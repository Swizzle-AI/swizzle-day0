"""Tests for Stage 3 KernelHillclimber, Stage 4 Day0Verifier, and unified Day0Engine."""

from __future__ import annotations

from pathlib import Path

import torch

from swizzle_day0.engine import Day0Engine
from swizzle_day0.hillclimb import KernelCandidate, KernelHillclimber
from swizzle_day0.inspector import HardwareProfile, ModelInspector
from swizzle_day0.verifier import Day0Verifier
from tests.test_kernels_and_lowering import TinyDecoderLM


class DummySynthesizer:
    """Mock LLM kernel synthesizer verifying the pluggable synthesis protocol."""

    def __init__(self) -> None:
        self.called = False

    def propose(
        self,
        op_name: str,
        shape_info: dict[str, int],
        history: list[KernelCandidate],
    ) -> list[dict[str, int]]:
        self.called = True
        if op_name == "rmsnorm":
            return [{"num_warps": 1, "num_stages": 2}]
        return []


def test_kernel_hillclimber_tune_cache_and_synthesizer(tmp_path: Path) -> None:
    synth = DummySynthesizer()
    climber = KernelHillclimber(
        hardware=HardwareProfile.cpu_fallback(),
        cache_dir=tmp_path,
        synthesizer=synth,
        warmup=1,
        repeats=3,
    )
    res1 = climber.tune_rmsnorm(hidden_size=64, batch_tokens=16, dtype=torch.float32, device="cpu")
    assert res1.best_candidate.passed_correctness is True
    assert res1.best_candidate.cosine_sim >= 0.9999
    assert res1.from_cache is False
    assert synth.called is True
    assert (tmp_path / "cpu.json").exists()

    # Second run should hit persistent JSON cache!
    res2 = climber.tune_rmsnorm(hidden_size=64, batch_tokens=16, dtype=torch.float32, device="cpu")
    assert res2.from_cache is True
    assert res2.best_candidate.params == res1.best_candidate.params


def test_logit_parity_pass_and_fail() -> None:
    torch.manual_seed(0)
    ref = torch.randn(2, 8, 64)
    near = ref + 1e-4 * torch.randn_like(ref)
    rep_ok = Day0Verifier.verify_logits(ref, near)
    assert rep_ok.passed is True
    assert rep_ok.top1_match_rate == 1.0
    assert rep_ok.kl_divergence < 1e-4

    corrupted = -ref
    rep_bad = Day0Verifier.verify_logits(ref, corrupted)
    assert rep_bad.passed is False


def test_day0_engine_end_to_end_onboard_and_report(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = TinyDecoderLM(vocab=128, hidden=32, inter=64).eval()
    ir = ModelInspector.from_config_dict(
        "swizzle/tiny-day0-test",
        {
            "model_type": "qwen3",
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "vocab_size": 128,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
        },
    )
    engine = Day0Engine("swizzle/tiny-day0-test", hardware=HardwareProfile.colab_l4(), cache_dir=tmp_path)
    report = engine.onboard_module(
        model,
        ir,
        batch_tokens=16,
        verify_seq_len=8,
        verify_gen_len=4,
    )
    assert report.overall_passed is True
    assert report.lowering is not None
    assert report.lowering.rmsnorm_lowered == 2
    assert report.lowering.swiglu_lowered == 1
    assert set(report.hillclimb.keys()) == {"rmsnorm", "swiglu", "rope"}
    assert report.logit_parity is not None and report.logit_parity.passed is True
    assert report.token_parity is not None and report.token_parity.passed is True
    assert len(report.pareto_points) == 2

    md = report.render_markdown()
    assert "# Swizzle Day-0 Qualification Report" in md
    assert "Stage 1: Hardware & Memory Plan" in md
    assert "Stage 3: Closed-Loop Kernel Hillclimbing" in md
    assert "PASS" in md

    raw_json = report.to_json()
    assert '"overall_passed": true' in raw_json
