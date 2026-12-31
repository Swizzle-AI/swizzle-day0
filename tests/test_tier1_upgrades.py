"""Comprehensive unit tests for Swizzle Day-0 v0.2.0 (Tier 1 Upgrades)."""

from __future__ import annotations

import copy
import http.server
import json
import socketserver
import struct
import threading
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from swizzle_day0.agent_v import AgentVSynthesizer
from swizzle_day0.hillclimb import KernelHillclimber
from swizzle_day0.inspector import (
    ChatTemplateAudit,
    HardwarePlanner,
    HardwareProfile,
    ModelInspector,
    QuantizationInfo,
    TensorLayoutAudit,
    read_safetensors_header_remote,
)
from swizzle_day0.kernels import (
    FP8Linear,
    fused_add_rmsnorm,
    fused_qk_norm_rope,
    reference_add_rmsnorm,
    reference_qk_norm_rope,
)
from swizzle_day0.lowering import Day0Lowerer, FusedAddRMSNorm, FusedGateUpSwiGLUMLP


def _build_safetensors_blob(header: dict[str, Any]) -> bytes:
    raw_hdr = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * 128


def test_remote_http_range_safetensors_header_and_layout_audit() -> None:
    fake_header = {
        "__metadata__": {"format": "pt"},
        "model.layers.0.self_attn.qkv_proj.weight": {"dtype": "F8_E4M3", "shape": [4096, 4096], "data_offsets": [0, 1]},
        "model.layers.0.self_attn.qkv_proj.weight_scale_inv": {"dtype": "F32", "shape": [32, 32], "data_offsets": [1, 2]},
        "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128], "data_offsets": [2, 3]},
        "model.layers.0.mlp.gate_up_proj.weight": {"dtype": "F8_E4M3", "shape": [8192, 4096], "data_offsets": [3, 4]},
    }
    blob = _build_safetensors_blob(fake_header)

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            rng = self.headers.get("Range", "")
            assert rng.startswith("bytes=")
            start_s, end_s = rng.replace("bytes=", "").split("-")
            start, end = int(start_s), int(end_s)
            chunk = blob[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    with socketserver.TCPServer(("127.0.0.1", 0), RangeHandler) as srv:
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            parsed = read_safetensors_header_remote(f"http://127.0.0.1:{port}/model.safetensors")
        finally:
            srv.shutdown()

    audit = TensorLayoutAudit.from_header(parsed)
    assert audit.inspected_via_header is True
    assert audit.tensor_count == 4
    assert audit.has_qk_norm is True
    assert audit.has_fused_qkv is True
    assert audit.has_fused_gate_up is True
    assert audit.has_fp8_block_scales is True
    assert audit.dominant_dtype == "F8_E4M3"


def test_prequantized_checkpoint_parsing_and_planner() -> None:
    cfg = {
        "model_type": "qwen3",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 12288,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    }
    q = QuantizationInfo.from_config(cfg)
    assert q.is_prequantized is True
    assert q.effective_precision == "FP8"
    assert q.weight_block_size == (128, 128)

    ir = ModelInspector.from_config_dict("Qwen/Qwen3-8B-FP8", cfg)
    plan = HardwarePlanner.plan(ir, hardware=HardwareProfile.colab_l4())
    assert plan.fits_in_vram is True
    assert plan.recommended_precision == "FP8"
    # Should NOT re-add --quantization fp8 when checkpoint is already pre-quantized
    assert "--quantization fp8" not in plan.vllm_day0_command
    assert "--kv-cache-dtype fp8" in plan.vllm_day0_command


def test_hybrid_ssm_and_sliding_layer_memory_accounting() -> None:
    # Nemotron-H / Jamba style hybrid: 2 attention layers + 6 Mamba SSM layers
    cfg = {
        "model_type": "jamba",
        "num_hidden_layers": 8,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 6144,
        "vocab_size": 32000,
        "hybrid_override_pattern": "MMM*MMM*",
        "mamba_num_heads": 32,
        "mamba_head_dim": 64,
        "ssm_state_size": 128,
    }
    ir = ModelInspector.from_config_dict("hybrid/jamba-test", cfg)
    assert ir.attention_kind == "Hybrid"
    assert ir.hybrid.is_hybrid is True
    assert ir.hybrid.full_attention_layers == 2
    assert ir.hybrid.linear_or_ssm_layers == 6
    # KV cache should ONLY count the 2 attention layers (not all 8)!
    assert ir.kv_bytes_per_token("BF16") == 2 * 2 * 4 * 128 * 2
    assert ir.recurrent_state_bytes_per_seq() == 6 * (32 * 64 * 128 * 4)


def test_live_jinja2_chat_template_fuzzer() -> None:
    pytest.importorskip("jinja2")

    safe_tpl = (
        "{%- if tools is iterable and tools is not none and tools | length > 0 %}TOOLS{% endif %}"
        "{%- for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}"
    )
    ok_audit = ChatTemplateAudit.analyze(safe_tpl, run_live_fuzz=True)
    assert ok_audit.fuzz_cases_total == 6
    assert ok_audit.fuzz_cases_passed == 6
    assert ok_audit.fuzz_errors == ()

    # Broken template: calls `tools | length` when tools=None -> must fail live fuzz!
    broken_tpl = "{% if tools is defined and tools | length > 0 %}T{% endif %}{{ messages[0]['content'] }}"
    bad_audit = ChatTemplateAudit.analyze(broken_tpl, run_live_fuzz=True)
    assert bad_audit.fuzz_cases_total == 6
    assert bad_audit.fuzz_cases_passed < 6
    assert len(bad_audit.fuzz_errors) >= 1


def test_fused_add_rmsnorm_and_qk_norm_rope_parity() -> None:
    torch.manual_seed(11)
    x = torch.randn(2, 12, 64)
    res = torch.randn(2, 12, 64)
    w = torch.randn(64)

    y_f, r_f = fused_add_rmsnorm(x, res, w)
    y_r, r_r = reference_add_rmsnorm(x, res, w)
    assert torch.allclose(y_f, y_r, atol=1e-5)
    assert torch.allclose(r_f, r_r, atol=1e-5)

    mod = FusedAddRMSNorm(nn.Parameter(w.clone()))
    y_m, r_m = mod(x, res)
    assert torch.allclose(y_m, y_r, atol=1e-5)
    assert torch.allclose(r_m, r_r, atol=1e-5)

    q = torch.randn(2, 8, 4, 32)
    qw = torch.randn(32)
    angles = torch.linspace(0.0, 2.0, 8 * 16).view(8, 16)
    cos, sin = torch.cos(angles), torch.sin(angles)
    for unit_off in (False, True):
        out_f = fused_qk_norm_rope(q, qw, cos, sin, add_unit_offset=unit_off)
        out_r = reference_qk_norm_rope(q, qw, cos, sin, add_unit_offset=unit_off)
        assert torch.allclose(out_f, out_r, atol=1e-5)


def test_gate_up_swiglu_fp8_linear_and_fx_functional_lowering() -> None:
    torch.manual_seed(5)

    class PhiStyleMLP(nn.Module):
        def __init__(self, hidden: int = 32, inter: int = 64) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(hidden, inter * 2, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g, u = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(self.act_fn(g) * u)

    class PackedBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = PhiStyleMLP(32, 64)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.mlp(x))

    ref = PackedBlock().eval()
    cand = copy.deepcopy(ref).eval()
    lowered, rep = Day0Lowerer.lower(cand, lower_fp8_linear=True)
    assert rep.gate_up_swiglu_lowered == 1
    assert rep.fp8_linear_lowered == 2  # gate_up_proj + down_proj; lm_head skipped!
    assert isinstance(lowered.mlp, FusedGateUpSwiGLUMLP)
    assert isinstance(lowered.mlp.gate_up_proj, FP8Linear)
    assert isinstance(lowered.lm_head, nn.Linear)

    x = torch.randn(2, 6, 32)
    with torch.inference_mode():
        y_ref = ref(x)
        y_cand = lowered(x)
    cos = float(F.cosine_similarity(y_ref.reshape(-1), y_cand.reshape(-1), dim=0).item())
    assert cos > 0.995

    # Functional FX rewrite test (no wrapper MLP class)
    class FunctionalSwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_g = nn.Linear(32, 64, bias=False)
            self.w_u = nn.Linear(32, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(self.w_g(x)) * self.w_u(x)

    f_ref = FunctionalSwiGLU().eval()
    f_cand = copy.deepcopy(f_ref).eval()
    gm, fx_rep = Day0Lowerer.lower(f_cand, lower_fx=True)
    assert fx_rep.fx_swiglu_lowered == 1
    assert torch.allclose(f_ref(x), gm(x), atol=1e-5)


def test_hillclimb_fused_ops_and_agent_v_subprocess_sandbox() -> None:
    synth = AgentVSynthesizer(hardware=HardwareProfile.cpu_fallback(), timeout_s=20.0)
    climber = KernelHillclimber(
        hardware=HardwareProfile.cpu_fallback(),
        synthesizer=synth,
        warmup=1,
        repeats=3,
    )
    res_add = climber.tune_add_rmsnorm(hidden_size=64, batch_tokens=16, dtype=torch.float32, device="cpu")
    assert res_add.best_candidate.passed_correctness is True
    assert res_add.roofline_bottleneck in {"hbm-bandwidth-saturated", "launch-latency-bound", "memory-access-underutilized"}

    res_qk = climber.tune_qk_norm_rope(num_heads=4, head_dim=32, seq_len=8, dtype=torch.float32, device="cpu")
    assert res_qk.best_candidate.passed_correctness is True

    # Built-in Agent V subprocess synthesis campaign
    run = synth.synthesize_and_verify("rmsnorm", rounds=2, bench_tokens=16, bench_hidden=64, device="cpu")
    assert run.best is not None
    assert run.best.passed is True
    assert run.best.shapes_tested == 4
    assert run.best.cosine_sim >= 0.9999

    # Broken/NaN kernel must be cleanly rejected inside the subprocess sandbox!
    bad_eval = synth.evaluate_in_sandbox(
        "rmsnorm",
        "def candidate_kernel(x, w, eps=1e-6):\n    return torch.full_like(x, float('nan'))\n",
        device="cpu",
    )
    assert bad_eval.passed is False
    assert bad_eval.error_msg is not None and "Non-finite" in bad_eval.error_msg

    crash_eval = synth.evaluate_in_sandbox(
        "rmsnorm",
        "def candidate_kernel(x, w, eps=1e-6):\n    raise RuntimeError('simulated kernel crash')\n",
        device="cpu",
    )
    assert crash_eval.passed is False
    assert crash_eval.error_msg is not None and "simulated kernel crash" in crash_eval.error_msg
