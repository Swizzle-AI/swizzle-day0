"""Tests for fused kernels (RMSNorm, SwiGLU, RoPE) and Stage 2 Day0Lowerer."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from swizzle_day0.kernels import (
    fused_rmsnorm,
    fused_rope,
    fused_swiglu,
    reference_rmsnorm,
    reference_rope,
    reference_swiglu,
)
from swizzle_day0.lowering import Day0Lowerer, FusedRMSNorm, FusedSwiGLUMLP


class MockLlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return reference_rmsnorm(x, self.weight, self.variance_epsilon)


class MockGemmaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return reference_rmsnorm(x, 1.0 + self.weight, self.eps)


class MockSwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TinyDecoderLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 32, inter: int = 64, gemma_norm: bool = False) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        norm_cls = MockGemmaRMSNorm if gemma_norm else MockLlamaRMSNorm
        self.norm1 = norm_cls(hidden)
        self.mlp = MockSwiGLUMLP(hidden, inter)
        self.final_norm = norm_cls(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        h = h + self.mlp(self.norm1(h))
        return self.lm_head(self.final_norm(h))


def test_kernel_numerical_parity() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 16, 64)
    w = torch.randn(64)
    assert torch.allclose(fused_rmsnorm(x, w), reference_rmsnorm(x, w), atol=1e-5)

    g = torch.randn(4, 128)
    u = torch.randn(4, 128)
    assert torch.allclose(fused_swiglu(g, u), reference_swiglu(g, u), atol=1e-5)

    q = torch.randn(2, 8, 4, 32)
    angles = torch.linspace(0, 2.0, 8 * 16).view(8, 16)
    cos, sin = torch.cos(angles), torch.sin(angles)
    assert torch.allclose(fused_rope(q, cos, sin), reference_rope(q, cos, sin), atol=1e-5)


def test_day0_lowerer_llama_zero_copy_and_exact_parity() -> None:
    torch.manual_seed(42)
    ref = TinyDecoderLM(gemma_norm=False).eval()
    cand = copy.deepcopy(ref).eval()

    orig_norm_weight = cand.norm1.weight
    orig_gate_weight = cand.mlp.gate_proj.weight

    lowered, report = Day0Lowerer.lower(cand, rmsnorm_config={"num_warps": 8}, swiglu_config={"block_size": 2048})
    assert report.rmsnorm_lowered == 2
    assert report.swiglu_lowered == 1
    assert isinstance(lowered.norm1, FusedRMSNorm)
    assert isinstance(lowered.mlp, FusedSwiGLUMLP)
    # Zero weight duplication: parameter objects must be identical!
    assert lowered.norm1.weight is orig_norm_weight
    assert lowered.mlp.gate_proj.weight is orig_gate_weight
    assert lowered.norm1.num_warps == 8
    assert lowered.mlp.block_size == 2048

    ids = torch.randint(0, 128, (2, 10))
    with torch.inference_mode():
        y_ref = ref(ids)
        y_cand = lowered(ids)
    assert torch.allclose(y_ref, y_cand, atol=1e-5)

    updated = Day0Lowerer.apply_tuned_configs(
        lowered, rmsnorm_params={"num_warps": 4, "num_stages": 3}, swiglu_params={"block_size": 512, "num_warps": 4}
    )
    assert updated == 3
    assert lowered.norm1.num_stages == 3
    assert lowered.mlp.block_size == 512


def test_day0_lowerer_gemma_unit_offset_rmsnorm() -> None:
    torch.manual_seed(7)
    ref = TinyDecoderLM(gemma_norm=True).eval()
    cand = copy.deepcopy(ref).eval()

    lowered, report = Day0Lowerer.lower(cand)
    assert report.rmsnorm_lowered == 2
    assert isinstance(lowered.norm1, FusedRMSNorm)
    assert lowered.norm1.add_unit_offset is True

    ids = torch.randint(0, 128, (2, 8))
    with torch.inference_mode():
        assert torch.allclose(ref(ids), lowered(ids), atol=1e-5)


def test_day0_lowerer_skips_non_silu_mlp() -> None:
    class GeluMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(16, 32, bias=False)
            self.up_proj = nn.Linear(16, 32, bias=False)
            self.down_proj = nn.Linear(32, 16, bias=False)
            self.act_fn = F.gelu

    m = GeluMLP()
    _, report = Day0Lowerer.lower(m)
    assert report.swiglu_lowered == 0
