"""Fused Triton Per-Head QK-Norm + Rotary Position Embedding (RoPE) kernel.

Modern 2025/2026 Day-0 architectures (Qwen3, Gemma 3/4, OLMo 2/3) apply per-head RMSNorm
to Q and K right before RoPE. Fusing both ops in SRAM eliminates an intermediate
`[B, S, H, D]` HBM write + read per attention layer.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def reference_qk_norm_rope(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    add_unit_offset: bool = False,
) -> torch.Tensor:
    """Exact FP32 per-head RMSNorm followed by half-split RoPE on `[B, S, H, D]`."""
    x_fp32 = x.to(torch.float32)
    var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    w = norm_weight.to(torch.float32)
    if add_unit_offset:
        w = 1.0 + w
    normed = x_fp32 * torch.rsqrt(var + eps) * w

    half = normed.shape[-1] // 2
    x1 = normed[..., :half]
    x2 = normed[..., half:]
    c = cos.to(torch.float32).unsqueeze(0).unsqueeze(2)
    s = sin.to(torch.float32).unsqueeze(0).unsqueeze(2)
    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


if _HAS_TRITON:

    @triton.jit
    def _qk_norm_rope_fwd_kernel(
        X_ptr,
        W_ptr,
        COS_ptr,
        SIN_ptr,
        Y_ptr,
        stride_b,
        stride_s,
        stride_h,
        stride_cos_s,
        HALF_DIM: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        EPS: tl.constexpr,
        UNIT_OFFSET: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_h = tl.program_id(2)

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_DIM

        base = pid_b * stride_b + pid_s * stride_s + pid_h * stride_h
        x1 = tl.load(X_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + base + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)

        w1 = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        if UNIT_OFFSET:
            w1 = w1 + 1.0
            w2 = w2 + 1.0

        sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=0)
        rstd = tl.math.rsqrt(sum_sq / (2 * HALF_DIM) + EPS)

        n1 = x1 * rstd * w1
        n2 = x2 * rstd * w2

        c = tl.load(COS_ptr + pid_s * stride_cos_s + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(SIN_ptr + pid_s * stride_cos_s + offs, mask=mask, other=0.0).to(tl.float32)

        y1 = n1 * c - n2 * s
        y2 = n2 * c + n1 * s

        tl.store(Y_ptr + base + offs, y1.to(Y_ptr.dtype.element_ty), mask=mask)
        tl.store(Y_ptr + base + HALF_DIM + offs, y2.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_qk_norm_rope(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    add_unit_offset: bool = False,
    num_warps: int = 2,
) -> torch.Tensor:
    """Run fused per-head QK-Norm + RoPE on CUDA, falling back to exact PyTorch on CPU."""
    if not (_HAS_TRITON and x.is_cuda):
        return reference_qk_norm_rope(x, norm_weight, cos, sin, eps=eps, add_unit_offset=add_unit_offset)

    x_c = x.contiguous()
    w_c = norm_weight.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    y = torch.empty_like(x_c)
    b, s, h, d = x_c.shape
    half = d // 2
    block_half = triton.next_power_of_2(half)

    _qk_norm_rope_fwd_kernel[(b, s, h)](
        x_c,
        w_c,
        cos_c,
        sin_c,
        y,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        cos_c.stride(0),
        HALF_DIM=half,
        BLOCK_HALF=block_half,
        EPS=eps,
        UNIT_OFFSET=add_unit_offset,
        num_warps=num_warps,
    )
    return y
