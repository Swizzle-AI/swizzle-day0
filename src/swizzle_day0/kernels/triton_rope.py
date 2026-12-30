"""Fused Triton Rotary Position Embedding (RoPE) kernel with exact PyTorch fallback."""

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


def reference_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE to `[batch, seq, heads, head_dim]` using `[seq, head_dim//2]` cos/sin."""
    x_fp32 = x.to(torch.float32)
    half = x_fp32.shape[-1] // 2
    x1 = x_fp32[..., :half]
    x2 = x_fp32[..., half:]
    c = cos.to(torch.float32).unsqueeze(0).unsqueeze(2)
    s = sin.to(torch.float32).unsqueeze(0).unsqueeze(2)
    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


if _HAS_TRITON:

    @triton.jit
    def _rope_fwd_kernel(
        X_ptr,
        COS_ptr,
        SIN_ptr,
        Y_ptr,
        stride_b,
        stride_s,
        stride_h,
        stride_cos_s,
        HALF_DIM: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_h = tl.program_id(2)

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_DIM

        base = pid_bh * stride_b + pid_s * stride_s + pid_h * stride_h
        x1 = tl.load(X_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + base + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)

        c = tl.load(COS_ptr + pid_s * stride_cos_s + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(SIN_ptr + pid_s * stride_cos_s + offs, mask=mask, other=0.0).to(tl.float32)

        y1 = x1 * c - x2 * s
        y2 = x2 * c + x1 * s

        tl.store(Y_ptr + base + offs, y1.to(Y_ptr.dtype.element_ty), mask=mask)
        tl.store(Y_ptr + base + HALF_DIM + offs, y2.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_warps: int = 2,
) -> torch.Tensor:
    """Apply fused RoPE on CUDA, falling back to exact PyTorch on CPU."""
    if not (_HAS_TRITON and x.is_cuda):
        return reference_rope(x, cos, sin)

    x_c = x.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    y = torch.empty_like(x_c)
    b, s, h, d = x_c.shape
    half = d // 2
    block_half = triton.next_power_of_2(half)
    _rope_fwd_kernel[(b, s, h)](
        x_c,
        cos_c,
        sin_c,
        y,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        cos_c.stride(0),
        HALF_DIM=half,
        BLOCK_HALF=block_half,
        num_warps=num_warps,
    )
    return y
