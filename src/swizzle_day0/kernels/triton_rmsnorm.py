"""Fused Triton RMSNorm kernel with exact PyTorch fallback."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU/Windows environments without triton
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def reference_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact FP32-accumulated RMSNorm reference matching Llama/Qwen/Gemma/OLMo."""
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    y = x_fp32 * torch.rsqrt(variance + eps)
    return (y * weight.to(torch.float32)).to(x.dtype)


if TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        N: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_ptrs = X_ptr + row_idx * stride_x_row + cols
        x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = x * rstd * w

        y_ptrs = Y_ptr + row_idx * stride_y_row + cols
        tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Run fused single-pass Triton RMSNorm on CUDA, falling back to exact PyTorch on CPU."""
    if not (TRITON_AVAILABLE and x.is_cuda):
        return reference_rmsnorm(x, weight, eps)

    orig_shape = x.shape
    n = orig_shape[-1]
    block_size = triton.next_power_of_2(n)
    if block_size > 65536:
        return reference_rmsnorm(x, weight, eps)

    x_2d = x.contiguous().view(-1, n)
    y_2d = torch.empty_like(x_2d)
    n_rows = x_2d.shape[0]
    _rmsnorm_fwd_kernel[(n_rows,)](
        x_2d,
        weight.contiguous(),
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        N=n,
        EPS=eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y_2d.view(orig_shape)
