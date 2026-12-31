"""Fused Triton Residual-Add + RMSNorm kernel (`res = x + residual; y = rmsnorm(res, w)`).

Eliminates 2 full `[T, H]` HBM round-trips per transformer sub-layer (attention + MLP)
compared to eager `residual = x + residual; y = rmsnorm(residual)`.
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


def reference_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-accumulated residual addition + RMSNorm returning `(normed, updated_residual)`."""
    res_fp32 = x.to(torch.float32) + residual.to(torch.float32)
    variance = res_fp32.pow(2).mean(dim=-1, keepdim=True)
    y = res_fp32 * torch.rsqrt(variance + eps) * weight.to(torch.float32)
    return y.to(x.dtype), res_fp32.to(residual.dtype)


if _HAS_TRITON:

    @triton.jit
    def _fused_add_rmsnorm_fwd_kernel(
        X_ptr,
        RES_ptr,
        W_ptr,
        Y_ptr,
        OUT_RES_ptr,
        stride_row,
        N: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        offs = row * stride_row + cols

        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RES_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        summed = x + r
        tl.store(OUT_RES_ptr + offs, summed.to(OUT_RES_ptr.dtype.element_ty), mask=mask)

        mean_sq = tl.sum(summed * summed, axis=0) / N
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = summed * rstd * w
        tl.store(Y_ptr + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    num_warps: int = 4,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused single-pass Triton Add+RMSNorm on CUDA with exact PyTorch fallback."""
    if not (_HAS_TRITON and x.is_cuda and residual.is_cuda):
        return reference_add_rmsnorm(x, residual, weight, eps)

    orig_shape = x.shape
    n = orig_shape[-1]
    block_size = triton.next_power_of_2(n)
    if block_size > 65536:
        return reference_add_rmsnorm(x, residual, weight, eps)

    x_2d = x.contiguous().view(-1, n)
    r_2d = residual.contiguous().view(-1, n)
    y_2d = torch.empty_like(x_2d)
    out_r_2d = torch.empty_like(r_2d)
    n_rows = x_2d.shape[0]

    _fused_add_rmsnorm_fwd_kernel[(n_rows,)](
        x_2d,
        r_2d,
        weight.contiguous(),
        y_2d,
        out_r_2d,
        x_2d.stride(0),
        N=n,
        EPS=eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y_2d.view(orig_shape), out_r_2d.view(orig_shape)
