"""Fused Triton SwiGLU activation kernel (`silu(gate) * up`) eliminating HBM round-trips."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def reference_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch SwiGLU reference."""
    return (F.silu(gate.to(torch.float32)) * up.to(torch.float32)).to(gate.dtype)


if _HAS_TRITON:

    @triton.jit
    def _swiglu_fwd_kernel(
        GATE_ptr,
        UP_ptr,
        OUT_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        g = tl.load(GATE_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UP_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        silu_g = g * tl.sigmoid(g)
        out = silu_g * u
        tl.store(OUT_ptr + offs, out.to(OUT_ptr.dtype.element_ty), mask=mask)


def fused_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    block_size: int = 1024,
    num_warps: int = 4,
) -> torch.Tensor:
    """Fused SRAM `silu(gate) * up` on CUDA (saves 2 HBM transfers vs eager PyTorch)."""
    if not (_HAS_TRITON and gate.is_cuda and up.is_cuda):
        return reference_swiglu(gate, up)

    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n_elements = gate_c.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    _swiglu_fwd_kernel[grid](
        gate_c,
        up_c,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return out
