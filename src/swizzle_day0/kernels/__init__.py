"""Fused Triton kernels with exact PyTorch CPU/GPU fallbacks."""

from swizzle_day0.kernels.triton_rmsnorm import TRITON_AVAILABLE, fused_rmsnorm, reference_rmsnorm
from swizzle_day0.kernels.triton_rope import fused_rope, reference_rope
from swizzle_day0.kernels.triton_swiglu import fused_swiglu, reference_swiglu

__all__ = [
    "TRITON_AVAILABLE",
    "fused_rmsnorm",
    "fused_rope",
    "fused_swiglu",
    "reference_rmsnorm",
    "reference_rope",
    "reference_swiglu",
]
