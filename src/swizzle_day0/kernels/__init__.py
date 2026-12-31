"""Fused Triton kernels and FP8 linear primitives with exact PyTorch CPU/GPU fallbacks."""

from swizzle_day0.kernels.fp8_linear import FP8Linear, quantize_to_fp8_e4m3
from swizzle_day0.kernels.triton_fused_add_rmsnorm import fused_add_rmsnorm, reference_add_rmsnorm
from swizzle_day0.kernels.triton_paged_attn import (
    fused_paged_decode_attention,
    reference_paged_decode_attention,
)
from swizzle_day0.kernels.triton_qk_norm_rope import fused_qk_norm_rope, reference_qk_norm_rope
from swizzle_day0.kernels.triton_rmsnorm import TRITON_AVAILABLE, fused_rmsnorm, reference_rmsnorm
from swizzle_day0.kernels.triton_rope import fused_rope, reference_rope
from swizzle_day0.kernels.triton_swiglu import fused_swiglu, reference_swiglu

__all__ = [
    "FP8Linear",
    "TRITON_AVAILABLE",
    "fused_add_rmsnorm",
    "fused_paged_decode_attention",
    "fused_qk_norm_rope",
    "fused_rmsnorm",
    "fused_rope",
    "fused_swiglu",
    "quantize_to_fp8_e4m3",
    "reference_add_rmsnorm",
    "reference_paged_decode_attention",
    "reference_qk_norm_rope",
    "reference_rmsnorm",
    "reference_rope",
    "reference_swiglu",
]
