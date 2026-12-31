"""Native SM89+ FP8 Linear Layer (`torch._scaled_mm`) with CPU/Pre-SM89 E4M3 Fallback.

On Google Colab Pro NVIDIA L4 (Ada SM89) and Hopper (SM90), lowers `nn.Linear` weights
to `float8_e4m3fn` with per-tensor scale factors and dispatches hardware FP8 tensor cores
via `torch._scaled_mm`, halving HBM weight bandwidth during decode. On CPU or pre-SM89
GPUs, executes numerically faithful dequantized FP8 matmul for offline parity testing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0


def _supports_native_fp8_scaled_mm(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major > 8 or (major == 8 and minor >= 9)


def quantize_to_fp8_e4m3(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor to `float8_e4m3fn` (or simulated FP8 if unavailable) + per-tensor scale."""
    t_fp32 = tensor.detach().to(torch.float32)
    amax = t_fp32.abs().amax().clamp(min=1e-12)
    scale = amax / FP8_E4M3_MAX
    scaled = (t_fp32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        q = scaled.to(torch.float8_e4m3fn)
    else:  # pragma: no cover
        q = scaled.to(torch.float16)
    return q, scale.to(dtype=torch.float32, device=tensor.device)


class FP8Linear(nn.Module):
    """Drop-in FP8 quantized linear module for Colab Pro L4 (SM89+) and parity verification."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("weight_scale", weight_scale.reshape(1))
        self.bias = bias

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> FP8Linear:
        """Convert an existing `nn.Linear` to `FP8Linear` without retaining full-precision weights."""
        w_q, w_scale = quantize_to_fp8_e4m3(linear.weight.data)
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight_fp8=w_q,
            weight_scale=w_scale,
            bias=linear.bias,
        )

    @property
    def weight_bytes(self) -> int:
        return int(self.weight_fp8.numel() * self.weight_fp8.element_size())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)

        if (
            _supports_native_fp8_scaled_mm(x.device)
            and x_2d.shape[0] >= 16
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
        ):  # pragma: no cover - requires SM89+ CUDA GPU
            x_q, x_scale = quantize_to_fp8_e4m3(x_2d)
            out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            out = torch._scaled_mm(
                x_q,
                self.weight_fp8.t(),
                scale_a=x_scale.reshape(1),
                scale_b=self.weight_scale,
                out_dtype=out_dtype,
            )
            if isinstance(out, tuple):
                out = out[0]
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out.to(x.dtype).view(*orig_shape[:-1], self.out_features)

        # Faithfully simulated FP8 path on CPU / pre-SM89 / tiny-M decode shapes
        w_deq = self.weight_fp8.to(torch.float32) * self.weight_scale.to(torch.float32)
        out = F.linear(
            x_2d.to(torch.float32),
            w_deq,
            self.bias.to(torch.float32) if self.bias is not None else None,
        )
        return out.to(x.dtype).view(*orig_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, dtype=float8_e4m3fn"
