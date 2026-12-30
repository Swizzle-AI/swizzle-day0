"""Stage 2: AutoDeploy-Style Automated Module & Graph Lowering.

Automatically discovers architecture-agnostic compute patterns (RMSNorm, SwiGLU gated MLPs)
inside any loaded Hugging Face or PyTorch `nn.Module` and lowers them in-place to fused
Triton-backed modules without writing per-model boilerplate or duplicating weight tensors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from swizzle_day0.kernels import fused_rmsnorm, fused_swiglu


class FusedRMSNorm(nn.Module):
    """Drop-in fused Triton RMSNorm wrapper preserving original weight storage (zero copy)."""

    def __init__(
        self,
        weight: nn.Parameter,
        eps: float = 1e-6,
        add_unit_offset: bool = False,
        num_warps: int = 4,
        num_stages: int = 2,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.eps = float(eps)
        self.add_unit_offset = bool(add_unit_offset)
        self.num_warps = int(num_warps)
        self.num_stages = int(num_stages)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w = (1.0 + self.weight.to(torch.float32)).to(self.weight.dtype) if self.add_unit_offset else self.weight
        return fused_rmsnorm(
            hidden_states,
            w,
            eps=self.eps,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )

    def extra_repr(self) -> str:
        return (
            f"shape={tuple(self.weight.shape)}, eps={self.eps}, "
            f"unit_offset={self.add_unit_offset}, warps={self.num_warps}, stages={self.num_stages}"
        )


class FusedSwiGLUMLP(nn.Module):
    """Drop-in fused SwiGLU MLP wrapper (`down_proj(fused_swiglu(gate_proj(x), up_proj(x)))`)."""

    def __init__(
        self,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        down_proj: nn.Module,
        block_size: int = 1024,
        num_warps: int = 4,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.block_size = int(block_size)
        self.num_warps = int(num_warps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        hidden = fused_swiglu(gate, up, block_size=self.block_size, num_warps=self.num_warps)
        return self.down_proj(hidden)

    def extra_repr(self) -> str:
        return f"block_size={self.block_size}, warps={self.num_warps}"


@dataclass(frozen=True)
class LoweringRecord:
    """Single submodule rewrite record emitted during Day-0 lowering."""

    path: str
    original_class: str
    lowered_class: str
    kind: str  # rmsnorm | swiglu


@dataclass
class LoweringReport:
    """Summary of automated graph/module lowering applied to a model."""

    total_modules_scanned: int = 0
    rmsnorm_lowered: int = 0
    swiglu_lowered: int = 0
    records: list[LoweringRecord] = field(default_factory=list)

    @property
    def total_lowered(self) -> int:
        return self.rmsnorm_lowered + self.swiglu_lowered

    @property
    def estimated_hbm_roundtrips_saved_per_forward(self) -> int:
        # Fused RMSNorm eliminates ~2 intermediate passes; fused SwiGLU eliminates 2 tensor writes/reads.
        return 2 * self.rmsnorm_lowered + 2 * self.swiglu_lowered

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_modules_scanned": self.total_modules_scanned,
            "rmsnorm_lowered": self.rmsnorm_lowered,
            "swiglu_lowered": self.swiglu_lowered,
            "total_lowered": self.total_lowered,
            "estimated_hbm_roundtrips_saved_per_forward": self.estimated_hbm_roundtrips_saved_per_forward,
            "records": [asdict(r) for r in self.records],
        }


def _extract_eps(mod: nn.Module) -> float:
    for attr in ("variance_epsilon", "eps", "epsilon", "layer_norm_eps"):
        val = getattr(mod, attr, None)
        if isinstance(val, (int, float)):
            return float(val)
    return 1e-6


def _is_silu_activation(mod: nn.Module) -> bool:
    act = getattr(mod, "act_fn", None)
    if act is None:
        return True
    name = act.__class__.__name__.lower()
    if "silu" in name or "swish" in name:
        return True
    if callable(act) and getattr(act, "__name__", "").lower() in {"silu", "swish"}:
        return True
    return False


class Day0Lowerer:
    """Recursively lowers RMSNorm and SwiGLU blocks in any PyTorch / HF transformer."""

    @staticmethod
    def is_rmsnorm_module(mod: nn.Module) -> bool:
        if isinstance(mod, FusedRMSNorm):
            return False
        cls_name = mod.__class__.__name__.lower()
        if "rmsnorm" not in cls_name:
            return False
        weight = getattr(mod, "weight", None)
        return isinstance(weight, nn.Parameter) and weight.ndim == 1

    @staticmethod
    def is_gemma_unit_offset_rmsnorm(mod: nn.Module) -> bool:
        cls_name = mod.__class__.__name__.lower()
        if "gemma" in cls_name and "rmsnorm" in cls_name:
            return True
        return bool(getattr(mod, "add_unit_offset", False))

    @staticmethod
    def is_swiglu_mlp(mod: nn.Module) -> bool:
        if isinstance(mod, FusedSwiGLUMLP):
            return False
        has_projs = (
            isinstance(getattr(mod, "gate_proj", None), nn.Module)
            and isinstance(getattr(mod, "up_proj", None), nn.Module)
            and isinstance(getattr(mod, "down_proj", None), nn.Module)
        )
        if not has_projs:
            return False
        return _is_silu_activation(mod)

    @classmethod
    def lower(
        cls,
        model: nn.Module,
        *,
        lower_rmsnorm: bool = True,
        lower_swiglu: bool = True,
        rmsnorm_config: dict[str, int] | None = None,
        swiglu_config: dict[str, int] | None = None,
    ) -> tuple[nn.Module, LoweringReport]:
        """Lower matched submodules in-place with zero weight duplication."""
        report = LoweringReport()
        rms_cfg = rmsnorm_config or {}
        swi_cfg = swiglu_config or {}

        def _walk(parent: nn.Module, prefix: str) -> None:
            for child_name, child in list(parent.named_children()):
                report.total_modules_scanned += 1
                full_path = f"{prefix}.{child_name}" if prefix else child_name

                if lower_rmsnorm and cls.is_rmsnorm_module(child):
                    fused = FusedRMSNorm(
                        weight=child.weight,  # type: ignore[arg-type]
                        eps=_extract_eps(child),
                        add_unit_offset=cls.is_gemma_unit_offset_rmsnorm(child),
                        num_warps=int(rms_cfg.get("num_warps", 4)),
                        num_stages=int(rms_cfg.get("num_stages", 2)),
                    )
                    setattr(parent, child_name, fused)
                    report.rmsnorm_lowered += 1
                    report.records.append(
                        LoweringRecord(
                            path=full_path,
                            original_class=child.__class__.__name__,
                            lowered_class="FusedRMSNorm",
                            kind="rmsnorm",
                        )
                    )
                    continue

                if lower_swiglu and cls.is_swiglu_mlp(child):
                    fused_mlp = FusedSwiGLUMLP(
                        gate_proj=child.gate_proj,  # type: ignore[arg-type]
                        up_proj=child.up_proj,  # type: ignore[arg-type]
                        down_proj=child.down_proj,  # type: ignore[arg-type]
                        block_size=int(swi_cfg.get("block_size", 1024)),
                        num_warps=int(swi_cfg.get("num_warps", 4)),
                    )
                    setattr(parent, child_name, fused_mlp)
                    report.swiglu_lowered += 1
                    report.records.append(
                        LoweringRecord(
                            path=full_path,
                            original_class=child.__class__.__name__,
                            lowered_class="FusedSwiGLUMLP",
                            kind="swiglu",
                        )
                    )
                    continue

                _walk(child, full_path)

        _walk(model, "")
        return model, report

    @staticmethod
    def apply_tuned_configs(
        model: nn.Module,
        *,
        rmsnorm_params: dict[str, int] | None = None,
        swiglu_params: dict[str, int] | None = None,
    ) -> int:
        """Hot-inject winning kernel launch hyperparameters from Stage 3 hillclimbing."""
        updated = 0
        for mod in model.modules():
            if isinstance(mod, FusedRMSNorm) and rmsnorm_params:
                if "num_warps" in rmsnorm_params:
                    mod.num_warps = int(rmsnorm_params["num_warps"])
                if "num_stages" in rmsnorm_params:
                    mod.num_stages = int(rmsnorm_params["num_stages"])
                updated += 1
            elif isinstance(mod, FusedSwiGLUMLP) and swiglu_params:
                if "block_size" in swiglu_params:
                    mod.block_size = int(swiglu_params["block_size"])
                if "num_warps" in swiglu_params:
                    mod.num_warps = int(swiglu_params["num_warps"])
                updated += 1
        return updated
