"""Stage 2: AutoDeploy-Style Automated Module & FX Graph Lowering.

Automatically discovers architecture-agnostic compute patterns inside any loaded Hugging Face
or PyTorch `nn.Module` and lowers them to fused Triton/FP8 modules without per-model boilerplate:
  - `RMSNorm` (including Gemma `(1 + weight)` unit-offset norms) -> `FusedRMSNorm`
  - `Add + RMSNorm` residual wrapper -> `FusedAddRMSNorm`
  - Split `gate_proj / up_proj / down_proj` SwiGLU MLPs -> `FusedSwiGLUMLP`
  - Packed `gate_up_proj / down_proj` SwiGLU MLPs (Phi-3/4, InternLM) -> `FusedGateUpSwiGLUMLP`
  - Eligible `nn.Linear` projections -> `FP8Linear` (SM89+ `torch._scaled_mm` on Colab L4)
  - `torch.fx` functional graph rewrite: `F.silu(gate) * up` -> `fused_swiglu(gate, up)`
"""

from __future__ import annotations

import operator
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from swizzle_day0.kernels import (
    FP8Linear,
    fused_add_rmsnorm,
    fused_rmsnorm,
    fused_swiglu,
)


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


class FusedAddRMSNorm(nn.Module):
    """Drop-in fused Residual-Add + RMSNorm module returning `(normed, updated_residual)`."""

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

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = (1.0 + self.weight.to(torch.float32)).to(self.weight.dtype) if self.add_unit_offset else self.weight
        return fused_add_rmsnorm(
            x,
            residual,
            w,
            eps=self.eps,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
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


class FusedGateUpSwiGLUMLP(nn.Module):
    """Drop-in fused SwiGLU MLP wrapper for packed `gate_up_proj` models (Phi-3/4, InternLM)."""

    def __init__(
        self,
        gate_up_proj: nn.Module,
        down_proj: nn.Module,
        block_size: int = 1024,
        num_warps: int = 4,
    ) -> None:
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.block_size = int(block_size)
        self.num_warps = int(num_warps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = fused_swiglu(gate, up, block_size=self.block_size, num_warps=self.num_warps)
        return self.down_proj(hidden)

    def extra_repr(self) -> str:
        return f"packed_gate_up=True, block_size={self.block_size}, warps={self.num_warps}"


@dataclass(frozen=True)
class LoweringRecord:
    """Single submodule or FX graph rewrite record emitted during Day-0 lowering."""

    path: str
    original_class: str
    lowered_class: str
    kind: str  # rmsnorm | swiglu | gate_up_swiglu | fp8_linear | fx_swiglu


@dataclass
class LoweringReport:
    """Summary of automated graph/module lowering applied to a model."""

    total_modules_scanned: int = 0
    rmsnorm_lowered: int = 0
    swiglu_lowered: int = 0
    gate_up_swiglu_lowered: int = 0
    fp8_linear_lowered: int = 0
    fx_swiglu_lowered: int = 0
    records: list[LoweringRecord] = field(default_factory=list)

    @property
    def total_lowered(self) -> int:
        return (
            self.rmsnorm_lowered
            + self.swiglu_lowered
            + self.gate_up_swiglu_lowered
            + self.fp8_linear_lowered
            + self.fx_swiglu_lowered
        )

    @property
    def estimated_hbm_roundtrips_saved_per_forward(self) -> int:
        return (
            2 * self.rmsnorm_lowered
            + 2 * (self.swiglu_lowered + self.gate_up_swiglu_lowered + self.fx_swiglu_lowered)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_modules_scanned": self.total_modules_scanned,
            "rmsnorm_lowered": self.rmsnorm_lowered,
            "swiglu_lowered": self.swiglu_lowered,
            "gate_up_swiglu_lowered": self.gate_up_swiglu_lowered,
            "fp8_linear_lowered": self.fp8_linear_lowered,
            "fx_swiglu_lowered": self.fx_swiglu_lowered,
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
    act = getattr(mod, "act_fn", getattr(mod, "activation_fn", None))
    if act is None:
        return True
    name = act.__class__.__name__.lower()
    if "silu" in name or "swish" in name:
        return True
    if callable(act) and getattr(act, "__name__", "").lower() in {"silu", "swish"}:
        return True
    return False


def _is_silu_node(node: fx.Node) -> bool:
    if node.op == "call_function" and node.target in (F.silu, torch.nn.functional.silu):
        return True
    return False


class Day0Lowerer:
    """Recursively lowers RMSNorm, SwiGLU (split + packed), FP8 Linear, and FX functional ops."""

    @staticmethod
    def is_rmsnorm_module(mod: nn.Module) -> bool:
        if isinstance(mod, (FusedRMSNorm, FusedAddRMSNorm)):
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
        if isinstance(mod, (FusedSwiGLUMLP, FusedGateUpSwiGLUMLP)):
            return False
        has_projs = (
            isinstance(getattr(mod, "gate_proj", None), nn.Module)
            and isinstance(getattr(mod, "up_proj", None), nn.Module)
            and isinstance(getattr(mod, "down_proj", None), nn.Module)
        )
        if not has_projs:
            return False
        return _is_silu_activation(mod)

    @staticmethod
    def is_gate_up_swiglu_mlp(mod: nn.Module) -> bool:
        if isinstance(mod, (FusedSwiGLUMLP, FusedGateUpSwiGLUMLP)):
            return False
        has_projs = (
            isinstance(getattr(mod, "gate_up_proj", None), nn.Module)
            and isinstance(getattr(mod, "down_proj", None), nn.Module)
        )
        if not has_projs:
            return False
        return _is_silu_activation(mod)

    @staticmethod
    def lower_fx_functional(model: nn.Module) -> tuple[nn.Module, int]:
        """Trace functional `F.silu(gate) * up` patterns via `torch.fx` and rewrite to `fused_swiglu`."""
        try:
            gm = fx.symbolic_trace(model)
        except Exception:
            return model, 0

        rewrites = 0
        graph = gm.graph
        for node in list(graph.nodes):
            if node.op == "call_function" and node.target in (operator.mul, torch.mul):
                if len(node.args) != 2:
                    continue
                lhs, rhs = node.args
                gate_node: fx.Node | None = None
                up_node: fx.Node | None = None
                silu_node: fx.Node | None = None
                if isinstance(lhs, fx.Node) and _is_silu_node(lhs) and isinstance(rhs, fx.Node):
                    silu_node = lhs
                    gate_node = lhs.args[0]  # type: ignore[assignment]
                    up_node = rhs
                elif isinstance(rhs, fx.Node) and _is_silu_node(rhs) and isinstance(lhs, fx.Node):
                    silu_node = rhs
                    gate_node = rhs.args[0]  # type: ignore[assignment]
                    up_node = lhs

                if silu_node is not None and gate_node is not None and up_node is not None:
                    with graph.inserting_before(node):
                        fused_node = graph.call_function(fused_swiglu, args=(gate_node, up_node))
                    node.replace_all_uses_with(fused_node)
                    graph.erase_node(node)
                    if len(silu_node.users) == 0:
                        graph.erase_node(silu_node)
                    rewrites += 1

        if rewrites > 0:
            graph.lint()
            gm.recompile()
            return gm, rewrites
        return model, 0

    @classmethod
    def lower(
        cls,
        model: nn.Module,
        *,
        lower_rmsnorm: bool = True,
        lower_swiglu: bool = True,
        lower_gate_up_swiglu: bool = True,
        lower_fp8_linear: bool = False,
        skip_fp8_names: tuple[str, ...] = ("lm_head", "embed_tokens"),
        lower_fx: bool = False,
        rmsnorm_config: dict[str, int] | None = None,
        swiglu_config: dict[str, int] | None = None,
    ) -> tuple[nn.Module, LoweringReport]:
        """Lower matched submodules (and optional FP8 linears / FX patterns) in-place."""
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
                    if lower_fp8_linear:
                        _walk(fused_mlp, full_path)
                    continue

                if lower_gate_up_swiglu and cls.is_gate_up_swiglu_mlp(child):
                    fused_packed = FusedGateUpSwiGLUMLP(
                        gate_up_proj=child.gate_up_proj,  # type: ignore[arg-type]
                        down_proj=child.down_proj,  # type: ignore[arg-type]
                        block_size=int(swi_cfg.get("block_size", 1024)),
                        num_warps=int(swi_cfg.get("num_warps", 4)),
                    )
                    setattr(parent, child_name, fused_packed)
                    report.gate_up_swiglu_lowered += 1
                    report.records.append(
                        LoweringRecord(
                            path=full_path,
                            original_class=child.__class__.__name__,
                            lowered_class="FusedGateUpSwiGLUMLP",
                            kind="gate_up_swiglu",
                        )
                    )
                    if lower_fp8_linear:
                        _walk(fused_packed, full_path)
                    continue

                if (
                    lower_fp8_linear
                    and isinstance(child, nn.Linear)
                    and child.in_features % 16 == 0
                    and child.out_features % 16 == 0
                    and not any(skip in full_path for skip in skip_fp8_names)
                ):
                    fp8_mod = FP8Linear.from_linear(child)
                    setattr(parent, child_name, fp8_mod)
                    report.fp8_linear_lowered += 1
                    report.records.append(
                        LoweringRecord(
                            path=full_path,
                            original_class=child.__class__.__name__,
                            lowered_class="FP8Linear",
                            kind="fp8_linear",
                        )
                    )
                    continue

                _walk(child, full_path)

        _walk(model, "")

        if lower_fx:
            model, fx_count = cls.lower_fx_functional(model)
            if fx_count > 0:
                report.fx_swiglu_lowered = fx_count
                report.records.append(
                    LoweringRecord(
                        path="<fx.graph>",
                        original_class="F.silu(gate) * up",
                        lowered_class="fused_swiglu",
                        kind="fx_swiglu",
                    )
                )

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
            if isinstance(mod, (FusedRMSNorm, FusedAddRMSNorm)) and rmsnorm_params:
                if "num_warps" in rmsnorm_params:
                    mod.num_warps = int(rmsnorm_params["num_warps"])
                if "num_stages" in rmsnorm_params:
                    mod.num_stages = int(rmsnorm_params["num_stages"])
                updated += 1
            elif isinstance(mod, (FusedSwiGLUMLP, FusedGateUpSwiGLUMLP)) and swiglu_params:
                if "block_size" in swiglu_params:
                    mod.block_size = int(swiglu_params["block_size"])
                if "num_warps" in swiglu_params:
                    mod.num_warps = int(swiglu_params["num_warps"])
                updated += 1
        return updated
