"""Swizzle Day-0: Autonomous Day-0 LLM Inference Onboarding & Kernel Hillclimbing Engine."""

from swizzle_day0.engine import Day0Engine
from swizzle_day0.hillclimb import (
    HillclimbResult,
    KernelCandidate,
    KernelHillclimber,
    KernelSynthesizer,
)
from swizzle_day0.inspector import (
    ChatTemplateAudit,
    ColabExecutionPlan,
    HardwarePlanner,
    HardwareProfile,
    ModelInspector,
    ModelIR,
)
from swizzle_day0.kv_cache import PagedKVCache, PrefixBlockTable
from swizzle_day0.lowering import Day0Lowerer, FusedRMSNorm, FusedSwiGLUMLP, LoweringReport
from swizzle_day0.verifier import (
    Day0QualificationReport,
    Day0Verifier,
    LogitParityReport,
    ParetoPoint,
    TokenParityReport,
)

__version__ = "0.1.0"

__all__ = [
    "ChatTemplateAudit",
    "ColabExecutionPlan",
    "Day0Engine",
    "Day0Lowerer",
    "Day0QualificationReport",
    "Day0Verifier",
    "FusedRMSNorm",
    "FusedSwiGLUMLP",
    "HardwarePlanner",
    "HardwareProfile",
    "HillclimbResult",
    "KernelCandidate",
    "KernelHillclimber",
    "KernelSynthesizer",
    "LogitParityReport",
    "LoweringReport",
    "ModelIR",
    "ModelInspector",
    "PagedKVCache",
    "ParetoPoint",
    "PrefixBlockTable",
    "TokenParityReport",
    "__version__",
]
