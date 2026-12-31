"""Swizzle Day-0: Autonomous Day-0 LLM Inference Onboarding & Kernel Hillclimbing Engine."""

from swizzle_day0.agent_v import AgentVSynthesizer, SynthesisRunResult, SynthesizedKernelEval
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
    HybridLayerInfo,
    ModelInspector,
    ModelIR,
    QuantizationInfo,
    TensorLayoutAudit,
    read_safetensors_header_remote,
)
from swizzle_day0.kernels import FP8Linear
from swizzle_day0.kv_cache import PagedKVCache, PrefixBlockTable
from swizzle_day0.lowering import (
    Day0Lowerer,
    FusedAddRMSNorm,
    FusedGateUpSwiGLUMLP,
    FusedRMSNorm,
    FusedSwiGLUMLP,
    LoweringReport,
)
from swizzle_day0.verifier import (
    Day0QualificationReport,
    Day0Verifier,
    LogitParityReport,
    ParetoPoint,
    TokenParityReport,
)

__version__ = "0.2.0"

__all__ = [
    "AgentVSynthesizer",
    "ChatTemplateAudit",
    "ColabExecutionPlan",
    "Day0Engine",
    "Day0Lowerer",
    "Day0QualificationReport",
    "Day0Verifier",
    "FP8Linear",
    "FusedAddRMSNorm",
    "FusedGateUpSwiGLUMLP",
    "FusedRMSNorm",
    "FusedSwiGLUMLP",
    "HardwarePlanner",
    "HardwareProfile",
    "HillclimbResult",
    "HybridLayerInfo",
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
    "QuantizationInfo",
    "SynthesisRunResult",
    "SynthesizedKernelEval",
    "TensorLayoutAudit",
    "TokenParityReport",
    "__version__",
    "read_safetensors_header_remote",
]
