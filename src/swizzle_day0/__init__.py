"""Swizzle Day-0: Autonomous Day-0 LLM Inference Onboarding & Kernel Hillclimbing Engine."""

from swizzle_day0.agent_v import AgentVSynthesizer, SynthesisRunResult, SynthesizedKernelEval
from swizzle_day0.cuda_graph import CUDAGraphStats, StaticCUDAGraphRunner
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
from swizzle_day0.kernels import FP8Linear, fused_paged_decode_attention
from swizzle_day0.kv_cache import PagedKVCache, PrefixBlockTable
from swizzle_day0.lowering import (
    Day0Lowerer,
    FusedAddRMSNorm,
    FusedGateUpSwiGLUMLP,
    FusedRMSNorm,
    FusedSwiGLUMLP,
    LoweringReport,
)
from swizzle_day0.manifest import (
    MANIFEST_SCHEMA_VERSION,
    SwizzleRuntimeManifest,
    compile_swizzle_manifest,
)
from swizzle_day0.scheduler import ContinuousBatchScheduler, ScheduledBatch, SequenceRequest
from swizzle_day0.verifier import (
    Day0QualificationReport,
    Day0Verifier,
    FrontendParityReport,
    LogitParityReport,
    PagedKVParityReport,
    ParetoPoint,
    TokenParityReport,
)
from swizzle_day0.vllm_sidecar import SidecarProbeResult, VLLMSidecar

__version__ = "0.3.0"

__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "AgentVSynthesizer",
    "CUDAGraphStats",
    "ChatTemplateAudit",
    "ColabExecutionPlan",
    "ContinuousBatchScheduler",
    "Day0Engine",
    "Day0Lowerer",
    "Day0QualificationReport",
    "Day0Verifier",
    "FP8Linear",
    "FrontendParityReport",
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
    "PagedKVParityReport",
    "ParetoPoint",
    "PrefixBlockTable",
    "QuantizationInfo",
    "ScheduledBatch",
    "SequenceRequest",
    "SidecarProbeResult",
    "StaticCUDAGraphRunner",
    "SwizzleRuntimeManifest",
    "SynthesisRunResult",
    "SynthesizedKernelEval",
    "TensorLayoutAudit",
    "TokenParityReport",
    "VLLMSidecar",
    "__version__",
    "compile_swizzle_manifest",
    "fused_paged_decode_attention",
    "read_safetensors_header_remote",
]
