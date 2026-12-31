"""Tier 3: Day-0 Manifest Compiler for `Swizzle-AI/swizzle-runtime` (Rust/CUDA Engine).

Compiles Stage 1 (`ModelIR`, `QuantizationInfo`, `HybridLayerInfo`, `TensorLayoutAudit`),
Stage 1 (`ColabExecutionPlan`), and Stage 3 (`HillclimbResult` winning SM configs) into a
versioned `swizzle_day0_manifest.json` consumable directly by the Rust/CUDA `swizzle-runtime`
to onboard Day-0 model architectures without writing hand-coded Rust model definitions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from swizzle_day0.hillclimb import HillclimbResult
from swizzle_day0.inspector import ColabExecutionPlan, ModelIR

MANIFEST_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class SwizzleRuntimeManifest:
    """Versioned IR + tuned kernel execution manifest for `swizzle-runtime`."""

    schema_version: str
    generated_at_utc: str
    model_id: str
    architecture: dict[str, Any]
    kv_cache_geometry: dict[str, Any]
    quantization: dict[str, Any]
    tensor_layout_hints: dict[str, Any]
    hardware_target: dict[str, Any]
    tuned_kernels: dict[str, dict[str, Any]] = field(default_factory=dict)
    frontend_contract: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json() + "\n", encoding="utf-8")
        return out


def compile_swizzle_manifest(
    ir: ModelIR,
    plan: ColabExecutionPlan,
    hillclimb_results: dict[str, HillclimbResult] | None = None,
) -> SwizzleRuntimeManifest:
    """Compile Stage 1–3 outputs into a `SwizzleRuntimeManifest` for `swizzle-runtime`."""
    tuned: dict[str, dict[str, Any]] = {}
    for op_name, res in (hillclimb_results or {}).items():
        tuned[op_name] = {
            "sm_tag": res.sm_tag,
            "shape_key": res.shape_key,
            "params": dict(res.best_candidate.params),
            "latency_ms": res.best_candidate.latency_ms,
            "bandwidth_gbs": res.best_candidate.bandwidth_gbs,
            "speedup_vs_eager": res.speedup_vs_eager,
            "roofline_bottleneck": res.roofline_bottleneck,
            "l2_flushed": res.l2_flushed,
        }

    return SwizzleRuntimeManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        model_id=ir.model_id,
        architecture={
            "model_type": ir.model_type,
            "architectures": list(ir.architectures),
            "attention_kind": ir.attention_kind,
            "num_hidden_layers": ir.num_hidden_layers,
            "hidden_size": ir.hidden_size,
            "num_attention_heads": ir.num_attention_heads,
            "num_key_value_heads": ir.num_key_value_heads,
            "head_dim": ir.head_dim,
            "intermediate_size": ir.intermediate_size,
            "vocab_size": ir.vocab_size,
            "max_position_embeddings": ir.max_position_embeddings,
            "norm_type": ir.norm_type,
            "activation": ir.activation,
            "rope_type": ir.rope_type,
            "tie_word_embeddings": ir.tie_word_embeddings,
            "is_moe": ir.is_moe,
            "num_experts": ir.num_experts,
            "num_experts_per_tok": ir.num_experts_per_tok,
            "is_multimodal": ir.is_multimodal,
            "hybrid": asdict(ir.hybrid),
        },
        kv_cache_geometry={
            "block_size": plan.block_size,
            "max_paged_kv_blocks": plan.max_paged_kv_blocks,
            "recommended_kv_dtype": plan.recommended_kv_dtype,
            "kv_bytes_per_token": ir.kv_bytes_per_token(plan.recommended_kv_dtype),
            "recurrent_state_bytes_per_seq": ir.recurrent_state_bytes_per_seq(),
            "kv_lora_rank": ir.kv_lora_rank,
            "sliding_window": ir.sliding_window,
        },
        quantization={
            "recommended_precision": plan.recommended_precision,
            "native_dtype": ir.native_dtype,
            "prequantized": asdict(ir.quantization),
        },
        tensor_layout_hints=asdict(ir.tensor_layout),
        hardware_target={
            "name": plan.hardware.name,
            "sm_tag": plan.hardware.sm_tag,
            "vram_gb": plan.hardware.vram_gb,
            "hbm_bandwidth_gbs": plan.hardware.hbm_bandwidth_gbs,
            "recommended_max_model_len": plan.recommended_max_model_len,
            "recommended_backend": plan.recommended_backend,
        },
        tuned_kernels=tuned,
        frontend_contract={
            "has_chat_template": ir.chat_template.has_template,
            "bind_absent_tools_to_none": ir.chat_template.checks_tools_is_none,
            "uses_think_tags": ir.chat_template.uses_think_tags,
            "uses_xml_tool_calls": ir.chat_template.uses_xml_tool_calls,
            "uses_gemma4_call_syntax": ir.chat_template.uses_gemma4_call_syntax,
            "jinja_fuzz_passed": ir.chat_template.fuzz_cases_passed,
            "jinja_fuzz_total": ir.chat_template.fuzz_cases_total,
        },
    )
