"""Stage 1: Zero-Load Checkpoint Inspector & Single-GPU / Colab Pro Hardware Planner.

Reads only lightweight metadata (`config.json`, `tokenizer_config.json`, `chat_template.jinja`,
and local or remote HTTP Range-request 8-byte-prefixed `.safetensors` headers) without
downloading multi-GB weights. Produces a strongly typed `ModelIR` (including pre-quantization,
hybrid SSM/DeltaNet/SlidingWindow layer budgets, tensor-layout audit, and live Jinja2 fuzzing)
plus an OOM-safe VRAM/precision/KV-cache plan for Colab Pro GPUs (T4 SM75, L4 SM89, A100 SM80).
"""

from __future__ import annotations

import json
import math
import struct
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

DTYPE_BYTES: dict[str, float] = {
    "F32": 4.0,
    "FP32": 4.0,
    "float32": 4.0,
    "BF16": 2.0,
    "bfloat16": 2.0,
    "F16": 2.0,
    "FP16": 2.0,
    "float16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "FP8": 1.0,
    "fp8": 1.0,
    "I8": 1.0,
    "INT8": 1.0,
    "int8": 1.0,
    "INT4": 0.56,  # 4-bit weights + group scales/zeros overhead
    "int4": 0.56,
    "AWQ": 0.56,
    "GPTQ": 0.56,
    "NF4": 0.56,
    "FP4": 0.56,
    "MXFP4": 0.56,
    "NVFP4": 0.56,
}

_MAX_SAFE_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap on remote safetensors headers


def _build_jinja_fuzz_cases() -> list[tuple[str, dict[str, Any]]]:
    """6-case Day-0 chat-template fuzz matrix modeled on vLLM Rust/Python frontend traps."""
    base_msg = [{"role": "user", "content": "Summarize PagedAttention."}]
    sample_tool = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_stats",
                "description": "Fetch GPU VRAM usage",
                "parameters": {
                    "type": "object",
                    "properties": {"device_id": {"type": "integer"}},
                    "required": ["device_id"],
                },
            },
        }
    ]
    tool_history = [
        {"role": "system", "content": "You are an inference assistant."},
        {"role": "user", "content": "Check GPU 0."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_gpu_stats", "arguments": '{"device_id": 0}'},
                }
            ],
        },
        {"role": "tool", "name": "get_gpu_stats", "tool_call_id": "call_1", "content": '{"vram_gb": 22.5}'},
    ]
    multi_turn = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Explain FP8."},
    ]
    multimodal = [
        {"role": "user", "content": [{"type": "text", "text": "Describe this diagram."}]}
    ]
    return [
        ("tools_none", {"messages": base_msg, "tools": None, "documents": None, "add_generation_prompt": True}),
        ("tools_empty", {"messages": base_msg, "tools": [], "documents": [], "add_generation_prompt": True}),
        ("tools_schema", {"messages": base_msg, "tools": sample_tool, "documents": None, "add_generation_prompt": True}),
        ("tool_history", {"messages": tool_history, "tools": sample_tool, "documents": None, "add_generation_prompt": True}),
        ("multi_turn", {"messages": multi_turn, "tools": None, "documents": None, "add_generation_prompt": True}),
        ("multimodal_content", {"messages": multimodal, "tools": None, "documents": None, "add_generation_prompt": True}),
    ]


@dataclass(frozen=True)
class ChatTemplateAudit:
    """Static + live Jinja2 fuzz audit of a checkpoint's chat template."""

    has_template: bool
    checks_tools_is_none: bool = False
    checks_tools_is_iterable: bool = False
    checks_tools_length: bool = False
    uses_think_tags: bool = False
    uses_xml_tool_calls: bool = False
    uses_gemma4_call_syntax: bool = False
    warnings: tuple[str, ...] = ()
    fuzz_cases_passed: int = 0
    fuzz_cases_total: int = 0
    fuzz_errors: tuple[str, ...] = ()

    @classmethod
    def analyze(cls, template: str | None, *, run_live_fuzz: bool = True) -> ChatTemplateAudit:
        if not template:
            return cls(has_template=False)

        checks_none = "tools is none" in template or "documents is none" in template
        checks_iter = "tools is iterable" in template or "documents is iterable" in template
        checks_len = "tools | length" in template or "tools|length" in template
        uses_think = "<think>" in template or "</think>" in template or "<|channel>thought" in template
        uses_xml = "<tool_call>" in template and "<function=" in template
        uses_gemma4 = "<|tool_call>" in template or '<|"|>' in template

        warnings: list[str] = []
        if checks_none:
            warnings.append(
                "Template branches on `tools is none` / `documents is none`: runtime must bind absent fields to None (not undefined)."
            )
        if checks_iter and checks_len:
            warnings.append(
                "Template guards with `is iterable and | length`: MiniJinja runtimes must ensure `none is iterable == False`."
            )
        if "tools is defined and tools | length" in template and "and tools and" not in template:
            warnings.append(
                "Template uses `tools is defined and tools | length` without truthiness guard: will raise TypeError when tools=None."
            )

        passed = 0
        total = 0
        fuzz_errors: list[str] = []
        if run_live_fuzz:
            passed, total, fuzz_errors = cls._fuzz_with_jinja2(template)
            if fuzz_errors:
                warnings.append(
                    f"Live Jinja2 fuzzing failed {len(fuzz_errors)}/{total} cases: {fuzz_errors[0]}"
                )

        return cls(
            has_template=True,
            checks_tools_is_none=checks_none,
            checks_tools_is_iterable=checks_iter,
            checks_tools_length=checks_len,
            uses_think_tags=uses_think,
            uses_xml_tool_calls=uses_xml,
            uses_gemma4_call_syntax=uses_gemma4,
            warnings=tuple(warnings),
            fuzz_cases_passed=passed,
            fuzz_cases_total=total,
            fuzz_errors=tuple(fuzz_errors),
        )

    @staticmethod
    def _fuzz_with_jinja2(template: str) -> tuple[int, int, list[str]]:
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:  # pragma: no cover - optional dependency
            return 0, 0, []

        cases = _build_jinja_fuzz_cases()
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(str(msg)))
        env.globals["strftime_now"] = lambda fmt="%Y-%m-%d": "2026-12-31"
        env.filters["tojson"] = lambda v, **kw: json.dumps(v)

        try:
            compiled = env.from_string(template)
        except Exception as exc:
            return 0, len(cases), [f"compile_error: {type(exc).__name__}: {exc}"]

        passed = 0
        errors: list[str] = []
        for name, ctx in cases:
            try:
                rendered = compiled.render(**ctx, bos_token="<bos>", eos_token="<eos>")
                if not isinstance(rendered, str):
                    errors.append(f"{name}: non-string render output")
                else:
                    passed += 1
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        return passed, len(cases), errors


@dataclass(frozen=True)
class QuantizationInfo:
    """Pre-quantization metadata extracted from `config.json` `quantization_config`."""

    is_prequantized: bool = False
    quant_method: str = "none"
    bits: int = 16
    group_size: int | None = None
    weight_block_size: tuple[int, ...] = ()
    effective_precision: str = "BF16"

    @classmethod
    def from_config(cls, config: dict[str, Any], fallback_dtype: str = "BF16") -> QuantizationInfo:
        qcfg = config.get("quantization_config")
        if not isinstance(qcfg, dict) or not qcfg:
            return cls(is_prequantized=False, effective_precision=fallback_dtype)

        method = str(qcfg.get("quant_method", qcfg.get("format", "unknown"))).lower()
        bits_raw = qcfg.get("bits")
        group_size = qcfg.get("group_size")
        block_size_raw = qcfg.get("weight_block_size") or ()
        block_size = tuple(int(x) for x in block_size_raw) if isinstance(block_size_raw, (list, tuple)) else ()

        if "fp8" in method or method == "fbgemm_fp8":
            eff, bits = "FP8", 8
        elif "mxfp4" in method:
            eff, bits = "MXFP4", 4
        elif "nvfp4" in method or "fp4" in method:
            eff, bits = "NVFP4", 4
        elif "awq" in method:
            eff, bits = "AWQ", int(bits_raw or 4)
        elif "gptq" in method:
            eff, bits = "GPTQ", int(bits_raw or 4)
        elif "compressed-tensors" in method:
            # Inspect config_groups weights num_bits if present
            num_bits = int(bits_raw or 8)
            groups = qcfg.get("config_groups")
            if isinstance(groups, dict):
                for grp in groups.values():
                    if isinstance(grp, dict) and isinstance(grp.get("weights"), dict):
                        num_bits = int(grp["weights"].get("num_bits", num_bits))
                        break
            eff = "INT4" if num_bits <= 4 else "FP8"
            bits = num_bits
        elif "bitsandbytes" in method or qcfg.get("load_in_4bit"):
            eff, bits = "NF4", 4
        elif qcfg.get("load_in_8bit"):
            eff, bits = "INT8", 8
        else:
            bits = int(bits_raw or 16)
            eff = "INT4" if bits <= 4 else ("INT8" if bits <= 8 else fallback_dtype)

        return cls(
            is_prequantized=True,
            quant_method=method,
            bits=bits,
            group_size=int(group_size) if group_size is not None else None,
            weight_block_size=block_size,
            effective_precision=eff,
        )


@dataclass(frozen=True)
class HybridLayerInfo:
    """Layer-level attention vs. sliding-window vs. recurrent SSM/DeltaNet breakdown."""

    is_hybrid: bool = False
    full_attention_layers: int = 0
    sliding_window_layers: int = 0
    linear_or_ssm_layers: int = 0
    recurrent_state_bytes_per_layer: int = 0

    @classmethod
    def from_config(
        cls,
        text_cfg: dict[str, Any],
        num_layers: int,
        hidden_size: int,
        head_dim: int,
    ) -> HybridLayerInfo:
        layer_types = text_cfg.get("layer_types")
        if isinstance(layer_types, list) and layer_types:
            full = sum(1 for t in layer_types if "full" in str(t).lower())
            sliding = sum(1 for t in layer_types if "sliding" in str(t).lower())
            linear = sum(
                1
                for t in layer_types
                if any(k in str(t).lower() for k in ("linear", "mamba", "ssm", "deltanet", "recurrent"))
            )
            other = max(0, len(layer_types) - full - sliding - linear)
            full += other
            is_hybrid = sum(1 for c in (full, sliding, linear) if c > 0) > 1
            state_bytes = cls._estimate_recurrent_state_bytes(text_cfg, hidden_size, head_dim) if linear > 0 else 0
            return cls(
                is_hybrid=is_hybrid,
                full_attention_layers=full,
                sliding_window_layers=sliding,
                linear_or_ssm_layers=linear,
                recurrent_state_bytes_per_layer=state_bytes,
            )

        # Nemotron-H / Jamba `hybrid_override_pattern` (e.g. "M-M-M-*-M-M-M-*")
        pattern = text_cfg.get("hybrid_override_pattern")
        if isinstance(pattern, str) and pattern:
            attn_layers = pattern.count("*")
            ssm_layers = pattern.count("M")
            if attn_layers > 0 and ssm_layers > 0:
                state_bytes = cls._estimate_recurrent_state_bytes(text_cfg, hidden_size, head_dim)
                return cls(
                    is_hybrid=True,
                    full_attention_layers=attn_layers,
                    sliding_window_layers=0,
                    linear_or_ssm_layers=ssm_layers,
                    recurrent_state_bytes_per_layer=state_bytes,
                )

        # Jamba / Qwen3-Next `attn_layer_period` or `full_attention_interval`
        interval = text_cfg.get("full_attention_interval") or text_cfg.get("attn_layer_period")
        if isinstance(interval, int) and interval > 1:
            full = max(1, num_layers // interval)
            linear = max(0, num_layers - full)
            state_bytes = cls._estimate_recurrent_state_bytes(text_cfg, hidden_size, head_dim)
            return cls(
                is_hybrid=True,
                full_attention_layers=full,
                sliding_window_layers=0,
                linear_or_ssm_layers=linear,
                recurrent_state_bytes_per_layer=state_bytes,
            )

        return cls(is_hybrid=False, full_attention_layers=num_layers)

    @staticmethod
    def _estimate_recurrent_state_bytes(text_cfg: dict[str, Any], hidden_size: int, head_dim: int) -> int:
        # Mamba-2 / Gated DeltaNet fixed-size per-sequence recurrent state (in FP32/BF16)
        mamba_heads = int(text_cfg.get("mamba_num_heads", text_cfg.get("linear_num_value_heads", 0)))
        ssm_state = int(text_cfg.get("ssm_state_size", text_cfg.get("linear_key_head_dim", 128)))
        mamba_head_dim = int(text_cfg.get("mamba_head_dim", text_cfg.get("linear_value_head_dim", head_dim)))
        if mamba_heads > 0:
            return mamba_heads * mamba_head_dim * ssm_state * 4  # FP32 recurrent state
        return hidden_size * ssm_state * 4


@dataclass(frozen=True)
class TensorLayoutAudit:
    """Structural weight audit extracted directly from `.safetensors` headers (zero weight bytes read)."""

    inspected_via_header: bool = False
    tensor_count: int = 0
    has_qk_norm: bool = False
    has_fused_qkv: bool = False
    has_fused_gate_up: bool = False
    has_fp8_block_scales: bool = False
    has_int4_packing: bool = False
    has_mxfp4_scales: bool = False
    exact_params: int | None = None
    dominant_dtype: str | None = None

    @classmethod
    def from_header(cls, header: dict[str, Any]) -> TensorLayoutAudit:
        names = [k for k in header.keys() if k != "__metadata__"]
        exact_params, dom_dtype = count_params_from_safetensors_header(header)
        lowered = [n.lower() for n in names]
        return cls(
            inspected_via_header=True,
            tensor_count=len(names),
            has_qk_norm=any(("q_norm" in n or "k_norm" in n) for n in lowered),
            has_fused_qkv=any("qkv_proj" in n for n in lowered),
            has_fused_gate_up=any("gate_up_proj" in n for n in lowered),
            has_fp8_block_scales=any(("weight_scale_inv" in n or "weight_scale" in n) for n in lowered),
            has_int4_packing=any(("qweight" in n or "qzeros" in n or ".g_idx" in n) for n in lowered),
            has_mxfp4_scales=any((".blocks" in n or "e2m1" in n) for n in lowered),
            exact_params=exact_params,
            dominant_dtype=dom_dtype,
        )


@dataclass(frozen=True)
class ModelIR:
    """Architecture-neutral Day-0 Intermediate Representation extracted from checkpoint metadata."""

    model_id: str
    model_type: str
    architectures: tuple[str, ...]
    attention_kind: str  # MHA | GQA | MQA | MLA | SlidingWindow | Hybrid
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    norm_type: str  # RMSNorm | LayerNorm
    activation: str  # silu | gelu | gelu_pytorch_tanh | unknown
    rope_type: str  # standard | yarn | llama3 | dynamic | mrope | none
    tie_word_embeddings: bool
    is_moe: bool
    num_experts: int
    num_experts_per_tok: int
    is_multimodal: bool
    native_dtype: str
    estimated_params: int
    kv_lora_rank: int | None = None
    sliding_window: int | None = None
    chat_template: ChatTemplateAudit = field(default_factory=lambda: ChatTemplateAudit(False))
    quantization: QuantizationInfo = field(default_factory=QuantizationInfo)
    hybrid: HybridLayerInfo = field(default_factory=HybridLayerInfo)
    tensor_layout: TensorLayoutAudit = field(default_factory=TensorLayoutAudit)

    def kv_bytes_per_token(self, kv_dtype: str = "BF16") -> int:
        """Exact KV-cache memory in bytes for 1 token across KV-bearing layers."""
        elem_bytes = int(max(1, round(DTYPE_BYTES.get(kv_dtype, 2.0))))
        kv_layers = (
            self.hybrid.full_attention_layers + self.hybrid.sliding_window_layers
            if self.hybrid.is_hybrid
            else self.num_hidden_layers
        )
        if self.attention_kind == "MLA" and self.kv_lora_rank:
            # DeepSeek MLA caches compressed latent + decoupled RoPE key (typically 64 dims)
            qk_rope_dim = 64
            return kv_layers * (self.kv_lora_rank + qk_rope_dim) * elem_bytes
        return 2 * kv_layers * self.num_key_value_heads * self.head_dim * elem_bytes

    def recurrent_state_bytes_per_seq(self) -> int:
        """Fixed per-sequence state memory for hybrid SSM / Mamba / Gated DeltaNet layers."""
        if not self.hybrid.is_hybrid or self.hybrid.linear_or_ssm_layers == 0:
            return 0
        return self.hybrid.linear_or_ssm_layers * self.hybrid.recurrent_state_bytes_per_layer

    def weight_memory_gb(self, precision: str | None = None) -> float:
        """Estimated weight footprint in GiB for a chosen (or pre-quantized) precision."""
        chosen = precision or (
            self.quantization.effective_precision if self.quantization.is_prequantized else self.native_dtype
        )
        bpe = DTYPE_BYTES.get(chosen, 2.0)
        return (self.estimated_params * bpe) / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or target GPU specification for Day-0 planning."""

    name: str
    sm_major: int
    sm_minor: int
    vram_gb: float
    hbm_bandwidth_gbs: float
    supports_bf16: bool
    supports_fp8: bool
    supports_flash_attn: bool

    @property
    def sm_tag(self) -> str:
        if self.sm_major == 0:
            return "cpu"
        return f"sm{self.sm_major}{self.sm_minor}"

    @classmethod
    def colab_t4(cls) -> HardwareProfile:
        return cls("NVIDIA Tesla T4 (Colab)", 7, 5, 15.0, 320.0, False, False, False)

    @classmethod
    def colab_l4(cls) -> HardwareProfile:
        return cls("NVIDIA L4 (Colab Pro)", 8, 9, 22.5, 300.0, True, True, True)

    @classmethod
    def colab_a100_40(cls) -> HardwareProfile:
        return cls("NVIDIA A100-SXM4-40GB (Colab Pro)", 8, 0, 40.0, 1555.0, True, False, True)

    @classmethod
    def colab_a100_80(cls) -> HardwareProfile:
        return cls("NVIDIA A100-SXM4-80GB (Colab Pro+)", 8, 0, 80.0, 2039.0, True, False, True)

    @classmethod
    def cpu_fallback(cls) -> HardwareProfile:
        return cls("CPU Fallback", 0, 0, 0.0, 50.0, False, False, False)

    @classmethod
    def detect(cls) -> HardwareProfile:
        if not torch.cuda.is_available():
            return cls.cpu_fallback()
        props = torch.cuda.get_device_properties(0)
        name = props.name
        major, minor = props.major, props.minor
        vram_gb = props.total_memory / (1024**3)
        name_u = name.upper()
        if "A100" in name_u:
            bw = 2039.0 if vram_gb > 60 else 1555.0
        elif "H100" in name_u:
            bw = 3350.0
        elif "L4" in name_u:
            bw = 300.0
        elif "T4" in name_u:
            bw = 320.0
        elif "3050" in name_u:
            bw = 192.0
        else:
            bw = 400.0
        return cls(
            name=name,
            sm_major=major,
            sm_minor=minor,
            vram_gb=round(vram_gb, 2),
            hbm_bandwidth_gbs=bw,
            supports_bf16=(major >= 8),
            supports_fp8=(major > 8 or (major == 8 and minor >= 9)),
            supports_flash_attn=(major >= 8),
        )


@dataclass(frozen=True)
class ColabExecutionPlan:
    """Auto-computed Day-0 serving & memory plan for a single GPU."""

    model_id: str
    hardware: HardwareProfile
    fits_in_vram: bool
    recommended_precision: str
    recommended_kv_dtype: str
    recommended_backend: str  # swizzle-triton | vllm-transformers | trtllm-autodeploy | cpu-reference
    weight_vram_gb: float
    kv_cache_budget_gb: float
    activation_overhead_gb: float
    recommended_max_model_len: int
    max_paged_kv_blocks: int
    block_size: int
    vllm_day0_command: str
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hardware"]["sm_tag"] = self.hardware.sm_tag
        return d


def read_safetensors_header_local(path: Path) -> dict[str, Any]:
    """Read ONLY the JSON header of a local `.safetensors` file (zero tensor bytes read)."""
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len > _MAX_SAFE_HEADER_BYTES:
            raise ValueError(f"Safetensors header exceeds safety cap ({header_len} bytes): {path}")
        header_bytes = f.read(header_len)
    return json.loads(header_bytes.decode("utf-8"))


def read_safetensors_header_remote(
    url: str,
    token: str | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Fetch ONLY the 8-byte length prefix + JSON header of a remote `.safetensors` via HTTP Range."""
    base_headers = {"User-Agent": "swizzle-day0/0.2.0"}
    if token:
        base_headers["Authorization"] = f"Bearer {token}"

    req_len = urllib.request.Request(url, headers={**base_headers, "Range": "bytes=0-7"})
    with urllib.request.urlopen(req_len, timeout=timeout) as resp:
        prefix = resp.read(8)
    if len(prefix) < 8:
        raise ValueError(f"Remote safetensors prefix too short ({len(prefix)} bytes): {url}")
    (header_len,) = struct.unpack("<Q", prefix)
    if header_len <= 0 or header_len > _MAX_SAFE_HEADER_BYTES:
        raise ValueError(f"Invalid remote safetensors header length ({header_len}): {url}")

    req_hdr = urllib.request.Request(
        url,
        headers={**base_headers, "Range": f"bytes=8-{8 + header_len - 1}"},
    )
    with urllib.request.urlopen(req_hdr, timeout=timeout) as resp:
        raw = resp.read(header_len)
    return json.loads(raw.decode("utf-8"))


def count_params_from_safetensors_header(header: dict[str, Any]) -> tuple[int, str]:
    """Compute exact parameter count and dominant dtype from a safetensors header."""
    total = 0
    dtype_counts: dict[str, int] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        shape = meta.get("shape", [])
        n = 1
        for dim in shape:
            n *= int(dim)
        total += n
        dt = str(meta.get("dtype", "BF16"))
        dtype_counts[dt] = dtype_counts.get(dt, 0) + n
    dominant = max(dtype_counts, key=dtype_counts.get) if dtype_counts else "BF16"
    return total, dominant


class ModelInspector:
    """Zero-load checkpoint metadata inspector for Day-0 onboarding."""

    @staticmethod
    def _fetch_hf_json(repo_id: str, filename: str, token: str | None = None) -> dict[str, Any] | None:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        headers = {"User-Agent": "swizzle-day0/0.2.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None

    @staticmethod
    def _fetch_hf_text(repo_id: str, filename: str, token: str | None = None) -> str | None:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        headers = {"User-Agent": "swizzle-day0/0.2.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError):
            return None

    @classmethod
    def _inspect_remote_tensor_layout(cls, repo_id: str, token: str | None = None) -> TensorLayoutAudit:
        """Inspect remote checkpoint tensors via HTTP Range header without downloading weights."""
        index = cls._fetch_hf_json(repo_id, "model.safetensors.index.json", token=token)
        target_shard = "model.safetensors"
        total_weight_map_tensors = 0
        if isinstance(index, dict) and isinstance(index.get("weight_map"), dict) and index["weight_map"]:
            total_weight_map_tensors = len(index["weight_map"])
            shards = sorted(set(index["weight_map"].values()))
            target_shard = shards[0]

        url = f"https://huggingface.co/{repo_id}/resolve/main/{target_shard}"
        try:
            header = read_safetensors_header_remote(url, token=token)
            audit = TensorLayoutAudit.from_header(header)
            if total_weight_map_tensors > audit.tensor_count:
                # Sharded checkpoint: inspect first shard layout flags, keep analytical param total unless single-shard
                return TensorLayoutAudit(
                    inspected_via_header=True,
                    tensor_count=total_weight_map_tensors,
                    has_qk_norm=audit.has_qk_norm,
                    has_fused_qkv=audit.has_fused_qkv,
                    has_fused_gate_up=audit.has_fused_gate_up,
                    has_fp8_block_scales=audit.has_fp8_block_scales,
                    has_int4_packing=audit.has_int4_packing,
                    has_mxfp4_scales=audit.has_mxfp4_scales,
                    exact_params=None,
                    dominant_dtype=audit.dominant_dtype,
                )
            return audit
        except Exception:
            return TensorLayoutAudit(inspected_via_header=False)

    @classmethod
    def from_config_dict(
        cls,
        model_id: str,
        config: dict[str, Any],
        chat_template: str | None = None,
        exact_params: int | None = None,
        dominant_dtype: str | None = None,
        tensor_layout: TensorLayoutAudit | None = None,
    ) -> ModelIR:
        # Handle multimodal nested text_config (e.g. Qwen2-VL, Gemma3/4, Llama-Vision)
        is_mm = any(k in config for k in ("vision_config", "audio_config", "video_config"))
        text_cfg = config.get("text_config", config) if isinstance(config.get("text_config"), dict) else config

        model_type = str(config.get("model_type", text_cfg.get("model_type", "unknown")))
        architectures = tuple(str(a) for a in config.get("architectures", ()))

        num_layers = int(text_cfg.get("num_hidden_layers", text_cfg.get("n_layer", 32)))
        hidden = int(text_cfg.get("hidden_size", text_cfg.get("n_embd", 4096)))
        num_heads = int(text_cfg.get("num_attention_heads", text_cfg.get("n_head", 32)))
        num_kv_heads = int(text_cfg.get("num_key_value_heads", num_heads))
        head_dim = int(text_cfg.get("head_dim", hidden // max(1, num_heads)))
        inter = int(
            text_cfg.get(
                "intermediate_size",
                text_cfg.get("moe_intermediate_size", hidden * 4),
            )
        )
        vocab = int(text_cfg.get("vocab_size", 32000))
        max_pos = int(
            text_cfg.get("max_position_embeddings", text_cfg.get("n_positions", 8192))
        )
        tie = bool(text_cfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))

        hybrid = HybridLayerInfo.from_config(text_cfg, num_layers, hidden, head_dim)
        kv_lora_rank = text_cfg.get("kv_lora_rank")
        sliding_window = text_cfg.get("sliding_window")
        if kv_lora_rank is not None:
            attn_kind = "MLA"
        elif hybrid.is_hybrid and hybrid.linear_or_ssm_layers > 0:
            attn_kind = "Hybrid"
        elif sliding_window is not None and int(sliding_window) < max_pos:
            attn_kind = "SlidingWindow"
        elif num_kv_heads == 1:
            attn_kind = "MQA"
        elif num_kv_heads < num_heads:
            attn_kind = "GQA"
        else:
            attn_kind = "MHA"

        num_experts = int(
            text_cfg.get(
                "num_local_experts",
                text_cfg.get("n_routed_experts", text_cfg.get("num_experts", 1)),
            )
        )
        experts_per_tok = int(text_cfg.get("num_experts_per_tok", 1))
        is_moe = num_experts > 1

        norm_type = (
            "RMSNorm"
            if (
                "rms_norm_eps" in text_cfg
                or model_type
                in {
                    "llama",
                    "qwen2",
                    "qwen3",
                    "qwen3_next",
                    "mistral",
                    "gemma",
                    "gemma2",
                    "gemma3",
                    "gemma4",
                    "deepseek_v2",
                    "deepseek_v3",
                    "olmo2",
                    "olmo3",
                    "phi3",
                    "jamba",
                }
            )
            else "LayerNorm"
        )
        activation = str(text_cfg.get("hidden_act", text_cfg.get("activation_function", "silu")))

        rope_scaling = text_cfg.get("rope_scaling") or {}
        if isinstance(rope_scaling, dict) and rope_scaling:
            rope_type = str(rope_scaling.get("rope_type", rope_scaling.get("type", "standard")))
        else:
            rope_type = "standard"

        layout = tensor_layout or TensorLayoutAudit()
        native_dtype = (
            dominant_dtype
            or layout.dominant_dtype
            or str(text_cfg.get("torch_dtype", config.get("torch_dtype", "bfloat16")))
        )
        quant = QuantizationInfo.from_config(config, fallback_dtype=native_dtype)

        resolved_params = exact_params if exact_params is not None else layout.exact_params
        if resolved_params is None:
            embed_params = vocab * hidden * (1 if tie else 2)
            attn_q = hidden * (num_heads * head_dim)
            attn_kv = 2 * hidden * (num_kv_heads * head_dim)
            attn_o = (num_heads * head_dim) * hidden
            if is_moe:
                moe_inter = int(text_cfg.get("moe_intermediate_size", inter))
                mlp_params = num_experts * 3 * hidden * moe_inter + hidden * num_experts
            else:
                mlp_params = 3 * hidden * inter
            norm_params = 2 * hidden
            estimated_params = embed_params + num_layers * (attn_q + attn_kv + attn_o + mlp_params + norm_params)
        else:
            estimated_params = resolved_params

        return ModelIR(
            model_id=model_id,
            model_type=model_type,
            architectures=architectures,
            attention_kind=attn_kind,
            num_hidden_layers=num_layers,
            hidden_size=hidden,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=inter,
            vocab_size=vocab,
            max_position_embeddings=max_pos,
            norm_type=norm_type,
            activation=activation,
            rope_type=rope_type,
            tie_word_embeddings=tie,
            is_moe=is_moe,
            num_experts=num_experts,
            num_experts_per_tok=experts_per_tok,
            is_multimodal=is_mm,
            native_dtype=native_dtype,
            estimated_params=estimated_params,
            kv_lora_rank=int(kv_lora_rank) if kv_lora_rank is not None else None,
            sliding_window=int(sliding_window) if sliding_window is not None else None,
            chat_template=ChatTemplateAudit.analyze(chat_template),
            quantization=quant,
            hybrid=hybrid,
            tensor_layout=layout,
        )

    @classmethod
    def inspect(
        cls,
        model_id_or_path: str,
        hf_token: str | None = None,
        *,
        fetch_remote_header: bool = True,
    ) -> ModelIR:
        """Inspect either a local checkpoint directory or a Hugging Face Hub model ID."""
        local = Path(model_id_or_path)
        if local.is_dir():
            cfg = json.loads((local / "config.json").read_text(encoding="utf-8"))
            chat_tpl: str | None = None
            jinja_path = local / "chat_template.jinja"
            tok_cfg_path = local / "tokenizer_config.json"
            if jinja_path.exists():
                chat_tpl = jinja_path.read_text(encoding="utf-8")
            elif tok_cfg_path.exists():
                tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
                if isinstance(tok_cfg.get("chat_template"), str):
                    chat_tpl = tok_cfg["chat_template"]

            exact_params: int | None = None
            dom_dtype: str | None = None
            merged_header: dict[str, Any] = {}
            st_files = sorted(local.glob("*.safetensors"))
            if st_files:
                total = 0
                for sf in st_files:
                    hdr = read_safetensors_header_local(sf)
                    merged_header.update({k: v for k, v in hdr.items() if k != "__metadata__"})
                    n, dt = count_params_from_safetensors_header(hdr)
                    total += n
                    dom_dtype = dt
                exact_params = total
            layout = TensorLayoutAudit.from_header(merged_header) if merged_header else TensorLayoutAudit()
            return cls.from_config_dict(
                model_id=local.name,
                config=cfg,
                chat_template=chat_tpl,
                exact_params=exact_params,
                dominant_dtype=dom_dtype,
                tensor_layout=layout,
            )

        cfg = cls._fetch_hf_json(model_id_or_path, "config.json", token=hf_token)
        if cfg is None:
            raise RuntimeError(
                f"Failed to fetch config.json for '{model_id_or_path}' from Hugging Face Hub."
            )
        chat_tpl = cls._fetch_hf_text(model_id_or_path, "chat_template.jinja", token=hf_token)
        if chat_tpl is None:
            tok_cfg = cls._fetch_hf_json(model_id_or_path, "tokenizer_config.json", token=hf_token)
            if tok_cfg and isinstance(tok_cfg.get("chat_template"), str):
                chat_tpl = tok_cfg["chat_template"]

        layout = (
            cls._inspect_remote_tensor_layout(model_id_or_path, token=hf_token)
            if fetch_remote_header
            else TensorLayoutAudit()
        )
        return cls.from_config_dict(
            model_id=model_id_or_path,
            config=cfg,
            chat_template=chat_tpl,
            tensor_layout=layout,
        )


class HardwarePlanner:
    """Computes an exact, OOM-safe Day-0 execution recipe for Colab Pro or local GPUs."""

    @staticmethod
    def plan(
        ir: ModelIR,
        hardware: HardwareProfile | None = None,
        gpu_memory_utilization: float = 0.88,
        block_size: int = 16,
        target_max_len: int | None = None,
    ) -> ColabExecutionPlan:
        hw = hardware or HardwareProfile.detect()
        notes: list[str] = []

        if hw.sm_major == 0:
            return ColabExecutionPlan(
                model_id=ir.model_id,
                hardware=hw,
                fits_in_vram=False,
                recommended_precision="FP32",
                recommended_kv_dtype="FP32",
                recommended_backend="cpu-reference",
                weight_vram_gb=round(ir.weight_memory_gb("FP32"), 2),
                kv_cache_budget_gb=0.0,
                activation_overhead_gb=0.5,
                recommended_max_model_len=min(2048, ir.max_position_embeddings),
                max_paged_kv_blocks=0,
                block_size=block_size,
                vllm_day0_command=f"vllm serve {ir.model_id} --model-impl transformers --device cpu",
                notes=("No CUDA GPU detected; using CPU reference verification mode.",),
            )

        usable_gb = hw.vram_gb * gpu_memory_utilization
        act_overhead_gb = min(2.5, max(1.0, hw.vram_gb * 0.08))

        # Respect pre-quantized checkpoints instead of falsely sizing them in BF16
        if ir.quantization.is_prequantized:
            pq = ir.quantization.effective_precision
            kv_dt = "FP8" if (hw.supports_fp8 and pq == "FP8") else ("BF16" if hw.supports_bf16 else "FP16")
            ladder = [(pq, kv_dt)]
            notes.append(
                f"Pre-quantized checkpoint detected ({ir.quantization.quant_method}, {ir.quantization.bits}-bit): preserving native {pq} weights."
            )
        else:
            ladder = []
            if hw.supports_bf16:
                ladder.append(("BF16", "BF16"))
            else:
                ladder.append(("FP16", "FP16"))
            if hw.supports_fp8:
                ladder.append(("FP8", "FP8"))
            ladder.append(("INT4", "FP16" if not hw.supports_bf16 else "BF16"))

        chosen_prec = ladder[-1][0]
        chosen_kv = ladder[-1][1]
        weight_gb = ir.weight_memory_gb(chosen_prec)
        fits = False

        for prec, kv_dt in ladder:
            w_gb = ir.weight_memory_gb(prec)
            if w_gb + act_overhead_gb + 1.2 <= usable_gb:
                chosen_prec = prec
                chosen_kv = kv_dt
                weight_gb = w_gb
                fits = True
                break

        kv_budget_gb = max(0.0, usable_gb - weight_gb - act_overhead_gb)
        kv_bytes_per_tok = ir.kv_bytes_per_token(chosen_kv)
        max_kv_tokens = int((kv_budget_gb * (1024**3)) // max(1, kv_bytes_per_tok))
        max_blocks = max_kv_tokens // block_size

        desired_len = target_max_len or min(ir.max_position_embeddings, 8192)
        rec_max_len = min(desired_len, max(512, (max_kv_tokens // 2) if max_kv_tokens >= 1024 else max_kv_tokens))
        if not fits:
            rec_max_len = 0
            notes.append(
                f"Model weights ({weight_gb:.2f} GB in {chosen_prec}) exceed {hw.name} usable VRAM ({usable_gb:.2f} GB). Upgrade to A100-40/80GB or use a smaller checkpoint."
            )

        if hw.supports_fp8 and chosen_prec == "FP8":
            notes.append("L4/Hopper SM89+ detected: enabling native FP8 weight + KV cache quantization.")
        if not hw.supports_bf16:
            notes.append("T4 (SM75) lacks native BF16 tensor cores: forcing FP16 + eager/SDPA fallback.")
        if ir.is_moe:
            notes.append(f"MoE architecture detected ({ir.num_experts} experts, top-{ir.num_experts_per_tok}): prefer fused MoE / vLLM transformers backend.")
        if ir.attention_kind == "MLA":
            notes.append(f"DeepSeek MLA detected (kv_lora_rank={ir.kv_lora_rank}): compressed KV cache slashes VRAM per token.")
        if ir.hybrid.is_hybrid:
            notes.append(
                f"Hybrid architecture detected ({ir.hybrid.full_attention_layers} full-attn, {ir.hybrid.sliding_window_layers} sliding, {ir.hybrid.linear_or_ssm_layers} SSM/DeltaNet; fixed state {ir.recurrent_state_bytes_per_seq() / (1024**2):.2f} MiB/seq)."
            )
        if ir.tensor_layout.inspected_via_header:
            flags = [
                lbl
                for lbl, ok in (
                    ("QK-Norm", ir.tensor_layout.has_qk_norm),
                    ("fused-QKV", ir.tensor_layout.has_fused_qkv),
                    ("fused-gate_up", ir.tensor_layout.has_fused_gate_up),
                    ("FP8-scales", ir.tensor_layout.has_fp8_block_scales),
                )
                if ok
            ]
            if flags:
                notes.append(f"Safetensors header layout detected: {', '.join(flags)}.")

        backend = "vllm-transformers" if fits and hw.sm_major >= 8 else ("swizzle-triton" if fits else "cpu-reference")

        vllm_flags = [
            f"vllm serve {ir.model_id}",
            "--model-impl transformers",
            f"--gpu-memory-utilization {gpu_memory_utilization:.2f}",
        ]
        if not hw.supports_bf16:
            vllm_flags.append("--dtype half")
        if not ir.quantization.is_prequantized:
            if chosen_prec == "FP8":
                vllm_flags.append("--quantization fp8")
                vllm_flags.append("--kv-cache-dtype fp8")
            elif chosen_prec == "INT4":
                vllm_flags.append("--quantization bitsandbytes")
        elif chosen_kv == "FP8":
            vllm_flags.append("--kv-cache-dtype fp8")
        if rec_max_len > 0:
            vllm_flags.append(f"--max-model-len {rec_max_len}")
        if ir.chat_template.warnings:
            notes.extend(ir.chat_template.warnings)

        return ColabExecutionPlan(
            model_id=ir.model_id,
            hardware=hw,
            fits_in_vram=fits,
            recommended_precision=chosen_prec,
            recommended_kv_dtype=chosen_kv,
            recommended_backend=backend,
            weight_vram_gb=round(weight_gb, 2),
            kv_cache_budget_gb=round(kv_budget_gb, 2),
            activation_overhead_gb=round(act_overhead_gb, 2),
            recommended_max_model_len=int(math.floor(rec_max_len / 64) * 64) if rec_max_len >= 64 else rec_max_len,
            max_paged_kv_blocks=max_blocks,
            block_size=block_size,
            vllm_day0_command=" ".join(vllm_flags),
            notes=tuple(notes),
        )
