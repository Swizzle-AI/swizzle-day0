"""Stage 1: Zero-Load Checkpoint Inspector & Single-GPU / Colab Pro Hardware Planner.

Reads only lightweight metadata (`config.json`, `tokenizer_config.json`, and optional
8-byte-prefixed `safetensors` JSON headers) without downloading multi-GB weights,
producing a strongly typed `ModelIR` and an exact VRAM/precision/KV-cache plan for
Colab Pro GPUs (T4 SM75, L4 SM89, A100 SM80) or local GPUs.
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
}


@dataclass(frozen=True)
class ChatTemplateAudit:
    """Static audit of a checkpoint's Jinja chat template for Day-0 frontend parity traps."""

    has_template: bool
    checks_tools_is_none: bool = False
    checks_tools_is_iterable: bool = False
    checks_tools_length: bool = False
    uses_think_tags: bool = False
    uses_xml_tool_calls: bool = False
    uses_gemma4_call_syntax: bool = False
    warnings: tuple[str, ...] = ()

    @classmethod
    def analyze(cls, template: str | None) -> ChatTemplateAudit:
        if not template:
            return cls(has_template=False)

        checks_none = "tools is none" in template or "documents is none" in template
        checks_iter = "tools is iterable" in template or "documents is iterable" in template
        checks_len = "tools | length" in template or "tools|length" in template
        uses_think = "<think>" in template or "</think>" in template or "<|channel>thought" in template
        uses_xml = "<tool_call>" in template and "<function=" in template
        uses_gemma4 = "<|tool_call>" in template or "<|\"|>" in template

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

        return cls(
            has_template=True,
            checks_tools_is_none=checks_none,
            checks_tools_is_iterable=checks_iter,
            checks_tools_length=checks_len,
            uses_think_tags=uses_think,
            uses_xml_tool_calls=uses_xml,
            uses_gemma4_call_syntax=uses_gemma4,
            warnings=tuple(warnings),
        )


@dataclass(frozen=True)
class ModelIR:
    """Architecture-neutral Day-0 Intermediate Representation extracted from checkpoint metadata."""

    model_id: str
    model_type: str
    architectures: tuple[str, ...]
    attention_kind: str  # MHA | GQA | MQA | MLA | SlidingWindow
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

    def kv_bytes_per_token(self, kv_dtype: str = "BF16") -> int:
        """Exact KV-cache memory in bytes for 1 token across all layers."""
        elem_bytes = int(max(1, round(DTYPE_BYTES.get(kv_dtype, 2.0))))
        if self.attention_kind == "MLA" and self.kv_lora_rank:
            # DeepSeek MLA caches compressed latent + decoupled RoPE key (typically 64 dims)
            qk_rope_dim = 64
            return self.num_hidden_layers * (self.kv_lora_rank + qk_rope_dim) * elem_bytes
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * elem_bytes

    def weight_memory_gb(self, precision: str | None = None) -> float:
        """Estimated weight footprint in GiB for a chosen precision."""
        bpe = DTYPE_BYTES.get(precision or self.native_dtype, 2.0)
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
        header_bytes = f.read(header_len)
    return json.loads(header_bytes.decode("utf-8"))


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
        headers = {"User-Agent": "swizzle-day0/0.1.0"}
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
        headers = {"User-Agent": "swizzle-day0/0.1.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError):
            return None

    @classmethod
    def from_config_dict(
        cls,
        model_id: str,
        config: dict[str, Any],
        chat_template: str | None = None,
        exact_params: int | None = None,
        dominant_dtype: str | None = None,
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

        kv_lora_rank = text_cfg.get("kv_lora_rank")
        sliding_window = text_cfg.get("sliding_window")
        if kv_lora_rank is not None:
            attn_kind = "MLA"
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

        norm_type = "RMSNorm" if ("rms_norm_eps" in text_cfg or model_type in {"llama", "qwen2", "qwen3", "mistral", "gemma", "gemma2", "gemma3", "gemma4", "deepseek_v2", "deepseek_v3", "olmo2", "olmo3"}) else "LayerNorm"
        activation = str(text_cfg.get("hidden_act", text_cfg.get("activation_function", "silu")))

        rope_scaling = text_cfg.get("rope_scaling") or {}
        if isinstance(rope_scaling, dict) and rope_scaling:
            rope_type = str(rope_scaling.get("rope_type", rope_scaling.get("type", "standard")))
        else:
            rope_type = "standard"

        native_dtype = dominant_dtype or str(
            text_cfg.get("torch_dtype", config.get("torch_dtype", "bfloat16"))
        )

        # Estimate params analytically when safetensors header is not supplied
        if exact_params is None:
            embed_params = vocab * hidden * (1 if tie else 2)
            attn_q = hidden * (num_heads * head_dim)
            attn_kv = 2 * hidden * (num_kv_heads * head_dim)
            attn_o = (num_heads * head_dim) * hidden
            if is_moe:
                moe_inter = int(text_cfg.get("moe_intermediate_size", inter))
                mlp_params = num_experts * 3 * hidden * moe_inter + hidden * num_experts
            else:
                mlp_params = 3 * hidden * inter  # SwiGLU/GeGLU gate + up + down
            norm_params = 2 * hidden
            estimated_params = embed_params + num_layers * (attn_q + attn_kv + attn_o + mlp_params + norm_params)
        else:
            estimated_params = exact_params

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
        )

    @classmethod
    def inspect(cls, model_id_or_path: str, hf_token: str | None = None) -> ModelIR:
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
            st_files = sorted(local.glob("*.safetensors"))
            if st_files:
                total = 0
                for sf in st_files:
                    n, dt = count_params_from_safetensors_header(read_safetensors_header_local(sf))
                    total += n
                    dom_dtype = dt
                exact_params = total
            return cls.from_config_dict(
                model_id=local.name,
                config=cfg,
                chat_template=chat_tpl,
                exact_params=exact_params,
                dominant_dtype=dom_dtype,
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
        return cls.from_config_dict(model_id=model_id_or_path, config=cfg, chat_template=chat_tpl)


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
        # Reserve ~1.2-2.0 GB for CUDA context, PyTorch allocator fragmentation & activations
        act_overhead_gb = min(2.5, max(1.0, hw.vram_gb * 0.08))

        # Precision ladder tuned to GPU SM capabilities (L4 SM89 prefers FP8 over INT4)
        ladder: list[tuple[str, str]] = []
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
            # Need at least 1.2 GB left for KV cache after weights + activations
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
        # Keep safe headroom for at least 2 concurrent sequences when possible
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

        backend = "vllm-transformers" if fits and hw.sm_major >= 8 else ("swizzle-triton" if fits else "cpu-reference")

        vllm_flags = [
            f"vllm serve {ir.model_id}",
            "--model-impl transformers",
            f"--gpu-memory-utilization {gpu_memory_utilization:.2f}",
        ]
        if not hw.supports_bf16:
            vllm_flags.append("--dtype half")
        if chosen_prec == "FP8":
            vllm_flags.append("--quantization fp8")
            vllm_flags.append("--kv-cache-dtype fp8")
        elif chosen_prec == "INT4":
            vllm_flags.append("--quantization bitsandbytes")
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
