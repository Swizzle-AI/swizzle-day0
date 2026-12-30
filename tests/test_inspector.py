"""Tests for Stage 1: Zero-Load ModelInspector, ChatTemplateAudit, and HardwarePlanner."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from swizzle_day0.inspector import (
    ChatTemplateAudit,
    HardwarePlanner,
    HardwareProfile,
    ModelInspector,
    count_params_from_safetensors_header,
    read_safetensors_header_local,
)


def _write_fake_safetensors(path: Path, tensors: dict[str, dict[str, object]]) -> None:
    header_bytes = json.dumps(tensors).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00" * 16)


def test_qwen3_gqa_inspection_and_l4_plan() -> None:
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 12288,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "torch_dtype": "bfloat16",
    }
    ir = ModelInspector.from_config_dict("Qwen/Qwen3-8B", cfg)
    assert ir.attention_kind == "GQA"
    assert ir.norm_type == "RMSNorm"
    assert not ir.is_moe
    # 2 * 36 * 8 * 128 * 2 bytes = 147,456 bytes/tok in BF16
    assert ir.kv_bytes_per_token("BF16") == 147_456
    assert ir.kv_bytes_per_token("FP8") == 73_728

    l4_plan = HardwarePlanner.plan(ir, hardware=HardwareProfile.colab_l4())
    assert l4_plan.fits_in_vram is True
    assert l4_plan.recommended_precision in {"BF16", "FP8"}
    assert l4_plan.recommended_max_model_len >= 1024
    assert "--model-impl transformers" in l4_plan.vllm_day0_command


def test_deepseek_mla_and_moe_planning() -> None:
    cfg = {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "head_dim": 128,
        "kv_lora_rank": 512,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "vocab_size": 129280,
        "max_position_embeddings": 163840,
        "rms_norm_eps": 1e-6,
        "torch_dtype": "fp8",
    }
    ir = ModelInspector.from_config_dict("deepseek-ai/DeepSeek-V3", cfg)
    assert ir.attention_kind == "MLA"
    assert ir.is_moe is True
    assert ir.num_experts == 256
    # Compressed MLA KV bytes/token: 61 * (512 + 64) * 2 = 70,272 bytes (tiny vs MHA!)
    assert ir.kv_bytes_per_token("BF16") == 61 * (512 + 64) * 2

    # Should NOT fit on single L4 (22.5 GB)
    plan = HardwarePlanner.plan(ir, hardware=HardwareProfile.colab_l4())
    assert plan.fits_in_vram is False
    assert plan.recommended_max_model_len == 0


def test_t4_disables_bf16_and_forces_fp16() -> None:
    cfg = {
        "model_type": "llama",
        "num_hidden_layers": 16,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "intermediate_size": 5632,
        "vocab_size": 32000,
        "max_position_embeddings": 8192,
        "rms_norm_eps": 1e-5,
    }
    ir = ModelInspector.from_config_dict("meta-llama/Llama-3.2-1B", cfg)
    t4_plan = HardwarePlanner.plan(ir, hardware=HardwareProfile.colab_t4())
    assert t4_plan.fits_in_vram is True
    assert t4_plan.recommended_precision == "FP16"
    assert "--dtype half" in t4_plan.vllm_day0_command


def test_multimodal_nested_text_config() -> None:
    cfg = {
        "model_type": "gemma4",
        "vision_config": {"hidden_size": 1152},
        "text_config": {
            "num_hidden_layers": 28,
            "hidden_size": 2560,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 10240,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
            "sliding_window": 1024,
            "rms_norm_eps": 1e-6,
        },
    }
    ir = ModelInspector.from_config_dict("google/gemma-4-test", cfg)
    assert ir.is_multimodal is True
    assert ir.attention_kind == "SlidingWindow"
    assert ir.hidden_size == 2560


def test_chat_template_audit_detects_day0_traps() -> None:
    tpl = (
        "{%- if tools is none %}{% else %}"
        "{%- if tools is iterable and tools | length > 0 %}"
        "<think></think><tool_call><function=get_weather></function></tool_call>"
        "{%- endif %}{%- endif %}"
    )
    audit = ChatTemplateAudit.analyze(tpl)
    assert audit.has_template is True
    assert audit.checks_tools_is_none is True
    assert audit.checks_tools_is_iterable is True
    assert audit.uses_think_tags is True
    assert audit.uses_xml_tool_calls is True
    assert len(audit.warnings) >= 2


def test_local_directory_and_safetensors_zero_load_header(tmp_path: Path) -> None:
    cfg = {
        "model_type": "qwen2",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 128,
        "vocab_size": 512,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "chat_template.jinja").write_text("{% if tools is none %}ok{% endif %}", encoding="utf-8")

    st_path = tmp_path / "model.safetensors"
    _write_fake_safetensors(
        st_path,
        {
            "__metadata__": {"format": "pt"},
            "embed_tokens.weight": {"dtype": "BF16", "shape": [512, 64], "data_offsets": [0, 1]},
            "layers.0.weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [1, 2]},
        },
    )

    header = read_safetensors_header_local(st_path)
    n_params, dom_dtype = count_params_from_safetensors_header(header)
    assert n_params == 512 * 64 + 64 * 64
    assert dom_dtype == "BF16"

    ir = ModelInspector.inspect(str(tmp_path))
    assert ir.estimated_params == n_params
    assert ir.native_dtype == "BF16"
    assert ir.chat_template.checks_tools_is_none is True


def test_cpu_fallback_plan() -> None:
    ir = ModelInspector.from_config_dict(
        "tiny/test",
        {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4},
    )
    plan = HardwarePlanner.plan(ir, hardware=HardwareProfile.cpu_fallback())
    assert plan.recommended_backend == "cpu-reference"
    assert plan.fits_in_vram is False
    assert "--device cpu" in plan.vllm_day0_command


def test_safetensors_short_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"123")
    with pytest.raises(ValueError, match="too short"):
        read_safetensors_header_local(bad)
