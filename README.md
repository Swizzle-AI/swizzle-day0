# Swizzle Day-0

[![CI](https://github.com/Swizzle-AI/swizzle-day0/actions/workflows/ci.yml/badge.svg)](https://github.com/Swizzle-AI/swizzle-day0/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Swizzle-AI/swizzle-day0/blob/main/notebooks/Swizzle_Day0_Colab_Pro.ipynb)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Autonomous Day-0 LLM Inference Onboarding, Automated Graph/Triton Lowering, Closed-Loop Kernel Hillclimbing, and Parity Verification — built to run on a single GPU or Google Colab Pro (L4 / A100 / T4).**

`swizzle-day0` distills the core architectural primitives used by top inference organizations (**Inferact / vLLM**, **NVIDIA TensorRT-LLM AutoDeploy**, **SGLang**, and **Fireworks FireOptimizer**) into a clean, hackable, single-GPU engine that takes any freshly released Hugging Face checkpoint from `config.json` to verified, tuned inference on Day-0.

---

## Architecture: The 5-Stage Autonomous Day-0 Pipeline

```mermaid
flowchart LR
    HF["HF Checkpoint / Local Dir<br/>config.json + safetensors header"] --> S1["Stage 1: Zero-Load Inspector<br/>ModelIR + ChatTemplateAudit + VRAM Plan"]
    S1 --> S2["Stage 2: AutoDeploy Lowerer<br/>Zero-Copy RMSNorm & SwiGLU Fusion"]
    S1 --> S3["Stage 3: Kernel Hillclimber<br/>Correctness-Gated Triton Autotuning"]
    S3 -->|"Winning SM Configs"| S2
    S2 --> S4["Stage 4: Day-0 Verifier<br/>KL / Top-1 / Token Parity + Pareto"]
    S4 -->|"Qualification Report"| S5["Stage 5: Serving<br/>OpenAI API + vLLM --model-impl transformers"]
```

| Stage | Module | Industry Pattern Modeled | What It Does |
| :--- | :--- | :--- | :--- |
| **1. Zero-Load Inspector & Planner** | [`inspector.py`](src/swizzle_day0/inspector.py) | Inferact / vLLM Model Inspector | Parses `config.json` (including `quantization_config` FP8/MXFP4/AWQ and hybrid SSM/DeltaNet/SlidingWindow `layer_types`), runs **remote HTTP `Range`-request `.safetensors` header audits** without downloading weights, executes a **6-case live Jinja2 chat-template fuzzer**, and outputs an OOM-safe precision ladder + `vllm serve --model-impl transformers` recipe. |
| **2. Automated Graph/Module Lowering** | [`lowering.py`](src/swizzle_day0/lowering.py) | NVIDIA TensorRT-LLM AutoDeploy | Recursively lowers `RMSNorm` (including Gemma unit-offset norms), fused `Add+RMSNorm`, `QK-Norm+RoPE`, split & packed `gate_up_proj` SwiGLU MLPs, native Colab L4 SM89 `FP8Linear` (`torch._scaled_mm`), and `torch.fx` functional `F.silu(gate) * up` patterns with zero weight duplication. |
| **3. Closed-Loop Kernel Hillclimber & Agent V** | [`hillclimb.py`](src/swizzle_day0/hillclimb.py), [`agent_v.py`](src/swizzle_day0/agent_v.py) | NVIDIA Agent V / Fireworks FireOptimizer | Autotunes fused Triton kernels with **L2-cache-flushed CUDA-event benchmarking**, roofline bottleneck diagnosis, per-SM JSON caching, and a **subprocess-sandboxed LLM `AgentVSynthesizer`** that fuzz-tests synthesized kernel code across non-power-of-2 shapes without risking parent crashes. |
| **4. Parity & Pareto Verifier** | [`verifier.py`](src/swizzle_day0/verifier.py) | vLLM / SGLang Day-0 Release Gate | Compares eager reference vs. lowered Day-0 model on logit `max_abs_diff`, `KL divergence`, `top-1`/`top-5` overlap, and greedy token-for-token match, then sweeps TTFT/ITL/tok/s/VRAM into a Markdown + JSON **Day-0 Qualification Report**. |
| **5. Paged KV Cache & OpenAI Serving** | [`kv_cache.py`](src/swizzle_day0/kv_cache.py), [`server.py`](src/swizzle_day0/server.py) | vLLM PagedAttention / SGLang RadixAttention | Fixed-block `PagedKVCache` with `blake2b` content-addressed prefix block sharing + FastAPI OpenAI-compatible `/v1/chat/completions`, `/v1/day0/report`, and Prometheus `/metrics`. |

---

## Google Colab Pro GPU Support Matrix

| Colab GPU | SM Arch | VRAM | HBM BW | Auto-Selected Precision | KV Cache Dtype | Recommended Day-0 Sweet Spot |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tesla T4** | `sm75` | 15.0 GB | 320 GB/s | `FP16` / `INT4` | `FP16` | 0.5B–7B dense models |
| **NVIDIA L4** | `sm89` | 22.5 GB | 300 GB/s | `BF16` -> **`FP8`** -> `INT4` | **`FP8`** | 7B–14B dense / small MoE (native FP8) |
| **NVIDIA A100-40GB** | `sm80` | 40.0 GB | 1,555 GB/s | **`BF16`** -> `INT4` | `BF16` | 7B–32B dense / MoE |
| **NVIDIA A100-80GB** | `sm80` | 80.0 GB | 2,039 GB/s | **`BF16`** -> `INT4` | `BF16` | 32B–70B dense / large MoE |

Launch directly in Google Colab Pro:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Swizzle-AI/swizzle-day0/blob/main/notebooks/Swizzle_Day0_Colab_Pro.ipynb)

---

## Quickstart

### Installation

```bash
pip install -e ".[dev,serve]"
# On Colab / Linux CUDA GPUs, add Triton + Transformers:
pip install -e ".[colab,serve]"
```

### CLI

```bash
# 1. Zero-load inspect ANY newly released HF model for Colab L4 (no weights downloaded)
swizzle-day0 inspect Qwen/Qwen3-8B --gpu l4

# 2. Run closed-loop Triton kernel hillclimbing for a model's exact shapes
swizzle-day0 hillclimb --hidden 4096 --intermediate 12288 --heads 32 --head-dim 128 --tokens 1024

# 3. Run full Day-0 qualification pipeline and emit Markdown + JSON release reports
swizzle-day0 onboard Qwen/Qwen2.5-0.5B-Instruct --output day0_report.md --json-out day0_report.json

# 4. Serve OpenAI-compatible API + /v1/day0/report + /metrics
swizzle-day0 serve Qwen/Qwen2.5-0.5B-Instruct --load-weights --port 8000
```

### Python API

```python
from swizzle_day0 import Day0Engine, HardwareProfile

engine = Day0Engine("Qwen/Qwen2.5-0.5B-Instruct", hardware=HardwareProfile.detect())
report = engine.load_hf_and_onboard(run_hillclimb=True, run_parity=True, run_pareto=True)

print(report.render_markdown())
assert report.overall_passed
```

---

## Development & Testing

```bash
pytest
ruff check src tests
```

All unit tests run deterministically offline on CPU or GPU without downloading external Hugging Face checkpoints.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
