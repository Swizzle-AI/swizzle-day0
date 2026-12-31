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
| **4. Parity & Pareto Verifier** | [`verifier.py`](src/swizzle_day0/verifier.py) | vLLM / SGLang Day-0 Release Gate | Compares eager vs. lowered logits (`KL`, `top-1`/`top-5`), greedy tokens, **incremental PagedKV decode parity vs. unpaged SDPA**, and **tool-call/reasoning parser gates** (empty XML `<tool_call>`, Gemma 4 `u64` ints, `<think>` tags), emitting Markdown + JSON qualification reports. |
| **5. Paged Attention, Continuous Batching & Serving** | [`triton_paged_attn.py`](src/swizzle_day0/kernels/triton_paged_attn.py), [`cuda_graph.py`](src/swizzle_day0/cuda_graph.py), [`scheduler.py`](src/swizzle_day0/scheduler.py), [`server.py`](src/swizzle_day0/server.py), [`vllm_sidecar.py`](src/swizzle_day0/vllm_sidecar.py) | vLLM PagedAttention / SGLang RadixAttention | Online-softmax Triton **PagedAttention** decode, bucketed **`StaticCUDAGraphRunner`**, chunked-prefill prefix-aware **`ContinuousBatchScheduler`**, OpenAI **SSE streaming (`stream=True`)** server, Prometheus `/metrics`, and live **`VLLMSidecar`** verifier. |
| **6. Swizzle Runtime Bridge** | [`manifest.py`](src/swizzle_day0/manifest.py) | Swizzle AI Ecosystem | Compiles Stage 1–3 outputs (architecture IR, hybrid/KV geometry, quantization scales, frontend contract, winning SM kernel configs) into a versioned `swizzle_day0_manifest.json` directly consumable by Rust/CUDA [`Swizzle-AI/swizzle-runtime`](https://github.com/Swizzle-AI/swizzle-runtime). |

---

## Measured Google Colab Pro Benchmarks (NVIDIA L4, `sm89`, 64 MB L2 Flush)

Verified live on Google Colab Pro **NVIDIA L4** (`23,034 MiB`, `300 GB/s` HBM, `BF16` + native SM89 `FP8 torch._scaled_mm`) across **`Qwen/Qwen3-8B` (8.19B)** ([full log](benchmarks/colab_pro_l4_qwen3_8b_fp8.md)) and **`Qwen/Qwen2.5-0.5B-Instruct`** ([full log](benchmarks/colab_pro_l4_qwen25_05b.md)):

| Kernel / Primitive (`Qwen/Qwen3-8B` shapes on L4 `sm89`) | PyTorch Eager | Swizzle Day-0 | **L4 Speedup** | Bandwidth / TFLOPS | Fidelity (`cos`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Triton PagedAttention** (`B=4, S=1024, GQA 32/8, D=128`) | `2.037 ms` | **`0.140 ms`** | **`14.52x`** | Online-softmax SRAM | **`1.000000`** |
| **`StaticCUDAGraphRunner`** (`12x` Triton RMSNorm decode) | `0.6267 ms` | **`0.0753 ms`** | **`8.33x`** | `40` replays, `0` fallbacks | Exact |
| **Triton `swiglu`** (`T=1024, I=12288`, 64 MB L2 flush) | `2.0470 ms` | **`0.3410 ms`** | **`6.00x`** | **`221.4 GB/s` (`73.8%` L4)** | `1.000000` |
| **Triton `qk_norm_rope`** (`T=1024, NH=32, D=128`) | `0.1444 ms` | **`0.0277 ms`** | **`5.22x`** | `154.1 GB/s` (`51.4%` L4) | `1.000000` |
| **Triton `add_rmsnorm`** (`T=1024, H=4096`, 64 MB L2 flush) | `0.5847 ms` | **`0.1495 ms`** | **`3.91x`** | **`224.5 GB/s` (`74.8%` L4)** | `1.000000` |
| **Triton `rmsnorm`** (`T=1024, H=4096`, 64 MB L2 flush) | `0.2837 ms` | **`0.0727 ms`** | **`3.90x`** | **`230.9 GB/s` (`77.0%` L4)** | `1.000000` |
| **`FP8Linear` (`torch._scaled_mm`, `M=32, 4096->12288`)** | `0.600 ms` | **`0.416 ms`** | **`1.44x`** | `5.4 -> 7.7 TFLOPS` (`-50%` wt) | `0.999328` |
| **`FP8Linear` (`torch._scaled_mm`, `M=1024, 4096->12288`)** | `1.512 ms` | **`1.203 ms`** | **`1.26x`** | **`68.2 -> 85.7 TFLOPS`** | `0.999323` |

- **Live End-to-End `Qwen/Qwen3-8B` (8.19B) on Single L4 (22 GB):** Automatically lowered **`145` RMSNorm + `36` SwiGLU + `252` FP8Linear** (`362` HBM round-trips saved/forward), shrinking VRAM **`15.41 GB -> 8.94 GB` (`-6.47 GB / -42.0%`)** with **`12/12` (`100.0%`) exact greedy token match** (`cosine = 0.9964`, `KL = 1.32e-02`, `6/6` Jinja2 fuzz passed, remote `Range` header detected `qk_norm=True` across `399` tensors).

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

# 4. Serve OpenAI-compatible API (with SSE stream=True) + /v1/day0/report + /metrics
swizzle-day0 serve Qwen/Qwen2.5-0.5B-Instruct --load-weights --port 8000

# 5. Export a Day-0 manifest directly consumable by Swizzle-AI/swizzle-runtime (Rust/CUDA)
swizzle-day0 export-manifest Qwen/Qwen3-8B --gpu l4 --output swizzle_day0_manifest.json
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
