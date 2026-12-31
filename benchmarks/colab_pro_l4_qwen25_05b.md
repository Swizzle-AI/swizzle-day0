# Google Colab Pro Benchmark — NVIDIA L4 (`sm89`, 22.0 GB VRAM, 300 GB/s HBM)

- **Date:** 2026-12-31
- **Hardware:** NVIDIA L4 (`23,034 MiB`, Compute Capability `8.9 / sm89`, `300.0 GB/s` HBM)
- **Notebook:** [`notebooks/Swizzle_Day0_Colab_Pro.ipynb`](../notebooks/Swizzle_Day0_Colab_Pro.ipynb)
- **Model Tested:** `Qwen/Qwen2.5-0.5B-Instruct` (`qwen2`, GQA, `24L x 896H`, `14Q / 2KV` heads, `head_dim=64`, `0.49B` params, `BF16`)

---

## Stage 1 — Zero-Load Checkpoint Inspector & Planner

- **Remote HTTP `Range` Safetensors Header:** `inspected=True` (zero weight bytes downloaded)
- **KV Cache Bytes/Token (`BF16`):** `12,288 B`
- **Memory Plan:** `0.92 GB` weights | `16.70 GB` KV budget | `1.76 GB` overhead -> `max_model_len=8192` (`91,224` paged KV blocks @ 16 tok/block)
- **Live 6-Case Jinja2 Chat-Template Fuzzer:** `5/6 passed` — automatically caught a real template trap on `multimodal_content`: `TypeError: can only concatenate str (not "list") to str`.
- **Auto-Generated Day-0 `vLLM` Command:**
  ```bash
  vllm serve Qwen/Qwen2.5-0.5B-Instruct --model-impl transformers --gpu-memory-utilization 0.88 --max-model-len 8192
  ```

---

## Stage 2 — Automated Graph/Module Lowering

- **Modules Scanned:** `222`
- **RMSNorm Fused:** `49`
- **SwiGLU MLPs Fused:** `24`
- **Estimated HBM Round-Trips Eliminated / Forward Pass:** `146`

---

## Stage 3 — L2-Flushed Triton Kernel Hillclimber (`batch_tokens=1024`, `BF16`, 64 MB L2 Flush)

| Operator | Eager PyTorch (ms) | Swizzle Triton (ms) | Speedup | HBM BW (GB/s) | Roofline % | Bottleneck Diagnosis | Winning SM89 Params |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`rmsnorm`** | `0.0778` | **`0.0174`** | **`4.47x`** | **`210.9`** | **`70.3%`** | `hbm-bandwidth-saturated` | `{'num_warps': 2, 'num_stages': 2}` |
| **`swiglu`** | `0.4639` | **`0.1362`** | **`3.41x`** | **`219.4`** | **`73.1%`** | `hbm-bandwidth-saturated` | `{'block_size': 1024, 'num_warps': 8}` |
| **`rope`** | `0.0440` | **`0.0113`** | **`3.91x`** | `84.4` | `28.1%` | `launch-latency-bound` | `{'num_warps': 1}` |
| **`add_rmsnorm`** | `0.1116` | **`0.0348`** | **`3.21x`** | **`210.9`** | **`70.3%`** | `hbm-bandwidth-saturated` | `{'num_warps': 2, 'num_stages': 2}` |

- **Agent V Subprocess Sandbox Synthesis:** `torch_functional_rmsnorm` -> **`1.649x`** speedup across 4 multi-shape fuzz cases.

---

## Stage 4 — Parity & Pareto Qualification (`Qwen/Qwen2.5-0.5B-Instruct`, `BF16`)

- **Logit Parity (random token stress test):** `KL = 2.90e-03`, `cosine = 0.999438`, `top-1 = 96.88%` (31/32 positions), `top-5 = 93.75%`
  - *Root cause observed:* Hugging Face `Qwen2RMSNorm` casts normalized activations to `BF16` prior to `weight` multiplication, whereas fused Triton multiplies in `FP32` before storing `BF16`, producing ~1 BF16 ULP (`1.56e-02`) difference across 49 norms.
- **Greedy Autoregressive Token Parity:** **`PASS` (`6/6` exact tokens, `100.00%` match)**

| Batch | Prompt Len | Gen Len | TTFT (ms) | ITL (ms) | Throughput (tok/s) | Peak VRAM (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 6 | 27.32 | 26.68 | 37.3 | 1.87 |
| 2 | 16 | 6 | 27.50 | 27.39 | 73.0 | 1.89 |
