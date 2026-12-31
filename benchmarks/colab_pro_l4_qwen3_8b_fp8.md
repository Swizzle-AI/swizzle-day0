# Google Colab Pro Benchmark — `Qwen/Qwen3-8B` (8.19B) on NVIDIA L4 (`sm89`)

- **Date:** 2026-12-31
- **Hardware:** NVIDIA L4 (`23,034 MiB` / `22.03 GB` PyTorch VRAM, Compute Capability `8.9 / sm89`, `300.0 GB/s` HBM)
- **Model Tested:** `Qwen/Qwen3-8B` (`qwen3`, GQA, `36L x 4096H`, `32Q / 8KV` heads, `head_dim=128`, `I=12288`, `8.19B` params, `BF16`)

---

## Stage 1 — Zero-Load Checkpoint Inspector & Planner

- **Remote HTTP `Range` Safetensors Header:** `inspected=True`, `tensors=399`, **`qk_norm=True`**, `gate_up=False`, `fp8_scales=False` (zero weight bytes downloaded)
- **KV Cache Bytes/Token:** `147,456 B` (`BF16`) | `73,728 B` (`FP8`)
- **Live 6-Case Jinja2 Chat-Template Fuzzer:** **`6/6 passed`**, `think=True`, `warnings=()`
- **Auto-Generated Day-0 `vLLM` Command:**
  ```bash
  vllm serve Qwen/Qwen3-8B --model-impl transformers --gpu-memory-utilization 0.88 --max-model-len 8192
  ```

---

## Stage 3 — L2-Flushed Triton Kernel Hillclimber (`Qwen3-8B` Exact Shapes, `T=1024`, `BF16`, 64 MB L2 Flush)

| Operator | Eager PyTorch (ms) | Swizzle Triton (ms) | Speedup | HBM BW (GB/s) | Roofline % | Bottleneck Diagnosis | Winning SM89 Params |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`swiglu`** (`I=12288`) | `2.0470` | **`0.3410`** | **`6.00x`** | **`221.4`** | **`73.8%`** | `hbm-bandwidth-saturated` | `{'block_size': 512, 'num_warps': 4}` |
| **`qk_norm_rope`** (`NH=32, D=128`) | `0.1444` | **`0.0277`** | **`5.22x`** | `154.1` | `51.4%` | `launch-latency-bound` | `{'num_warps': 1}` |
| **`add_rmsnorm`** (`H=4096`) | `0.5847` | **`0.1495`** | **`3.91x`** | **`224.5`** | **`74.8%`** | `hbm-bandwidth-saturated` | `{'num_warps': 4, 'num_stages': 2}` |
| **`rmsnorm`** (`H=4096`) | `0.2837` | **`0.0727`** | **`3.90x`** | **`230.9`** | **`77.0%`** | `hbm-bandwidth-saturated` | `{'num_warps': 4, 'num_stages': 3}` |
| **`rope`** (`NH=32, D=128`) | `0.1045` | **`0.0277`** | **`3.78x`** | `154.1` | `51.4%` | `launch-latency-bound` | `{'num_warps': 1}` |

---

## L4 SM89 Hardware Microbenchmarks (`FP8 _scaled_mm`, Triton PagedAttention, CUDA Graphs)

| Primitive | Baseline (Eager BF16) | Swizzle Day-0 | Speedup | Fidelity (`cos`) | Memory Impact |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Triton PagedAttention** (`B=4, S=1024, GQA 32/8, D=128`) | `2.037 ms` | **`0.140 ms`** | **`14.52x`** | **`1.000000`** | Non-contiguous paged KV |
| **`StaticCUDAGraphRunner`** (`12x` RMSNorm decode, buckets `(1, 4)`) | `0.6267 ms` | **`0.0753 ms`** | **`8.33x`** | Exact | `40` replays, `0` fallbacks |
| **`FP8Linear` Decode (`M=32, 4096->12288`)** | `0.600 ms` (`5.4 TFLOPS`) | **`0.416 ms`** (`7.7 TFLOPS`) | **`1.44x`** | `0.999328` | `100.7 MB -> 50.3 MB` (`-50%`) |
| **`FP8Linear` MLP (`M=1024, 4096->12288`)** | `1.512 ms` (`68.2 TFLOPS`) | **`1.203 ms`** (`85.7 TFLOPS`) | **`1.26x`** | `0.999323` | `100.7 MB -> 50.3 MB` (`-50%`) |
| **`FP8Linear` Attn-O (`M=1024, 4096->4096`)** | `0.598 ms` (`57.5 TFLOPS`) | **`0.593 ms`** (`58.0 TFLOPS`) | `1.01x` | `0.999321` | `33.6 MB -> 16.8 MB` (`-50%`) |

---

## Stage 2 & 4 — Live End-to-End `Qwen/Qwen3-8B` BF16 -> Lowered Triton + FP8 (`torch._scaled_mm`)

- **Automated In-Place Lowering:** **`145` RMSNorm** + **`36` SwiGLU** + **`252` FP8Linear** (`lm_head` preserved in BF16) — **`362` HBM round-trips eliminated/forward**.
- **GPU VRAM Reduction:** **`15.41 GB` (BF16) -> `8.94 GB` (FP8+Triton)** — **`6.47 GB` saved (`-42.0%` VRAM)**.
- **Logit Parity (BF16 vs FP8+Triton on real prompts):** **`PASS`** (`cosine = 0.996441`, `KL = 1.32e-02`, `top-1 = 90.00%`, `top-5 = 94.00%`).
- **Greedy 12-Token Generation Parity:** **`12/12` (`100.0%` exact token match)**:
  - `BF16`: ` what are the benefits and how do they work? Paged`
  - `FP8 `: ` what are the benefits and how do they work? Paged`
- **Prefill Latency (`2x15`):** `111.10 ms` warmed FP8+Triton (vs `383.44 ms` cold first-call BF16).
- **Tier 3 Manifest Exported:** `schema=1.0 | sm=sm89 | tuned_ops=['rmsnorm', 'swiglu', 'rope', 'add_rmsnorm', 'qk_norm_rope']`.
