# Contributing to Swizzle Day-0

We welcome contributions covering new Day-0 model architectures, Triton/CUDA kernels, LLM kernel synthesizers, quantization planners, and Colab Pro benchmarks.

## Local Setup

```bash
git clone https://github.com/Swizzle-AI/swizzle-day0.git
cd swizzle-day0
pip install -e ".[dev,serve]"
```

## Quality Gates

Before opening a pull request, ensure both lint and tests pass cleanly:

```bash
ruff check src tests
pytest
```

### Adding a New Fused Kernel or Lowering Pattern

1. Implement both an exact FP32-accumulated PyTorch reference (`reference_<op>`) and the Triton GPU kernel (`fused_<op>`) under `src/swizzle_day0/kernels/`.
2. Add a CPU/GPU parity unit test under `tests/test_kernels_and_lowering.py`.
3. Register the lowering pass in `Day0Lowerer` and the hillclimb grid in `KernelHillclimber`.
