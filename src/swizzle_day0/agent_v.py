"""Subprocess-Sandboxed LLM Kernel Synthesizer ("Agent V" Loop).

Provides both:
1. `KernelSynthesizer.propose(...)`: roofline-guided hyperparameter mutation hook for `KernelHillclimber`.
2. `synthesize_and_verify(...)`: closed-loop code-level Python/Triton kernel synthesis where
   candidate source code is proposed (via OpenAI-compatible/Ollama LLM endpoint or built-in
   offline candidates), executed inside an **isolated subprocess sandbox** with multi-shape
   edge fuzzing (non-power-of-2 shapes, extreme magnitudes, NaN/Inf guards), and benchmarked
   without ever risking crashing the parent process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from swizzle_day0.hillclimb import KernelCandidate
from swizzle_day0.inspector import HardwareProfile


@dataclass(frozen=True)
class SynthesizedKernelEval:
    """Result of executing one synthesized kernel candidate inside the subprocess sandbox."""

    round_idx: int
    candidate_name: str
    passed: bool
    latency_ms: float
    speedup_vs_ref: float
    max_abs_err: float
    cosine_sim: float
    shapes_tested: int
    error_msg: str | None = None
    source_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SynthesisRunResult:
    """Summary of an Agent V closed-loop kernel synthesis campaign."""

    op_name: str
    hardware_sm: str
    best: SynthesizedKernelEval | None
    history: tuple[SynthesizedKernelEval, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "hardware_sm": self.hardware_sm,
            "best": self.best.to_dict() if self.best else None,
            "history": [h.to_dict() for h in self.history],
        }


_SANDBOX_WORKER = r'''
import json, statistics, sys, time, traceback
import torch
import torch.nn.functional as F

payload = json.loads(sys.stdin.read())
op_name = payload["op_name"]
code = payload["source_code"]
device = torch.device(payload["device"])
dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
dtype = dtype_map[payload["dtype"]]
warmup = int(payload["warmup"])
repeats = int(payload["repeats"])
l2_flush_mb = int(payload.get("l2_flush_mb", 64))

ns = {"torch": torch, "F": F}
try:
    exec(compile(code, "<agent_v_candidate>", "exec"), ns)
    fn = ns.get("candidate_kernel")
    if not callable(fn):
        raise ValueError("Candidate source must define callable `candidate_kernel(...)`.")
except Exception as exc:
    print(json.dumps({"passed": False, "error_msg": f"compile_error: {exc}"}))
    sys.exit(0)

def ref_rmsnorm(x, w, eps=1e-6):
    xf = x.to(torch.float32)
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.to(torch.float32)).to(x.dtype)

def ref_swiglu(gate, up):
    return (F.silu(gate.to(torch.float32)) * up.to(torch.float32)).to(gate.dtype)

# Multi-shape fuzz suite: non-power-of-2 hidden dims, odd batch sizes, extreme scales
fuzz_shapes = [(1, 64), (7, 192), (32, 384), (64, 512)]
tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)

worst_abs = 0.0
worst_cos = 1.0
try:
    torch.manual_seed(0)
    for idx, (t, h) in enumerate(fuzz_shapes):
        scale = 1e-2 if idx == 1 else (10.0 if idx == 2 else 1.0)
        if op_name == "rmsnorm":
            x = torch.randn((t, h), device=device, dtype=dtype) * scale
            w = torch.randn((h,), device=device, dtype=dtype)
            ref = ref_rmsnorm(x, w)
            out = fn(x, w)
        elif op_name == "swiglu":
            g = torch.randn((t, h), device=device, dtype=dtype) * scale
            u = torch.randn((t, h), device=device, dtype=dtype) * scale
            ref = ref_swiglu(g, u)
            out = fn(g, u)
        else:
            raise ValueError(f"Unsupported op_name in sandbox: {op_name}")

        if not isinstance(out, torch.Tensor) or out.shape != ref.shape:
            raise ValueError(f"Shape mismatch: expected {tuple(ref.shape)}, got {type(out)}")
        if not torch.isfinite(out).all():
            raise ValueError("Non-finite output (NaN or Inf)")

        of = out.detach().to(torch.float32).reshape(-1)
        rf = ref.detach().to(torch.float32).reshape(-1)
        max_abs = float((of - rf).abs().max().item())
        cos = float(F.cosine_similarity(of.unsqueeze(0), rf.unsqueeze(0)).item())
        worst_abs = max(worst_abs, max_abs)
        worst_cos = min(worst_cos, cos)
        if max_abs > tol or cos < 0.9995:
            raise ValueError(f"Parity failed on {(t, h)}: max_abs={max_abs:.3e}, cos={cos:.6f}")

    # Benchmark on target shape
    bt, bh = int(payload["bench_tokens"]), int(payload["bench_hidden"])
    if op_name == "rmsnorm":
        bx = torch.randn((bt, bh), device=device, dtype=dtype)
        bw = torch.ones((bh,), device=device, dtype=dtype)
        run_ref = lambda: ref_rmsnorm(bx, bw)
        run_cand = lambda: fn(bx, bw)
    else:
        bg = torch.randn((bt, bh), device=device, dtype=dtype)
        bu = torch.randn((bt, bh), device=device, dtype=dtype)
        run_ref = lambda: ref_swiglu(bg, bu)
        run_cand = lambda: fn(bg, bu)

    def bench(call):
        for _ in range(warmup):
            call()
        if device.type == "cuda":
            torch.cuda.synchronize()
            flush = torch.empty((max(1, l2_flush_mb) * 262144,), dtype=torch.int32, device="cuda") if l2_flush_mb > 0 else None
            ts = []
            for _ in range(repeats):
                if flush is not None:
                    flush.zero_()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record(); call(); e.record()
                torch.cuda.synchronize()
                ts.append(float(s.elapsed_time(e)))
            return float(statistics.median(ts))
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter(); call(); t1 = time.perf_counter()
            ts.append((t1 - t0) * 1000.0)
        return float(statistics.median(ts))

    ref_ms = max(1e-6, bench(run_ref))
    cand_ms = max(1e-6, bench(run_cand))
    print(json.dumps({
        "passed": True,
        "latency_ms": round(cand_ms, 5),
        "speedup_vs_ref": round(ref_ms / cand_ms, 3),
        "max_abs_err": worst_abs,
        "cosine_sim": worst_cos,
        "shapes_tested": len(fuzz_shapes),
        "error_msg": None,
    }))
except Exception as exc:
    print(json.dumps({
        "passed": False,
        "latency_ms": float("inf"),
        "speedup_vs_ref": 0.0,
        "max_abs_err": worst_abs if worst_abs > 0 else float("inf"),
        "cosine_sim": worst_cos,
        "shapes_tested": len(fuzz_shapes),
        "error_msg": f"{type(exc).__name__}: {exc}",
    }))
'''


def _extract_code_block(text: str) -> str:
    if "```python" in text:
        part = text.split("```python", 1)[1]
        return part.split("```", 1)[0].strip()
    if "```" in text:
        part = text.split("```", 1)[1]
        return part.split("```", 1)[0].strip()
    return text.strip()


class AgentVSynthesizer:
    """Roofline-feedback LLM + subprocess-sandboxed kernel synthesizer."""

    def __init__(
        self,
        hardware: HardwareProfile | None = None,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        model_name: str = "gpt-4o-mini",
        timeout_s: float = 20.0,
        code_generator: Callable[[str, int], str] | None = None,
    ) -> None:
        self.hardware = hardware or HardwareProfile.detect()
        self.api_base = api_base or os.environ.get("SWIZZLE_LLM_API_BASE")
        self.api_key = api_key or os.environ.get("SWIZZLE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model_name = model_name
        self.timeout_s = float(timeout_s)
        self.code_generator = code_generator

    def propose(
        self,
        op_name: str,
        shape_info: dict[str, int],
        history: list[KernelCandidate],
    ) -> list[dict[str, int]]:
        """KernelSynthesizer protocol: propose roofline-guided launch mutations."""
        valid = [c for c in history if c.passed_correctness]
        if not valid:
            return []
        best = min(valid, key=lambda c: c.latency_ms)
        proposals: list[dict[str, int]] = []
        if op_name in {"rmsnorm", "add_rmsnorm"}:
            warps = int(best.params.get("num_warps", 4))
            stages = int(best.params.get("num_stages", 2))
            for w in (max(1, warps // 2), min(16, warps * 2)):
                proposals.append({"num_warps": w, "num_stages": stages})
            proposals.append({"num_warps": warps, "num_stages": min(4, stages + 1)})
        elif op_name == "swiglu":
            bs = int(best.params.get("block_size", 1024))
            warps = int(best.params.get("num_warps", 4))
            proposals.append({"block_size": min(4096, bs * 2), "num_warps": min(16, warps * 2)})
            proposals.append({"block_size": max(256, bs // 2), "num_warps": max(2, warps // 2)})
        elif op_name in {"rope", "qk_norm_rope"}:
            proposals.append({"num_warps": 8})
        return proposals

    def build_roofline_prompt(
        self,
        op_name: str,
        bench_tokens: int,
        bench_hidden: int,
        history: list[SynthesizedKernelEval],
    ) -> str:
        lines = [
            f"Target GPU: {self.hardware.name} ({self.hardware.sm_tag}), peak HBM BW: {self.hardware.hbm_bandwidth_gbs} GB/s.",
            f"Operator: `{op_name}` | Target benchmark shape: ({bench_tokens}, {bench_hidden}).",
            "Write a Python function `candidate_kernel(...)` using PyTorch/Triton that maximizes HBM bandwidth while preserving FP32 accumulation parity (cosine_sim >= 0.9995 across non-power-of-2 shapes).",
        ]
        if history:
            lines.append("Prior round feedback:")
            for h in history[-3:]:
                lines.append(
                    f"- Round {h.round_idx} ({h.candidate_name}): passed={h.passed}, latency={h.latency_ms}ms, speedup={h.speedup_vs_ref}x, err={h.error_msg}"
                )
        return "\n".join(lines)

    def _call_llm(self, prompt: str) -> str:
        if not self.api_base:
            raise RuntimeError("No LLM API base configured (set SWIZZLE_LLM_API_BASE or pass code_generator).")
        url = self.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps(
            {
                "model": self.model_name,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": "You are a GPU kernel optimization researcher. Return ONLY valid Python code defining `candidate_kernel`."},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return _extract_code_block(data["choices"][0]["message"]["content"])

    @staticmethod
    def _builtin_candidates(op_name: str) -> list[tuple[str, str]]:
        if op_name == "rmsnorm":
            return [
                (
                    "fp32_rsqrt_rmsnorm",
                    "def candidate_kernel(x, w, eps=1e-6):\n"
                    "    xf = x.to(torch.float32)\n"
                    "    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)\n"
                    "    return (xf * inv * w.to(torch.float32)).to(x.dtype)\n",
                ),
                (
                    "torch_functional_rmsnorm",
                    "def candidate_kernel(x, w, eps=1e-6):\n"
                    "    if hasattr(F, 'rms_norm'):\n"
                    "        return F.rms_norm(x.to(torch.float32), (x.shape[-1],), w.to(torch.float32), eps).to(x.dtype)\n"
                    "    xf = x.to(torch.float32)\n"
                    "    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.to(torch.float32)).to(x.dtype)\n",
                ),
            ]
        return [
            (
                "fp32_silu_mul",
                "def candidate_kernel(gate, up):\n"
                "    return (F.silu(gate.to(torch.float32)) * up.to(torch.float32)).to(gate.dtype)\n",
            ),
            (
                "sigmoid_fused_swiglu",
                "def candidate_kernel(gate, up):\n"
                "    g = gate.to(torch.float32)\n"
                "    return (g * torch.sigmoid(g) * up.to(torch.float32)).to(gate.dtype)\n",
            ),
        ]

    def evaluate_in_sandbox(
        self,
        op_name: str,
        source_code: str,
        *,
        round_idx: int = 1,
        candidate_name: str = "candidate",
        bench_tokens: int = 64,
        bench_hidden: int = 256,
        device: str = "cpu",
        dtype: str = "float32",
        warmup: int = 2,
        repeats: int = 5,
    ) -> SynthesizedKernelEval:
        """Execute and parity-fuzz a synthesized kernel in a strictly isolated subprocess."""
        with tempfile.NamedTemporaryFile("w", suffix="_agentv_worker.py", delete=False, encoding="utf-8") as f:
            f.write(_SANDBOX_WORKER)
            worker_path = Path(f.name)

        payload = json.dumps(
            {
                "op_name": op_name,
                "source_code": source_code,
                "device": device,
                "dtype": dtype,
                "bench_tokens": bench_tokens,
                "bench_hidden": bench_hidden,
                "warmup": warmup,
                "repeats": repeats,
                "l2_flush_mb": 64 if device == "cuda" else 0,
            }
        )
        try:
            proc = subprocess.run(
                [sys.executable, str(worker_path)],
                input=payload,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                err = proc.stderr.strip() or f"sandbox exited with rc={proc.returncode}"
                return SynthesizedKernelEval(
                    round_idx=round_idx,
                    candidate_name=candidate_name,
                    passed=False,
                    latency_ms=float("inf"),
                    speedup_vs_ref=0.0,
                    max_abs_err=float("inf"),
                    cosine_sim=0.0,
                    shapes_tested=0,
                    error_msg=err[:300],
                    source_code=source_code,
                )
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            return SynthesizedKernelEval(
                round_idx=round_idx,
                candidate_name=candidate_name,
                passed=bool(res.get("passed", False)),
                latency_ms=float(res.get("latency_ms", float("inf"))),
                speedup_vs_ref=float(res.get("speedup_vs_ref", 0.0)),
                max_abs_err=float(res.get("max_abs_err", float("inf"))),
                cosine_sim=float(res.get("cosine_sim", 0.0)),
                shapes_tested=int(res.get("shapes_tested", 0)),
                error_msg=res.get("error_msg"),
                source_code=source_code,
            )
        except subprocess.TimeoutExpired:
            return SynthesizedKernelEval(
                round_idx=round_idx,
                candidate_name=candidate_name,
                passed=False,
                latency_ms=float("inf"),
                speedup_vs_ref=0.0,
                max_abs_err=float("inf"),
                cosine_sim=0.0,
                shapes_tested=0,
                error_msg=f"sandbox timeout after {self.timeout_s}s",
                source_code=source_code,
            )
        finally:
            worker_path.unlink(missing_ok=True)

    def synthesize_and_verify(
        self,
        op_name: str,
        *,
        rounds: int = 2,
        bench_tokens: int = 64,
        bench_hidden: int = 256,
        device: str = "cpu",
        dtype: str = "float32",
    ) -> SynthesisRunResult:
        """Run an N-round closed-loop synthesis -> sandbox fuzz -> roofline feedback loop."""
        history: list[SynthesizedKernelEval] = []
        builtins = self._builtin_candidates(op_name)

        for r in range(1, rounds + 1):
            prompt = self.build_roofline_prompt(op_name, bench_tokens, bench_hidden, history)
            if self.code_generator is not None:
                cname = f"synth_r{r}"
                code = _extract_code_block(self.code_generator(prompt, r))
            elif self.api_base is not None:
                cname = f"llm_r{r}"
                try:
                    code = self._call_llm(prompt)
                except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
                    history.append(
                        SynthesizedKernelEval(
                            round_idx=r,
                            candidate_name=cname,
                            passed=False,
                            latency_ms=float("inf"),
                            speedup_vs_ref=0.0,
                            max_abs_err=float("inf"),
                            cosine_sim=0.0,
                            shapes_tested=0,
                            error_msg=f"llm_error: {exc}",
                        )
                    )
                    continue
            else:
                cname, code = builtins[(r - 1) % len(builtins)]

            ev = self.evaluate_in_sandbox(
                op_name,
                code,
                round_idx=r,
                candidate_name=cname,
                bench_tokens=bench_tokens,
                bench_hidden=bench_hidden,
                device=device,
                dtype=dtype,
            )
            history.append(ev)

        valid = [h for h in history if h.passed]
        best = min(valid, key=lambda h: h.latency_ms) if valid else None
        return SynthesisRunResult(
            op_name=op_name,
            hardware_sm=self.hardware.sm_tag,
            best=best,
            history=tuple(history),
        )
