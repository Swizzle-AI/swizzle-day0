"""Stage 3: Closed-Loop Kernel Hillclimber ("Mini Agent V").

Autotunes fused Triton kernels (RMSNorm, SwiGLU, RoPE) directly against exact model shapes
extracted in Stage 1 (`ModelIR`). Every candidate must pass strict numerical parity
(`max_abs_err`, `cosine_sim >= 0.9995`, finite outputs) before timing via CUDA events (or
high-resolution CPU clock). Winning configs are cached per GPU SM architecture.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F

from swizzle_day0.inspector import HardwareProfile, ModelIR
from swizzle_day0.kernels import (
    fused_rmsnorm,
    fused_rope,
    fused_swiglu,
    reference_rmsnorm,
    reference_rope,
    reference_swiglu,
)


@dataclass(frozen=True)
class KernelCandidate:
    """Single evaluated kernel launch configuration or synthesized kernel variant."""

    op_name: str
    candidate_id: str
    params: dict[str, int]
    latency_ms: float
    bandwidth_gbs: float
    hbm_utilization_pct: float
    max_abs_err: float
    cosine_sim: float
    passed_correctness: bool
    error_msg: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HillclimbResult:
    """Result of closed-loop hillclimbing for one operator and concrete tensor shape."""

    op_name: str
    shape_key: str
    sm_tag: str
    baseline_latency_ms: float
    baseline_bandwidth_gbs: float
    best_candidate: KernelCandidate
    speedup_vs_eager: float
    candidates: tuple[KernelCandidate, ...] = field(default_factory=tuple)
    from_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "shape_key": self.shape_key,
            "sm_tag": self.sm_tag,
            "baseline_latency_ms": self.baseline_latency_ms,
            "baseline_bandwidth_gbs": self.baseline_bandwidth_gbs,
            "best_candidate": self.best_candidate.to_dict(),
            "speedup_vs_eager": self.speedup_vs_eager,
            "from_cache": self.from_cache,
            "candidates": [c.to_dict() for c in self.candidates],
        }


class KernelSynthesizer(Protocol):
    """Optional extension hook for LLM-driven kernel config/code synthesis."""

    def propose(
        self,
        op_name: str,
        shape_info: dict[str, int],
        history: list[KernelCandidate],
    ) -> list[dict[str, int]]:
        """Propose additional hyperparameter configs given prior benchmark feedback."""
        ...


def _check_parity(
    out: torch.Tensor,
    ref: torch.Tensor,
    max_abs_tol: float,
    min_cosine: float = 0.9995,
) -> tuple[bool, float, float, str | None]:
    if not torch.isfinite(out).all():
        return False, float("inf"), 0.0, "non-finite output (NaN/Inf)"
    out_f = out.detach().to(torch.float32).reshape(-1)
    ref_f = ref.detach().to(torch.float32).reshape(-1)
    max_abs = float((out_f - ref_f).abs().max().item()) if out_f.numel() else 0.0
    if out_f.norm().item() == 0.0 and ref_f.norm().item() == 0.0:
        cos_sim = 1.0
    else:
        cos_sim = float(F.cosine_similarity(out_f.unsqueeze(0), ref_f.unsqueeze(0)).item())
    passed = (max_abs <= max_abs_tol) and (cos_sim >= min_cosine)
    err = None if passed else f"parity failed (max_abs={max_abs:.3e} > {max_abs_tol:.3e} or cos={cos_sim:.6f})"
    return passed, max_abs, cos_sim, err


def _benchmark_fn(fn: Callable[[], torch.Tensor], is_cuda: bool, warmup: int, repeats: int) -> float:
    """Measure median execution latency in milliseconds."""
    for _ in range(warmup):
        fn()

    if is_cuda:
        torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(float(start.elapsed_time(end)))
        return float(statistics.median(times))

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return float(statistics.median(times))


class KernelHillclimber:
    """Closed-loop correctness-gated kernel autotuner with persistent SM profile cache."""

    def __init__(
        self,
        hardware: HardwareProfile | None = None,
        cache_dir: str | Path | None = None,
        synthesizer: KernelSynthesizer | None = None,
        warmup: int = 3,
        repeats: int = 10,
    ) -> None:
        self.hardware = hardware or HardwareProfile.detect()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.synthesizer = synthesizer
        self.warmup = max(1, int(warmup))
        self.repeats = max(3, int(repeats))

    def _cache_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{self.hardware.sm_tag}.json"

    def _load_cache(self) -> dict[str, Any]:
        p = self._cache_path()
        if p is None or not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self, data: dict[str, Any]) -> None:
        p = self._cache_path()
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    def _eval_candidates(
        self,
        op_name: str,
        shape_key: str,
        bytes_moved: int,
        ref_fn: Callable[[], torch.Tensor],
        make_fn: Callable[[dict[str, int]], Callable[[], torch.Tensor]],
        param_grid: list[dict[str, int]],
        is_cuda: bool,
        max_abs_tol: float,
        shape_info: dict[str, int],
        use_cache: bool = True,
    ) -> HillclimbResult:
        cache_key = f"{op_name}:{shape_key}"
        cache = self._load_cache() if use_cache else {}

        ref_out = ref_fn()
        base_ms = max(1e-6, _benchmark_fn(ref_fn, is_cuda, self.warmup, self.repeats))
        base_bw = (bytes_moved / (base_ms / 1000.0)) / 1e9

        if use_cache and cache_key in cache:
            cached = cache[cache_key]
            params = {k: int(v) for k, v in cached["params"].items()}
            fn = make_fn(params)
            out = fn()
            passed, max_abs, cos_sim, err = _check_parity(out, ref_out, max_abs_tol)
            if passed:
                lat_ms = max(1e-6, _benchmark_fn(fn, is_cuda, self.warmup, self.repeats))
                bw = (bytes_moved / (lat_ms / 1000.0)) / 1e9
                util = min(100.0, (bw / max(1.0, self.hardware.hbm_bandwidth_gbs)) * 100.0)
                cand = KernelCandidate(
                    op_name=op_name,
                    candidate_id=f"{op_name}_cached",
                    params=params,
                    latency_ms=round(lat_ms, 5),
                    bandwidth_gbs=round(bw, 2),
                    hbm_utilization_pct=round(util, 1),
                    max_abs_err=max_abs,
                    cosine_sim=cos_sim,
                    passed_correctness=True,
                )
                return HillclimbResult(
                    op_name=op_name,
                    shape_key=shape_key,
                    sm_tag=self.hardware.sm_tag,
                    baseline_latency_ms=round(base_ms, 5),
                    baseline_bandwidth_gbs=round(base_bw, 2),
                    best_candidate=cand,
                    speedup_vs_eager=round(base_ms / lat_ms, 3),
                    candidates=(cand,),
                    from_cache=True,
                )

        evaluated: list[KernelCandidate] = []
        queue = list(param_grid)
        seen: set[str] = set()

        def _run_batch(batch: list[dict[str, int]]) -> None:
            for params in batch:
                sig = json.dumps(params, sort_keys=True)
                if sig in seen:
                    continue
                seen.add(sig)
                cid = f"{op_name}_c{len(evaluated) + 1}"
                try:
                    fn = make_fn(params)
                    out = fn()
                    passed, max_abs, cos_sim, err = _check_parity(out, ref_out, max_abs_tol)
                    if passed:
                        lat_ms = max(1e-6, _benchmark_fn(fn, is_cuda, self.warmup, self.repeats))
                        bw = (bytes_moved / (lat_ms / 1000.0)) / 1e9
                        util = min(100.0, (bw / max(1.0, self.hardware.hbm_bandwidth_gbs)) * 100.0)
                    else:
                        lat_ms, bw, util = float("inf"), 0.0, 0.0
                    evaluated.append(
                        KernelCandidate(
                            op_name=op_name,
                            candidate_id=cid,
                            params=dict(params),
                            latency_ms=round(lat_ms, 5) if lat_ms != float("inf") else lat_ms,
                            bandwidth_gbs=round(bw, 2),
                            hbm_utilization_pct=round(util, 1),
                            max_abs_err=max_abs,
                            cosine_sim=cos_sim,
                            passed_correctness=passed,
                            error_msg=err,
                        )
                    )
                except Exception as exc:  # pragma: no cover - defensive around Triton compile failures
                    evaluated.append(
                        KernelCandidate(
                            op_name=op_name,
                            candidate_id=cid,
                            params=dict(params),
                            latency_ms=float("inf"),
                            bandwidth_gbs=0.0,
                            hbm_utilization_pct=0.0,
                            max_abs_err=float("inf"),
                            cosine_sim=0.0,
                            passed_correctness=False,
                            error_msg=str(exc),
                        )
                    )

        _run_batch(queue)
        if self.synthesizer is not None:
            proposed = self.synthesizer.propose(op_name, shape_info, evaluated)
            if proposed:
                _run_batch(proposed)

        valid = [c for c in evaluated if c.passed_correctness]
        if not valid:
            raise RuntimeError(f"All kernel candidates failed correctness for {op_name} ({shape_key}).")

        best = min(valid, key=lambda c: c.latency_ms)
        if use_cache and self.cache_dir is not None:
            cache[cache_key] = {"params": best.params, "latency_ms": best.latency_ms, "sm_tag": self.hardware.sm_tag}
            self._save_cache(cache)

        return HillclimbResult(
            op_name=op_name,
            shape_key=shape_key,
            sm_tag=self.hardware.sm_tag,
            baseline_latency_ms=round(base_ms, 5),
            baseline_bandwidth_gbs=round(base_bw, 2),
            best_candidate=best,
            speedup_vs_eager=round(base_ms / max(1e-6, best.latency_ms), 3),
            candidates=tuple(evaluated),
            from_cache=False,
        )

    def tune_rmsnorm(
        self,
        hidden_size: int,
        batch_tokens: int = 256,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        use_cache: bool = True,
    ) -> HillclimbResult:
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dt = dtype or (torch.bfloat16 if dev.type == "cuda" and self.hardware.supports_bf16 else (torch.float16 if dev.type == "cuda" else torch.float32))
        x = torch.randn((batch_tokens, hidden_size), device=dev, dtype=dt)
        w = torch.ones((hidden_size,), device=dev, dtype=dt)
        elem_bytes = x.element_size()
        # Read X + Read W + Write Y
        bytes_moved = (2 * batch_tokens * hidden_size + hidden_size) * elem_bytes
        tol = 2e-2 if dt == torch.bfloat16 else (5e-3 if dt == torch.float16 else 1e-4)

        grid = [
            {"num_warps": 2, "num_stages": 2},
            {"num_warps": 4, "num_stages": 2},
            {"num_warps": 8, "num_stages": 2},
            {"num_warps": 4, "num_stages": 3},
            {"num_warps": 8, "num_stages": 3},
        ]
        return self._eval_candidates(
            op_name="rmsnorm",
            shape_key=f"T{batch_tokens}_H{hidden_size}_{str(dt).split('.')[-1]}",
            bytes_moved=bytes_moved,
            ref_fn=lambda: reference_rmsnorm(x, w),
            make_fn=lambda p: (lambda: fused_rmsnorm(x, w, num_warps=p["num_warps"], num_stages=p["num_stages"])),
            param_grid=grid,
            is_cuda=(dev.type == "cuda"),
            max_abs_tol=tol,
            shape_info={"batch_tokens": batch_tokens, "hidden_size": hidden_size},
            use_cache=use_cache,
        )

    def tune_swiglu(
        self,
        intermediate_size: int,
        batch_tokens: int = 256,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        use_cache: bool = True,
    ) -> HillclimbResult:
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dt = dtype or (torch.bfloat16 if dev.type == "cuda" and self.hardware.supports_bf16 else (torch.float16 if dev.type == "cuda" else torch.float32))
        gate = torch.randn((batch_tokens, intermediate_size), device=dev, dtype=dt)
        up = torch.randn((batch_tokens, intermediate_size), device=dev, dtype=dt)
        # Read gate + Read up + Write out = 3 tensors
        bytes_moved = 3 * batch_tokens * intermediate_size * gate.element_size()
        tol = 2e-2 if dt == torch.bfloat16 else (5e-3 if dt == torch.float16 else 1e-4)

        grid = [
            {"block_size": 512, "num_warps": 4},
            {"block_size": 1024, "num_warps": 4},
            {"block_size": 1024, "num_warps": 8},
            {"block_size": 2048, "num_warps": 8},
        ]
        return self._eval_candidates(
            op_name="swiglu",
            shape_key=f"T{batch_tokens}_I{intermediate_size}_{str(dt).split('.')[-1]}",
            bytes_moved=bytes_moved,
            ref_fn=lambda: reference_swiglu(gate, up),
            make_fn=lambda p: (lambda: fused_swiglu(gate, up, block_size=p["block_size"], num_warps=p["num_warps"])),
            param_grid=grid,
            is_cuda=(dev.type == "cuda"),
            max_abs_tol=tol,
            shape_info={"batch_tokens": batch_tokens, "intermediate_size": intermediate_size},
            use_cache=use_cache,
        )

    def tune_rope(
        self,
        num_heads: int,
        head_dim: int,
        seq_len: int = 128,
        batch_size: int = 1,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        use_cache: bool = True,
    ) -> HillclimbResult:
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dt = dtype or (torch.bfloat16 if dev.type == "cuda" and self.hardware.supports_bf16 else (torch.float16 if dev.type == "cuda" else torch.float32))
        x = torch.randn((batch_size, seq_len, num_heads, head_dim), device=dev, dtype=dt)
        half = head_dim // 2
        angles = torch.linspace(0.0, 3.14, seq_len * half, device=dev, dtype=torch.float32).view(seq_len, half)
        cos = torch.cos(angles).to(dt)
        sin = torch.sin(angles).to(dt)
        bytes_moved = (2 * x.numel() + cos.numel() + sin.numel()) * x.element_size()
        tol = 2e-2 if dt == torch.bfloat16 else (5e-3 if dt == torch.float16 else 1e-4)

        grid = [
            {"num_warps": 1},
            {"num_warps": 2},
            {"num_warps": 4},
        ]
        return self._eval_candidates(
            op_name="rope",
            shape_key=f"B{batch_size}_S{seq_len}_NH{num_heads}_D{head_dim}_{str(dt).split('.')[-1]}",
            bytes_moved=bytes_moved,
            ref_fn=lambda: reference_rope(x, cos, sin),
            make_fn=lambda p: (lambda: fused_rope(x, cos, sin, num_warps=p["num_warps"])),
            param_grid=grid,
            is_cuda=(dev.type == "cuda"),
            max_abs_tol=tol,
            shape_info={"batch_size": batch_size, "seq_len": seq_len, "num_heads": num_heads, "head_dim": head_dim},
            use_cache=use_cache,
        )

    def tune_for_model(
        self,
        ir: ModelIR,
        batch_tokens: int = 128,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        use_cache: bool = True,
    ) -> dict[str, HillclimbResult]:
        """Run closed-loop autotuning for all core ops matching a checkpoint's `ModelIR`."""
        results: dict[str, HillclimbResult] = {}
        results["rmsnorm"] = self.tune_rmsnorm(
            hidden_size=ir.hidden_size,
            batch_tokens=batch_tokens,
            dtype=dtype,
            device=device,
            use_cache=use_cache,
        )
        results["swiglu"] = self.tune_swiglu(
            intermediate_size=ir.intermediate_size,
            batch_tokens=batch_tokens,
            dtype=dtype,
            device=device,
            use_cache=use_cache,
        )
        results["rope"] = self.tune_rope(
            num_heads=ir.num_attention_heads,
            head_dim=ir.head_dim,
            seq_len=min(batch_tokens, 256),
            dtype=dtype,
            device=device,
            use_cache=use_cache,
        )
        return results
