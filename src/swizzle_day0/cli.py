"""Command-line interface for Swizzle Day-0 (`swizzle-day0`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from swizzle_day0.engine import Day0Engine
from swizzle_day0.hillclimb import KernelHillclimber
from swizzle_day0.inspector import HardwarePlanner, HardwareProfile, ModelInspector
from swizzle_day0.manifest import compile_swizzle_manifest
from swizzle_day0.verifier import Day0QualificationReport


def _resolve_hardware(gpu_arg: str) -> HardwareProfile:
    key = gpu_arg.lower().strip()
    if key == "auto":
        return HardwareProfile.detect()
    if key == "t4":
        return HardwareProfile.colab_t4()
    if key == "l4":
        return HardwareProfile.colab_l4()
    if key in {"a100", "a100-40"}:
        return HardwareProfile.colab_a100_40()
    if key == "a100-80":
        return HardwareProfile.colab_a100_80()
    if key == "cpu":
        return HardwareProfile.cpu_fallback()
    raise ValueError(f"Unknown --gpu profile: {gpu_arg}. Choose from auto, t4, l4, a100-40, a100-80, cpu.")


def _resolve_dtype(dtype_arg: str) -> torch.dtype:
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_arg.lower() not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_arg}")
    return mapping[dtype_arg.lower()]


def _cmd_inspect(args: argparse.Namespace) -> int:
    hw = _resolve_hardware(args.gpu)
    ir = ModelInspector.inspect(args.model, hf_token=args.hf_token)
    plan = HardwarePlanner.plan(
        ir,
        hardware=hw,
        gpu_memory_utilization=args.gpu_memory_utilization,
        target_max_len=args.max_len,
    )
    if args.json:
        print(json.dumps({"model_ir": ir.to_dict(), "execution_plan": plan.to_dict()}, indent=2))
        return 0

    report = Day0QualificationReport(model_ir=ir, execution_plan=plan)
    print(report.render_markdown())
    return 0


def _cmd_hillclimb(args: argparse.Namespace) -> int:
    hw = _resolve_hardware(args.gpu)
    dt = _resolve_dtype(args.dtype) if args.dtype else None
    dev = "cpu" if args.gpu.lower() == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")

    climber = KernelHillclimber(
        hardware=hw,
        cache_dir=args.cache_dir,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    results = {
        "rmsnorm": climber.tune_rmsnorm(args.hidden, args.tokens, dtype=dt, device=dev, use_cache=not args.no_cache),
        "swiglu": climber.tune_swiglu(args.intermediate, args.tokens, dtype=dt, device=dev, use_cache=not args.no_cache),
        "rope": climber.tune_rope(args.heads, args.head_dim, min(args.tokens, 256), dtype=dt, device=dev, use_cache=not args.no_cache),
    }

    if args.json:
        print(json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2))
        return 0

    print(f"Swizzle Day-0 Kernel Hillclimber ({hw.name} / {hw.sm_tag})")
    print("-" * 88)
    for op, res in results.items():
        b = res.best_candidate
        print(
            f"{op:<10} | {res.shape_key:<22} | eager={res.baseline_latency_ms:.4f}ms "
            f"| best={b.latency_ms:.4f}ms ({res.speedup_vs_eager:.2f}x) "
            f"| bw={b.bandwidth_gbs:.1f} GB/s | err={b.max_abs_err:.2e} | {b.params}"
        )
    return 0


def _cmd_onboard(args: argparse.Namespace) -> int:
    hw = _resolve_hardware(args.gpu)
    engine = Day0Engine(args.model, hardware=hw, cache_dir=args.cache_dir, hf_token=args.hf_token)
    if args.metadata_only:
        ir, plan = engine.inspect_and_plan(target_max_len=args.max_len)
        dev = "cpu" if hw.sm_major == 0 or not torch.cuda.is_available() else "cuda"
        climber = KernelHillclimber(hardware=hw, cache_dir=args.cache_dir, warmup=2, repeats=5)
        hc = climber.tune_for_model(ir, batch_tokens=args.tokens, device=dev)
        report = Day0QualificationReport(model_ir=ir, execution_plan=plan, hillclimb=hc)
    else:
        report = engine.load_hf_and_onboard(
            run_hillclimb=not args.skip_hillclimb,
            run_parity=not args.skip_parity,
            run_pareto=not args.skip_pareto,
        )

    md = report.render_markdown()
    if args.output:
        Path(args.output).write_text(md, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(report.to_json(), encoding="utf-8")
    print(md)
    return 0 if report.overall_passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from swizzle_day0.server import create_app

    hw = _resolve_hardware(args.gpu)
    engine = Day0Engine(args.model, hardware=hw, cache_dir=args.cache_dir, hf_token=args.hf_token)
    report = None
    if args.load_weights:
        report = engine.load_hf_and_onboard(run_parity=False, run_pareto=False)
    else:
        ir, plan = engine.inspect_and_plan()
        report = Day0QualificationReport(model_ir=ir, execution_plan=plan)

    app = create_app(engine, report=report)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_export_manifest(args: argparse.Namespace) -> int:
    hw = _resolve_hardware(args.gpu)
    ir = ModelInspector.inspect(args.model, hf_token=args.hf_token)
    plan = HardwarePlanner.plan(ir, hardware=hw, target_max_len=args.max_len)
    hc_results = {}
    if not args.skip_hillclimb:
        dev = "cpu" if hw.sm_major == 0 or not torch.cuda.is_available() else "cuda"
        climber = KernelHillclimber(hardware=hw, cache_dir=args.cache_dir, warmup=2, repeats=5)
        hc_results = climber.tune_for_model(ir, batch_tokens=args.tokens, device=dev)

    manifest = compile_swizzle_manifest(ir, plan, hillclimb_results=hc_results)
    if args.output:
        manifest.write(args.output)
    print(manifest.to_json())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swizzle-day0",
        description="Autonomous Day-0 LLM inference onboarding, kernel hillclimbing & serving.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Zero-load inspect a checkpoint and generate a Colab/GPU plan.")
    p_inspect.add_argument("model", help="Hugging Face repo ID or local checkpoint directory.")
    p_inspect.add_argument("--gpu", default="auto", help="Target GPU: auto | t4 | l4 | a100-40 | a100-80 | cpu")
    p_inspect.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p_inspect.add_argument("--max-len", type=int, default=None)
    p_inspect.add_argument("--hf-token", default=None)
    p_inspect.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_hc = sub.add_parser("hillclimb", help="Run closed-loop Triton/CPU kernel autotuning for model shapes.")
    p_hc.add_argument("--hidden", type=int, default=4096)
    p_hc.add_argument("--intermediate", type=int, default=11008)
    p_hc.add_argument("--heads", type=int, default=32)
    p_hc.add_argument("--head-dim", type=int, default=128)
    p_hc.add_argument("--tokens", type=int, default=256)
    p_hc.add_argument("--gpu", default="auto")
    p_hc.add_argument("--dtype", default=None, help="fp32 | fp16 | bf16")
    p_hc.add_argument("--warmup", type=int, default=3)
    p_hc.add_argument("--repeats", type=int, default=10)
    p_hc.add_argument("--cache-dir", default=".swizzle_day0_cache")
    p_hc.add_argument("--no-cache", action="store_true")
    p_hc.add_argument("--json", action="store_true")
    p_hc.set_defaults(func=_cmd_hillclimb)

    p_onb = sub.add_parser("onboard", help="Run full Day-0 qualification pipeline and emit Markdown/JSON report.")
    p_onb.add_argument("model", help="Hugging Face repo ID or local checkpoint directory.")
    p_onb.add_argument("--gpu", default="auto")
    p_onb.add_argument("--max-len", type=int, default=None)
    p_onb.add_argument("--tokens", type=int, default=128)
    p_onb.add_argument("--cache-dir", default=".swizzle_day0_cache")
    p_onb.add_argument("--hf-token", default=None)
    p_onb.add_argument("--metadata-only", action="store_true", help="Inspect + hillclimb shapes without downloading weights.")
    p_onb.add_argument("--skip-hillclimb", action="store_true")
    p_onb.add_argument("--skip-parity", action="store_true")
    p_onb.add_argument("--skip-pareto", action="store_true")
    p_onb.add_argument("--output", default=None, help="Path to write Markdown report.")
    p_onb.add_argument("--json-out", default=None, help="Path to write JSON report.")
    p_onb.set_defaults(func=_cmd_onboard)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible Day-0 inference server.")
    p_srv.add_argument("model", help="Hugging Face repo ID or local checkpoint directory.")
    p_srv.add_argument("--gpu", default="auto")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--cache-dir", default=".swizzle_day0_cache")
    p_srv.add_argument("--hf-token", default=None)
    p_srv.add_argument("--load-weights", action="store_true", help="Load HF weights into memory via transformers.")
    p_srv.set_defaults(func=_cmd_serve)

    p_man = sub.add_parser(
        "export-manifest",
        help="Compile a Day-0 Swizzle Runtime manifest JSON for Swizzle-AI/swizzle-runtime.",
    )
    p_man.add_argument("model", help="Hugging Face repo ID or local checkpoint directory.")
    p_man.add_argument("--gpu", default="auto")
    p_man.add_argument("--max-len", type=int, default=None)
    p_man.add_argument("--tokens", type=int, default=128)
    p_man.add_argument("--cache-dir", default=".swizzle_day0_cache")
    p_man.add_argument("--hf-token", default=None)
    p_man.add_argument("--skip-hillclimb", action="store_true")
    p_man.add_argument("--output", default=None, help="Write swizzle_day0_manifest.json to path.")
    p_man.set_defaults(func=_cmd_export_manifest)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
