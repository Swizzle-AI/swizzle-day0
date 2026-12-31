"""Unified Autonomous Day-0 Inference Engine orchestrating Stages 1–5."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from swizzle_day0.hillclimb import HillclimbResult, KernelHillclimber
from swizzle_day0.inspector import (
    ColabExecutionPlan,
    HardwarePlanner,
    HardwareProfile,
    ModelInspector,
    ModelIR,
)
from swizzle_day0.kv_cache import PagedKVCache
from swizzle_day0.lowering import Day0Lowerer, LoweringReport
from swizzle_day0.verifier import Day0QualificationReport, Day0Verifier


class Day0Engine:
    """End-to-end autonomous Day-0 pipeline: inspect -> plan -> lower -> hillclimb -> verify -> serve."""

    def __init__(
        self,
        model_id_or_path: str,
        *,
        hardware: HardwareProfile | None = None,
        cache_dir: str | Path = ".swizzle_day0_cache",
        hf_token: str | None = None,
    ) -> None:
        self.model_id_or_path = model_id_or_path
        self.hardware = hardware or HardwareProfile.detect()
        self.cache_dir = Path(cache_dir)
        self.hf_token = hf_token

        self.ir: ModelIR | None = None
        self.plan: ColabExecutionPlan | None = None
        self.model: nn.Module | None = None
        self.tokenizer: Any | None = None
        self.lowering_report: LoweringReport | None = None
        self.hillclimb_results: dict[str, HillclimbResult] = {}
        self.qualification_report: Day0QualificationReport | None = None
        self.kv_cache: PagedKVCache | None = None

    def inspect_and_plan(
        self,
        *,
        ir: ModelIR | None = None,
        gpu_memory_utilization: float = 0.88,
        target_max_len: int | None = None,
    ) -> tuple[ModelIR, ColabExecutionPlan]:
        """Stage 1: Zero-load inspection and hardware planning."""
        self.ir = ir or ModelInspector.inspect(self.model_id_or_path, hf_token=self.hf_token)
        self.plan = HardwarePlanner.plan(
            self.ir,
            hardware=self.hardware,
            gpu_memory_utilization=gpu_memory_utilization,
            target_max_len=target_max_len,
        )
        return self.ir, self.plan

    def onboard_module(
        self,
        model: nn.Module,
        ir: ModelIR,
        *,
        run_hillclimb: bool = True,
        run_parity: bool = True,
        run_pareto: bool = True,
        batch_tokens: int = 64,
        verify_seq_len: int = 16,
        verify_gen_len: int = 6,
    ) -> Day0QualificationReport:
        """Run full Stages 1–4 on an already-instantiated PyTorch/HF `nn.Module`."""
        self.inspect_and_plan(ir=ir)
        assert self.plan is not None

        ref_model = copy.deepcopy(model).eval() if run_parity else None
        cand_model = model.eval()

        hillclimb_results: dict[str, HillclimbResult] = {}
        rms_params: dict[str, int] | None = None
        swi_params: dict[str, int] | None = None

        if run_hillclimb:
            dev = next(cand_model.parameters()).device
            dt = next(cand_model.parameters()).dtype
            climber = KernelHillclimber(
                hardware=self.hardware,
                cache_dir=self.cache_dir,
                warmup=2,
                repeats=5,
            )
            hillclimb_results = climber.tune_for_model(
                ir,
                batch_tokens=batch_tokens,
                dtype=dt,
                device=dev,
            )
            rms_params = hillclimb_results["rmsnorm"].best_candidate.params
            swi_params = hillclimb_results["swiglu"].best_candidate.params

        cand_model, lowering_report = Day0Lowerer.lower(
            cand_model,
            rmsnorm_config=rms_params,
            swiglu_config=swi_params,
        )

        logit_parity = None
        token_parity = None
        if run_parity and ref_model is not None:
            dev = next(cand_model.parameters()).device
            dt = next(cand_model.parameters()).dtype
            if self.tokenizer is not None:
                prompts = [
                    "Explain PagedAttention and KV-cache prefix sharing in LLM inference:",
                    "Write a Python function that computes binary search on a sorted list:",
                ]
                encoded = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max(verify_seq_len, 24),
                )["input_ids"].to(dev)
                sample_ids = encoded
            else:
                sample_ids = torch.randint(0, max(2, ir.vocab_size), (2, verify_seq_len), device=dev)
            min_top1 = 0.95 if dt == torch.bfloat16 else 0.99
            logit_parity = Day0Verifier.verify_model_pair(
                ref_model, cand_model, sample_ids, min_top1_match=min_top1
            )
            token_parity = Day0Verifier.verify_greedy_generation(
                ref_model, cand_model, sample_ids[:1], max_new_tokens=verify_gen_len
            )

        pareto_points = []
        if run_pareto:
            dev = next(cand_model.parameters()).device
            pareto_points = Day0Verifier.benchmark_model(
                cand_model,
                vocab_size=ir.vocab_size,
                batch_sizes=(1, 2),
                prompt_len=verify_seq_len,
                gen_len=verify_gen_len,
                device=dev,
            )

        self.model = cand_model
        self.lowering_report = lowering_report
        self.hillclimb_results = hillclimb_results
        self.qualification_report = Day0QualificationReport(
            model_ir=ir,
            execution_plan=self.plan,
            lowering=lowering_report,
            hillclimb=hillclimb_results,
            logit_parity=logit_parity,
            token_parity=token_parity,
            pareto_points=pareto_points,
        )
        return self.qualification_report

    def load_hf_and_onboard(
        self,
        *,
        run_hillclimb: bool = True,
        run_parity: bool = True,
        run_pareto: bool = True,
        trust_remote_code: bool = True,
    ) -> Day0QualificationReport:
        """Load any Day-0 Hugging Face checkpoint via `transformers` and onboard it end-to-end."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Loading Hugging Face weights requires `transformers`. Install with: pip install swizzle-day0[colab]"
            ) from exc

        ir, plan = self.inspect_and_plan()
        dtype = (
            torch.bfloat16
            if plan.recommended_precision in {"BF16", "FP8"} and self.hardware.supports_bf16
            else (torch.float16 if self.hardware.sm_major > 0 else torch.float32)
        )
        device_map = "auto" if self.hardware.sm_major > 0 else None

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id_or_path,
            trust_remote_code=trust_remote_code,
            token=self.hf_token,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id_or_path,
                dtype=dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
                token=self.hf_token,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id_or_path,
                torch_dtype=dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
                token=self.hf_token,
            )
        return self.onboard_module(
            model,
            ir,
            run_hillclimb=run_hillclimb,
            run_parity=run_parity,
            run_pareto=run_pareto,
        )

    @torch.inference_mode()
    def generate_text(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> tuple[str, int, int]:
        """Generate a completion using the loaded HF tokenizer/model or deterministic echo fallback."""
        if self.model is not None and self.tokenizer is not None:
            if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"

            dev = next(self.model.parameters()).device
            inputs = self.tokenizer(prompt, return_tensors="pt").to(dev)
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            gen_kwargs: dict[str, Any] = {"max_new_tokens": max_tokens}
            if temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
            else:
                gen_kwargs["do_sample"] = False
            out_ids = self.model.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0, prompt_tokens:]
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            return text, prompt_tokens, int(new_ids.shape[-1])

        # Lightweight dry-run / test response when running server without full HF weights
        last_user = next(
            (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        reply = f"[swizzle-day0 ready: {self.model_id_or_path}] Received prompt ({len(last_user)} chars)."
        return reply, max(1, len(last_user.split())), max(1, len(reply.split()))
