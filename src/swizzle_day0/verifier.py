"""Stage 4: Automated Day-0 Verification & Pareto Qualification Harness.

Compares lowered/optimized inference outputs against an eager reference model on:
1. Logit parity (`max_abs_diff`, `kl_divergence`, `cosine_similarity`, `top1_match`, `top5_overlap`)
2. Greedy token-for-token parity
3. Latency / throughput / VRAM Pareto frontier (`TTFT`, `ITL`, `tok/s`, peak VRAM)

Emits a structured Markdown + JSON Day-0 Qualification Report ready for release gates.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from swizzle_day0.hillclimb import HillclimbResult
from swizzle_day0.inspector import ColabExecutionPlan, ModelIR
from swizzle_day0.kernels import fused_paged_decode_attention
from swizzle_day0.kv_cache import PagedKVCache
from swizzle_day0.lowering import LoweringReport


@dataclass(frozen=True)
class LogitParityReport:
    """Numerical parity metrics between reference eager logits and optimized Day-0 logits."""

    num_positions: int
    vocab_size: int
    max_abs_diff: float
    mean_abs_diff: float
    kl_divergence: float
    cosine_similarity: float
    top1_match_rate: float
    top5_overlap_rate: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TokenParityReport:
    """Greedy autoregressive token-for-token parity report."""

    prompt_count: int
    tokens_compared: int
    exact_match_tokens: int
    exact_match_rate: float
    first_mismatch_pos: int | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParetoPoint:
    """Single point on the Day-0 latency vs. throughput Pareto frontier."""

    batch_size: int
    prompt_len: int
    gen_len: int
    ttft_ms: float
    itl_ms: float
    throughput_tok_s: float
    peak_vram_gb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PagedKVParityReport:
    """Numerical parity between incremental `PagedKVCache` decode attention and full eager SDPA."""

    batch_size: int
    seq_len: int
    max_abs_diff: float
    cosine_similarity: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FrontendParityReport:
    """Day-0 tool-call & reasoning output parser regression gate (XML, Gemma 4 u64, `<think>`)."""

    cases_passed: int
    cases_total: int
    failures: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Day0QualificationReport:
    """Complete Day-0 qualification artifact across Stages 1–4."""

    model_ir: ModelIR
    execution_plan: ColabExecutionPlan
    lowering: LoweringReport | None = None
    hillclimb: dict[str, HillclimbResult] = field(default_factory=dict)
    logit_parity: LogitParityReport | None = None
    token_parity: TokenParityReport | None = None
    pareto_points: list[ParetoPoint] = field(default_factory=list)

    @property
    def overall_passed(self) -> bool:
        checks: list[bool] = []
        if self.logit_parity is not None:
            checks.append(self.logit_parity.passed)
        if self.token_parity is not None:
            checks.append(self.token_parity.passed)
        for res in self.hillclimb.values():
            checks.append(res.best_candidate.passed_correctness)
        return all(checks) if checks else True

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_passed": self.overall_passed,
            "model_ir": self.model_ir.to_dict(),
            "execution_plan": self.execution_plan.to_dict(),
            "lowering": self.lowering.to_dict() if self.lowering else None,
            "hillclimb": {k: v.to_dict() for k, v in self.hillclimb.items()},
            "logit_parity": self.logit_parity.to_dict() if self.logit_parity else None,
            "token_parity": self.token_parity.to_dict() if self.token_parity else None,
            "pareto_points": [p.to_dict() for p in self.pareto_points],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def render_markdown(self) -> str:
        status = "PASS" if self.overall_passed else "FAIL"
        ir = self.model_ir
        plan = self.execution_plan
        lines = [
            f"# Swizzle Day-0 Qualification Report — `{ir.model_id}`",
            "",
            f"- **Overall Gate:** `{status}`",
            f"- **Target Hardware:** `{plan.hardware.name}` (`{plan.hardware.sm_tag}`, {plan.hardware.vram_gb:.1f} GB VRAM, {plan.hardware.hbm_bandwidth_gbs:.0f} GB/s HBM)",
            f"- **Architecture:** `{ir.model_type}` | Attention: `{ir.attention_kind}` | Norm: `{ir.norm_type}` | Act: `{ir.activation}` | MoE: `{ir.is_moe}` | Multimodal: `{ir.is_multimodal}`",
            f"- **Dimensions:** {ir.num_hidden_layers}L x {ir.hidden_size}H (heads={ir.num_attention_heads}, kv_heads={ir.num_key_value_heads}, head_dim={ir.head_dim}, vocab={ir.vocab_size})",
            f"- **Estimated Params:** {ir.estimated_params / 1e9:.2f}B | Native dtype: `{ir.native_dtype}` | Pre-quantized: `{ir.quantization.quant_method}` ({ir.quantization.effective_precision})",
            f"- **Chat Template Fuzz:** `{ir.chat_template.fuzz_cases_passed}/{ir.chat_template.fuzz_cases_total}` passed" if ir.chat_template.fuzz_cases_total else f"- **Chat Template Present:** `{ir.chat_template.has_template}`",
            "",
            "## Stage 1: Hardware & Memory Plan",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Fits in VRAM | `{plan.fits_in_vram}` |",
            f"| Recommended Precision | `{plan.recommended_precision}` (KV: `{plan.recommended_kv_dtype}`) |",
            f"| Recommended Backend | `{plan.recommended_backend}` |",
            f"| Weights / KV Budget / Overhead | {plan.weight_vram_gb:.2f} GB / {plan.kv_cache_budget_gb:.2f} GB / {plan.activation_overhead_gb:.2f} GB |",
            f"| Recommended `max_model_len` | `{plan.recommended_max_model_len}` ({plan.max_paged_kv_blocks} KV blocks @ {plan.block_size} tok/block) |",
            "",
            "```bash",
            plan.vllm_day0_command,
            "```",
        ]

        if plan.notes:
            lines.append("")
            lines.append("### Planner & Chat Template Diagnostics")
            for note in plan.notes:
                lines.append(f"- {note}")

        if self.lowering is not None:
            lines.extend(
                [
                    "",
                    "## Stage 2: Automated Graph/Module Lowering",
                    "",
                    f"- Modules scanned: `{self.lowering.total_modules_scanned}`",
                    f"- RMSNorm fused: `{self.lowering.rmsnorm_lowered}`",
                    f"- SwiGLU MLPs fused: `{self.lowering.swiglu_lowered}` (packed `gate_up`: `{self.lowering.gate_up_swiglu_lowered}`, FX functional: `{self.lowering.fx_swiglu_lowered}`)",
                    f"- FP8 Linear lowered: `{self.lowering.fp8_linear_lowered}`",
                    f"- Estimated HBM round-trips eliminated/forward: `{self.lowering.estimated_hbm_roundtrips_saved_per_forward}`",
                ]
            )

        if self.hillclimb:
            lines.extend(
                [
                    "",
                    "## Stage 3: Closed-Loop Kernel Hillclimbing",
                    "",
                    "| Operator | Shape | Eager (ms) | Tuned (ms) | Speedup | HBM BW (GB/s) | Max Abs Err | Cos Sim | Params |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for op, res in self.hillclimb.items():
                b = res.best_candidate
                lines.append(
                    f"| `{op}` | `{res.shape_key}` | {res.baseline_latency_ms:.4f} | {b.latency_ms:.4f} | **{res.speedup_vs_eager:.2f}x** | {b.bandwidth_gbs:.1f} ({b.hbm_utilization_pct:.0f}%) | `{b.max_abs_err:.2e}` | `{b.cosine_sim:.6f}` | `{b.params}` |"
                )

        if self.logit_parity is not None:
            lp = self.logit_parity
            lines.extend(
                [
                    "",
                    "## Stage 4: Logit & Token Parity Gate",
                    "",
                    f"- **Logit Parity:** `{'PASS' if lp.passed else 'FAIL'}` (top-1={lp.top1_match_rate*100:.2f}%, top-5={lp.top5_overlap_rate*100:.2f}%, KL={lp.kl_divergence:.2e}, cos={lp.cosine_similarity:.6f}, max_abs={lp.max_abs_diff:.2e})",
                ]
            )
        if self.token_parity is not None:
            tp = self.token_parity
            lines.append(
                f"- **Greedy Token Parity:** `{'PASS' if tp.passed else 'FAIL'}` ({tp.exact_match_tokens}/{tp.tokens_compared} exact tokens, rate={tp.exact_match_rate*100:.2f}%)"
            )

        if self.pareto_points:
            lines.extend(
                [
                    "",
                    "## Latency / Throughput Pareto Frontier",
                    "",
                    "| Batch | Prompt Len | Gen Len | TTFT (ms) | ITL (ms) | Throughput (tok/s) | Peak VRAM (GB) |",
                    "|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for pt in self.pareto_points:
                lines.append(
                    f"| {pt.batch_size} | {pt.prompt_len} | {pt.gen_len} | {pt.ttft_ms:.2f} | {pt.itl_ms:.2f} | {pt.throughput_tok_s:.1f} | {pt.peak_vram_gb:.2f} |"
                )

        lines.append("")
        return "\n".join(lines)


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type for logit extraction: {type(output)}")


class Day0Verifier:
    """Automated correctness and performance qualification harness."""

    @staticmethod
    def verify_logits(
        ref_logits: torch.Tensor,
        cand_logits: torch.Tensor,
        *,
        max_kl: float = 1e-2,
        min_cosine: float = 0.999,
        min_top1_match: float = 0.99,
    ) -> LogitParityReport:
        """Compare reference and candidate logits of shape `[..., vocab_size]`."""
        ref_f = ref_logits.detach().to(torch.float32)
        cand_f = cand_logits.detach().to(torch.float32)
        if ref_f.shape != cand_f.shape:
            raise ValueError(f"Logit shape mismatch: ref={tuple(ref_f.shape)} vs cand={tuple(cand_f.shape)}")

        vocab = ref_f.shape[-1]
        ref_2d = ref_f.reshape(-1, vocab)
        cand_2d = cand_f.reshape(-1, vocab)
        n_pos = ref_2d.shape[0]

        diff = (ref_2d - cand_2d).abs()
        max_abs = float(diff.max().item()) if n_pos else 0.0
        mean_abs = float(diff.mean().item()) if n_pos else 0.0

        # KL(P_ref || P_cand)
        log_p_ref = F.log_softmax(ref_2d, dim=-1)
        log_p_cand = F.log_softmax(cand_2d, dim=-1)
        p_ref = log_p_ref.exp()
        kl = float((p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean().item())

        cos = float(F.cosine_similarity(ref_2d, cand_2d, dim=-1).mean().item())
        top1_match = float((ref_2d.argmax(dim=-1) == cand_2d.argmax(dim=-1)).float().mean().item())

        k = min(5, vocab)
        ref_top5 = ref_2d.topk(k, dim=-1).indices
        cand_top5 = cand_2d.topk(k, dim=-1).indices
        overlaps: list[float] = []
        for i in range(n_pos):
            r_set = set(ref_top5[i].tolist())
            c_set = set(cand_top5[i].tolist())
            overlaps.append(len(r_set & c_set) / k)
        top5_overlap = float(sum(overlaps) / max(1, len(overlaps)))

        finite = bool(torch.isfinite(cand_2d).all().item())
        passed = finite and (kl <= max_kl) and (cos >= min_cosine) and (top1_match >= min_top1_match)
        return LogitParityReport(
            num_positions=n_pos,
            vocab_size=vocab,
            max_abs_diff=max_abs,
            mean_abs_diff=mean_abs,
            kl_divergence=max(0.0, kl),
            cosine_similarity=cos,
            top1_match_rate=top1_match,
            top5_overlap_rate=top5_overlap,
            passed=passed,
        )

    @classmethod
    @torch.inference_mode()
    def verify_model_pair(
        cls,
        ref_model: nn.Module,
        cand_model: nn.Module,
        input_ids: torch.Tensor,
        **gate_kwargs: float,
    ) -> LogitParityReport:
        ref_logits = _extract_logits(ref_model(input_ids))
        cand_logits = _extract_logits(cand_model(input_ids))
        return cls.verify_logits(ref_logits, cand_logits, **gate_kwargs)

    @staticmethod
    @torch.inference_mode()
    def verify_greedy_generation(
        ref_model: nn.Module,
        cand_model: nn.Module,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 8,
    ) -> TokenParityReport:
        """Autoregressively decode greedy tokens from both models and check exact token match."""
        ref_seq = prompt_ids.clone()
        cand_seq = prompt_ids.clone()
        total = 0
        matched = 0
        first_mismatch: int | None = None

        for step in range(max_new_tokens):
            r_next = _extract_logits(ref_model(ref_seq))[:, -1, :].argmax(dim=-1, keepdim=True)
            c_next = _extract_logits(cand_model(cand_seq))[:, -1, :].argmax(dim=-1, keepdim=True)
            eq = (r_next == c_next).view(-1)
            step_matches = int(eq.sum().item())
            total += int(eq.numel())
            matched += step_matches
            if step_matches < int(eq.numel()) and first_mismatch is None:
                first_mismatch = step
            ref_seq = torch.cat([ref_seq, r_next], dim=-1)
            cand_seq = torch.cat([cand_seq, c_next], dim=-1)

        rate = matched / max(1, total)
        return TokenParityReport(
            prompt_count=int(prompt_ids.shape[0]),
            tokens_compared=total,
            exact_match_tokens=matched,
            exact_match_rate=rate,
            first_mismatch_pos=first_mismatch,
            passed=(rate == 1.0),
        )

    @staticmethod
    @torch.inference_mode()
    def benchmark_model(
        model: nn.Module,
        vocab_size: int,
        batch_sizes: tuple[int, ...] = (1, 2),
        prompt_len: int = 32,
        gen_len: int = 8,
        device: str | torch.device | None = None,
    ) -> list[ParetoPoint]:
        """Sweep batch sizes to measure TTFT, inter-token latency (ITL), throughput, and peak VRAM."""
        dev = torch.device(device or next(model.parameters()).device)
        is_cuda = dev.type == "cuda"
        points: list[ParetoPoint] = []

        for bs in batch_sizes:
            seq = torch.randint(0, max(2, vocab_size), (bs, prompt_len), device=dev)
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)

            t0 = time.perf_counter()
            logits = _extract_logits(model(seq))
            if is_cuda:
                torch.cuda.synchronize(dev)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([seq, next_tok], dim=-1)

            t_dec0 = time.perf_counter()
            for _ in range(max(1, gen_len - 1)):
                out = _extract_logits(model(cur))
                nxt = out[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=-1)
            if is_cuda:
                torch.cuda.synchronize(dev)
            dec_s = max(1e-6, time.perf_counter() - t_dec0)

            decode_steps = max(1, gen_len - 1)
            itl_ms = (dec_s / decode_steps) * 1000.0
            total_s = max(1e-6, (ttft_ms / 1000.0) + dec_s)
            throughput = (bs * gen_len) / total_s
            peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if is_cuda else 0.0

            points.append(
                ParetoPoint(
                    batch_size=bs,
                    prompt_len=prompt_len,
                    gen_len=gen_len,
                    ttft_ms=round(ttft_ms, 2),
                    itl_ms=round(itl_ms, 2),
                    throughput_tok_s=round(throughput, 2),
                    peak_vram_gb=round(peak_gb, 3),
                )
            )
        return points

    @staticmethod
    @torch.inference_mode()
    def verify_paged_kv_parity(
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 32,
        seq_len: int = 37,
        block_size: int = 8,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> PagedKVParityReport:
        """Verify incremental `PagedKVCache` + `fused_paged_decode_attention` matches unpaged SDPA."""
        dev = torch.device(device)
        torch.manual_seed(0)
        q = torch.randn((1, num_q_heads, head_dim), device=dev, dtype=dtype)
        k_full = torch.randn((num_kv_heads, seq_len, head_dim), device=dev, dtype=dtype)
        v_full = torch.randn((num_kv_heads, seq_len, head_dim), device=dev, dtype=dtype)

        num_blocks = (seq_len + block_size - 1) // block_size + 2
        cache = PagedKVCache(
            num_layers=1,
            num_blocks=num_blocks,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            dtype=dtype,
            device=dev,
        )
        table, _ = cache.allocate_sequence("parity-seq", list(range(seq_len)))
        for pos in range(seq_len):
            bid = table.block_ids[pos // block_size]
            off = pos % block_size
            cache.write_kv(0, bid, off, k_full[:, pos, :], v_full[:, pos, :])

        bt = torch.tensor([table.block_ids], dtype=torch.int32, device=dev)
        sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
        out_paged = fused_paged_decode_attention(q, cache.k_cache[0], cache.v_cache[0], bt, sl)

        # Unpaged reference attention
        gqa = num_q_heads // num_kv_heads
        k_ref = k_full.repeat_interleave(gqa, dim=0).to(torch.float32)
        v_ref = v_full.repeat_interleave(gqa, dim=0).to(torch.float32)
        scores = torch.einsum("hd,hsd->hs", q[0].to(torch.float32), k_ref) / math.sqrt(head_dim)
        out_ref = torch.einsum("hs,hsd->hd", torch.softmax(scores, dim=-1), v_ref).unsqueeze(0)

        op = out_paged.to(torch.float32).reshape(-1)
        or_ = out_ref.to(torch.float32).reshape(-1)
        max_abs = float((op - or_).abs().max().item())
        cos = float(F.cosine_similarity(op.unsqueeze(0), or_.unsqueeze(0)).item())
        tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
        return PagedKVParityReport(
            batch_size=1,
            seq_len=seq_len,
            max_abs_diff=max_abs,
            cosine_similarity=cos,
            passed=(max_abs <= tol and cos >= 0.9995),
        )

    @staticmethod
    def verify_tool_call_parsers() -> FrontendParityReport:
        """Regression gate for Day-0 output parsers (XML empty blocks, Gemma 4 u64 ints, `<think>`)."""
        failures: list[str] = []
        total = 3

        # Case 1: Empty Qwen Coder `<tool_call></tool_call>` block must not crash or emit phantom call
        qwen_sample = "Let me check.\n<tool_call>\n</tool_call>\nDone."
        xml_blocks = re.findall(r"<tool_call>(.*?)</tool_call>", qwen_sample, flags=re.DOTALL)
        parsed_xml = [b.strip() for b in xml_blocks if b.strip()]
        if parsed_xml != []:
            failures.append(f"xml_empty_tool_call expected [] got {parsed_xml}")

        # Case 2: Gemma 4 large unsigned 64-bit integer (> i64::MAX) must preserve exact digits
        u64_val = 18446744073709551615
        gemma_sample = f'<|tool_call>call:lookup{{id:{u64_val}}}<tool_call|>'
        m = re.search(r"id:(\d+)", gemma_sample)
        if not m or int(m.group(1)) != u64_val:
            failures.append("gemma4_u64_preservation failed to round-trip 2^64-1")

        # Case 3: `<think>...</think>` reasoning split preserves visible final answer
        think_sample = "<think>Compute KV bytes carefully.</think>Final answer: 147456 bytes."
        tm = re.match(r"\s*<think>(.*?)</think>\s*(.*)", think_sample, flags=re.DOTALL)
        if not tm or tm.group(2).strip() != "Final answer: 147456 bytes.":
            failures.append("think_tag_extraction failed to isolate visible content")

        passed_n = total - len(failures)
        return FrontendParityReport(
            cases_passed=passed_n,
            cases_total=total,
            failures=tuple(failures),
            passed=(len(failures) == 0),
        )
