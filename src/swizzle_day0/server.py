"""Stage 5: OpenAI-Compatible Serving Layer (SSE Streaming + Scheduler Stats + Prometheus)."""

import json
import time
import uuid
from collections.abc import Iterator
from typing import Any

from swizzle_day0.engine import Day0Engine
from swizzle_day0.scheduler import ContinuousBatchScheduler
from swizzle_day0.verifier import Day0QualificationReport


def create_app(
    engine: Day0Engine,
    report: Day0QualificationReport | None = None,
    scheduler: ContinuousBatchScheduler | None = None,
) -> Any:
    """Create a FastAPI OpenAI-compatible inference & Day-0 qualification server."""
    try:
        from fastapi import FastAPI
        from fastapi.responses import PlainTextResponse, StreamingResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "FastAPI serving requires optional `serve` extras. Install with: pip install swizzle-day0[serve]"
        ) from exc

    app = FastAPI(
        title="Swizzle Day-0 Inference Server",
        version="0.3.0",
        description="Autonomous Day-0 LLM onboarding, kernel hillclimbing, and OpenAI-compatible serving.",
    )

    stats = {
        "requests_total": 0,
        "stream_requests_total": 0,
        "prompt_tokens_total": 0,
        "completion_tokens_total": 0,
    }
    active_report = report or engine.qualification_report

    class ChatMessage(BaseModel):
        role: str
        content: Any = ""

    class ChatCompletionRequest(BaseModel):
        model: str = engine.model_id_or_path
        messages: list[ChatMessage]
        max_tokens: int = Field(default=128, ge=1, le=32768)
        temperature: float = Field(default=0.0, ge=0.0, le=2.0)
        stream: bool = False
        tools: list[dict[str, Any]] | None = None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": engine.model_id_or_path,
            "hardware": engine.hardware.name,
            "sm_tag": engine.hardware.sm_tag,
            "day0_gate_passed": active_report.overall_passed if active_report else None,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id_or_path,
                    "object": "model",
                    "owned_by": "swizzle-day0",
                }
            ],
        }

    @app.get("/v1/day0/report")
    def day0_report() -> dict[str, Any]:
        if active_report is not None:
            return active_report.to_dict()
        ir, plan = engine.inspect_and_plan()
        return {
            "model_ir": ir.to_dict(),
            "execution_plan": plan.to_dict(),
        }

    @app.get("/v1/scheduler/stats")
    def scheduler_stats() -> dict[str, Any]:
        if scheduler is not None:
            return scheduler.stats()
        return {
            "scheduler_attached": False,
            "requests_total": stats["requests_total"],
            "stream_requests_total": stats["stream_requests_total"],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Any:
        t0 = time.perf_counter()
        msgs = [m.model_dump() for m in req.messages]
        text, p_toks, c_toks = engine.generate_text(
            msgs,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats["requests_total"] += 1
        stats["prompt_tokens_total"] += p_toks
        stats["completion_tokens_total"] += c_toks

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if req.stream:
            stats["stream_requests_total"] += 1

            def _event_stream() -> Iterator[str]:
                # Opening role delta flushed immediately (mirrors vLLM semantic-router TTFT fix)
                first = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first)}\n\n"
                words = text.split(" ")
                for idx, word in enumerate(words):
                    piece = word if idx == 0 else f" {word}"
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                final = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                    },
                }
                yield f"data: {json.dumps(final)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_event_stream(), media_type="text/event-stream")

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
            },
            "swizzle_day0": {"latency_ms": elapsed_ms},
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        lines = [
            "# HELP swizzle_day0_requests_total Total chat completion requests served.",
            "# TYPE swizzle_day0_requests_total counter",
            f"swizzle_day0_requests_total {stats['requests_total']}",
            "# HELP swizzle_day0_stream_requests_total Total SSE streaming requests served.",
            "# TYPE swizzle_day0_stream_requests_total counter",
            f"swizzle_day0_stream_requests_total {stats['stream_requests_total']}",
            "# HELP swizzle_day0_prompt_tokens_total Total prompt tokens processed.",
            "# TYPE swizzle_day0_prompt_tokens_total counter",
            f"swizzle_day0_prompt_tokens_total {stats['prompt_tokens_total']}",
            "# HELP swizzle_day0_completion_tokens_total Total completion tokens generated.",
            "# TYPE swizzle_day0_completion_tokens_total counter",
            f"swizzle_day0_completion_tokens_total {stats['completion_tokens_total']}",
        ]
        if scheduler is not None:
            s = scheduler.stats()
            lines.append(f"swizzle_day0_kv_utilization {s['kv_utilization']}")
            lines.append(f"swizzle_day0_kv_prefix_hit_rate {s['kv_prefix_hit_rate']}")
        if active_report and active_report.hillclimb:
            for op, res in active_report.hillclimb.items():
                lines.append(f'swizzle_day0_kernel_speedup{{op="{op}"}} {res.speedup_vs_eager}')
        return "\n".join(lines) + "\n"

    return app
