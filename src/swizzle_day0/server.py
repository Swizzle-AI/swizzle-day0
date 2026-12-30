"""Stage 5: OpenAI-Compatible Serving Layer & Prometheus Telemetry Endpoint."""

import time
import uuid
from typing import Any

from swizzle_day0.engine import Day0Engine
from swizzle_day0.verifier import Day0QualificationReport


def create_app(
    engine: Day0Engine,
    report: Day0QualificationReport | None = None,
) -> Any:
    """Create a FastAPI OpenAI-compatible inference & Day-0 qualification server."""
    try:
        from fastapi import FastAPI
        from fastapi.responses import PlainTextResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "FastAPI serving requires optional `serve` extras. Install with: pip install swizzle-day0[serve]"
        ) from exc

    app = FastAPI(
        title="Swizzle Day-0 Inference Server",
        version="0.1.0",
        description="Autonomous Day-0 LLM onboarding, kernel hillclimbing, and OpenAI-compatible serving.",
    )

    stats = {
        "requests_total": 0,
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

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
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

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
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
            "# HELP swizzle_day0_prompt_tokens_total Total prompt tokens processed.",
            "# TYPE swizzle_day0_prompt_tokens_total counter",
            f"swizzle_day0_prompt_tokens_total {stats['prompt_tokens_total']}",
            "# HELP swizzle_day0_completion_tokens_total Total completion tokens generated.",
            "# TYPE swizzle_day0_completion_tokens_total counter",
            f"swizzle_day0_completion_tokens_total {stats['completion_tokens_total']}",
        ]
        if active_report and active_report.hillclimb:
            for op, res in active_report.hillclimb.items():
                lines.append(f'swizzle_day0_kernel_speedup{{op="{op}"}} {res.speedup_vs_eager}')
        return "\n".join(lines) + "\n"

    return app
