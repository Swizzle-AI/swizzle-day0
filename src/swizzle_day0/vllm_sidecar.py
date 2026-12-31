"""Live `vllm serve --model-impl transformers` Sidecar Manager & Endpoint Verifier.

Spawns the Stage 1 auto-tuned `vllm` Day-0 serving command as a managed subprocess, polls
`/health`, executes live OpenAI `/v1/chat/completions` latency + output-coherence probes,
and tears down cleanly on exit.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from swizzle_day0.inspector import ColabExecutionPlan


@dataclass(frozen=True)
class SidecarProbeResult:
    """Result of probing a live OpenAI-compatible `vllm` or `swizzle-day0` endpoint."""

    endpoint_url: str
    model_id: str
    healthy: bool
    status_code: int
    latency_ms: float
    completion_text: str
    completion_tokens: int
    tok_per_sec: float
    error_msg: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VLLMSidecar:
    """Context-managed subprocess launcher and live verifier for `vllm serve --model-impl transformers`."""

    def __init__(
        self,
        plan: ColabExecutionPlan,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        startup_timeout_s: float = 180.0,
    ) -> None:
        self.plan = plan
        self.host = host
        self.port = int(port)
        self.startup_timeout_s = float(startup_timeout_s)
        self.base_url = f"http://{self.host}:{self.port}"
        self._proc: subprocess.Popen[str] | None = None

    def build_argv(self) -> list[str]:
        parts = shlex.split(self.plan.vllm_day0_command)
        if "--host" not in parts:
            parts.extend(["--host", self.host])
        if "--port" not in parts:
            parts.extend(["--port", str(self.port)])
        return parts

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            self.build_argv(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def wait_until_healthy(self, poll_interval_s: float = 1.0) -> bool:
        deadline = time.monotonic() + self.startup_timeout_s
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(health_url, timeout=3) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(poll_interval_s)
        return False

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self._proc.kill()
        self._proc = None

    def __enter__(self) -> VLLMSidecar:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    @staticmethod
    def probe_endpoint(
        base_url: str,
        model_id: str,
        *,
        prompt: str = "Respond with the single word OK.",
        max_tokens: int = 32,
        timeout_s: float = 30.0,
    ) -> SidecarProbeResult:
        """Send a live OpenAI `/v1/chat/completions` probe and compute latency & tok/s."""
        url = base_url.rstrip("/") + "/v1/chat/completions"
        payload = json.dumps(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = int(resp.status)
                body = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
            text = str(body["choices"][0]["message"].get("content", ""))
            usage = body.get("usage", {})
            c_toks = int(usage.get("completion_tokens", max(1, len(text.split()))))
            tps = c_toks / (elapsed_ms / 1000.0)
            return SidecarProbeResult(
                endpoint_url=url,
                model_id=model_id,
                healthy=(status == 200 and len(text.strip()) > 0),
                status_code=status,
                latency_ms=round(elapsed_ms, 2),
                completion_text=text,
                completion_tokens=c_toks,
                tok_per_sec=round(tps, 2),
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SidecarProbeResult(
                endpoint_url=url,
                model_id=model_id,
                healthy=False,
                status_code=0,
                latency_ms=elapsed_ms,
                completion_text="",
                completion_tokens=0,
                tok_per_sec=0.0,
                error_msg=f"{type(exc).__name__}: {exc}",
            )
