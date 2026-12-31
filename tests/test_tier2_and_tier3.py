"""Unit tests for Swizzle Day-0 v0.3.0 (Tier 2 & Tier 3 Upgrades)."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
from pathlib import Path

import pytest
import torch

from swizzle_day0.cli import main as cli_main
from swizzle_day0.cuda_graph import StaticCUDAGraphRunner
from swizzle_day0.engine import Day0Engine
from swizzle_day0.inspector import HardwarePlanner, HardwareProfile, ModelInspector
from swizzle_day0.kv_cache import PagedKVCache
from swizzle_day0.manifest import MANIFEST_SCHEMA_VERSION, compile_swizzle_manifest
from swizzle_day0.scheduler import ContinuousBatchScheduler
from swizzle_day0.verifier import Day0Verifier
from swizzle_day0.vllm_sidecar import VLLMSidecar


def test_paged_kv_decode_attention_and_frontend_parser_gates() -> None:
    kv_rep = Day0Verifier.verify_paged_kv_parity(
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=32,
        seq_len=37,
        block_size=8,
    )
    assert kv_rep.passed is True
    assert kv_rep.max_abs_diff < 1e-4
    assert kv_rep.cosine_similarity > 0.9999

    fe_rep = Day0Verifier.verify_tool_call_parsers()
    assert fe_rep.passed is True
    assert fe_rep.cases_passed == fe_rep.cases_total


def test_static_cuda_graph_runner_cpu_fallback_and_buckets() -> None:
    runner = StaticCUDAGraphRunner(lambda x: x * 2.0 + 1.0, batch_buckets=(1, 2, 4))
    captured = runner.capture((8,), dtype=torch.float32, device="cpu")
    assert captured == ()

    inp = torch.ones((3, 8))
    out = runner.run(inp)
    assert torch.allclose(out, torch.full((3, 8), 3.0))
    assert runner.stats.eager_fallbacks == 1
    assert runner.stats.graph_replays == 0


def test_continuous_batch_scheduler_chunked_prefill_and_prefix_hits() -> None:
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=16,
        num_kv_heads=2,
        head_dim=8,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
    )
    sched = ContinuousBatchScheduler(cache, max_num_seqs=4, max_num_batched_tokens=6)

    shared_sys = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks (8 tokens)
    sched.add_request("r1", shared_sys + [9, 10], max_new_tokens=2)

    # Step 1: r1 has 10 prompt tokens, budget is 6 -> chunk 1 of 6 tokens
    b1 = sched.step()
    assert b1.prefill_chunks == (("r1", 0, 6),)
    assert b1.decode_seq_ids == ()

    # Step 2: remaining 4 tokens of r1 prefill complete
    b2 = sched.step()
    assert b2.prefill_chunks == (("r1", 6, 4),)

    # Admit r2 with identical 8-token system prompt -> 8 tokens cached, only 2 tokens left to prefill!
    sched.add_request("r2", shared_sys + [99, 100], max_new_tokens=1)
    b3 = sched.step()
    assert b3.decode_seq_ids == ("r1",)
    assert b3.prefill_chunks == (("r2", 8, 2),)
    assert cache.prefix_hits == 2

    # Drain remaining decode steps until both finish and all blocks return to free pool
    for _ in range(5):
        if not sched.has_pending_work():
            break
        sched.step()

    assert not sched.has_pending_work()
    assert len(sched.completed) == 2
    assert cache.num_free_blocks == 16
    assert sched.stats()["kv_prefix_hit_rate"] > 0.0


def test_sse_streaming_and_scheduler_stats_server(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from swizzle_day0.server import create_app

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    engine = Day0Engine(str(tmp_path), hardware=HardwareProfile.colab_l4())
    engine.inspect_and_plan()
    cache = PagedKVCache(num_layers=1, num_blocks=4, num_kv_heads=2, head_dim=8, block_size=4)
    sched = ContinuousBatchScheduler(cache)
    app = create_app(engine, scheduler=sched)
    client = testclient.TestClient(app)

    r_sched = client.get("/v1/scheduler/stats")
    assert r_sched.status_code == 200
    assert r_sched.json()["completed_seqs"] == 0

    r_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": str(tmp_path),
            "messages": [{"role": "user", "content": "Stream test"}],
            "stream": True,
        },
    )
    assert r_stream.status_code == 200
    assert "text/event-stream" in r_stream.headers["content-type"]
    body = r_stream.text
    assert '"object": "chat.completion.chunk"' in body
    assert '"finish_reason": "stop"' in body
    assert "data: [DONE]" in body

    r_metrics = client.get("/metrics")
    assert "swizzle_day0_stream_requests_total 1" in r_metrics.text


def test_vllm_sidecar_probe_against_mock_openai_server() -> None:
    ir = ModelInspector.from_config_dict(
        "Qwen/Qwen3-0.6B",
        {"model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 1024, "num_attention_heads": 16},
    )
    plan = HardwarePlanner.plan(ir, hardware=HardwareProfile.colab_l4())
    sidecar = VLLMSidecar(plan, host="127.0.0.1", port=8099)
    argv = sidecar.build_argv()
    assert "--model-impl" in argv and "transformers" in argv and "--port" in argv

    class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            resp = json.dumps(
                {
                    "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    with socketserver.TCPServer(("127.0.0.1", 0), MockOpenAIHandler) as srv:
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            probe = VLLMSidecar.probe_endpoint(f"http://127.0.0.1:{port}", "Qwen/Qwen3-0.6B")
        finally:
            srv.shutdown()

    assert probe.healthy is True
    assert probe.status_code == 200
    assert probe.completion_text == "OK"
    assert probe.completion_tokens == 4
    assert probe.tok_per_sec > 0.0


def test_swizzle_runtime_manifest_compiler_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "num_hidden_layers": 4,
                "hidden_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "intermediate_size": 128,
                "vocab_size": 512,
                "rms_norm_eps": 1e-6,
            }
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "swizzle_day0_manifest.json"
    rc = cli_main(
        [
            "export-manifest",
            str(ckpt),
            "--gpu",
            "l4",
            "--tokens",
            "16",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert data["architecture"]["model_type"] == "qwen3"
    assert data["hardware_target"]["sm_tag"] == "sm89"
    assert set(data["tuned_kernels"].keys()) == {"rmsnorm", "swiglu", "rope"}

    # Direct Python API check
    ir = ModelInspector.inspect(str(ckpt))
    plan = HardwarePlanner.plan(ir, hardware=HardwareProfile.colab_a100_40())
    manifest = compile_swizzle_manifest(ir, plan)
    assert manifest.kv_cache_geometry["block_size"] == 16
    assert manifest.hardware_target["sm_tag"] == "sm80"
    _ = capsys.readouterr()
