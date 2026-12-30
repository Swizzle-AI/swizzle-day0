"""Tests for CLI (`swizzle-day0`) and Stage 5 OpenAI-compatible FastAPI server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from swizzle_day0.cli import main as cli_main
from swizzle_day0.engine import Day0Engine
from swizzle_day0.inspector import HardwareProfile


def _make_local_checkpoint(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "vocab_size": 256,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return tmp_path


def test_cli_inspect_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = _make_local_checkpoint(tmp_path)
    rc = cli_main(["inspect", str(ckpt), "--gpu", "l4", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_ir"]["model_type"] == "qwen3"
    assert payload["execution_plan"]["hardware"]["sm_tag"] == "sm89"
    assert payload["execution_plan"]["fits_in_vram"] is True


def test_cli_hillclimb_cpu(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "hillclimb",
            "--hidden",
            "32",
            "--intermediate",
            "64",
            "--heads",
            "4",
            "--head-dim",
            "8",
            "--tokens",
            "16",
            "--gpu",
            "cpu",
            "--dtype",
            "fp32",
            "--warmup",
            "1",
            "--repeats",
            "3",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data.keys()) == {"rmsnorm", "swiglu", "rope"}
    assert data["rmsnorm"]["best_candidate"]["passed_correctness"] is True


def test_cli_onboard_metadata_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = _make_local_checkpoint(tmp_path / "ckpt")
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"

    rc = cli_main(
        [
            "onboard",
            str(ckpt),
            "--gpu",
            "l4",
            "--tokens",
            "16",
            "--metadata-only",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output",
            str(md_out),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    assert md_out.exists()
    assert json_out.exists()
    assert "Swizzle Day-0 Qualification Report" in capsys.readouterr().out


def test_fastapi_server_endpoints(tmp_path: Path) -> None:
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    assert fastapi is not None

    from swizzle_day0.server import create_app

    ckpt = _make_local_checkpoint(tmp_path)
    engine = Day0Engine(str(ckpt), hardware=HardwareProfile.colab_l4())
    engine.inspect_and_plan()
    app = create_app(engine)

    client = testclient.TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["data"]) == 1

    r_report = client.get("/v1/day0/report")
    assert r_report.status_code == 200
    assert "model_ir" in r_report.json()

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": str(ckpt),
            "messages": [{"role": "user", "content": "Hello Day-0"}],
            "max_tokens": 32,
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["total_tokens"] > 0

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "swizzle_day0_requests_total 1" in r_metrics.text
