"""Static CUDA Graph Capture & Bucketed Replay Runner for Zero-Overhead Decode.

Single-GPU decode at small batch sizes (`B = 1..8`) is heavily bottlenecked by Python
kernel-launch overhead (~20 us/kernel x 250 kernels = 5 ms/token). `StaticCUDAGraphRunner`
captures fixed batch-size buckets into `torch.cuda.CUDAGraph` with static input/output
buffers so an entire multi-layer decode step launches in a single CUDA Graph replay, while
gracefully falling back to eager execution on CPU or uncaptured shapes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass
class CUDAGraphStats:
    captured_buckets: tuple[int, ...] = ()
    graph_replays: int = 0
    eager_fallbacks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StaticCUDAGraphRunner:
    """Bucketed `torch.cuda.CUDAGraph` capture/replay wrapper for decode step functions."""

    def __init__(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        batch_buckets: tuple[int, ...] = (1, 2, 4, 8),
        warmup_steps: int = 3,
    ) -> None:
        self.fn = fn
        self.batch_buckets = tuple(sorted(set(int(b) for b in batch_buckets if b > 0)))
        self.warmup_steps = max(1, int(warmup_steps))
        self._graphs: dict[int, tuple[Any, torch.Tensor, torch.Tensor]] = {}
        self.graph_replays = 0
        self.eager_fallbacks = 0

    @property
    def captured_buckets(self) -> tuple[int, ...]:
        return tuple(sorted(self._graphs.keys()))

    @property
    def stats(self) -> CUDAGraphStats:
        return CUDAGraphStats(
            captured_buckets=self.captured_buckets,
            graph_replays=self.graph_replays,
            eager_fallbacks=self.eager_fallbacks,
        )

    def _select_bucket(self, batch_size: int) -> int | None:
        for b in self.batch_buckets:
            if b >= batch_size:
                return b
        return None

    def capture(
        self,
        sample_shape_without_batch: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.long,
        device: str | torch.device = "cuda",
    ) -> tuple[int, ...]:
        """Pre-capture CUDA graphs for all configured batch buckets when running on CUDA."""
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return ()

        stream = torch.cuda.Stream(device=dev)  # pragma: no cover - requires CUDA
        for b in self.batch_buckets:  # pragma: no cover
            static_in = torch.zeros((b, *sample_shape_without_batch), dtype=dtype, device=dev)
            with torch.cuda.stream(stream):
                for _ in range(self.warmup_steps):
                    _ = self.fn(static_in)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                static_out = self.fn(static_in)
            torch.cuda.synchronize(dev)
            self._graphs[b] = (g, static_in, static_out)
        return self.captured_buckets

    @torch.inference_mode()
    def run(self, x: torch.Tensor) -> torch.Tensor:
        """Execute via captured CUDA graph if available for bucket; otherwise run eager."""
        bs = int(x.shape[0])
        bucket = self._select_bucket(bs)
        if bucket is not None and bucket in self._graphs and x.is_cuda:  # pragma: no cover
            g, static_in, static_out = self._graphs[bucket]
            static_in[:bs].copy_(x)
            if bs < bucket:
                static_in[bs:].zero_()
            g.replay()
            self.graph_replays += 1
            return static_out[:bs].clone()

        self.eager_fallbacks += 1
        return self.fn(x)
