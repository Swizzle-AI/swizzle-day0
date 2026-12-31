"""Iteration-Level Continuous Batching & Chunked Prefill Scheduler.

Coordinates `waiting` and `running` sequence queues against `PagedKVCache`, enforcing a
strict per-step `max_num_batched_tokens` budget so long prefills are chunked and
interleaved with active decode requests (preventing head-of-line ITL stalls) while
automatically reusing content-addressed prefix blocks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from swizzle_day0.kv_cache import PagedKVCache


@dataclass
class SequenceRequest:
    """Tracked lifecycle state of one inference sequence inside the continuous batcher."""

    seq_id: str
    prompt_tokens: list[int]
    max_new_tokens: int
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    cached_prefix_tokens: int = 0
    finished: bool = False

    @property
    def remaining_prefill(self) -> int:
        return max(0, len(self.prompt_tokens) - self.prefilled_tokens)

    @property
    def is_prefilling(self) -> bool:
        return self.remaining_prefill > 0


@dataclass(frozen=True)
class ScheduledBatch:
    """Exact token work scheduled for one engine forward iteration."""

    step_idx: int
    prefill_chunks: tuple[tuple[str, int, int], ...]  # (seq_id, start_pos, chunk_len)
    decode_seq_ids: tuple[str, ...]
    total_tokens: int
    finished_seq_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ContinuousBatchScheduler:
    """Chunked-prefill, prefix-aware continuous batching scheduler backed by `PagedKVCache`."""

    def __init__(
        self,
        kv_cache: PagedKVCache,
        *,
        max_num_seqs: int = 16,
        max_num_batched_tokens: int = 512,
    ) -> None:
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError("max_num_seqs and max_num_batched_tokens must be positive")
        self.kv_cache = kv_cache
        self.max_num_seqs = int(max_num_seqs)
        self.max_num_batched_tokens = int(max_num_batched_tokens)

        self.waiting: deque[SequenceRequest] = deque()
        self.running: list[SequenceRequest] = []
        self.completed: list[SequenceRequest] = []

        self.step_count: int = 0
        self.prefill_chunks_scheduled: int = 0
        self.decode_tokens_scheduled: int = 0
        self.preemptions: int = 0

    def add_request(self, seq_id: str, prompt_tokens: list[int], max_new_tokens: int = 32) -> SequenceRequest:
        req = SequenceRequest(
            seq_id=seq_id,
            prompt_tokens=list(prompt_tokens),
            max_new_tokens=max(1, int(max_new_tokens)),
        )
        self.waiting.append(req)
        return req

    def has_pending_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _try_admit_waiting(self) -> None:
        while self.waiting and len(self.running) < self.max_num_seqs:
            req = self.waiting[0]
            try:
                _, cached = self.kv_cache.allocate_sequence(req.seq_id, req.prompt_tokens)
            except MemoryError:
                break
            self.waiting.popleft()
            req.cached_prefix_tokens = cached
            # Skip already-cached prefix tokens during prefill compute!
            req.prefilled_tokens = min(cached, max(0, len(req.prompt_tokens) - 1))
            self.running.append(req)

    def step(self) -> ScheduledBatch:
        """Build the next mixed decode + chunked-prefill batch within `max_num_batched_tokens`."""
        self.step_count += 1
        self._try_admit_waiting()

        budget = self.max_num_batched_tokens
        decode_ids: list[str] = []
        prefill_chunks: list[tuple[str, int, int]] = []
        finished_ids: list[str] = []

        # 1. Prioritize active decode requests (1 token each) to keep ITL low & jitter-free
        still_running: list[SequenceRequest] = []
        for req in self.running:
            if not req.is_prefilling:
                if budget <= 0:
                    still_running.append(req)
                    continue
                try:
                    self.kv_cache.append_token(req.seq_id)
                except MemoryError:
                    # Preempt back to waiting queue cleanly and release blocks
                    self.kv_cache.free_sequence(req.seq_id)
                    req.prefilled_tokens = 0
                    self.waiting.appendleft(req)
                    self.preemptions += 1
                    continue
                decode_ids.append(req.seq_id)
                self.decode_tokens_scheduled += 1
                req.generated_tokens += 1
                budget -= 1
                if req.generated_tokens >= req.max_new_tokens:
                    req.finished = True
                    self.kv_cache.free_sequence(req.seq_id)
                    self.completed.append(req)
                    finished_ids.append(req.seq_id)
                else:
                    still_running.append(req)
            else:
                still_running.append(req)

        # 2. Fill remaining token budget with chunked prefill slices
        for req in still_running:
            if budget <= 0:
                break
            if req.is_prefilling:
                take = min(req.remaining_prefill, budget)
                start = req.prefilled_tokens
                prefill_chunks.append((req.seq_id, start, take))
                req.prefilled_tokens += take
                self.prefill_chunks_scheduled += 1
                budget -= take

        self.running = still_running
        total_scheduled = len(decode_ids) + sum(c[2] for c in prefill_chunks)
        return ScheduledBatch(
            step_idx=self.step_count,
            prefill_chunks=tuple(prefill_chunks),
            decode_seq_ids=tuple(decode_ids),
            total_tokens=total_scheduled,
            finished_seq_ids=tuple(finished_ids),
        )

    def stats(self) -> dict[str, Any]:
        return {
            "steps": self.step_count,
            "waiting_seqs": len(self.waiting),
            "running_seqs": len(self.running),
            "completed_seqs": len(self.completed),
            "prefill_chunks_scheduled": self.prefill_chunks_scheduled,
            "decode_tokens_scheduled": self.decode_tokens_scheduled,
            "preemptions": self.preemptions,
            "kv_utilization": round(self.kv_cache.utilization, 4),
            "kv_prefix_hit_rate": round(self.kv_cache.prefix_hit_rate, 4),
        }
