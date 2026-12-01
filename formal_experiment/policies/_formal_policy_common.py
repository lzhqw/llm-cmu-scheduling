"""按观察长度计算的 KV 预测账本。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import accumulate, islice
from math import ceil

from formal_experiment.policies.base import (
    RequestView,
    StepOutcome,
    StepView,
    next_step_tokens,
)


def check_resident_progress(view: StepView) -> None:
    """
    检查当前的request的进度是否合理, 例如generated_tokens应当大于0, computed_tokens应当小于prompt_tokens + generated_tokens
    """
    assert all(
        request.generated_tokens >= 0
        and 0 <= request.computed_tokens < request.prompt_tokens + request.generated_tokens
        for request in view.running
    )


# reviewed
@dataclass(slots=True)
class FutureKVLedger:
    """
    预测未来 KV 占用的循环数组；每个元素记录相对于前一步的 KV 块净变化。
    horizon: 从当前步起，最多能预测多少个调度步
    _events: [5, 4, -3, ... ] 记录每个步的 KV 块净变化，长度为 horizon + 1
    _head: 当前步在 _events 中的索引
    _staged_requests: 当前步已准入但尚未提交的请求，按 request_id 索引
    """
    block_size: int
    usable_kv_blocks: int
    horizon: int
    _events: list[int]
    _head: int = 0
    prefill_chunk_tokens: int = 32768
    _staged_requests: dict[str, RequestView] = field(default_factory=dict)

    @classmethod
    def from_view(cls, view: StepView) -> "FutureKVLedger":
        check_resident_progress(view)
        ledger = cls(
            view.block_size,
            view.usable_kv_blocks,
            view.max_model_len,
            [0] * (view.max_model_len + 1),
            prefill_chunk_tokens=view.prefill_chunk_tokens,
        )
        for request in view.running:
            ledger._add_request_events(request)
        ledger._assert_valid()
        return ledger

    @property
    def staged_requests(self) -> tuple[RequestView, ...]:
        return tuple(self._staged_requests.values())

    def _event_index(self, offset: int) -> int:
        # 循环队列, 根据offset计算对应索引
        assert 0 <= offset <= self.horizon
        return (self._head + offset) % len(self._events)

    def matches_config(self, view: StepView) -> bool:
        return (
                self.block_size == view.block_size
                and self.usable_kv_blocks == view.usable_kv_blocks
                and self.horizon == view.max_model_len
                and self.prefill_chunk_tokens == view.prefill_chunk_tokens
        )

    def _assert_valid(self) -> None:
        assert self.block_size > 0
        assert self.usable_kv_blocks > 0
        assert self.horizon > 0
        assert len(self._events) == self.horizon + 1
        assert sum(self._events) == 0
        # from_view 新建账本时，事件从下标 0 起按时间排列。
        min_reserved = min(accumulate(islice(self._events, self.horizon)))
        if min_reserved < 0:
            raise AssertionError("exact-future reservation became negative")
        # 低估后预测峰值可能超出容量。阻止新准入，实际分配由 vLLM 抢占处理。

    def _add_request_events(self, request: RequestView) -> None:
        """从请求的当前进度出发，把它在未来各步的 KV 块数变化累加到 _events。
        例：prompt 长度 s=100，预测输出长度 o=10，prefill 分块 c=64，block_size=8。
        新请求的 computed_tokens 和 generated_tokens 均为 0。假设 _head=0，账本初始全为 0。
        prefill 分成 64 + 36，累计占用从 8 块增至 13 块。最后一个 prefill 步生成第一个输出，
        剩余 9 个 decode 步从下标 2 开始。下面列出 _events[:12]：
        调用 _add_profile_events(100, 9, 2) 前：[8, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0,   0]
        调用后：                               [8, 5, 0, 0, 0, 0, 1, 0, 0, 0, 0, -14]
        """
        target = request.prompt_tokens + request.generated_tokens
        prefill_steps = ceil((target - request.computed_tokens) / self.prefill_chunk_tokens)
        previous_blocks = 0
        for step in range(1, prefill_steps + 1):
            computed = min(target, request.computed_tokens + step * self.prefill_chunk_tokens)
            blocks = ceil(computed / self.block_size)
            self._events[self._event_index(step - 1)] += blocks - previous_blocks
            previous_blocks = blocks
        decode_steps = max(0, request.predicted_output_tokens - request.generated_tokens - 1)
        self._add_profile_events(target, decode_steps, prefill_steps)

    def _add_profile_events(self, start_tokens: int, decode_steps: int, offset: int) -> None:
        """start_tokens 已计入账本。从 offset 起，每个 decode 步再计算一个 token。
        只在跨入新块时记 +1，在 offset + decode_steps 释放该请求占用的全部块。
        """
        assert start_tokens > 0
        assert decode_steps >= 0 and offset + decode_steps <= self.horizon
        # 最新的KV block还剩多少空间, 从free_slots开始，每block_size步增加1个block
        free_slots = ceil(start_tokens / self.block_size) * self.block_size - start_tokens
        for step in range(free_slots, decode_steps, self.block_size):
            self._events[self._event_index(offset + step)] += 1
        final_blocks = ceil((start_tokens + decode_steps) / self.block_size)
        self._events[self._event_index(offset + decode_steps)] -= final_blocks

    def can_admit(self, request: RequestView) -> bool:
        assert request.prompt_tokens > 0
        target = request.prompt_tokens + request.generated_tokens
        computed = request.computed_tokens
        prefill_steps = ceil((target - computed) / self.prefill_chunk_tokens)
        decode_steps = max(0, request.predicted_output_tokens - request.generated_tokens - 1)
        assert 0 < prefill_steps and prefill_steps + decode_steps <= self.horizon
        reserved_blocks = 0
        for step in range(prefill_steps + decode_steps):
            reserved_blocks += self._events[self._event_index(step)]
            if step < prefill_steps:
                computed = min(target, computed + self.prefill_chunk_tokens)
            else:
                computed += 1
            if reserved_blocks + ceil(computed / self.block_size) > self.usable_kv_blocks:
                return False
        return True

    def try_admit(self, request: RequestView) -> bool:
        if not self.can_admit(request):
            return False
        assert request.request_id not in self._staged_requests
        self._add_request_events(request)
        self._staged_requests[request.request_id] = request
        return True

    def advance_one(self) -> None:
        """Advance one validated engine step without shifting the array."""

        next_head = (self._head + 1) % len(self._events)
        self._events[next_head] += self._events[self._head]
        self._events[self._head] = 0
        self._head = next_head
        self._staged_requests.clear()


# reviewed
def predicted_request_after(request: RequestView, steps: int, prefill_chunk_tokens: int) -> RequestView | None:
    """预测连续执行 steps 步后的状态；按预测长度结束时返回 None。"""
    pending = request.prompt_tokens + request.generated_tokens - request.computed_tokens
    prefill_steps = ceil(pending / prefill_chunk_tokens)
    if steps < prefill_steps:
        return replace(request, computed_tokens=request.computed_tokens + steps * prefill_chunk_tokens)
    generated = request.generated_tokens + 1 + steps - prefill_steps
    if generated >= request.predicted_output_tokens:
        return None
    return replace(request, computed_tokens=request.prompt_tokens + generated - 1, generated_tokens=generated)


# reviewed
def _expected_progress_matches(expected: dict[str, RequestView], actual: dict[str, RequestView]) -> bool:
    """逐个核对预计仍在运行的请求；实际多出的请求由调用方处理。"""
    for request_id, predicted in expected.items():
        current = actual.get(request_id)
        if (
                current is None
                or current.prompt_tokens != predicted.prompt_tokens
                or current.predicted_output_tokens != predicted.predicted_output_tokens
                or current.computed_tokens != predicted.computed_tokens
                or current.generated_tokens != predicted.generated_tokens
        ):
            return False
    return True


# reviewed
@dataclass(slots=True)
class _KVStep:
    residents: dict[str, RequestView]
    ledger: FutureKVLedger

    def try_add_overrunning_decodes(self, view: StepView) -> bool:
        """原先预计仍在运行的请求都按计划推进时，只补算超过预测长度的请求。"""
        if not self.ledger.matches_config(view):
            return False

        extra_requests = [r for r in view.running if r.request_id not in self.residents]
        for request in extra_requests:
            if (request.generated_tokens < request.predicted_output_tokens
                    or request.computed_tokens != request.prompt_tokens + request.generated_tokens - 1):
                return False

        # 这些请求在旧预测中已结束；每个请求只补当前生成步的 KV 占用。
        for request in extra_requests:
            self.ledger._add_request_events(request)
        return True


@dataclass(slots=True)
class FutureKVState:
    """Policy-owned rolling ledger committed only through validation."""

    _pending: _KVStep | None = None
    _tentative: _KVStep | None = None

    def begin(self, view: StepView) -> FutureKVLedger:
        check_resident_progress(view)
        actual = {request.request_id: request for request in view.running}
        assert len(actual) == len(view.running)
        # ------------------------------------------------------ #
        # 如果上一步的预测仍然有效，直接使用它；否则按当前运行状态重建。
        # ------------------------------------------------------ #
        tentative = self._tentative
        if (
                tentative is not None  # ① 上一步留下了本步可核对的预测账本。
                and _expected_progress_matches(tentative.residents, actual)  # ② 预计仍在运行的请求都在，且进度一致。
                and (
                    len(actual) == len(tentative.residents)  # ③ 数量也一致，直接复用，跳过④。
                    # ④ 只有实际多出请求时才调用；若它们都因超出预测长度而继续 decode，补记本步占用后复用。
                    or tentative.try_add_overrunning_decodes(view)
                )
        ):
            ledger = tentative.ledger
            assert ledger.matches_config(view)
        else:
            ledger = FutureKVLedger.from_view(view)
        self._tentative = None
        self._pending = _KVStep(actual, ledger)
        return ledger

    def commit(self, view: StepView, outcome: StepOutcome) -> None:
        # GPU执行后，检查实际结果是否与预测一致；若不一致，丢弃预测账本，下次按当前状态重建。
        pending = self._pending
        assert pending is not None
        assert self._tentative is None
        running = {request.request_id: request for request in view.running}
        assert len(running) == len(view.running) == len(pending.residents)
        assert _expected_progress_matches(pending.residents, running)
        # admit的请求
        staged = {
            request.request_id: request
            for request in pending.ledger.staged_requests
        }
        known = {**running, **staged}
        # running列表包含了所有在调度前正在运行的请求, staged列表包含了所有policy准入的请求, known是两者的并集
        # 因此所有scheduled的请求都必须在known中, 所有preempted的请求也必须在known中
        assert set(outcome.scheduled_tokens_by_request) <= set(known)
        assert set(outcome.preempted_request_ids) <= set(known)
        chunk = view.prefill_chunk_tokens
        # 如果没有抢占，且所有准入的请求都按计划执行，且所有scheduled的请求都按计划执行，则认为是普通步
        # 此时可以简单的将循环队列向前推进一格，更新预测账本
        ordinary_step = (
                not outcome.preempted_request_ids
                and set(outcome.admitted_request_ids + outcome.readmitted_request_ids) == set(staged)
                and set(outcome.scheduled_tokens_by_request) == set(known)
                and all(outcome.scheduled_tokens_by_request[rid] == next_step_tokens(request, chunk)
                        for rid, request in known.items())
        )
        if not ordinary_step:
            # 部分执行或抢占后，下一步用引擎当前状态重建预测账本。
            self._pending = None
            return

        expected = {}
        for request in known.values():
            advanced = predicted_request_after(request, 1, chunk)
            if advanced is not None:
                expected[advanced.request_id] = advanced

        pending.ledger.advance_one()
        self._tentative = _KVStep(expected, pending.ledger)
        self._pending = None


__all__ = [
    "FutureKVLedger",
    "FutureKVState",
    "check_resident_progress",
]
