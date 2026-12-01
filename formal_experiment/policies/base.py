from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import Enum
from math import ceil
from typing import Literal, Protocol, TypeAlias

class PreemptionMode(str, Enum):
    UPSTREAM = "upstream"
    FORBID = "forbid"


IndexScalar: TypeAlias = float | int | str
IndexKey: TypeAlias = int | tuple[IndexScalar, ...]

# reviewed
@dataclass(frozen=True, slots=True)
class RequestView:
    """策略只读取两个观察矩；KV 点预测长度由一阶矩派生。"""
    request_id: str
    arrival_seq: int
    prompt_tokens: int
    observed_mean_o: float
    observed_second_moment_o: float
    cost: float
    computed_tokens: int
    generated_tokens: int
    is_preempted: bool = False
    class_id: str | None = None

    @property
    def predicted_output_tokens(self) -> int:
        return ceil(self.observed_mean_o)

# reviewed
@dataclass(frozen=True, slots=True)
class WaitingIndexSpec:
    kind: Literal["priority", "group"]
    key: Callable[[RequestView], IndexKey]

    def __post_init__(self) -> None:
        assert self.kind in ("priority", "group")


# reviewed
class WaitingView(Protocol):
    @property
    def version(self) -> int: ...

    def __len__(self) -> int: ...

    def iter_fcfs(self) -> Iterator[RequestView]: ...

    def priority_cursor(
            self,
    ) -> AbstractContextManager[Iterator[RequestView]]: ...

    def group_keys_cursor(
            self,
    ) -> AbstractContextManager[Iterator[IndexKey]]: ...

    def iter_group(self, key: IndexKey) -> Iterator[RequestView]: ...

# reviewed
@dataclass(frozen=True, slots=True)
class StepView:
    prefill_chunk_tokens: int
    block_size: int
    usable_kv_blocks: int
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int
    running: tuple[RequestView, ...]
    waiting: WaitingView
    draining: bool

# reviewed
@dataclass(frozen=True, slots=True)
class StepPlan:
    """Controls for one call to the upstream scheduler.

    ``admission_order`` and ``run_order`` are ordered request selections.
    ``None`` leaves the corresponding choice to the upstream scheduler, while
    an empty tuple explicitly selects no requests.
    """

    admission_order: tuple[str, ...] | None
    run_order: tuple[str, ...] | None = None

#reviewed
@dataclass(frozen=True, slots=True)
class StepOutcome:
    scheduled_tokens_by_request: dict[str, int]
    admitted_request_ids: tuple[str, ...]
    readmitted_request_ids: tuple[str, ...]
    preempted_request_ids: tuple[str, ...]

# reviewed
class Policy:
    name: str
    preemption_mode: PreemptionMode

    def __init__(self, parameters, capacity_tokens, prefill_chunk_tokens, trace_metadata):
        pass

    def waiting_index_spec(self) -> WaitingIndexSpec | None:
        """返回等待队列的索引规则，固定参数已由构造函数保存。"""
        return None

    def decide(self, view: StepView) -> StepPlan:
        raise NotImplementedError

    def next_idle_duration(self, view: StepView) -> float | None:
        """Seconds until an empty plan can make progress, if time can unblock it."""
        del view
        return None

    def advance_idle(self, duration_seconds: float) -> None:
        """Account for elapsed logical idle time; ordinary policies have no timer."""
        del duration_seconds

    def check_and_commit_step(
            self,
            view: StepView,
            plan: StepPlan,
            outcome: StepOutcome,
    ) -> None:
        return None


# reviewed
def next_step_tokens(request: RequestView, prefill_chunk_tokens: int) -> int:
    """Prefill/重算每步固定处理 C 个 token（末块除外）；decode 处理 1 个。"""
    pending = request.prompt_tokens + request.generated_tokens - request.computed_tokens
    assert pending > 0
    return min(prefill_chunk_tokens, pending)
