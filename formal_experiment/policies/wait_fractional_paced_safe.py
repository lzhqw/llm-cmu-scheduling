"""WAIT 按类和阶段分配 credit，按预测峰值准入，允许原生抢占。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from math import ceil, floor, fsum, isfinite, ulp
from typing import Any, TypeAlias

from formal_experiment.data_types import RuntimeContext
from formal_experiment.policies.base import (
    Policy,
    PreemptionMode,
    RequestView,
    StepOutcome,
    StepPlan,
    StepView,
    WaitingIndexSpec,
    next_step_tokens,
)

from ._formal_policy_common import check_resident_progress
from ._service_work import tilde_m


FractionalClassKey: TypeAlias = tuple[str]
FractionalStageKey: TypeAlias = tuple[str, int]
CREDIT_UNIT_SCALE = 10**12
CREDIT_PROTOCOL = "finite_lifetime_fifo_credit_v1"


def fcfs_key(request: RequestView) -> tuple[int, str]:
    """Return the deterministic FCFS tie-break used by formal policies."""

    return request.arrival_seq, request.request_id


# reviewed
def peak_blocks(request: RequestView, block_size: int) -> int:
    """预测峰值；仍未结束的请求至少还需要一个生成步。"""
    return ceil(
        (request.prompt_tokens + max(request.predicted_output_tokens, request.generated_tokens + 1) - 1) / block_size
    )


def _fractional_n_units(value: object) -> int:
    fractional_n = Decimal(str(value))
    if not fractional_n.is_finite() or fractional_n <= Decimal(0):
        raise ValueError("fractional_n must be positive and finite")
    units = int(
        (fractional_n * CREDIT_UNIT_SCALE).to_integral_value(
            rounding=ROUND_HALF_UP
        )
    )
    if units <= 0:
        raise ValueError("fractional_n is outside the fixed-point resolution")
    return units


@dataclass(frozen=True, slots=True)
class FractionalPacedWaitConfig:
    """Immutable class-id budget increments for one workload cell."""

    implementation: str
    class_increments: tuple[tuple[str, int], ...]
    iteration_time_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.implementation != "wait_fractional_paced_safe":
            raise ValueError("invalid fractional WAIT implementation")
        if not self.class_increments:
            raise ValueError("fractional WAIT requires at least one class")
        keys = [class_id for class_id, _ in self.class_increments]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate fractional WAIT class")
        if any(
            not class_id
            or increment <= 0
            for class_id, increment in self.class_increments
        ):
            raise ValueError("invalid fractional WAIT class")
        if self.iteration_time_seconds is not None and (
            not isfinite(self.iteration_time_seconds)
            or self.iteration_time_seconds <= 0.0
        ):
            raise ValueError("WAIT iteration_time_seconds must be positive and finite")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "FractionalPacedWaitConfig":
        classes = value.get("classes")
        if not isinstance(classes, (list, tuple)) or not classes:
            raise ValueError("fractional WAIT config must contain classes")
        increments: list[tuple[str, int]] = []
        for raw_item in classes:
            if not isinstance(raw_item, Mapping):
                raise TypeError("fractional WAIT class must be a mapping")
            class_id = str(raw_item["class_id"])
            increments.append(
                (
                    class_id,
                    _fractional_n_units(raw_item["fractional_n"]),
                )
            )

        raw_iteration_time = value.get("iteration_time_seconds")
        if raw_iteration_time is None:
            raise ValueError("fractional WAIT runtime config requires iteration_time_seconds")
        iteration_time_seconds = float(raw_iteration_time)
        if not isfinite(iteration_time_seconds) or iteration_time_seconds <= 0.0:
            raise ValueError("WAIT iteration_time_seconds must be positive and finite")
        return cls(
            implementation="wait_fractional_paced_safe",
            class_increments=tuple(sorted(increments)),
            iteration_time_seconds=iteration_time_seconds,
        )

    def increments(self) -> dict[str, int]:
        return dict(self.class_increments)

    @staticmethod
    def class_key(request: RequestView) -> FractionalClassKey:
        if request.class_id is None:
            raise ValueError("fractional WAIT request has no class_id")
        return (request.class_id,)

def wait_rate_inputs(
    rate_model: Mapping[str, Any],
    runtime_context: RuntimeContext,
) -> tuple[list[tuple[str, float]], float]:
    """Return class rates and the denominator of the theoretical iteration time.

    Sampled request counts and realized load are intentionally not inputs to
    this calculation.  A trace-side rate model can explicitly select either
    its per-class mean rates or its per-class rolling-window peak envelope.
    """

    raw_classes = rate_model.get("classes")
    if not isinstance(raw_classes, (list, tuple)) or not raw_classes:
        raise ValueError("theoretical rate model must contain classes")
    prefill_chunk_tokens = runtime_context.engine_config.prefill_chunk_tokens

    lambda_source = rate_model.get("wait_lambda_source", "theoretical_mean")
    if lambda_source == "theoretical_mean":
        lambda_field = "theoretical_mean_lambda"
    elif lambda_source == "per_class_rolling_peak":
        lambda_field = "theoretical_peak_lambda"
    else:
        raise ValueError(f"unsupported WAIT lambda source {lambda_source!r}")

    class_rates, prefill_load_terms, stage_load_terms = [], [], []
    seen_class_ids = set()
    for item in raw_classes:
        class_id = str(item["class_id"])
        if not class_id or class_id in seen_class_ids:
            raise ValueError(f"duplicate or empty theoretical class_id {class_id!r}")
        seen_class_ids.add(class_id)
        rate = float(item[lambda_field])
        if not isfinite(rate) or rate <= 0:
            raise ValueError("theoretical arrival rates must be positive and finite")
        prompt, output = int(item["prompt_tokens"]), int(item["output_tokens"])
        prefill_load_terms.append(rate * prompt)
        stage_load_terms.append(rate * tilde_m(prompt, output, output * output, prefill_chunk_tokens))
        class_rates.append((class_id, rate))

    margin = 1.0 - runtime_context.a_pf * fsum(prefill_load_terms) - runtime_context.a_kv * fsum(stage_load_terms)
    if not isfinite(margin):
        raise ValueError("fractional WAIT theoretical model is non-finite")
    return class_rates, margin


def build_fractional_wait_parameters(
    class_rates: list[tuple[str, float]],
    iteration_time_seconds: float,
) -> dict[str, Any]:
    """用各类到达率和当前迭代时长计算每步额度。"""
    iteration_time = float(iteration_time_seconds)
    if not isfinite(iteration_time) or iteration_time <= 0:
        raise ValueError("WAIT iteration-time override must be positive and finite")
    policy_parameters = {
        "iteration_time_seconds": iteration_time,
        "classes": [{"class_id": class_id, "fractional_n": rate * iteration_time} for class_id, rate in class_rates],
    }
    FractionalPacedWaitConfig.from_mapping(policy_parameters)
    return policy_parameters


def resolve_fractional_wait_config(
    rate_model: Mapping[str, Any],
    runtime_context: RuntimeContext,
    iteration_time_seconds: float | None = None,
) -> dict[str, Any]:
    """Prepare class quotas using a theoretical or explicitly measured iteration time."""
    class_rates, margin = wait_rate_inputs(rate_model, runtime_context)
    if iteration_time_seconds is None:
        if margin <= 0:
            raise ValueError("fractional WAIT theoretical model is unstable")
        iteration_time_seconds = runtime_context.b / margin
    return build_fractional_wait_parameters(class_rates, iteration_time_seconds)


@dataclass(frozen=True, slots=True)
class _PendingStep:
    plan_admission_order: tuple[str, ...]
    plan_run_order: tuple[str, ...]
    credit_tick: int
    consumed_stages: tuple[tuple[str, FractionalStageKey], ...]
    admitted_classes: tuple[tuple[str, str], ...]
    draining: bool
    admitted_requests: tuple[RequestView, ...]


class FractionalPacedWaitSafePolicy(Policy):
    """Pace each class/lifecycle stage with an independent fractional budget."""

    name = "wait_fractional_paced_safe"
    preemption_mode = PreemptionMode.UPSTREAM

    def __init__(self, parameters, capacity_tokens, prefill_chunk_tokens, trace_metadata) -> None:
        parsed = FractionalPacedWaitConfig.from_mapping(parameters["policies"][self.name])
        self.class_increments = parsed.class_increments
        self.iteration_time_seconds = parsed.iteration_time_seconds
        self._increments = dict(self.class_increments)
        self._class_shapes = {row["class_id"]: (row["prompt_tokens"], row["output_tokens"])
                              for row in trace_metadata.get("rate_model", {}).get("classes", [])}
        self._stage_credit_state: dict[FractionalStageKey, tuple[int, int]] = {}
        self._admitted_by_class = {class_id: 0 for class_id in self._increments}
        self._pending: _PendingStep | None = None
        self._validated_steps = 0
        self._credit_ticks = 0
        self._idle_credit_ticks = 0
        self._idle_remainder_seconds = 0.0
        self._idle_duration_seconds = 0.0
        self._admitted_requests = 0
        self._scheduled_decode_stages = 0
        self._drain_bypass_stage_services = 0

    def _class_id(self, request: RequestView) -> str:
        if self._class_shapes:
            # 在已有类中心中按观察到的 (s,o) 选择最近者；不读取真实长度。
            return min(self._class_shapes, key=lambda key: (
                (request.prompt_tokens - self._class_shapes[key][0]) ** 2
                + (request.predicted_output_tokens - self._class_shapes[key][1]) ** 2, key))
        (class_id,) = FractionalPacedWaitConfig.class_key(request)
        if class_id not in self._increments:
            raise KeyError(f"fractional WAIT config has no class {class_id!r}")
        return class_id

    def _credit_units(self, key: FractionalStageKey, tick: int) -> int:
        class_id, _ = key
        increment = self._increments[class_id]
        capacity = self._credit_capacity_units(class_id)
        state = self._stage_credit_state.get(key)
        if state is None:
            # Each stage has one bootstrap credit until its first validated
            # service. Regular minting starts on the following credit tick;
            # expiry never restores this one-time startup allowance.
            return CREDIT_UNIT_SCALE
        units, last_tick = state
        assert 0 <= units <= capacity
        assert 0 <= last_tick <= tick
        # With constant minting and FIFO consumption, unused credit is always
        # a suffix of cumulative minted credit. The newest H cohorts contain
        # exactly H*n units, so this cap expires whole AND fractional credit
        # exactly, without iterating over cohorts or elapsed idle ticks.
        return min(capacity, units + (tick - last_tick) * increment)

    def _credit_ttl_ticks(self, class_id: str) -> int:
        increment = self._increments[class_id]
        if increment % CREDIT_UNIT_SCALE == 0:
            return 1
        # Minted at k, usable through k + ceil(1/n), both endpoints included.
        return (CREDIT_UNIT_SCALE + increment - 1) // increment + 1

    def _service_limit_per_step(self, class_id: str) -> int:
        increment = self._increments[class_id]
        return (increment + CREDIT_UNIT_SCALE - 1) // CREDIT_UNIT_SCALE

    def _credit_capacity_units(self, class_id: str) -> int:
        return self._increments[class_id] * self._credit_ttl_ticks(class_id)

    def waiting_index_spec(self) -> WaitingIndexSpec:
        return WaitingIndexSpec(kind="group", key=lambda request: (self._class_id(request),))

    def _stage_key(self, request: RequestView, chunk: int) -> FractionalStageKey:
        prefill_steps = ceil(request.prompt_tokens / chunk)
        stage = (prefill_steps - 1 + request.generated_tokens if request.generated_tokens
                 else min(request.computed_tokens // chunk, prefill_steps - 1))
        return self._class_id(request), stage

    def _iteration_time(self) -> float:
        iteration_time = self.iteration_time_seconds
        if iteration_time is None:
            raise RuntimeError("WAIT idle pacing requires iteration_time_seconds")
        return iteration_time

    def next_idle_duration(self, view: StepView) -> float | None:
        """Return the next credit event for a resource-feasible pending stage.

        This is read-only. The caller charges elapsed logical time and calls
        advance_idle(), possibly stopping early at an arrival or time limit.
        """
        if view.draining:
            return None
        check_resident_progress(view)
        current_blocks = sum(
            ceil(request.computed_tokens / view.block_size)
            for request in view.running
        )
        peak_reserved = sum(
            peak_blocks(request, view.block_size) for request in view.running
        )
        feasible_stages: set[FractionalStageKey] = set()
        if view.max_num_batched_tokens > 0:
            for request in view.running:
                block_growth = (
                    ceil((request.computed_tokens + next_step_tokens(request, view.prefill_chunk_tokens)) / view.block_size)
                    - ceil(request.computed_tokens / view.block_size)
                )
                if (next_step_tokens(request, view.prefill_chunk_tokens) <= view.max_num_batched_tokens
                        and current_blocks + block_growth <= view.usable_kv_blocks):
                    feasible_stages.add(self._stage_key(request, view.prefill_chunk_tokens))
        if len(view.running) < view.max_num_seqs:
            with view.waiting.group_keys_cursor() as keys:
                for key in keys:
                    request = next(view.waiting.iter_group(key))
                    if (
                        next_step_tokens(request, view.prefill_chunk_tokens) <= view.max_num_batched_tokens
                        and peak_reserved + peak_blocks(request, view.block_size)
                        <= view.usable_kv_blocks
                        and current_blocks + ceil((request.computed_tokens + next_step_tokens(request, view.prefill_chunk_tokens)) / view.block_size)
                        <= view.usable_kv_blocks
                    ):
                        feasible_stages.add(self._stage_key(request, view.prefill_chunk_tokens))
        if not feasible_stages:
            return None

        extra_ticks: list[int] = []
        for stage_key in feasible_stages:
            units = self._credit_units(stage_key, self._credit_ticks + 1)
            if units >= CREDIT_UNIT_SCALE:
                # Time cannot explain an empty plan when a feasible stage is due.
                return None
            increment = self._increments[stage_key[0]]
            # FIFO expiry cannot postpone this threshold: the balance grows
            # as min(H*n, units + d*n), and H*n is at least one full credit.
            extra_ticks.append((CREDIT_UNIT_SCALE - units + increment - 1) // increment)
        duration = min(extra_ticks) * self._iteration_time() - self._idle_remainder_seconds
        assert duration > 0.0
        return duration

    def advance_idle(self, duration_seconds: float) -> None:
        """Mint one tick per T seconds of paid idle time, retaining partial T."""
        if not isfinite(duration_seconds) or duration_seconds < 0.0:
            raise ValueError("WAIT idle duration must be nonnegative and finite")
        if duration_seconds == 0.0:
            return
        iteration_time = self._iteration_time()
        elapsed = self._idle_remainder_seconds + duration_seconds
        ticks = floor(elapsed / iteration_time)
        remainder = elapsed - ticks * iteration_time
        # T and interrupted idle intervals are floats. Snap only roundoff at
        # the boundary so the final tiny remainder cannot cause a zero-time loop.
        tolerance = max(4 * ulp(elapsed), iteration_time * 1e-12)
        if iteration_time - remainder <= tolerance:
            ticks += 1
            remainder = 0.0
        self._credit_ticks += ticks
        self._idle_credit_ticks += ticks
        self._idle_remainder_seconds = max(0.0, remainder)
        self._idle_duration_seconds += duration_seconds
        self._pending = None

    def decide(self, view: StepView) -> StepPlan:
        check_resident_progress(view)
        waiting_class_ids: list[str] = []
        with view.waiting.group_keys_cursor() as keys:
            for raw_key in keys:
                if (
                    not isinstance(raw_key, tuple)
                    or len(raw_key) != 1
                    or not isinstance(raw_key[0], str)
                ):
                    raise TypeError("fractional WAIT requires class-id keys")
                class_id = raw_key[0]
                if class_id not in self._increments:
                    raise KeyError(
                        f"fractional WAIT config has no class {class_id!r}"
                    )
                waiting_class_ids.append(class_id)

        running_by_stage: dict[FractionalStageKey, list[RequestView]] = {}
        for request in view.running:
            class_id = self._class_id(request)
            stage_key = self._stage_key(request, view.prefill_chunk_tokens)
            running_by_stage.setdefault(stage_key, []).append(request)
        for requests in running_by_stage.values():
            requests.sort(key=fcfs_key)

        credit_tick = self._credit_ticks + 1
        token_budget = view.max_num_batched_tokens
        current_blocks = sum(
            ceil(request.computed_tokens / view.block_size)
            for request in view.running
        )
        projected_blocks = current_blocks
        run_order: list[str] = []
        consumed_stages: list[tuple[str, FractionalStageKey]] = []
        prospective_credit: dict[FractionalStageKey, int] = {}

        def remaining_step_credit(stage_key: FractionalStageKey) -> int:
            if stage_key not in prospective_credit:
                # Expiry limits saved credit; this separate quota limits how
                # much a class/stage can submit in this particular step.
                prospective_credit[stage_key] = min(
                    self._credit_units(stage_key, credit_tick),
                    self._service_limit_per_step(stage_key[0]) * CREDIT_UNIT_SCALE,
                )
            return prospective_credit[stage_key]

        def spend_credit(stage_key: FractionalStageKey) -> bool:
            units = remaining_step_credit(stage_key)
            if units < CREDIT_UNIT_SCALE:
                return False
            prospective_credit[stage_key] = units - CREDIT_UNIT_SCALE
            return True

        for stage_key in sorted(running_by_stage):
            requests = running_by_stage[stage_key]
            for request in requests:
                if (
                    not view.draining
                    and remaining_step_credit(stage_key) < CREDIT_UNIT_SCALE
                ):
                    break
                tokens = next_step_tokens(request, view.prefill_chunk_tokens)
                if tokens > token_budget:
                    break
                next_blocks = ceil(
                    (request.computed_tokens + tokens) / view.block_size
                )
                old_blocks = ceil(request.computed_tokens / view.block_size)
                # 允许 decode 触及实际容量限制，由原生分配器选择抢占者。
                projected_blocks += next_blocks - old_blocks
                token_budget -= tokens
                run_order.append(request.request_id)
                if not view.draining:
                    assert spend_credit(stage_key)
                    consumed_stages.append((request.request_id, stage_key))

        sequence_budget = view.max_num_seqs - len(view.running)
        if sequence_budget < 0:
            raise AssertionError("resident set exceeds sequence capacity")
        peak_reserved = sum(
            peak_blocks(request, view.block_size) for request in view.running
        )

        selected: list[str] = []
        admitted_classes: list[tuple[str, str]] = []
        admitted_requests: list[RequestView] = []
        for class_id in sorted(waiting_class_ids):
            group_key: FractionalClassKey = (class_id,)
            requests = view.waiting.iter_group(group_key)
            for request in requests:
                stage_key = self._stage_key(request, view.prefill_chunk_tokens)
                if not view.draining and remaining_step_credit(stage_key) < CREDIT_UNIT_SCALE:
                    break
                assert request.computed_tokens >= 0
                tokens = next_step_tokens(request, view.prefill_chunk_tokens)
                if sequence_budget == 0 or tokens > token_budget:
                    break
                candidate_peak = peak_blocks(request, view.block_size)
                candidate_blocks = ceil((request.computed_tokens + next_step_tokens(request, view.prefill_chunk_tokens)) / view.block_size)
                if peak_reserved + candidate_peak > view.usable_kv_blocks:
                    break
                if projected_blocks + candidate_blocks > view.usable_kv_blocks:
                    break
                peak_reserved += candidate_peak
                projected_blocks += candidate_blocks
                token_budget -= tokens
                sequence_budget -= 1
                selected.append(request.request_id)
                admitted_classes.append((request.request_id, class_id))
                admitted_requests.append(request)
                if not view.draining:
                    assert spend_credit(stage_key)
                    consumed_stages.append((request.request_id, stage_key))

        plan = StepPlan(tuple(selected), tuple(run_order))
        self._pending = _PendingStep(
            plan_admission_order=plan.admission_order,
            plan_run_order=plan.run_order,
            credit_tick=credit_tick,
            consumed_stages=tuple(consumed_stages),
            admitted_classes=tuple(admitted_classes),
            draining=view.draining,
            admitted_requests=tuple(admitted_requests),
        )
        return plan

    def check_and_commit_step(
        self,
        view: StepView,
        plan: StepPlan,
        outcome: StepOutcome,
    ) -> None:
        pending = self._pending
        assert pending is not None
        assert plan.admission_order == pending.plan_admission_order
        assert plan.run_order == pending.plan_run_order
        actual_admissions = outcome.admitted_request_ids + outcome.readmitted_request_ids
        assert len(actual_admissions) == len(set(actual_admissions))
        assert set(actual_admissions) <= set(plan.admission_order or ())
        expected_scheduled = set(plan.admission_order or ()) | set(
            plan.run_order or ()
        )
        assert set(outcome.scheduled_tokens_by_request) <= expected_scheduled
        admitted = {
            request.request_id: request for request in pending.admitted_requests
        }
        known = {r.request_id: r for r in view.running} | admitted
        assert set(actual_admissions) <= set(outcome.scheduled_tokens_by_request)
        assert set(outcome.preempted_request_ids) <= set(known)
        assert all(0 < tokens <= next_step_tokens(known[rid], view.prefill_chunk_tokens)
                   for rid, tokens in outcome.scheduled_tokens_by_request.items())

        next_admitted_by_class = self._admitted_by_class.copy()
        for request_id, class_id in pending.admitted_classes:
            if request_id in outcome.admitted_request_ids:
                next_admitted_by_class[class_id] += 1

        next_stage_credit_state = self._stage_credit_state.copy()
        if not pending.draining:
            stage_spend = Counter(
                stage_key for request_id, stage_key in pending.consumed_stages
                if outcome.scheduled_tokens_by_request.get(request_id) == next_step_tokens(known[request_id], view.prefill_chunk_tokens)
            )
            for stage_key, count in stage_spend.items():
                assert count <= self._service_limit_per_step(stage_key[0])
                units = self._credit_units(stage_key, pending.credit_tick)
                spend = count * CREDIT_UNIT_SCALE
                assert units >= spend
                next_stage_credit_state[stage_key] = (
                    units - spend,
                    pending.credit_tick,
                )

        self._stage_credit_state = next_stage_credit_state
        self._admitted_by_class = next_admitted_by_class
        self._validated_steps += 1
        self._credit_ticks = pending.credit_tick
        self._admitted_requests += len(outcome.admitted_request_ids)
        self._scheduled_decode_stages += sum(
            outcome.scheduled_tokens_by_request.get(rid) == next_step_tokens(known[rid], view.prefill_chunk_tokens)
            for rid in plan.run_order or ())
        if pending.draining:
            self._drain_bypass_stage_services += len(outcome.scheduled_tokens_by_request)
        self._pending = None

    def terminal_state_errors(self) -> tuple[str, ...]:
        errors: list[str] = []
        if self._pending is not None:
            errors.append("fractional WAIT has an uncommitted prospective step")
        if self._credit_ticks != self._validated_steps + self._idle_credit_ticks:
            errors.append("fractional WAIT credit clock does not balance")
        return tuple(errors)

    def ledger(self) -> dict[str, object]:
        return {
            "credit_unit_scale": CREDIT_UNIT_SCALE,
            "credit_protocol": CREDIT_PROTOCOL,
            "credit_consumption_order": "fifo",
            "credit_expiry_semantics": "mint_tick <= tick < mint_tick + ttl_ticks",
            "credit_ttl_ticks": {
                class_id: self._credit_ttl_ticks(class_id)
                for class_id in sorted(self._increments)
            },
            "service_limit_per_step": {
                class_id: self._service_limit_per_step(class_id)
                for class_id in sorted(self._increments)
            },
            "initial_credit": "one_bootstrap_credit_until_first_validated_stage_service",
            "validated_steps": self._validated_steps,
            "credit_ticks": self._credit_ticks,
            "idle_credit_ticks": self._idle_credit_ticks,
            "idle_duration_seconds": self._idle_duration_seconds,
            "idle_remainder_seconds": self._idle_remainder_seconds,
            "admitted_requests": self._admitted_requests,
            "scheduled_decode_stages": self._scheduled_decode_stages,
            "drain_bypass_stage_services": self._drain_bypass_stage_services,
            "explicit_stage_credits": {
                f"{class_id}:{stage}": self._credit_units(
                    (class_id, stage), self._credit_ticks
                )
                / CREDIT_UNIT_SCALE
                for class_id, stage in sorted(self._stage_credit_state)
            },
            "fractional_n": {
                class_id: units / CREDIT_UNIT_SCALE
                for class_id, units in sorted(self._increments.items())
            },
            "credit_capacity": {
                class_id: self._credit_capacity_units(class_id)
                / CREDIT_UNIT_SCALE
                for class_id in sorted(self._increments)
            },
            "admitted_by_class": {
                class_id: count
                for class_id, count in sorted(self._admitted_by_class.items())
            },
        }

__all__ = [
    "CREDIT_PROTOCOL",
    "CREDIT_UNIT_SCALE",
    "FractionalPacedWaitConfig",
    "FractionalPacedWaitSafePolicy",
    "wait_rate_inputs",
    "resolve_fractional_wait_config",
]
