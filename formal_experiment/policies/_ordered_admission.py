from __future__ import annotations

from dataclasses import dataclass

from formal_experiment.policies._formal_policy_common import FutureKVLedger, FutureKVState
from formal_experiment.policies.base import Policy, RequestView, StepOutcome, StepPlan, StepView, next_step_tokens


class _OrderedAdmissionPolicy(Policy):
    """按策略索引顺序进行 exact KV 准入，并统一提交执行后的账本。"""

    def __init__(self, parameters, capacity_tokens, prefill_chunk_tokens, trace_metadata):
        self._future_kv = FutureKVState()

    def decide(self, view: StepView) -> StepPlan:
        budgets = FreshBudgets.with_all_residents_running(view)
        ledger = self._future_kv.begin(view)
        selected = []

        with view.waiting.priority_cursor() as requests:
            for request in requests:
                if not try_admit_request(request, budgets, ledger):
                    break
                selected.append(request.request_id)
        plan = StepPlan(tuple(selected))
        assert plan.admission_order == tuple(request.request_id for request in ledger.staged_requests)
        return plan

    def check_and_commit_step(self, view: StepView, plan: StepPlan, outcome: StepOutcome) -> None:
        assert plan.admission_order is not None

        actual = outcome.admitted_request_ids + outcome.readmitted_request_ids
        scheduled = outcome.scheduled_tokens_by_request.keys()
        assert len(actual) == len(set(actual))
        assert set(actual) <= set(plan.admission_order)
        assert set(actual) <= scheduled
        assert scheduled.isdisjoint(outcome.preempted_request_ids)

        self._future_kv.commit(view, outcome)


@dataclass(slots=True)
class FreshBudgets:
    """Per-step token and sequence budgets for fixed-chunk admission."""

    token_budget: int
    sequence_budget: int
    prefill_chunk_tokens: int = 32768

    @classmethod
    def with_all_residents_running(cls, view: StepView) -> "FreshBudgets":
        chunk = view.prefill_chunk_tokens
        token_budget = view.max_num_batched_tokens - sum(next_step_tokens(r, chunk) for r in view.running)
        sequence_budget = view.max_num_seqs - len(view.running)
        if token_budget < 0 or sequence_budget < 0:
            raise AssertionError("resident set already exceeds scheduler budgets")
        return cls(token_budget, sequence_budget, chunk)

    def can_admit(self, request: RequestView) -> bool:
        if self.sequence_budget <= 0:
            return False
        assert request.computed_tokens >= 0
        return next_step_tokens(request, self.prefill_chunk_tokens) <= self.token_budget

    def admit(self, request: RequestView) -> None:
        if not self.can_admit(request):
            raise AssertionError("request does not fit the fresh-admission budgets")
        self.token_budget -= next_step_tokens(request, self.prefill_chunk_tokens)
        self.sequence_budget -= 1


def try_admit_request(
    request: RequestView,
    budgets: FreshBudgets,
    ledger: FutureKVLedger,
) -> bool:
    if not budgets.can_admit(request):
        return False
    if not ledger.try_admit(request):
        return False
    budgets.admit(request)
    return True
