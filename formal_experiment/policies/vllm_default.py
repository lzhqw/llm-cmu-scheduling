from __future__ import annotations

from formal_experiment.policies.base import Policy, PreemptionMode, StepPlan, StepView


class VllmDefaultPolicy(Policy):
    name: str = "vllm_default"
    preemption_mode: PreemptionMode = PreemptionMode.UPSTREAM

    def decide(self, view: StepView) -> StepPlan:
        return StepPlan(None)
