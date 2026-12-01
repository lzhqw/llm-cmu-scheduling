"""Oracle MC-SF scheduling policy."""

from __future__ import annotations

from formal_experiment.policies.base import PreemptionMode, WaitingIndexSpec

from ._ordered_admission import _OrderedAdmissionPolicy


class McSfOraclePolicy(_OrderedAdmissionPolicy):
    """MC-SF 按观察长度排序，并选择预测可行的等待前缀。"""

    name: str = "mc_sf_oracle"
    preemption_mode: PreemptionMode = PreemptionMode.UPSTREAM

    def waiting_index_spec(self) -> WaitingIndexSpec:
        return WaitingIndexSpec(
            "priority",
            lambda request: (
                request.observed_mean_o,
                request.arrival_seq,
                request.request_id,
            ),
        )


__all__ = ["McSfOraclePolicy"]
