"""Oracle shortest-volume-first scheduling policy."""

from __future__ import annotations

from formal_experiment.policies.base import PreemptionMode, RequestView, WaitingIndexSpec

from ._ordered_admission import _OrderedAdmissionPolicy


def svf_volume(request: RequestView) -> float:
    """由两个观察矩计算 E[sO + O(O+1)/2]。"""
    mean = request.observed_mean_o
    return request.prompt_tokens * mean + (request.observed_second_moment_o + mean) / 2


class SvfOraclePolicy(_OrderedAdmissionPolicy):
    """SVF 按观察长度排序和准入；保留既有策略标识。"""

    name: str = "svf_oracle"
    preemption_mode: PreemptionMode = PreemptionMode.UPSTREAM

    def waiting_index_spec(self) -> WaitingIndexSpec:
        return WaitingIndexSpec(
            "priority",
            lambda request: (
                svf_volume(request),
                request.arrival_seq,
                request.request_id,
            ),
        )


__all__ = ["SvfOraclePolicy", "svf_volume"]
