from math import isfinite

from formal_experiment.policies._ordered_admission import _OrderedAdmissionPolicy
from formal_experiment.policies._service_work import service_work
from formal_experiment.policies.base import PreemptionMode, RequestView, WaitingIndexSpec


# reviewed
def request_cmu_score(
        request: RequestView,
        a_pf: float,
        a_kv: float,
        b: float,
        capacity_tokens: int,
        prefill_chunk_tokens: int,
) -> float:
    """Return the request's cost divided by its estimated service time."""
    return request.cost / service_work(
        request.prompt_tokens,
        request.observed_mean_o,
        request.observed_second_moment_o,
        a_pf, a_kv, b, capacity_tokens, prefill_chunk_tokens,
    )

# reviewed
class CmuPolicy(_OrderedAdmissionPolicy):
    """按 cμ 排序；遇到第一个不能准入的请求就停止。"""

    name = "cmu"
    preemption_mode = PreemptionMode.UPSTREAM

    def __init__(self, parameters, capacity_tokens, prefill_chunk_tokens, trace_metadata) -> None:
        super().__init__(parameters, capacity_tokens, prefill_chunk_tokens, trace_metadata)
        step_model = parameters["step_model"]
        assert all(isfinite(step_model[name]) and step_model[name] > 0 for name in ("a_pf", "a_kv", "b")), "invalid step model"
        self.a_pf = step_model["a_pf"]
        self.a_kv = step_model["a_kv"]
        self.b = step_model["b"]
        self.capacity_tokens = capacity_tokens
        self.prefill_chunk_tokens = prefill_chunk_tokens

    def waiting_index_spec(self):
        # 优先级大的在前；同优先级按到达顺序。
        def priority(request):
            score = request_cmu_score(request, self.a_pf, self.a_kv, self.b,
                                      self.capacity_tokens, self.prefill_chunk_tokens)
            return -score, request.arrival_seq, request.request_id

        return WaitingIndexSpec("priority", priority)

__all__ = ["CmuPolicy", "request_cmu_score"]
