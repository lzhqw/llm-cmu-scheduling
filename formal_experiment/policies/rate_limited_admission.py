"""Aggregate fractional FCFS admission-rate approximation, with expiring quotas.

This is not class-proportional allocation or a no-eviction guarantee. Native
resource limits, partial prefill, resident scheduling, and preemption remain.
"""
from decimal import Decimal, ROUND_HALF_UP
from itertools import islice
from math import ceil, floor, fsum, isclose, isfinite, ulp

from formal_experiment.policies.base import Policy, PreemptionMode, StepPlan

PHASE_SCALE = 10**12


def equilibrium_admission_rate(capacity_tokens, classes, prefill_chunk_tokens=32768):
    """Return M/E[C] for (probability, prompt length, E[O], E[O²]) rows.

    末块及输出仍使用原来的 o * (s + (o+1)/2) 近似；此前各 prefill
    块再增加 C + 2C + ... + (ceil(s/C)-1)C 的 KV 占用。
    The aggregate phase scheduler rounds only to its fixed-point resolution.
    """
    if isinstance(capacity_tokens, bool) or not isfinite(capacity_tokens) or capacity_tokens <= 0:
        raise ValueError("capacity_tokens must be positive and finite")
    rows = list(classes)
    if not rows or any(isinstance(p, bool) or not isfinite(p) or p < 0
                       or type(s) is not int or s <= 0 or not isfinite(m1) or m1 < 1
                       or not isfinite(m2) or m2 < m1 * m1
                       for p, s, m1, m2 in rows):
        raise ValueError("classes require nonnegative probabilities, positive prompts and valid output moments")
    if not isclose(fsum(p for p, _, _, _ in rows), 1., rel_tol=0., abs_tol=1e-10):
        raise ValueError("class probabilities must sum to one")
    return capacity_tokens / fsum(
        p * (s * m1 + (m2 + m1) / 2
             + prefill_chunk_tokens * ceil(s / prefill_chunk_tokens) * (ceil(s / prefill_chunk_tokens) - 1) / 2)
        for p, s, m1, m2 in rows)


def prepare_rate_limited_parameters(requests, runtime_context):
    classes = [(1 / len(requests), r.prompt_tokens, r.observed_mean_o, r.observed_second_moment_o)
               for r in requests]
    rate = RateLimitedAdmissionPolicy.rate_multiplier * equilibrium_admission_rate(
        runtime_context.capacity_tokens, classes, runtime_context.engine_config.prefill_chunk_tokens)
    return {"admissions_per_step": rate,
            "idle_iteration_seconds": RateLimitedAdmissionPolicy.idle_iteration_seconds}


class RateLimitedAdmissionPolicy(Policy):
    name = "rate_limited_admission"
    preemption_mode = PreemptionMode.UPSTREAM
    idle_iteration_seconds = .01
    rate_multiplier = 1.0

    def __init__(self, parameters, capacity_tokens, prefill_chunk_tokens, trace_metadata):
        policy_parameters = parameters["policies"][self.name]
        for name in ("admissions_per_step", "idle_iteration_seconds"):
            value = policy_parameters[name]
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        rate = policy_parameters["admissions_per_step"]
        rate_units = int((Decimal(str(rate)) * PHASE_SCALE).to_integral_value(rounding=ROUND_HALF_UP))
        if rate_units <= 0:
            raise ValueError("admission rate is below the fixed-point resolution")
        self.admissions_per_step = rate
        self.idle_iteration_seconds = policy_parameters["idle_iteration_seconds"]
        self._rate_units = rate_units
        self._phase = 0
        self._steps = self._total_admissions = self._quota_hit_steps = 0
        self._unused_quota_expired = self._idle_quota_expired = self._idle_ticks = 0
        self._idle_remainder_seconds = self._idle_duration_seconds = 0.

    def _prospective(self):
        return divmod(self._phase + self._rate_units, PHASE_SCALE)

    def decide(self, view):
        quota, _ = self._prospective()
        return StepPlan(tuple(r.request_id for r in islice(view.waiting.iter_fcfs(), min(quota, len(view.waiting)))))

    def check_and_commit_step(self, view, plan, outcome):
        quota, next_phase = self._prospective()
        actual = outcome.admitted_request_ids + outcome.readmitted_request_ids
        if (plan.admission_order is None or len(plan.admission_order) > quota
                or len(actual) > quota or len(set(actual)) != len(actual)
                or not set(actual).issubset(plan.admission_order)):
            raise AssertionError("native admissions/readmissions exceeded the selected fractional quota")
        # Commit one native tick only after an outcome. Unused integer quota expires.
        self._phase = next_phase
        self._steps += 1
        self._total_admissions += len(actual)
        self._quota_hit_steps += quota > 0 and len(actual) == quota
        self._unused_quota_expired += quota - len(actual)

    def next_idle_duration(self, view):
        quota, _ = self._prospective()
        if view.running or not len(view.waiting) or quota:
            return None
        ticks = (PHASE_SCALE - self._phase + self._rate_units - 1) // self._rate_units - 1
        return ticks * self.idle_iteration_seconds - self._idle_remainder_seconds

    def advance_idle(self, duration_seconds):
        if not isfinite(duration_seconds) or duration_seconds < 0:
            raise ValueError("idle duration must be nonnegative and finite")
        if duration_seconds == 0:
            return
        elapsed = self._idle_remainder_seconds + duration_seconds
        ticks = floor(elapsed / self.idle_iteration_seconds)
        remainder = elapsed - ticks * self.idle_iteration_seconds
        # Same boundary handling as WAIT: interrupted float intervals must not spin.
        tolerance = max(4 * ulp(elapsed), self.idle_iteration_seconds * 1e-12)
        if self.idle_iteration_seconds - remainder <= tolerance:
            ticks += 1
            remainder = 0.
        expired, self._phase = divmod(self._phase + ticks * self._rate_units, PHASE_SCALE)
        self._idle_quota_expired += expired
        self._idle_ticks += ticks
        self._idle_remainder_seconds = max(0., remainder)
        self._idle_duration_seconds += duration_seconds

    def ledger(self):
        return {"rate_units": self._rate_units,
                "phase_scale": PHASE_SCALE, "phase_units": self._phase,
                "effective_admissions_per_step": self._rate_units / PHASE_SCALE,
                "idle_iteration_seconds": self.idle_iteration_seconds,
                "validated_steps": self._steps, "actual_admissions_including_readmissions": self._total_admissions,
                "actual_quota_hit_steps": self._quota_hit_steps,
                "unused_native_quota_expired": self._unused_quota_expired,
                "idle_quota_expired": self._idle_quota_expired, "idle_ticks": self._idle_ticks,
                "idle_duration_seconds": self._idle_duration_seconds,
                "idle_remainder_seconds": self._idle_remainder_seconds}
