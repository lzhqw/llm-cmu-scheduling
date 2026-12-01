from __future__ import annotations

from formal_experiment.policies.base import Policy
from formal_experiment.policies.cmu import CmuPolicy
from formal_experiment.policies.rate_limited_admission import RateLimitedAdmissionPolicy
from formal_experiment.policies.mc_sf_oracle import McSfOraclePolicy
from formal_experiment.policies.svf_oracle import SvfOraclePolicy, svf_volume
from formal_experiment.policies.vllm_default import VllmDefaultPolicy
from formal_experiment.policies.wait_fractional_paced_safe import (
    FractionalPacedWaitConfig,
    FractionalPacedWaitSafePolicy,
    resolve_fractional_wait_config,
)


# One public registry is the source of truth. A run plan chooses a subset of
# these names; no second "formal" registry is maintained.
POLICIES: dict[str, type[Policy]] = {
    "vllm_default": VllmDefaultPolicy,
    "svf_oracle": SvfOraclePolicy,
    "mc_sf_oracle": McSfOraclePolicy,
    "cmu": CmuPolicy,
    "rate_limited_admission": RateLimitedAdmissionPolicy,
    "wait_fractional_paced_safe": FractionalPacedWaitSafePolicy,
}


def get_policy(policy_name, parameters, engine_config, block_size, usable_kv_blocks, trace_metadata) -> Policy:
    """完整参数交给策略读取；实际容量和分块大小来自本轮引擎。"""
    assert block_size > 0 and usable_kv_blocks > 0
    return POLICIES[policy_name](parameters=parameters,
                          capacity_tokens=block_size * usable_kv_blocks,
                          prefill_chunk_tokens=engine_config.prefill_chunk_tokens,
                          trace_metadata=trace_metadata)


__all__ = [
    "CmuPolicy",
    "FractionalPacedWaitConfig",
    "FractionalPacedWaitSafePolicy",
    "McSfOraclePolicy",
    "POLICIES",
    "SvfOraclePolicy",
    "get_policy",
    "resolve_fractional_wait_config",
    "svf_volume",
]
