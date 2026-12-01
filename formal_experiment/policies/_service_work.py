from __future__ import annotations

from math import ceil

# reviewed
def tilde_m(
    prompt_tokens: int,
    mean_o: float,
    second_moment_o: float,
    prefill_chunk_tokens: int,
) -> float:
    """由输出长度的两个矩计算期望累计 KV 工作量。"""
    prefill_steps = ceil(prompt_tokens / prefill_chunk_tokens)
    return (
        prefill_chunk_tokens * prefill_steps * (prefill_steps - 1) // 2
        + mean_o * prompt_tokens
        + (second_moment_o - mean_o) / 2
    )


# reviewed
def service_work(
    prompt_tokens: int,
    mean_o: float,
    second_moment_o: float,
    a_pf: float,
    a_kv: float,
    b: float,
    capacity_tokens: int,
    prefill_chunk_tokens: int,
) -> float:
    """统一由两个矩计算期望工作量；已知长度时传 O、O²。"""
    return a_pf * prompt_tokens + (a_kv + b / capacity_tokens) * tilde_m(
        prompt_tokens=prompt_tokens,
        mean_o=mean_o,
        second_moment_o=second_moment_o,
        prefill_chunk_tokens=prefill_chunk_tokens,
    )


__all__ = ["service_work", "tilde_m"]
