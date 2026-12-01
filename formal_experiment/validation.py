"""Configuration, input binding, completion and token-event validation.

Full log scans run on CPU after policy execution. Calibration still fits its
completed native steps before the next stage can use the new coefficients.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import Any, Mapping, Sequence
from formal_experiment.data_types import ACTIVE_STEP_TIME, REPLAY_CLOCK, EngineConfig, RuntimeContext, TraceRequest
from formal_experiment.utils import (
    hash_json, hash_engine_config, hash_trace_requests, read_trace, read_json, read_jsonl, resolve_log_path,
    hash_file, experiment_path,
)
from formal_experiment.policies import POLICIES


# reviewed
def validate_config(config) -> None:
    """
    加载实验配置时检查以下条件。
    1. task存在且task id不重复，不能使用保留的id "reference"
    2. 如果有policy_group，则对应列表必须非空。
       任务优先用自己的策略列表，否则用所属组的列表。最终列表必须非空、无重复，且策略均已注册。
       如果最终列表包含 WAIT，任务的 workload 必须是 synthetic。
    3. 用 EngineConfig 检查引擎配置
    4. 如果指定 WAIT 的固定迭代时长或自动校准的初始时长，必须为有限正数。
    5. prompt_seed 必须是非负整数，target_rho 必须是有限正数，允许超过 1。
    6. workload 只能是 original 或 synthetic。合成 trace 的 synthetic_seed 必须是非负整数。
    7. 有任务使用 synthetic 时，trace_bin_seconds 和 wait_window_seconds 必须为有限正数。
    """
    tasks = config["tasks"]
    groups = config.get("policy_groups", {})
    # ------------------------------------------------------ #
    assert tasks, "no experiment tasks"
    task_ids = [task["id"] for task in tasks]
    assert len(set(task_ids)) == len(task_ids), "duplicate task ID"
    assert "reference" not in task_ids, "task ID 'reference' is reserved for shared calibration"
    # ------------------------------------------------------ #
    for name, group in groups.items():
        policies = group["policies"]
        assert isinstance(policies, list) and policies, f"expected a nonempty policies list for {name}"
    # ------------------------------------------------------ #
    # 优先检查任务自己的策略。任务没有指定策略时，检查它所属组的策略。
    for task in tasks:
        group_name = task.get("policy_group")
        policies = groups[group_name]["policies"] if group_name is not None else None
        policies = task.get("policies", policies)
        assert isinstance(policies, list) and policies, f"expected a nonempty policies list for {task['id']}"
        assert len(set(policies)) == len(policies), f"duplicate policy: {task['id']}"
        assert all(name in POLICIES for name in policies), f"unknown policy: {task['id']}"
        if "wait_fractional_paced_safe" in policies:
            assert task["workload"] == "synthetic", f"WAIT requires workload=synthetic: {task['id']}"
    # ------------------------------------------------------ #
    # 检查engine相关配置
    EngineConfig(**config["engine"])
    # ------------------------------------------------------ #
    # 检查生成 trace 所需的配置，以及可选的 WAIT 固定时长和校准初值。
    preparation = config["preparation"]
    # ------------------------------------------------------ #
    for key in ("wait_iteration_time_seconds", "wait_initial_iteration_time_seconds"):
        seconds = preparation.get(key)
        if seconds is not None:
            assert (type(seconds) in (int, float) and isfinite(seconds)
                    and seconds > 0), f"preparation.{key} must be a finite positive number"
    # ------------------------------------------------------ #
    assert type(preparation["prompt_seed"]) is int and preparation["prompt_seed"] >= 0, "invalid prompt_seed"
    target_rho = preparation["target_rho"]
    assert (type(target_rho) in (int, float) and isfinite(target_rho) and target_rho > 0), \
        f"invalid target_rho: {target_rho!r}"
    # ------------------------------------------------------ #
    for task in tasks:
        assert task["workload"] in {"original", "synthetic"}, f"invalid workload: {task['id']}"
        if task["workload"] == "synthetic":
            assert type(task["synthetic_seed"]) is int and task["synthetic_seed"] >= 0, "invalid arrival seed"
    # ------------------------------------------------------ #
    # 不生成合成 trace 时，不检查分箱和滑动窗口配置。
    if not any(task["workload"] == "synthetic" for task in tasks):
        return
    # 合成 trace 按分箱时长估算到达率，WAIT 按滑动窗口计算到达率。
    for key in ("trace_bin_seconds", "wait_window_seconds"):
        number = preparation[key]
        assert type(number) in (int, float) and isfinite(number) and number > 0, f"invalid {key}: {number!r}"


# reviewed
def validate_source_trace(root, config, task, *, trace) -> None:
    """校验 read_trace() 读出的单个 source。"""
    from formal_experiment.generate_trace import _raw_source_path, hash_trace_generation_inputs

    trace_metadata, requests = trace
    workload = task["workload"]
    engine_config = EngineConfig(**config["engine"])
    # ------------------------------------------------------ #
    # 1. 按当前原始数据和配置重算生成条件哈希，再和文件头比较。
    # 合成 trace 的生成条件还包含参考校准的 P2 参数。
    # ------------------------------------------------------ #
    root = Path(root).resolve()
    raw_data_hash = hash_file(_raw_source_path(root, task["scenario"]))
    reference_stage = experiment_path(root, "stage_dir", run_id=config["run_id"],
                                      task_id="reference", stage="p2")
    reference_context = RuntimeContext.from_parameters_file(reference_stage / "parameters.json", engine_config)
    expected_inputs_hash = hash_trace_generation_inputs(config, task, raw_data_hash, reference_context)
    assert trace_metadata.get("trace_generation_inputs_hash") == expected_inputs_hash, \
        "source trace generation inputs changed"
    # ------------------------------------------------------ #
    # 2. 文件头的 workload 必须与任务配置一致，请求长度必须符合引擎限制。
    # 总时长必须是有限正数，最后一个请求的到达时间不能超过总时长。
    # ------------------------------------------------------ #
    assert trace_metadata.get("workload") == workload, f"source workload must be {workload}: {task['id']}"
    validate_request_lengths(engine_config, requests)
    duration = float(trace_metadata["duration_seconds"])
    assert isfinite(duration) and duration > 0, "invalid source horizon"
    assert requests[-1].arrival_time <= duration, "arrival exceeds source horizon"
    # ------------------------------------------------------ #
    # 3. 有到达率模型时，核对其哈希。合成 trace 必须有模型，
    # 每个请求的输入和输出长度必须与所属类别一致。
    # ------------------------------------------------------ #
    rate_model = trace_metadata.get("rate_model")
    if rate_model is not None:
        assert trace_metadata.get("rate_model_hash") == hash_json(rate_model), "theoretical rate model hash mismatch"
        assert "wait_window_seconds" in rate_model, "rate model is missing wait_window_seconds"
    if workload == "synthetic":
        assert rate_model is not None, "invalid generated source"
        shapes = {c["class_id"]: (c["prompt_tokens"], c["output_tokens"]) for c in rate_model["classes"]}
        assert all(shapes.get(r.class_id) == (r.prompt_tokens, r.output_tokens) for r in requests), \
            "generated class marks changed"


def validate_run_records(
    run_metadata: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    request_records: Sequence[Mapping[str, Any]],
) -> None:
    """统一检查运行元信息、请求记录和 step 事件的一致性。"""
    trace_metadata = run_metadata["trace_metadata"]
    assert isinstance(run_metadata["vllm_version"], str) and run_metadata["vllm_version"]
    status = run_metadata["status"]
    assert status == "complete" and run_metadata["failure_reason"] is None
    assert 0 <= run_metadata["submitted_request_count"] <= len(request_records)
    assert 0 <= run_metadata["completed_request_count"] <= run_metadata["submitted_request_count"]
    assert run_metadata["policy"] in POLICIES
    assert run_metadata["engine_config_hash"] == hash_json(run_metadata["engine_config"])
    assert len(request_records) == run_metadata["request_count"] == trace_metadata["request_count"]
    assert len(steps) == run_metadata["step_count"]
    assert request_records
    if status == "complete":
        assert steps
    request_ids = {str(row["request_id"]) for row in request_records}
    assert len(request_ids) == len(request_records)
    submitted_ids = {
        str(row["request_id"])
        for row in request_records
        if row["submit_time"] is not None
    }
    assert len(submitted_ids) == run_metadata["submitted_request_count"]
    for row in request_records:
        if row["submit_time"] is None:
            assert row["first_admission_time"] is None
        else:
            assert row["arrival_time"] <= row["submit_time"]
            if row["first_admission_time"] is not None:
                assert row["submit_time"] <= row["first_admission_time"]
    finished_rows = {
        str(row["request_id"])
        for row in request_records
        if row["finish_time"] is not None
    }
    assert len(finished_rows) == run_metadata["completed_request_count"]
    assert run_metadata["unfinished_request_count"] == len(request_records) - len(finished_rows)
    if status == "complete":
        assert finished_rows == request_ids
    requests_hash = hash_trace_requests(
        TraceRequest(
            request_id=str(row["request_id"]),
            arrival_time=float(row["arrival_time"]),
            prompt_tokens=int(row["prompt_tokens"]),
            output_tokens=int(row["output_tokens"]),
            observed_mean_o=row.get("observed_mean_o"),
            observed_second_moment_o=row.get("observed_second_moment_o"),
            cost=float(row["cost"]),
            prompt_seed=int(row["prompt_seed"]),
            class_id=(
                str(row["class_id"])
                if row.get("class_id") is not None
                else None
            ),
        )
        for row in request_records
    )
    assert requests_hash == trace_metadata["trace_requests_hash"], "trace request hash mismatch"
    assert all(
        0 <= row["generated_tokens"] <= row["output_tokens"] for row in request_records
    )
    completed_rows = [row for row in request_records if row["finish_time"] is not None]
    assert all(
        row["arrival_time"]
        <= row["first_admission_time"]
        <= row["first_output_time"]
        <= row["finish_time"]
        for row in completed_rows
    )
    if status == "complete":
        assert all(
            row["generated_tokens"] == row["output_tokens"] for row in request_records
        )
    validate_step_records(run_metadata, steps, request_records)



@dataclass(slots=True)
class _RequestProgress:
    prompt: int
    output: int
    cost: float
    computed: int = 0
    generated: int = 0
    phase: str = "unsubmitted"
    first_admission: float | None = None
    first_output: float | None = None
    finish: float | None = None
    preemptions: int = 0
    readmissions: int = 0


class _CompensatedSum:
    """Neumaier summation avoids drift as requests enter and leave waiting."""

    def __init__(self) -> None:
        self.total = 0.0
        self.correction = 0.0

    def add(self, value: float) -> None:
        updated = self.total + value
        if abs(self.total) >= abs(value):
            self.correction += (self.total - updated) + value
        else:
            self.correction += (value - updated) + self.total
        self.total = updated

    def value(self) -> float:
        return self.total + self.correction


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    assert type(value) is int and value >= minimum, f"{label}: expected integer >= {minimum}"
    return value


def _number(value: Any, label: str) -> float:
    assert not isinstance(value, bool) and isinstance(value, (int, float)), f"{label}: expected finite number"
    number = float(value)
    assert isfinite(number), f"{label}: expected finite number"
    return number


def _optional_time_matches(actual: Any, expected: float | None, label: str) -> None:
    if expected is None:
        assert actual is None, f"{label}: expected None, got {actual!r}"
    else:
        # Request times and step boundaries originate from the same value and
        # JSON conversion, so no clock-estimation tolerance is required here.
        assert _number(actual, label) == expected, f"{label}: expected {expected!r}, got {actual!r}"


def _event_ids(row: Mapping[str, Any], name: str, known: Mapping[str, Any], label: str) -> set[str]:
    raw = row[name]
    assert isinstance(raw, (list, tuple)), f"{label} {name}: expected list"
    assert all(isinstance(rid, str) and rid in known for rid in raw), f"{label} {name}: unknown request id"
    ids = set(raw)
    assert len(ids) == len(raw), f"{label} {name}: duplicate request id"
    return ids


def validate_step_records(
    run_metadata: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reconstruct one lifecycle to check tokens, events, clocks and capacity.

    Run-plan/provenance and policy-decision validation remain the caller's
    responsibility. This helper also accepts an interrupted partial replay
    with status='failed'; request counters must match the steps actually saved.
    It does not infer physical allocated-block usage from n_kv: n_kv counts
    scheduled context tokens and excludes paused resident context.
    """
    config = run_metadata["engine_config"]
    assert isinstance(config, Mapping), "engine_config: expected mapping"
    for name in ("enable_prefix_caching", "async_scheduling", "is_encoder_decoder", "is_encoder_only"):
        assert not config.get(name, False), f"token reconstruction does not support {name}"
    for name in ("speculative_config", "kv_transfer_config", "pooler_config"):
        assert config.get(name) is None, f"token reconstruction does not support {name}"
    assert config.get("stream_interval", 1) == 1, "token reconstruction requires stream_interval=1"
    max_tokens = _integer(config["max_num_batched_tokens"], "max_num_batched_tokens", minimum=1)
    max_seqs = _integer(config["max_num_seqs"], "max_num_seqs", minimum=1)
    max_model_len = _integer(config["max_model_len"], "max_model_len", minimum=2)
    if config.get("max_num_scheduled_tokens") is not None:
        max_tokens = min(max_tokens, _integer(config["max_num_scheduled_tokens"], "max_num_scheduled_tokens", minimum=1))

    progress: dict[str, _RequestProgress] = {}
    clock = run_metadata.get("clock")
    submissions: list[tuple[float, str, float]] = []
    for request in requests:
        rid = request["request_id"]
        assert isinstance(rid, str) and bool(rid) and rid not in progress, "duplicate/invalid request_id"
        prompt = _integer(request["prompt_tokens"], f"{rid} prompt_tokens", minimum=1)
        output = _integer(request["output_tokens"], f"{rid} output_tokens", minimum=1)
        assert prompt + output <= max_model_len, f"{rid}: request exceeds max_model_len"
        cost = _number(request["cost"], f"{rid} cost")
        assert cost > 0.0, f"{rid}: cost must be positive"
        progress[rid] = _RequestProgress(prompt, output, cost)
        if request["submit_time"] is not None:
            submit = _number(request["submit_time"], f"{rid} submit_time")
            arrival = _number(request["arrival_time"], f"{rid} arrival_time")
            assert 0.0 <= arrival <= submit, f"{rid}: submit precedes arrival"
            enqueue = _number(request["enqueue_time_seconds"], f"{rid} enqueue") if clock == REPLAY_CLOCK else 0.0
            assert enqueue >= 0
            submissions.append((submit, rid, enqueue))
    submissions.sort()
    submission_cursor = 0
    running_count = waiting_count = 0
    waiting_cost = _CompensatedSum()
    total_scheduled = 0
    reconstructed_output = 0
    previous_end = 0.0
    previous_finished: set[str] = set()
    capacities: set[int] = set()

    for index, row in enumerate(steps):
        label = f"step {index}"
        assert _integer(row["step_id"], label + " id") == index, f"{label}: nonconsecutive step_id"
        start = _number(row["step_start_time"], label + " start")
        end = _number(row["step_end_time"], label + " end")
        assert previous_end <= start <= end, f"{label}: nonmonotone step times"
        if clock in ("full_cycle", REPLAY_CLOCK):
            assert start == previous_end
        previous_end = end
        step_time = float(row["execution_time_seconds"])
        raw_time = float(row["raw_step_time_seconds"])
        scheduler_time = float(row["scheduler_time_seconds"])
        assert all(isfinite(value) for value in (raw_time, scheduler_time, step_time))
        assert raw_time > scheduler_time >= 0.0 and step_time > 0.0
        assert isclose(raw_time - scheduler_time, step_time, rel_tol=1e-9, abs_tol=1e-12)
        if clock == REPLAY_CLOCK:
            idle = _number(row["idle_advance_seconds"], label + " idle")
            enqueue = _number(row["enqueue_time_seconds"], label + " enqueue")
            check = _number(row["schedulable_check_seconds"], label + " successful check")
            missed = _number(row["unschedulable_check_seconds"], label + " unsuccessful checks")
            active = _number(row[ACTIVE_STEP_TIME], label + " active step")
            assert min(idle, enqueue, check, missed) >= 0.0
            assert isclose(active, check + raw_time, rel_tol=1e-9, abs_tol=1e-12)
            admission = row["admission_time"]
            assert isclose(end - admission, active, rel_tol=1e-9, abs_tol=1e-9)
            cycle = enqueue + missed + active
        elif clock == "full_cycle":
            cycle = row["cycle_time_seconds"]
            idle = row["idle_advance_seconds"]
            admission = row["admission_time"]
            assert cycle >= raw_time and idle >= 0.0
        else:
            cycle, idle, admission = step_time, 0.0, start
        assert start <= admission <= end and cycle > 0
        assert abs(end - start - idle - cycle) <= 1e-9 * max(1.0, cycle)
        assert isinstance(row["usable_kv_blocks"], int) and row["usable_kv_blocks"] > 0
        capacities.add(row["usable_kv_blocks"])
        assert 0.0 <= row["kv_usage_before_execute"] <= 1.0
        # Scheduler completion notifications refer to the previous engine step.
        assert set(map(str, row["scheduler_finished_request_ids"])) == previous_finished
        submitted_enqueue = 0.0
        while submission_cursor < len(submissions) and submissions[submission_cursor][0] <= admission:
            _, rid, request_enqueue = submissions[submission_cursor]
            submitted_enqueue += request_enqueue
            state = progress[rid]
            assert state.phase == "unsubmitted", f"{label} {rid}: duplicate submission"
            state.phase = "waiting_fresh"
            waiting_count += 1
            waiting_cost.add(state.cost)
            submission_cursor += 1
        if clock == REPLAY_CLOCK:
            assert isclose(enqueue, submitted_enqueue, rel_tol=1e-9, abs_tol=1e-12), f"{label}: enqueue sum mismatch"

        admitted = _event_ids(row, "admitted_request_ids", progress, label)
        readmitted = _event_ids(row, "readmitted_request_ids", progress, label)
        preempted = _event_ids(row, "preempted_request_ids", progress, label)
        paused = _event_ids(row, "paused_request_ids", progress, label)
        finished = _event_ids(row, "finished_request_ids", progress, label)
        scheduled = row["scheduled_tokens_by_request"]
        assert isinstance(scheduled, Mapping), f"{label}: scheduled tokens must be a mapping"
        assert all(isinstance(rid, str) and rid in progress for rid in scheduled), f"{label}: unknown scheduled request"
        assert not admitted & readmitted, f"{label}: fresh admission overlaps readmission"
        assert not preempted & (set(scheduled) | admitted | readmitted | paused), \
            f"{label}: preempted request executes or is readmitted in same step"
        assert not paused & (set(scheduled) | admitted | readmitted), \
            f"{label}: paused request executes or is admitted in same step"
        assert admitted | readmitted <= set(scheduled), f"{label}: admission has no scheduled tokens"

        for rid in preempted:
            state = progress[rid]
            assert state.phase == "running", f"{label} {rid}: preemption of nonresident"
            # Sync recomputation keeps already emitted output IDs but discards
            # computed KV, including a partly completed initial prefill.
            state.computed = 0
            state.phase = "waiting_preempted"
            state.preemptions += 1
            running_count -= 1
            waiting_count += 1
            waiting_cost.add(state.cost)
        for ids, expected_phase in ((admitted, "waiting_fresh"), (readmitted, "waiting_preempted")):
            for rid in ids:
                state = progress[rid]
                assert state.phase == expected_phase, f"{label} {rid}: invalid admission phase {state.phase}"
                state.phase = "running"
                running_count += 1
                waiting_count -= 1
                waiting_cost.add(-state.cost)
                if expected_phase == "waiting_fresh":
                    state.first_admission = admission
                else:
                    state.readmissions += 1
        assert all(progress[rid].phase == "running" for rid in paused), f"{label}: paused request is not resident"
        assert running_count <= max_seqs, f"{label}: sequence budget exceeded ({running_count}>{max_seqs})"
        assert _integer(row["running_count"], label + " running_count") == running_count, \
            f"{label}: running_count mismatch"
        assert _integer(row["waiting_count"], label + " waiting_count") == waiting_count, \
            f"{label}: waiting_count mismatch"
        logged_cost = _number(row["waiting_cost"], label + " waiting_cost")
        expected_cost = waiting_cost.value()
        assert isclose(logged_cost, expected_cost, rel_tol=1e-9, abs_tol=1e-8), \
            f"{label}: waiting_cost mismatch ({logged_cost!r} != {expected_cost!r})"

        scheduled_total = 0
        expected_prefill = expected_kv = 0
        expected_finished: set[str] = set()
        for rid, value in scheduled.items():
            count = _integer(value, f"{label} {rid} scheduled_tokens", minimum=1)
            scheduled_total += count
            state = progress[rid]
            assert state.phase == "running", f"{label} {rid}: scheduled nonresident"
            known_tokens = state.prompt + state.generated
            before = state.computed
            after = before + count
            assert after <= known_tokens, f"{label} {rid}: scheduled beyond known token prefix ({after}>{known_tokens})"
            assert after < max_model_len, f"{label} {rid}: computed prefix leaves no output position"
            if state.generated > 0 and before < known_tokens - 1:
                expected_prefill += count
            else:
                expected_prefill += max(0, min(after, state.prompt) - before)
            expected_kv += after
            state.computed = after
            # A partially recomputed prefix produces no new output. Catching
            # the entire known prefix yields exactly one next output token.
            if after == known_tokens:
                state.generated += 1
                reconstructed_output += 1
                if state.first_output is None:
                    state.first_output = end
                assert state.generated <= state.output, f"{label} {rid}: generated beyond output limit"
                if state.generated == state.output:
                    expected_finished.add(rid)
                    state.finish = end
        assert scheduled_total <= max_tokens, f"{label}: token budget exceeded ({scheduled_total}>{max_tokens})"
        assert _integer(row["n_prefill"], label + " n_prefill") == expected_prefill, \
            f"{label}: n_prefill mismatch (logged {row['n_prefill']!r}, reconstructed {expected_prefill})"
        assert _integer(row["n_kv"], label + " n_kv") == expected_kv, \
            f"{label}: n_kv mismatch (logged {row['n_kv']!r}, reconstructed {expected_kv})"
        assert finished == expected_finished, \
            f"{label}: finished ids mismatch (logged {sorted(finished)}, reconstructed {sorted(expected_finished)})"
        for rid in expected_finished:
            progress[rid].phase = "finished"
            running_count -= 1
        total_scheduled += scheduled_total
        previous_finished = finished

    assert len(capacities) <= 1
    if run_metadata["status"] == "complete":
        assert running_count == waiting_count == 0
        assert submission_cursor == len(submissions)
    for request in requests:
        rid = request["request_id"]
        state = progress[rid]
        assert request["preemption_count"] == state.preemptions
        assert request["readmission_count"] == state.readmissions
        assert _integer(request["generated_tokens"], f"{rid} generated_tokens") == state.generated, \
            f"{rid}: generated_tokens mismatch (logged {request['generated_tokens']!r}, reconstructed {state.generated})"
        _optional_time_matches(request["first_admission_time"], state.first_admission, f"{rid} first_admission_time")
        _optional_time_matches(request["first_output_time"], state.first_output, f"{rid} first_output_time")
        _optional_time_matches(request["finish_time"], state.finish, f"{rid} finish_time")
        if state.finish is not None and "finish_reason" in request:
            assert request["finish_reason"] == "length", f"{rid}: unexpected finish_reason for fixed-length replay"
        if run_metadata["status"] == "complete":
            assert state.phase == "finished", f"{rid}: incomplete request in complete replay"
    return {
        "scope": "synchronous_text_no_prefix_cache_no_speculation_fixed_length_delta_output_v1",
        "steps": len(steps),
        "requests": len(requests),
        "scheduled_tokens": total_scheduled,
        "generated_tokens": reconstructed_output,
        "physical_block_usage_checked": False,
        "policy_order_or_protection_checked": False,
    }



def validate_parameters_binding(run_metadata: Mapping[str, Any], parameters) -> None:
    assert run_metadata.get("parameters_hash") == hash_json(parameters), "parameters hash mismatch"

# reviewed
def validate_request_lengths(engine_config: EngineConfig, requests: Sequence[TraceRequest]) -> None:
    """
    检查实际长度和预测长度是否满足本次引擎的 token 预算。
    1. 检查 prefill_chunk_tokens 是否小于 max_num_batched_tokens
    2. 检查 prompt_tokens + output_tokens 是否小于 max_model_len
    3. 检查 observed_mean_o 是否小于 max_model_len
    """
    assert all(min(request.prompt_tokens, engine_config.prefill_chunk_tokens) <= engine_config.max_num_batched_tokens
               for request in requests), "a fixed prefill chunk exceeds the batch token budget"
    assert all(request.prompt_tokens + request.output_tokens <= engine_config.max_model_len
               for request in requests), "trace contains a request above max_model_len"
    assert all(request.observed_mean_o is None
               or request.prompt_tokens + request.observed_mean_o <= engine_config.max_model_len
               for request in requests), "observed s+o exceeds max_model_len"


def validate_evaluation_inputs(engine_config: EngineConfig, parameters: Mapping[str, Any],
                               trace_metadata: Mapping[str, Any], requests: Sequence[TraceRequest]) -> None:
    """创建引擎前检查 trace 的配置、参数绑定和请求长度。"""
    assert trace_metadata.get("engine_config_hash") == hash_engine_config(engine_config), "trace engine config hash mismatch"
    validate_parameters_binding(trace_metadata, parameters)
    validate_request_lengths(engine_config, requests)


def validate_physical_runtime(run_metadata: Mapping[str, Any], engine_config) -> None:
    if run_metadata["status"] != "complete" or run_metadata["engine_config"] != engine_config:
        raise ValueError("physical runtime changed")
    if run_metadata["block_size"] != engine_config["block_size"]:
        raise ValueError("runtime block_size changed")
    if engine_config.get("num_gpu_blocks_override") is not None:
        assert run_metadata["usable_kv_blocks"] == engine_config["num_gpu_blocks_override"] - 1, "runtime KV allocation changed"


def read_completed_run(policy_records_dir, trace_path=None, parameters_path=None, engine_config=None, policy_name=None, full=False):
    """Check execution completion; scan step events only when explicitly requested."""
    policy_records_dir = Path(policy_records_dir)
    run_metadata = read_json(policy_records_dir / "run_meta.json")
    assert isinstance(run_metadata, dict), "run metadata must be an object"
    if not (run_metadata["status"] == "complete" and run_metadata["failure_reason"] is None):
        raise ValueError("run is not complete")
    assert run_metadata.get("policy_terminal_state_errors") == [], "unclean policy terminal state"
    if policy_name is not None:
        assert run_metadata["policy"] == policy_name, "wrong policy result"
    if parameters_path is not None:
        parameters = read_json(parameters_path)
        assert isinstance(parameters, dict), "parameters must be an object"
        validate_parameters_binding(run_metadata, parameters)
    if engine_config is not None:
        validate_physical_runtime(run_metadata, engine_config)
    trace_metadata = run_metadata["trace_metadata"]
    if trace_path is not None:
        current_trace_metadata, _ = read_trace(trace_path)
        assert trace_metadata == current_trace_metadata, "run input differs from the saved stage trace"
    for key in ("request_count", "submitted_request_count", "completed_request_count"):
        assert run_metadata[key] == trace_metadata["request_count"] and run_metadata[key] > 0, "incomplete request count"
    if run_metadata["unfinished_request_count"] != 0:
        raise ValueError("unfinished requests")
    for name in ("steps.jsonl", "requests.jsonl"):
        path = resolve_log_path(policy_records_dir / name)
        if not (path.is_file() and path.stat().st_size > 0):
            raise ValueError(f"missing or empty log: {name}")
    if full:
        validate_run_records(run_metadata, read_jsonl(resolve_log_path(policy_records_dir / "steps.jsonl")),
                       read_jsonl(resolve_log_path(policy_records_dir / "requests.jsonl")))
    return run_metadata


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Check complete request and step logs")
    parser.add_argument("policy_records_dir", type=Path)
    args = parser.parse_args()
    read_completed_run(args.policy_records_dir, full=True)
    print("Request and step checks passed")


if __name__ == "__main__":
    main()
