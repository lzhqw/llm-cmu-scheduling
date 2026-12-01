"""Calibration windows, step-time fits and arrival-rate scaling."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from math import fsum, isclose, isfinite

import numpy as np

from formal_experiment.policies._service_work import service_work
from formal_experiment.data_types import ACTIVE_STEP_TIME, RunState, TraceMetadata

RHO_RELATIVE_TOLERANCE = 0.02
WINDOWS_SECONDS = {"p0": 300.0, "p1": 900.0, "p2": 900.0}
# 所有阶段都要求足够的测试样本和合格的拟合条件数。
MIN_TEST_ROWS = 100
MAX_CONDITION = 1e8
# 仅 P1/P2 检查整个测试集的误差。
MAX_ABS_BIAS = 0.10
MAX_NRMSE = 0.30
WAIT_CALIBRATION_SECONDS = 90.
WAIT_WARMUP_SECONDS = 30.
WAIT_RELATIVE_TOLERANCE = .05
WAIT_MAX_ATTEMPTS = 8
COLUMNS = (
    "num_prefill_token",
    "num_kv_token",
    ACTIVE_STEP_TIME,
    "original_retained_index",
)


# reviewed
def feature_rows(steps, native=False):
    """Validate logged features and retain every step after the 32-step warmup."""
    # ------------------------------------------------------ #
    # 1. 检查step序号是否连续
    # 2. 检查step的scheduled_tokens_by_request是否为正整数
    # 3. 检查step的execution_time_seconds、raw_step_time_seconds、scheduler_time_seconds是否为有限正数
    # 4. 检查step的execution_time_seconds是否等于raw_step_time_seconds - scheduler_time_seconds
    # 5. 如果native为True，即使用vllm default，则检查step的in_step_policy_decide_time_seconds是否为0
    # 6. 检查step的n_prefill和n_kv是否为非负数
    # 7. 跳过前32个step，返回后续step的特征
    # ------------------------------------------------------ #
    result = []
    for expected_id, step in enumerate(steps):
        assert step["step_id"] == expected_id, "step IDs must be contiguous from zero"
        # e.g. "scheduled_tokens_by_request": {"A": 128, "B": 1},
        scheduled = step["scheduled_tokens_by_request"]
        assert all(isinstance(v, int) and v > 0 for v in scheduled.values()), "invalid scheduled tokens"
        actual, raw, scheduler = (float(step[k]) for k in
                                  ("execution_time_seconds", "raw_step_time_seconds", "scheduler_time_seconds"))
        if not (all(isfinite(v) for v in (actual, raw, scheduler)) and actual > 0 and scheduler >= 0):
            raise ValueError("invalid step clock")
        assert isclose(actual, raw - scheduler, rel_tol=1e-9, abs_tol=1e-12), "step clock mismatch"
        assert not native or step["in_step_policy_decide_time_seconds"] == 0, \
            "native run has nonzero Policy.decide time"
        assert step["n_prefill"] >= 0 and step["n_kv"] >= 0, "negative features"
        active = float(step[ACTIVE_STEP_TIME])
        check = float(step["schedulable_check_seconds"])
        assert isfinite(active) and check >= 0 and isclose(active, raw + check, rel_tol=1e-9, abs_tol=1e-12), \
            "active step time differs from successful check plus engine step"
        if expected_id >= 32:
            result.append([step["n_prefill"], step["n_kv"], active, expected_id - 32])
    return np.asarray(result, dtype=float).reshape((-1, len(COLUMNS)))  # shape: (n_steps, 4)


class FitGateError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("; ".join(report["failures"]))


# reviewed
def fit_step_model(rows, stage="p1"):
    # ------------------------------------------------------ #
    # 1. 检查rows是否valid
    # ------------------------------------------------------ #
    assert stage in {"p0", "p1", "p2"}, "unknown calibration stage"
    rows = np.asarray(rows, dtype=float)
    assert rows.ndim == 2 and rows.shape[1] == len(COLUMNS), "calibration feature schema mismatch"
    if not (np.isfinite(rows).all() and np.all(rows[:, 2] > 0)):
        raise ValueError("nonfinite calibration features")
    # ------------------------------------------------------ #
    # 2. 划分训练集和测试集，256个step为一个block，每5个block的最后一个block作为测试集，其他作为训练集
    # ------------------------------------------------------ #
    test_mask = (rows[:, 3].astype(int) // 256) % 5 == 4
    X = np.column_stack([rows[:, 0], rows[:, 1], np.ones(len(rows))])
    X_train, X_test = X[~test_mask], X[test_mask]
    y_train, y_test = rows[~test_mask, 2], rows[test_mask, 2]
    if len(y_test) < MIN_TEST_ROWS:
        raise ValueError("insufficient test rows")
    # ------------------------------------------------------ #
    # 3. 拟合线性模型
    # ------------------------------------------------------ #
    failures = []
    # 使用标准化的X_train进行最小二乘拟合，以避免数值不稳定
    feature_scale = np.maximum(np.std(X_train, axis=0), 1.)
    beta, _, rank, singular = np.linalg.lstsq(X_train / feature_scale, y_train, rcond=None)
    beta /= feature_scale
    # ------------------------------------------------------ #
    # 4. 检查拟合结果是否满足条件
    # ------------------------------------------------------ #
    # 满秩
    if rank != X_train.shape[1]:
        failures.append("step model fit rank deficient")
    # 三个系数都必须有限且大于 0。
    if not (np.isfinite(beta).all() and np.all(beta > 0)):
        failures.append("step model fit has nonphysical coefficients; no fallback")
    # 条件数不能过大
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    if condition is None or condition > MAX_CONDITION:
        failures.append("step model fit ill-conditioned")
    # ------------------------------------------------------ #
    # 5. 计算bias和nrmse，检查是否符合质量要求
    # ------------------------------------------------------ #
    test_residuals = X_test @ beta - y_test
    test_errors = {
        "n": len(y_test),
        "bias": float(test_residuals.sum() / y_test.sum()),
        "nrmse": float(np.sqrt(np.mean(test_residuals ** 2)) / y_test.mean()),
    }
    if stage != "p0" and (abs(test_errors["bias"]) > MAX_ABS_BIAS
                          or test_errors["nrmse"] > MAX_NRMSE):
        failures.append("step model test quality gate failed")
    # ------------------------------------------------------ #
    # 6. 生成拟合报告
    # ------------------------------------------------------ #
    names = ("a_pf", "a_kv", "b")
    report = {
        "stage": stage,
        "coefficients": dict(zip(names, map(float, beta))),
        "rank": int(rank),
        "solver": "ordinary_least_squares",
        "condition": condition,
        "test_errors": test_errors,
        "num_train": len(y_train),
        "num_test": len(y_test),
        "gates": {
            "min_test_rows": MIN_TEST_ROWS,
            "max_condition": MAX_CONDITION,
            "max_abs_bias": MAX_ABS_BIAS,
            "max_nrmse": MAX_NRMSE,
        },
        "startup_steps_excluded": 32,
        "split": "Every fifth block of 256 post-warmup steps goes to the test set. "
                 "The coefficients are fitted on the training set.",
        "retained_rows": len(rows),
    }
    if failures:
        raise FitGateError({**report, "status": "failed", "failures": failures})
    return report


def prepare_policy_parameters(policy_names, requests, runtime_context):
    """用已加载的请求准备最终策略参数；WAIT 另行进行 GPU 时长校准。"""
    from formal_experiment.policies.rate_limited_admission import prepare_rate_limited_parameters

    policy_parameters = {}
    if "rate_limited_admission" in policy_names:
        policy_parameters["rate_limited_admission"] = prepare_rate_limited_parameters(requests, runtime_context)
    return policy_parameters


# reviewed
def validate_reference_parameters(root, config):
    """
    在复用reference_prameters的时候，检查：
    1. reference model 与其拟合报告一致
    2. reference model 的系数都是有限正数
    3. reference engine config 的哈希值与拟合报告一致
    4. reference dataset 与拟合报告一致
    5. reference P1 记录的目标负载与当前配置一致
    """
    from formal_experiment.data_types import EngineConfig
    from formal_experiment.utils import experiment_path, hash_engine_config, read_json

    stage_dir = experiment_path(root, name="stage_dir", run_id=config["run_id"], task_id="reference", stage="p2")
    parameters = read_json(stage_dir / "parameters.json")
    report = read_json(stage_dir / "calibration.json")
    assert report.get("fit_target") == ACTIVE_STEP_TIME, "reference uses a different step clock"
    assert parameters["step_model"] == report["fit_report"][
        "coefficients"], "reference model differs from its fit report"
    assert all(isfinite(value) and value > 0 for value in parameters["step_model"].values()), "invalid reference model"
    assert report["engine_config_hash"] == hash_engine_config(
        EngineConfig(**config["engine"])), "reference engine config changed"
    assert report["scenario"] == config["reference_scenario"], "reference dataset changed"
    p1_dir = experiment_path(root, name="stage_dir", run_id=config["run_id"], task_id="reference", stage="p1")
    p1_report = read_json(p1_dir / "calibration.json")
    saved_target_rho = p1_report["scaling"]["target_rho"]
    target_rho = config["preparation"]["target_rho"]
    assert saved_target_rho == target_rho, f"reference target_rho changed from {saved_target_rho} to {target_rho}"


# reviewed
def calibrate_stage(root, config, task_id, stage, requests, duration, trace_metadata: TraceMetadata,
                    input_parameters_path=None, *, state: RunState, fixed_window=None):
    """在本阶段的完整时间轴上选窗并回放，返回拟合后的 context 和校准报告。"""
    from formal_experiment.data_types import EngineConfig, RuntimeContext
    from formal_experiment.evaluate_policy import run_policy
    from formal_experiment.utils import (
        hash_engine_config, hash_json, write_trace, read_jsonl, resolve_log_path, experiment_path,
    )
    # ------------------------------------------------------ #
    # 1. 更新阶段状态，读取引擎配置和已有参数
    # ------------------------------------------------------ #
    state.update(stage=stage)
    engine_config = EngineConfig(**config["engine"])
    input_context = RuntimeContext.from_parameters_file(
        input_parameters_path, engine_config) if input_parameters_path is not None else None

    # ------------------------------------------------------ #
    # 2. 在调用方给定的时间轴上选窗
    # ------------------------------------------------------ #
    window = WINDOWS_SECONDS[stage]
    if fixed_window is not None:
        selected, window_info = fixed_window
    elif input_context is None:
        # 生成 reference 时，P0 从第一个请求开始选窗。
        assert stage == "p0", "only P0 can run without initial parameters"
        start = requests[0].arrival_time
        assert 0 < window <= duration - start, "P0 calibration window exceeds the source arrival span"
        selected = [replace(r, arrival_time=r.arrival_time - start) for r in requests
                    if start <= r.arrival_time <= start + window]
        assert bool(selected), "empty P0 calibration window"
        window_info = {"start_seconds": start,
                       "end_seconds": start + window,
                       "duration_seconds": window,
                       "request_count": len(selected)}
    else:
        selected, window_info = maximum_work_window(requests, duration, window, input_context)

    # ------------------------------------------------------ #
    # 3. 整理 metadata，写入本阶段的窗口 trace
    # ------------------------------------------------------ #
    stage_dir = experiment_path(root, "stage_dir", run_id=config["run_id"], task_id=task_id, stage=stage)
    trace_path = stage_dir / "trace.jsonl.gz"
    window_fields = {
        "duration_seconds": window,
        "engine_config_hash": hash_engine_config(engine_config),
        "parameters_hash": hash_json(input_context.parameters if input_context is not None else {}),
    }
    if input_context is not None:
        work = fsum(request_work(r, input_context) for r in selected)
        window_fields["realized_rho"] = work / window
    stage_trace_metadata = trace_metadata.update(**window_fields)
    write_trace(trace_path=trace_path, trace_metadata=stage_trace_metadata, requests=selected)
    policy_name = "vllm_default" if task_id == "reference" else "cmu"
    policy_records_dir = experiment_path(root, "policy_records_dir", run_id=config["run_id"], task_id=task_id,
                                         stage=stage, policy_name=policy_name)
    print(f"{task_id}: {stage}", flush=True)
    # ------------------------------------------------------ #
    # 4. 用本阶段策略回放，拟合成功的调度检查和 engine.step() 耗时之和
    # ------------------------------------------------------ #
    run_metadata = run_policy(trace_path=trace_path,
                              parameters_path=input_parameters_path,
                              policy_name=policy_name,
                              policy_records_dir=policy_records_dir,
                              engine_config=config["engine"])
    features = feature_rows(read_jsonl(resolve_log_path(policy_records_dir / "steps.jsonl")), native=policy_name == "vllm_default")
    fit_report = fit_step_model(features, stage=stage)
    parameters = {"step_model": fit_report["coefficients"]}
    calibration_report = {"stage": stage, "policy": policy_name, "fit_target": ACTIVE_STEP_TIME, "window": window_info, "fit_report": fit_report,
                          "engine_config_hash": hash_engine_config(engine_config),
                          "scenario": trace_metadata.scenario, "raw_data_hash": trace_metadata.raw_data_hash,
                          "prompt_seed": selected[0].prompt_seed}
    fitted_context = RuntimeContext.from_parameters(parameters, engine_config, block_size=engine_config.block_size,
                                                    usable_kv_blocks=run_metadata["usable_kv_blocks"])
    return fitted_context, calibration_report


# reviewed
def calibrate(root, config, task_id, source_requests, duration, trace_metadata: TraceMetadata,
              initial_parameters_path=None, *, state: RunState):
    """公共 reference 逐轮缩放，任务在固定时间轴上迭代 CMU 参数。"""
    from formal_experiment.utils import experiment_path, hash_json, write_json

    target_rho = config["preparation"]["target_rho"]
    source_rate_model = trace_metadata.rate_model

    def save_stage(stage, context, report):
        stage_dir = experiment_path(root, "stage_dir", run_id=config["run_id"], task_id=task_id, stage=stage)
        parameters_path = stage_dir / "parameters.json"
        write_json(stage_dir / "calibration.json", report)
        write_json(parameters_path, context.parameters)
        return parameters_path

    # ------------------------------------------------------ #
    # 1. P0 在 source 时间轴上拟合。第一次缩放生成 P1 的输入。
    # ------------------------------------------------------ #
    p0_context, p0_report = calibrate_stage(
        root, config, task_id, stage="p0", requests=source_requests, duration=duration, trace_metadata=trace_metadata,
        input_parameters_path=initial_parameters_path, state=state,
    )
    if task_id != "reference":
        parameters_path = save_stage("p0", p0_context, p0_report)
        fixed_window = maximum_work_window(source_requests, duration, WINDOWS_SECONDS["p1"], p0_context)
        for stage in ("p1", "p2"):
            context, report = calibrate_stage(
                root, config, task_id, stage=stage, requests=source_requests, duration=duration,
                trace_metadata=trace_metadata, input_parameters_path=parameters_path,
                state=state, fixed_window=fixed_window,
            )
            parameters_path = save_stage(stage, context, report)
        return context, parameters_path, source_requests, trace_metadata

    p1_requests, p0_scaling = arrival_scale(
        source_requests, p0_context, duration, rate_model=source_rate_model, target_rho=target_rho)
    p0_report["scaling"] = p0_scaling
    p0_parameters_path = save_stage("p0", p0_context, p0_report)
    # ------------------------------------------------------ #
    # 2. P1 在第一次缩放的时间轴上拟合，再从完整 source 计算最终时间轴。
    # ------------------------------------------------------ #
    p0_duration = p0_scaling["duration_seconds"]
    p1_context, p1_report = calibrate_stage(
        root, config, task_id, stage="p1", requests=p1_requests, duration=p0_duration,
        trace_metadata=trace_metadata, input_parameters_path=p0_parameters_path, state=state,
    )
    final_requests, p1_scaling = arrival_scale(
        source_requests, p1_context, duration, rate_model=source_rate_model, target_rho=target_rho)
    p1_duration = p1_scaling["duration_seconds"]
    # ------------------------------------------------------ #
    # 3. 计算duration相对误差
    # 由于P0 P1 使用相同的trace，因此duration反应了不同校准下认为这个trace有多少工作量
    # 计算P0和P1的duration的相对误差，如果校准比较一致，则相对误差应该很小
    # ------------------------------------------------------ #
    relative_error = abs(p1_duration / p0_duration - 1.)
    p1_rho_check = {"relative_error": relative_error,
                    "within_reference_tolerance": (
                            relative_error <= RHO_RELATIVE_TOLERANCE or
                            isclose(relative_error, RHO_RELATIVE_TOLERANCE, rel_tol=0., abs_tol=1e-12))}
    p1_report["scaling"] = {**p1_scaling, "p1_rho_check": p1_rho_check}
    p1_parameters_path = save_stage("p1", p1_context, p1_report)
    # ------------------------------------------------------ #
    # 4. 根据P1的缩放结果，计算最终的rate model
    # ------------------------------------------------------ #
    final_rate_model = scaled_rate_model(rate_model=source_rate_model,
                                         runtime_context=p1_context,
                                         interval_scale=p1_scaling["interval_scale"],
                                         duration=duration,
                                         target_rho=target_rho) if source_rate_model is not None else None
    # ------------------------------------------------------ #
    # P2 在最终时间轴上拟合正式回放使用的模型。
    # ------------------------------------------------------ #
    p2_context, p2_report = calibrate_stage(
        root, config, task_id, stage="p2", requests=final_requests, duration=p1_duration,
        trace_metadata=trace_metadata, input_parameters_path=p1_parameters_path, state=state,
    )
    p2_parameters_path = save_stage("p2", p2_context, p2_report)
    final_trace_metadata = trace_metadata.update(
        duration_seconds=p1_duration,
        target_rho=target_rho,
        target_rho_model_stage="p1",
        interval_scale=p1_scaling["interval_scale"],
        rate_model=final_rate_model,
        rate_model_hash=hash_json(final_rate_model) if final_rate_model is not None else None,
    )
    return p2_context, p2_parameters_path, final_requests, final_trace_metadata


# reviewed
def generate_reference_parameters(root, config):
    """用 reference_scenario 的原始请求完成 P0/P1/P2，以 P2 结果作为参考参数。"""
    from formal_experiment.data_types import EngineConfig, TraceRequest
    from formal_experiment.generate_trace import _source_rows
    from formal_experiment.utils import experiment_path

    scenario = config["reference_scenario"]
    task_dir = experiment_path(root, "task_dir", run_id=config["run_id"], task_id="reference")
    existing = next((path for path in task_dir.rglob("*") if path.is_file()), None)
    if existing is not None:
        raise FileExistsError(f"reference output already exists; choose a new run_id: {existing}")
    # ------------------------------------------------------ #
    # 1. 读取原始请求
    # ------------------------------------------------------ #
    # 过滤掉不符合 engine 配置的请求
    engine_config = EngineConfig(**config["engine"])
    filters = {"max_model_len": engine_config.max_model_len}
    rows, raw_data_hash, duration = _source_rows(root, scenario, filters)
    requests = tuple(
        TraceRequest(
            request_id=f"reference-{row[0]}",
            arrival_time=row[1],
            prompt_tokens=row[2],
            output_tokens=row[3],
            cost=1.,
            prompt_seed=config["preparation"]["prompt_seed"],
        )
        for row in rows
    )
    # meta 信息用于 trace.jsonl.gz 的头部，便于后续分析。
    trace_metadata = TraceMetadata(workload="reference", scenario=scenario, raw_data_hash=raw_data_hash,
                                   max_num_batched_tokens=engine_config.max_num_batched_tokens)
    # ------------------------------------------------------ #
    # 2. 没有初始模型，调用与正式 task 相同的完整校准流程。
    # ------------------------------------------------------ #
    state = RunState(task_dir / "state.json", scenario=scenario)
    state.update()
    try:
        calibrate(root=root, config=config, task_id="reference", source_requests=requests,
                  duration=duration, trace_metadata=trace_metadata, state=state)
        state.update(status="complete", stage="finished", finished_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        state.update(status="failed", error=str(error),
                     fit_failure=error.report if isinstance(error, FitGateError) else None)
        raise


# reviewed
def calibrate_wait(root, config, task, requests, duration, runtime_context, rate_model,
                   source_trace_metadata: TraceMetadata):
    """优先用理论正解，否则用最高工作量的 90 秒窗口试跑校准 WAIT。"""
    from formal_experiment.policies.wait_fractional_paced_safe import (
        build_fractional_wait_parameters, wait_rate_inputs,
    )
    from formal_experiment.evaluate_policy import run_policy
    from formal_experiment.utils import (
        experiment_path, read_jsonl, resolve_log_path, write_json, write_trace, hash_engine_config, hash_json,
    )
    # ------------------------------------------------------ #
    # 1. 用 P2 的步耗时模型求 WAIT 的单步时长 T。
    # ------------------------------------------------------ #
    # NOTE:
    #    T = b / (1 - a_pf * sum_j(lambda_j * s_j) - a_kv * sum_j(lambda_j * tilde_m_j))
    #    WAIT 原论文公式（arXiv:2504.11320，式 9）
    #    T = d0 / (1 - d1 * sum_j(lambda_j * (l_prime_j + 1) * (l_j + l_prime_j / 2)))
    #    按全程平均率设置额度，高峰期准入可能跟不上到达，因此这里用各类滚动峰值。
    #    本地这批回放代入峰值后，理论公式的分母为负，因此用 GPU 试跑校准 T。
    #    每执行一步，WAIT 给第 j 类发放 lambda_j * T 的准入额度。若平均步耗时为
    #    t_actual，持续执行时每秒就发放约 lambda_j * T / t_actual 的额度。
    #    让 T 接近 t_actual，才能让额度按目标到达率 lambda_j 累积。
    #    T 越大，WAIT 每步给的准入额度越多，通常会准入更多请求，使步耗时 Delta(t) 变长。
    #    试跑是在找一个近似不动点 T ≈ t_actual(T)，即候选 T 接近用该 T 测得的平均步耗时。
    # ------------------------------------------------------ #
    class_rates, margin = wait_rate_inputs(rate_model, runtime_context)
    theoretical = runtime_context.b / margin if margin > 0 else None
    candidate = config.get("preparation", {}).get("wait_initial_iteration_time_seconds")
    if candidate is None:
        candidate = theoretical
    if candidate is None:
        p2_output = experiment_path(root, "policy_records_dir", run_id=config["run_id"], task_id=task["id"],
                                    stage="p2", policy_name="cmu")
        steps = read_jsonl(resolve_log_path(p2_output / "steps.jsonl"))
        measured = [s[ACTIVE_STEP_TIME] for s in steps[32:] if s["step_end_time"] <= WINDOWS_SECONDS["p2"]]
        if not measured:
            raise ValueError("no P2 steps available for an initial WAIT iteration time")
        candidate = fsum(measured) / len(measured)
    if not (isfinite(candidate) and candidate > 0):
        raise ValueError("invalid initial WAIT iteration time")
    # ------------------------------------------------------ #
    # 3. 准备 WAIT 校准的输出目录和报告文件
    # ------------------------------------------------------ #
    policy_name = "wait_fractional_paced_safe"
    # 选最大工作量的 90 秒窗口，作为 WAIT 校准的输入
    selected, window = maximum_work_window(requests, duration, WAIT_CALIBRATION_SECONDS, runtime_context)
    work = fsum(request_work(r, runtime_context) for r in selected)
    output_root = experiment_path(root, "wait_calibration_dir", run_id=config["run_id"], task_id=task["id"])
    report_path = output_root / "report.json"
    report = {"status": "running",
              "theoretical_margin": margin,
              "theoretical_iteration_seconds": theoretical,
              "initial_iteration_seconds": candidate,
              "window": window,
              "warmup_seconds": WAIT_WARMUP_SECONDS,
              "relative_tolerance": WAIT_RELATIVE_TOLERANCE,
              "max_attempts": WAIT_MAX_ATTEMPTS,
              "attempts": []}
    write_json(report_path, report)
    # ------------------------------------------------------ #
    # 4. 二分法查找 WAIT 的迭代时长 T，使得实际步耗时接近 T。
    # ------------------------------------------------------ #
    lower, upper, confirmation = None, None, None
    try:
        for attempt in range(1, WAIT_MAX_ATTEMPTS + 1):
            # ------------------------------------------------------ #
            # candidate T -> parameters -> write parameters.json
            # ------------------------------------------------------ #
            policy_parameters = build_fractional_wait_parameters(class_rates, candidate)
            parameters = {**runtime_context.parameters,
                          "policies": {**runtime_context.parameters.get("policies", {}),
                                       policy_name: policy_parameters}}
            stage = f"wait_calibration/attempt-{attempt:02d}"
            stage_dir = experiment_path(
                root, "stage_dir", run_id=config["run_id"], task_id=task["id"], stage=stage,
            )
            parameters_path = stage_dir / "parameters.json"
            write_json(parameters_path, parameters)
            # ------------------------------------------------------ #
            # trace_metadata -> trace.jsonl.gz
            # ------------------------------------------------------ #
            trace_path = stage_dir / "trace.jsonl.gz"
            trial_trace_metadata = source_trace_metadata.update(
                duration_seconds=WAIT_CALIBRATION_SECONDS,
                engine_config_hash=hash_engine_config(runtime_context.engine_config),
                parameters_hash=hash_json(parameters),
                max_num_batched_tokens=runtime_context.engine_config.max_num_batched_tokens,
                realized_rho=work / WAIT_CALIBRATION_SECONDS,
                rate_model=rate_model,
                rate_model_hash=hash_json(rate_model) if rate_model is not None else None,
            )
            write_trace(trace_path=trace_path, trace_metadata=trial_trace_metadata, requests=selected)
            # ------------------------------------------------------ #
            #  update report.json with the current attempt and candidate T
            # ------------------------------------------------------ #
            policy_records_dir = experiment_path(
                root, "policy_records_dir", run_id=config["run_id"], task_id=task["id"],
                stage=stage, policy_name=policy_name,
            )
            trial = {"attempt": attempt, "set_iteration_seconds": candidate, "status": "running"}
            report["attempts"].append(trial)
            write_json(report_path, report)
            print(f"{task['id']}: WAIT calibration {attempt}/{WAIT_MAX_ATTEMPTS}, T={candidate:.6g}s", flush=True)
            # ------------------------------------------------------ #
            # 5. run_policy -> steps.jsonl -> measured actual step time
            # ------------------------------------------------------ #
            run_metadata = run_policy(trace_path, parameters_path, policy_name, policy_records_dir,
                                      engine_config=config["engine"])
            steps = read_jsonl(resolve_log_path(policy_records_dir / "steps.jsonl"))
            # ------------------------------------------------------ #
            # 排除预热、空闲等待和尾部排空。
            end = min(WAIT_CALIBRATION_SECONDS, selected[-1].arrival_time)
            if run_metadata.get("tail_drain_start_time") is not None:
                end = min(end, run_metadata["tail_drain_start_time"])
            measured = [s[ACTIVE_STEP_TIME] for s in steps[32:]
                        if WAIT_WARMUP_SECONDS <= s["step_start_time"] and s["step_end_time"] <= end]
            if not measured:
                raise ValueError("no WAIT steps in the post-warmup arrival window")
            # ------------------------------------------------------ #
            actual = fsum(measured) / len(measured)
            if not (isfinite(actual) and actual > 0):
                raise ValueError("invalid measured WAIT iteration time")
            error = abs(actual / candidate - 1.)
            # ------------------------------------------------------ #
            # update report
            trial.update(status="complete", measured_iteration_seconds=actual, relative_error=error,
                         measured_steps=len(measured), measurement_end_seconds=end)
            write_json(report_path, report)
            # ------------------------------------------------------ #
            # 6. 检查误差是否在容忍范围内，如果是，则确认 candidate T 是否稳定。
            # ------------------------------------------------------ #
            if error <= WAIT_RELATIVE_TOLERANCE:
                # 如果已经复测，则说明 candidate T 稳定，直接通过校准。
                if confirmation == candidate:
                    report.update(status="passed", iteration_time_seconds=candidate)
                    write_json(report_path, report)
                    summary = {"theoretical_margin": margin,
                               "theoretical_iteration_seconds": theoretical,
                               "iteration_time_seconds": candidate,
                               "measured_iteration_seconds": actual,
                               "relative_error": error,
                               "attempt_count": attempt,
                               "report": str(report_path.relative_to(root))}
                    return policy_parameters, summary
                # 下一次用同一个 T 和全新引擎复测，也计入八次上限。
                confirmation = candidate
                continue
            # 如果误差不在容忍范围内，则根据实际步耗时调整 candidate T，继续下一次试跑。
            confirmation = None
            if actual > candidate:
                lower = candidate
            else:
                upper = candidate
            candidate = ((lower + upper) / 2 if lower is not None and upper is not None
                         else candidate * (2 if actual > candidate else .5))
        # 如果八次尝试都没有通过确认，则报错。
        raise ValueError(f"WAIT iteration time did not pass confirmation within {WAIT_MAX_ATTEMPTS} attempts")
    except BaseException as error:
        report.update(status="failed", failure=str(error))
        write_json(report_path, report)
        raise


# reviewed
def maximum_work_window(requests, duration, window, runtime_context):
    """在已按到达时间排序的请求中选取最大工作量窗口。"""
    # ------------------------------------------------------ #
    # 1. 检查选窗的输入
    # 窗口长度不能超过 trace 总时长。
    # 请求已按到达时间排序，检查首尾是否在 trace 的时间范围内。
    # ------------------------------------------------------ #
    assert isfinite(duration) and isfinite(window) and 0 < window <= duration, "calibration window longer than workload"
    times = np.array([r.arrival_time for r in requests], dtype=float)
    assert len(times) > 0 and 0 <= times[0] <= times[-1] <= duration, "invalid window source"
    weights = [request_work(r, runtime_context) for r in requests]
    assert all(isfinite(w) and w > 0 for w in weights), "invalid reference work"
    # ------------------------------------------------------ #
    # 2. 计算每个候选窗口的工作量，选取最大工作量的窗口
    # ------------------------------------------------------ #
    # 计算前缀和
    prefix = np.r_[0., np.cumsum(weights)]
    # 滑动窗口，滑动窗口的范围是0到duration-window，窗口的起点是每个请求的到达时间减去窗口长度，确保窗口在总持续时间内
    # e.g. times = [0, 1, 3, 4, 5], window = 2 ==> starts = [0, 1, 3]
    starts = sorted({0., duration - window, *(float(t - window) for t in times if window <= t <= duration)})
    best = None
    for start in starts:
        # 给定start和window，找到第一个大于等于start的请求索引left，和第一个大于start+window的请求索引right
        left = int(np.searchsorted(times, start, side="left"))
        right = int(np.searchsorted(times, start + window, side="right"))
        # 计算窗口内的工作量，即前缀和的差值
        work = float(prefix[right] - prefix[left])
        if best is None or (work > best[0] and not isclose(work, best[0], rel_tol=1e-12, abs_tol=1e-12)):
            best = (work, start, left, right)
    _, start, left, right = best
    selected = [replace(r, arrival_time=r.arrival_time - start) for r in requests[left:right]]
    assert bool(selected), "empty calibration window"
    return selected, {"start_seconds": start,
                      "end_seconds": start + window,
                      "duration_seconds": window,
                      "request_count": len(selected),
                      "reference_work_seconds": fsum(weights[left:right])}


# reviewed
def request_work(request, runtime_context):
    return service_work(prompt_tokens=request.prompt_tokens,
                        mean_o=request.output_tokens,
                        second_moment_o=request.output_tokens ** 2,
                        a_pf=runtime_context.a_pf, a_kv=runtime_context.a_kv, b=runtime_context.b,
                        capacity_tokens=runtime_context.capacity_tokens,
                        prefill_chunk_tokens=runtime_context.engine_config.prefill_chunk_tokens)


# reviewed
def arrival_scale(requests, runtime_context, duration, rate_model=None, *, target_rho):
    """
    requests: 原始请求列表
    runtime_context: 包含step time model
    duration: 原始请求的总持续时间
    rate_model: 可选的理论到达率模型
    target_rho: 目标负载率
    """
    assert isfinite(duration) and duration > 0, "invalid source horizon"
    realized_work = fsum(request_work(r, runtime_context) for r in requests)
    nominal_work = realized_work
    # 如果是synthetic trace，将理论到达率调整到target rho
    if rate_model is not None:
        classes = rate_model["classes"]
        assert len({c["class_id"] for c in classes}) == len(classes), "duplicate classes"
        prefill_chunk_tokens = runtime_context.engine_config.prefill_chunk_tokens
        nominal_work = duration * fsum(
            c["theoretical_mean_lambda"] * service_work(
                prompt_tokens=c["prompt_tokens"], mean_o=c["output_tokens"], second_moment_o=c["output_tokens"] ** 2,
                a_pf=runtime_context.a_pf, a_kv=runtime_context.a_kv, b=runtime_context.b,
                capacity_tokens=runtime_context.capacity_tokens, prefill_chunk_tokens=prefill_chunk_tokens,
            )
            for c in classes
        )
    interval_scale = nominal_work / (target_rho * duration)
    assert isfinite(interval_scale) and interval_scale > 0, "invalid arrival scale"
    scaled_requests = [replace(r, arrival_time=r.arrival_time * interval_scale) for r in requests]
    return scaled_requests, {"interval_scale": interval_scale, "reference_duration_seconds": duration,
                             "duration_seconds": duration * interval_scale, "target_rho": target_rho,
                             "nominal_work_seconds": nominal_work, "realized_work_seconds": realized_work,
                             "realized_rho": realized_work / (duration * interval_scale),
                             "rho_basis": "theoretical_expected" if rate_model is not None else "complete_request_set"}


# reviewed
def peak_rates(rates, bin_seconds, window_seconds):
    """
    对于每个类，计算在给定的时间窗口内的最大到达率
    rates: (n_bins, n_classes) 的二维数组，表示每个时间段的到达率
      - e.g.[[lambda_1(t_0), lambda_2(t_0), ...], [lambda_1(t_1), lambda_2(t_1), ...], ...]
    bin_seconds: 每个时间段的长度
    window_seconds: 计算最大到达率的时间窗口长度
    """
    rates = np.asarray(rates, dtype=float)
    assert rates.ndim == 2 and len(rates) and np.isfinite(rates).all() and np.all(rates >= 0), "invalid rate curve"
    assert isfinite(bin_seconds) and bin_seconds > 0 and isfinite(window_seconds) and window_seconds > 0, \
        "invalid rate time units"
    # 计算每个bin的边界
    edges = np.arange(len(rates) + 1) * bin_seconds
    # 计算每个边界之前，累计到达了多少请求 shape: (n_bins + 1, n_classes)
    integral = np.vstack([np.zeros(rates.shape[1]), np.cumsum(rates * bin_seconds, axis=0)])

    # 计算在时间t时的累计到达量
    def at(t):
        # 确保t在边界范围内
        t = min(max(float(t), 0.), edges[-1])
        # 计算t所在的bin索引
        i = min(int(t / bin_seconds), len(rates) - 1)
        # 计算积分
        return integral[i] + (t - edges[i]) * rates[i]

    # 最大值在边界处取得，边界包含了所有bin+window的起点和终点
    starts = set(edges.tolist()) | set((edges - window_seconds).tolist())
    # shape: (n_starts, n_classes) -> (n_classes,)
    return np.max(np.asarray([(at(t + window_seconds) - at(t)) / window_seconds for t in starts]), axis=0).tolist()


# reviewed
def scaled_rate_model(rate_model, runtime_context, interval_scale, duration, *, target_rho):
    """
    rate_model 记录每个类在每个bin下的到达率, shape: (n_bins, n_classes)
    WAIT在calibrate的时候需要该信息来计算每个类的理论峰值到达率, 因此final trace中需要保存scaled_rate_model
    """
    # ------------------------------------------------------ #
    # 1. 检查一下rate_model的格式是否正确, bin_seconds和duration是否匹配, 以及理论均值是否与曲线一致
    # ------------------------------------------------------ #
    rates = np.asarray(rate_model["rates"], dtype=float)
    classes = rate_model["classes"]
    assert rates.ndim == 2 and rates.shape[1] == len(classes), "rate/class schema mismatch"
    assert isclose(len(rates) * rate_model["trace_bin_seconds"], duration, rel_tol=1e-10), "rate horizon mismatch"
    old_means = rates.mean(axis=0)
    assert (all(isclose(c["theoretical_mean_lambda"], m, rel_tol=1e-10, abs_tol=1e-12)
                for c, m in zip(classes, old_means, strict=True))), "theoretical means differ from curve"
    # ------------------------------------------------------ #
    # 2. 根据interval_scale缩放rates
    # ------------------------------------------------------ #
    rates = rates / interval_scale
    # ------------------------------------------------------ #
    # 3. 计算每个类的理论峰值到达率
    # ------------------------------------------------------ #
    wait_window_seconds = rate_model["wait_window_seconds"]
    peaks = peak_rates(rates, rate_model["trace_bin_seconds"] * interval_scale, wait_window_seconds)
    prefill_chunk_tokens = runtime_context.engine_config.prefill_chunk_tokens
    final_classes = [c.copy() for c in classes]
    for c, mean, peak in zip(final_classes, rates.mean(axis=0), peaks, strict=True):
        c["theoretical_mean_lambda"] = float(mean)
        c["theoretical_peak_lambda"] = float(peak)
        c["expected_count"] = float(mean) * duration * interval_scale
        c["mean_service_work_seconds"] = service_work(c["prompt_tokens"], c["output_tokens"], c["output_tokens"] ** 2,
                                                      a_pf=runtime_context.a_pf, a_kv=runtime_context.a_kv,
                                                      b=runtime_context.b,
                                                      capacity_tokens=runtime_context.capacity_tokens,
                                                      prefill_chunk_tokens=prefill_chunk_tokens)
    # ------------------------------------------------------ #
    # 4. 生成最终的rate_model
    # ------------------------------------------------------ #
    final_rate_model = rate_model.copy()
    final_rate_model.update(classes=final_classes,
                            rates=rates.tolist(),
                            trace_bin_seconds=rate_model["trace_bin_seconds"] * interval_scale,
                            duration_seconds=duration * interval_scale,
                            target_rho=target_rho,
                            wait_lambda_source="per_class_rolling_peak",
                            mean_rho=fsum(
                                c["theoretical_mean_lambda"] * c["mean_service_work_seconds"] for c in final_classes))
    assert isclose(final_rate_model["mean_rho"], target_rho, rel_tol=1e-9), "scaled nominal rho mismatch"
    return final_rate_model
