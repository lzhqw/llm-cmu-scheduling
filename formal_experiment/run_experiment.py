"""Prepare reference parameters or run selected JSON tasks through calibration and policies."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from math import fsum
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from formal_experiment.data_types import RunState, TraceMetadata
from formal_experiment.calibration import (
    calibrate, FitGateError, generate_reference_parameters, validate_reference_parameters,
    prepare_policy_parameters, calibrate_wait, request_work,
)
from formal_experiment.utils import read_json, read_trace, write_json, write_trace, hash_engine_config, hash_json, \
    experiment_path
from formal_experiment.validation import validate_config, validate_source_trace
from formal_experiment import evaluate_policy
from formal_experiment.policies import resolve_fractional_wait_config


# reviewed
def load_experiment(path):
    """读取实验 JSON，校验基本约束，并展开每个 task 的策略执行顺序。"""
    # ------------------------------------------------------ #
    # 1. 读取配置文件
    # ------------------------------------------------------ #
    path = Path(path).resolve()
    config = read_json(path)
    # ------------------------------------------------------ #
    # 2. 校验实验配置
    # ------------------------------------------------------ #
    validate_config(config)

    # ------------------------------------------------------ #
    # 3. 展开策略组，并轮换组内策略顺序
    # ------------------------------------------------------ #
    groups = config.get("policy_groups", {})
    group_indices = {}
    for task in config["tasks"]:
        group_name = task.get("policy_group")
        policies = []
        if group_name is not None:
            group = groups[group_name]
            # 记录当前 task 在同组中的编号。
            index = group_indices.get(group_name, 0)
            group_indices[group_name] = index + 1
            # policy顺序轮换, e.g. A,B,C -> B,C,A -> C,A,B
            policies = group["policies"]
            shift = (index * group.get("rotation_step", 0)) % len(policies)
            policies = policies[shift:] + policies[:shift]
        # An explicit task list overrides the group, preserving its written order.
        task["policies"] = list(task.get("policies", policies))
    return path.parent, config


# reviewed
def check_environment():
    """显示 vLLM 版本，检查 PyTorch CUDA 版本及 GPU 可用性。"""
    from importlib.metadata import version
    import torch

    print(f"vLLM: {version('vllm')}; PyTorch CUDA: {torch.version.cuda}", flush=True)
    if torch.version.cuda is None or tuple(map(int, torch.version.cuda.split("."))) < (13, 0):
        raise RuntimeError(f"expected CUDA >= 13.0, got {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available")


# reviewed
def execute(root, config, task):
    # ------------------------------------------------------ #
    # 1. 取当前任务目录
    # ------------------------------------------------------ #
    task_dir = experiment_path(root=root, name="task_dir", run_id=config["run_id"], task_id=task["id"])
    # ------------------------------------------------------ #
    # 2. 读取并校验 source，取得参考参数路径。
    # ------------------------------------------------------ #
    source_trace = read_trace(task_dir / "source.jsonl.gz")
    validate_source_trace(root, config, task, trace=source_trace)
    source_metadata, source_requests = source_trace
    source_metadata = TraceMetadata(**source_metadata)
    reference_parameters_path = experiment_path(root, name="stage_dir", run_id=config["run_id"],
                                                task_id="reference", stage="p2") / "parameters.json"
    state = RunState(task_dir / "state.json", task=task, config=config, completed_policies=[])
    state.update()
    try:
        # ------------------------------------------------------ #
        # 3. 统一完成 P0/P1/P2；选窗口和完整 trace 的平均负载缩放由 calibration.py 负责。
        # ------------------------------------------------------ #
        # TODO: check calibrate
        p2_context, parameters_path, final_requests, final_metadata = calibrate(
            root, config, task_id=task["id"], source_requests=source_requests,
            duration=float(source_metadata.duration_seconds), trace_metadata=source_metadata,
            initial_parameters_path=reference_parameters_path, state=state,
        )
        final_duration = final_metadata.duration_seconds
        # ------------------------------------------------------ #
        # 4. 如果对比rate-limited模型，则需要根据trace计算对应参数
        # ------------------------------------------------------ #
        policy_parameters = prepare_policy_parameters(task["policies"], source_requests, p2_context)
        # ------------------------------------------------------ #
        # 5. 根据最终时间轴的理论到达率和 WAIT 迭代时间计算各类准入额度。
        # ------------------------------------------------------ #
        if "wait_fractional_paced_safe" in task["policies"]:
            wait_iteration_time = config.get("preparation", {}).get("wait_iteration_time_seconds")
            if wait_iteration_time is None:
                # update state
                state.update(stage="wait_calibration")
                # calibrate wait prameters
                # TODO: check calibrate_wait
                wait_parameters, wait_report = calibrate_wait(
                    root, config, task, final_requests, final_duration,
                    p2_context, final_metadata.rate_model, source_metadata,
                )
                # update calibration report with wait report
                report_path = parameters_path.with_name("calibration.json")
                report = read_json(report_path)
                report["wait"] = wait_report
                write_json(report_path, report)
            else:
                # TODO: check resolve_fractional_wait_config
                wait_parameters = resolve_fractional_wait_config(
                    final_metadata.rate_model, p2_context, iteration_time_seconds=wait_iteration_time,
                )
            # update policy parameters with wait parameters
            policy_parameters["wait_fractional_paced_safe"] = wait_parameters
        # ------------------------------------------------------ #
        # 6. 写入最终参数，p2_context.parameters包含step_model的参数, policy_parameters包含rate-limited和wait的参数
        # ------------------------------------------------------ #
        parameters = {**p2_context.parameters, "policies": policy_parameters}
        write_json(parameters_path, parameters)
        # ------------------------------------------------------ #
        # 7. 写入最终 trace
        # ------------------------------------------------------ #
        trace_path = experiment_path(
            root, "stage_dir", run_id=config["run_id"], task_id=task["id"], stage="final",
        ) / "trace.jsonl.gz"
        work = fsum(request_work(r, p2_context) for r in final_requests)
        final_metadata = replace(
            final_metadata,
            engine_config_hash=hash_engine_config(p2_context.engine_config),
            parameters_hash=hash_json(parameters),
            max_num_batched_tokens=p2_context.engine_config.max_num_batched_tokens,
            realized_rho=work / final_duration,
        )
        write_trace(trace_path=trace_path, trace_metadata=final_metadata, requests=final_requests)
        # ------------------------------------------------------ #
        # 8. 执行每个策略，记录状态
        # ------------------------------------------------------ #
        for policy_name in task["policies"]:
            # update state
            state.update(stage=policy_name)
            print(f"{task['id']}: {policy_name}", flush=True)
            # get policy_records_dir
            policy_records_dir = experiment_path(
                root, "policy_records_dir", run_id=config["run_id"], task_id=task["id"],
                stage="final", policy_name=policy_name,
            )
            # TODO: check run_policy
            # run policy
            evaluate_policy.run_policy(trace_path, parameters_path, policy_name, policy_records_dir,
                                       engine_config=config["engine"])
            state.update(completed_policies=state.completed_policies + [policy_name])
        # update state
        state.update(status="complete", stage="finished", finished_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        state.update(status="failed", error=str(error),
                     fit_failure=error.report if isinstance(error, FitGateError) else None)
        raise


# reviewed
def main(argv=None):
    # ------------------------------------------------------ #
    # 1. parser
    # ------------------------------------------------------ #
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("semi-synthetic.json"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task")
    selection.add_argument("--reference-only", action="store_true")
    args = parser.parse_args(argv)
    # ------------------------------------------------------ #
    # 2. 检查 CUDA 版本和 GPU 可用性。
    # ------------------------------------------------------ #
    check_environment()
    # ------------------------------------------------------ #
    # 3. 读取config，检查约束，展开每个task的策略顺序；返回config所在目录作为root。
    # ------------------------------------------------------ #
    root, config = load_experiment(args.config)
    # ------------------------------------------------------ #
    # 4. 根据命令行参数筛选task；若指定索引或ID不存在，则报错。
    # ------------------------------------------------------ #
    tasks = config["tasks"]
    if args.task is not None:
        # args.task是数字索引
        if args.task.isdigit():
            index = int(args.task)
            if index >= len(tasks): parser.error("task index outside config")
            tasks = [tasks[index]]
        # args.task是task ID
        else:
            tasks = [t for t in tasks if t["id"] == args.task]
            if not tasks: parser.error("unknown task ID")
    # ------------------------------------------------------ #
    # 5. 将父目录加入 PYTHONPATH，确保子进程可以导入 formal_experiment
    # ------------------------------------------------------ #
    package_parent = str(Path(__file__).resolve().parent.parent)
    os.environ["PYTHONPATH"] = package_parent + os.pathsep + os.environ.get("PYTHONPATH", "")
    # ------------------------------------------------------ #
    # 6. 按 reference_scenario 准备参考参数
    # 参考参数用于正式 task 的 P0 初始选窗，以及 GMM trace 的工作量和到达率计算。
    # ------------------------------------------------------ #
    reference_parameters_path = experiment_path(root, name="stage_dir", run_id=config["run_id"],
                                                task_id="reference", stage="p2") / "parameters.json"
    if args.reference_only:
        if not reference_parameters_path.is_file():
            generate_reference_parameters(root, config)
        validate_reference_parameters(root, config)
        missing = []
        for task in tasks:
            task_dir = experiment_path(root, "task_dir", run_id=config["run_id"], task_id=task["id"])
            source_path = task_dir / "source.jsonl.gz"
            if source_path.is_file():
                validate_source_trace(root, config, task, trace=read_trace(source_path))
            else:
                missing.append(task)
        if missing:
            from formal_experiment.generate_trace import prepare_experiment_inputs
            prepare_experiment_inputs(root, config, missing)
        print(f"reference ready: {reference_parameters_path}", flush=True)
        return
    else:
        if not reference_parameters_path.is_file():
            parser.error("reference is missing; run with --reference-only before launching parallel tasks")
        validate_reference_parameters(root, config)
    # ------------------------------------------------------ #
    # 7. 检查所有任务目录。任一 source 缺失或完整校验失败，就重新生成所选任务的 source。
    # ------------------------------------------------------ #
    regenerate_sources = False
    for task in tasks:
        task_dir = experiment_path(root=root, name="task_dir", run_id=config["run_id"], task_id=task["id"])
        source_path = task_dir / "source.jsonl.gz"
        for path in task_dir.rglob("*"):
            if path != source_path and path.is_file():
                raise FileExistsError(f"output already exists; choose a new run_id: {path}")
        if regenerate_sources or not source_path.is_file():
            regenerate_sources = True
            continue
        try:
            validate_source_trace(root, config, task, trace=read_trace(source_path))
        except Exception:
            regenerate_sources = True
    if regenerate_sources:
        from formal_experiment.generate_trace import prepare_experiment_inputs
        prepare_experiment_inputs(root, config, tasks)
    # ------------------------------------------------------ #
    # 8. 执行task
    # ------------------------------------------------------ #
    for task in tasks:
        execute(root, config, task)


if __name__ == "__main__":
    main()
