from __future__ import annotations

import argparse
import gc
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
import socket
import signal
import subprocess
from pathlib import Path
import sys
from time import perf_counter, monotonic, sleep
from typing import Any
from uuid import UUID

from formal_experiment.data_types import ACTIVE_STEP_TIME, REPLAY_CLOCK, EngineConfig, TraceRequest, RequestRecord
from formal_experiment.utils import (
    hash_engine_config,
    create_engine,
    deterministic_prompt_token_ids,
    hash_json,
    hash_experiment_code,
    read_trace,
    read_json,
    write_json,
    write_jsonl,
    canonical_json_bytes,
)
from formal_experiment.policies import POLICIES, get_policy
from formal_experiment.policies.base import Policy
from formal_experiment.validation import validate_evaluation_inputs

ENGINE_SHUTDOWN_TIMEOUT_SECONDS = 30


# reviewed
def run_policy(trace_path, parameters_path, policy_name, policy_records_dir, engine_config):
    """A fresh process per replay; all children inherit the allocated GPU."""
    # ------------------------------------------------------ #
    # 1. 构建命令行参数
    # ------------------------------------------------------ #
    command = [sys.executable, "-m", "formal_experiment.evaluate_policy",
               "--trace", str(trace_path), "--policy", policy_name,
               "--output-dir", str(policy_records_dir),
               "--engine-config", json.dumps(engine_config)]
    if parameters_path is not None:
        command.extend(["--parameters", str(parameters_path)])
    run_metadata_path = policy_records_dir / "run_meta.json"
    # ------------------------------------------------------ #
    # 2. 执行子进程，记录日志，等待完成或超时
    #   如果run_meta存在, 最多等待30秒让子进程完成
    # ------------------------------------------------------ #
    with policy_records_dir.with_suffix(".out").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        shutdown_deadline = None
        try:
            while process.poll() is None:
                if shutdown_deadline is not None and monotonic() >= shutdown_deadline:
                    print(f"engine shutdown timed out after {ENGINE_SHUTDOWN_TIMEOUT_SECONDS}s; "
                          "terminating process group", file=log, flush=True)
                    break
                if shutdown_deadline is None and run_metadata_path.is_file():
                    shutdown_deadline = monotonic() + ENGINE_SHUTDOWN_TIMEOUT_SECONDS
                sleep(1)
        finally:
            exit_code = process.poll()
            # 如果子进程还在运行，先发送SIGTERM信号，等待30秒，如果还没退出，再发送SIGKILL信号
            if exit_code is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    exit_code = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    exit_code = process.wait()
        # ------------------------------------------------------ #
        # 3. 检查子进程退出状态和run_meta.json文件
        # ------------------------------------------------------ #
        if not run_metadata_path.is_file():
            raise RuntimeError(f"policy failed: {policy_name}; see {log.name}")
        run_metadata = read_json(run_metadata_path)
        if run_metadata["status"] != "complete":
            raise RuntimeError(f"policy did not complete: {policy_name}; see {log.name}")
        if exit_code != 0:
            print(f"replay completed; subprocess exit code: {exit_code}", file=log)
        return run_metadata


def canonical_gpu_uuid(value: Any) -> str:
    # torch._C._CUuuid omits the NVIDIA-SMI "GPU-" prefix.
    return "GPU-" + str(UUID(str(value).removeprefix("GPU-")))


# reviewed
def _add_request(
        engine: Any,
        adapter: Any,
        request: TraceRequest,
        arrival_seq: int,
        vocabulary_size: int,
) -> float:
    assert request.observed_mean_o is not None and request.observed_second_moment_o is not None, "read the trace before replay"
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    # adapter记录request的metadata
    adapter.register_request(
        request.request_id,
        arrival_seq=arrival_seq,
        prompt_tokens=request.prompt_tokens,
        cost=request.cost,
        class_id=request.class_id,
        observed_mean_o=request.observed_mean_o,
        observed_second_moment_o=request.observed_second_moment_o,
    )
    # 将request提交给llm engine，使用deterministic_prompt_token_ids生成prompt token ids
    actual_request_id = engine.add_request(
        request_id=request.request_id,
        prompt=TokensPrompt(prompt_token_ids=deterministic_prompt_token_ids(
            request.prompt_seed, request.prompt_tokens, vocabulary_size=vocabulary_size,
        )),
        params=SamplingParams(
            temperature=0.0,
            max_tokens=request.output_tokens,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        ),
    )
    assert actual_request_id == request.request_id
    # The in-process engine has synchronously inserted this fresh request.
    timing = adapter.last_enqueue_timing
    assert timing is not None and timing[0] == actual_request_id, "missing scheduler enqueue timing"
    return timing[1]


# reviewed
def run_evaluation(
        engine: Any,
        adapter: Any,
        policy: Policy,
        requests: tuple[TraceRequest, ...],
        policy_records_dir: str | Path,
        run_metadata: dict[str, Any],
        driver_start: float,
) -> dict[str, Any]:
    """Replay prepared requests with an initialized engine and write the results."""
    # ------------------------------------------------------ #
    # 1. 初始化记录和状态
    # ------------------------------------------------------ #
    policy_records_dir = Path(policy_records_dir)
    vocabulary_size = engine.model_config.model_arch_config.vocab_size
    assert isinstance(vocabulary_size, int) and vocabulary_size > 512
    logical_time = 0.0
    # 以 request_id 来记录实验结果，方便后续按 request_id 进行索引和分析
    request_records_by_id = {
        request.request_id: RequestRecord(
            request_id=request.request_id,
            arrival_time=request.arrival_time,
            prompt_tokens=request.prompt_tokens,
            output_tokens=request.output_tokens,
            cost=request.cost,
            prompt_seed=request.prompt_seed,
            class_id=request.class_id,
            observed_mean_o=request.observed_mean_o,
            observed_second_moment_o=request.observed_second_moment_o,
        )
        for request in requests
    }
    step_count = 0
    policy_records_dir.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------ #
    # 2. 执行回放循环，直到所有请求完成
    # ------------------------------------------------------ #
    with (policy_records_dir / "steps.jsonl").open("xb", buffering=1024 * 1024) as steps_file:
        next_request_index = 0
        tail_drain_start_time: float | None = None
        # 外层循环：当还有未提交的请求或引擎中还有未完成的请求时，继续执行
        # 内层循环：提交所有到达时间小于等于当前逻辑时间的请求
        previous_end = 0.0
        cycle_enqueue = 0.0
        unschedulable_checks = 0.0
        cycle_idle = 0.0
        while next_request_index < len(requests) or engine.has_unfinished_requests():
            arrival_cutoff = logical_time
            while (next_request_index < len(requests)
                   and requests[next_request_index].arrival_time <= arrival_cutoff):
                request = requests[next_request_index]
                record = request_records_by_id[request.request_id]
                record.submit_time = logical_time
                enqueue = _add_request(engine, adapter, request, next_request_index, vocabulary_size=vocabulary_size)
                record.enqueue_time_seconds = enqueue
                cycle_enqueue += enqueue
                logical_time += enqueue
                next_request_index += 1
            # 如果没有可以调度的工作，计算下一个唤醒时间，并推进逻辑时间
            admission_time = logical_time
            check_start = perf_counter()
            schedulable = adapter.has_schedulable_work()
            check_seconds = perf_counter() - check_start
            logical_time += check_seconds
            if not schedulable:
                unschedulable_checks += check_seconds
                wakeups = []
                # 如果还有未提交的请求，唤醒时间为下一个请求的到达时间
                if next_request_index < len(requests):
                    wakeups.append(requests[next_request_index].arrival_time)
                # WAIT 和限速准入在有活时按步更新额度，空闲时按经过的时间累计。
                # 例如当前时间是 1.000 s，下一条请求在 1.180 s 到达。
                #
                # run_evaluation                  adapter                     WAIT
                #       |--- next_idle_duration() -->|--- next_idle_duration() -->|
                #       |<-------- 0.360 s ----------|<--------- 0.360 s ---------|
                #       |  min(1.000 + 0.360, 1.180) = 1.180
                #       |--- advance_idle(0.180) --->|--- advance_idle(0.180) --->|
                #       |                            |                            | 记入 180 ms
                #       |  logical_time = 1.180，回到循环提交下一条请求。
                idle_duration = adapter.next_idle_duration()
                if idle_duration is not None:
                    wakeups.append(logical_time + idle_duration)
                if wakeups:
                    next_time = min(wakeups)
                    if next_request_index < len(requests) and requests[next_request_index].arrival_time <= logical_time:
                        continue
                    idle = (idle_duration if idle_duration is not None and next_time == logical_time + idle_duration
                            else next_time - logical_time)
                    adapter.advance_idle(idle)
                    logical_time = next_time
                    cycle_idle += idle
                    continue
                # 如果没有wakeups，说明所有请求都已提交且引擎中没有可调度的工作
                # 此时需要发送一个drain信号给policy，以确保不会无限等待
                if engine.has_unfinished_requests():
                    # Policies with explicit credit wakeups never bypass credits
                    # merely because the trace has ended.  Other policies retain
                    # their existing finite-cohort drain behavior.
                    if tail_drain_start_time is not None:
                        raise RuntimeError("pending requests cannot make progress")
                    tail_drain_start_time = logical_time
                    adapter.begin_drain()
                    continue
                else:
                    break
            # ------------------------------------------------------ #
            # 3. 执行engin.step()，统计scheduler和policy的时间
            # ------------------------------------------------------ #
            step_start = previous_end
            decide_before = adapter._policy_decide_stats["total_seconds"]
            # ------------------------------------------------------ #
            start = perf_counter()
            outputs = engine.step()
            returned = perf_counter()
            raw_step_time_seconds = returned - start
            # ------------------------------------------------------ #
            # 取出step record
            scheduler_record = adapter.take_step_record().to_dict()
            # 计算本step中decide的时间与调度时间
            scheduler_record[
                "in_step_policy_decide_time_seconds"] = adapter._policy_decide_stats["total_seconds"] - decide_before
            execution_time_seconds = raw_step_time_seconds - scheduler_record["scheduler_time_seconds"]
            if not (execution_time_seconds > 0.0):
                raise ValueError("engine step must contain positive execution time")
            logical_time += raw_step_time_seconds
            step_end = previous_end = logical_time
            # ------------------------------------------------------ #
            # 4. 更新request_records_by_id，记录每个request的状态和时间
            # ------------------------------------------------------ #
            for request_id in scheduler_record["admitted_request_ids"]:
                record = request_records_by_id[request_id]
                if record.first_admission_time is None:
                    record.first_admission_time = admission_time
            for request_id in scheduler_record["readmitted_request_ids"]:
                request_records_by_id[request_id].readmission_count += 1
            for request_id in scheduler_record["preempted_request_ids"]:
                request_records_by_id[request_id].preemption_count += 1
            # outputs
            # ├─ RequestOutput
            # │  ├─ request_id = "A"
            # │  ├─ finished = False
            # │  └─ outputs
            # │     └─ CompletionOutput
            # │        ├─ token_ids = [321]
            # │        └─ finish_reason = None
            # └─ RequestOutput
            #    ├─ request_id = "B"
            #    ├─ finished = True
            #    └─ outputs
            #       └─ CompletionOutput
            #          ├─ token_ids = [859]
            #          └─ finish_reason = "length"
            finished_now: list[str] = []
            for output in outputs:
                record = request_records_by_id[output.request_id]
                assert len(output.outputs) == 1
                completion = output.outputs[0]
                generated = len(completion.token_ids)
                # 记录TTFT, finish_time
                if generated and record.first_output_time is None:
                    record.first_output_time = step_end
                record.generated_tokens += generated
                if output.finished:
                    record.finish_time = step_end
                    record.finish_reason = completion.finish_reason
                    finished_now.append(output.request_id)
            # ------------------------------------------------------ #
            # 5. 更新并写入step record到steps.jsonl
            # ------------------------------------------------------ #
            scheduler_finished = scheduler_record["finished_request_ids"]
            scheduler_record["step_start_time"] = step_start
            scheduler_record["step_end_time"] = step_end
            scheduler_record["admission_time"] = admission_time
            scheduler_record[ACTIVE_STEP_TIME] = check_seconds + raw_step_time_seconds
            scheduler_record["schedulable_check_seconds"] = check_seconds
            scheduler_record["unschedulable_check_seconds"] = unschedulable_checks
            scheduler_record["enqueue_time_seconds"] = cycle_enqueue
            scheduler_record["idle_advance_seconds"] = cycle_idle
            cycle_enqueue = 0.0
            unschedulable_checks = 0.0
            cycle_idle = 0.0
            scheduler_record["execution_time_seconds"] = execution_time_seconds
            scheduler_record["raw_step_time_seconds"] = raw_step_time_seconds
            scheduler_record["scheduler_finished_request_ids"] = scheduler_finished
            scheduler_record["finished_request_ids"] = finished_now
            steps_file.write(canonical_json_bytes(scheduler_record) + b"\n")
            step_count += 1
            if step_count % 100 == 0:
                steps_file.flush()
    # ------------------------------------------------------ #
    # 6. 检查所有请求是否完成，写入requests.jsonl和run_meta.json
    # ------------------------------------------------------ #
    request_records = [request_records_by_id[request.request_id].to_dict() for request in requests]
    completed_count = sum(row["finish_time"] is not None for row in request_records)
    assert next_request_index == len(requests)
    assert not engine.has_unfinished_requests()
    assert completed_count == len(requests)
    assert all(row["generated_tokens"] == row["output_tokens"] for row in request_records)
    # ------------------------------------------------------ #
    # 用于检查WAIT的额度是否正确，获得WAIT的统计信息
    terminal_check = getattr(policy, "terminal_state_errors", None)
    terminal_errors = (
        tuple(map(str, terminal_check()))
        if callable(terminal_check)
        else ()
    )
    if terminal_errors:
        raise RuntimeError(
            "policy terminal-state audit failed: " + "; ".join(terminal_errors)
        )
    ledger_fn = getattr(policy, "ledger", None)
    policy_ledger = ledger_fn() if callable(ledger_fn) else None
    # ------------------------------------------------------ #
    run_finished_at = datetime.now(timezone.utc).isoformat()
    driver_end = perf_counter()
    driver_wall_time = driver_end - driver_start
    run_metadata.update({
        "status": "complete",
        "failure_reason": None,
        "policy_ledger": policy_ledger,
        "policy_terminal_state_errors": [],
        "execution_identity": {**run_metadata["execution_identity"], "finished_monotonic_seconds": driver_end},
        "run_finished_at": run_finished_at,
        "clock": REPLAY_CLOCK,
        "run_duration": logical_time,
        "driver_wall_time": driver_wall_time,
        "policy_decide_timing": adapter.policy_decide_timing(),
        "tail_drain_start_time": tail_drain_start_time,
        "request_count": len(requests),
        "submitted_request_count": next_request_index,
        "completed_request_count": completed_count,
        "unfinished_request_count": len(requests) - completed_count,
        "step_count": step_count,
    })
    write_jsonl(policy_records_dir / "requests.jsonl", request_records)
    # Publish completion only after both streams are closed.  Interrupted
    # request writes cannot leave a completed cell for tuning to consume.
    write_json(policy_records_dir / "run_meta.json", run_metadata)
    return run_metadata


# reviewed
def main():
    # ------------------------------------------------------ #
    # 1. parser，检查已有输出文件
    # ------------------------------------------------------ #
    parser = argparse.ArgumentParser(description="Run one trace with one policy")
    parser.add_argument("--trace", dest="trace_path", type=Path, required=True)
    parser.add_argument("--parameters", dest="parameters_path", type=Path,
                        help="prepared parameters; optional for native calibration")
    parser.add_argument("--policy", dest="policy_name", choices=sorted(POLICIES), required=True)
    parser.add_argument("--output-dir", dest="policy_records_dir", type=Path, required=True)
    parser.add_argument("--engine-config", type=json.loads, required=True,
                        help="engine settings from the experiment config")
    args = parser.parse_args()
    for name in ("steps.jsonl", "requests.jsonl", "run_meta.json"):
        if (args.policy_records_dir / name).exists():
            raise FileExistsError(f"output already exists: {args.policy_records_dir / name}")
    # ------------------------------------------------------ #
    # 2. 读取和校验输入，在创建引擎前发现配置问题
    # ------------------------------------------------------ #
    engine_config = EngineConfig(**args.engine_config)
    trace_metadata, requests = read_trace(args.trace_path)
    parameters = read_json(args.parameters_path) if args.parameters_path is not None else {}
    assert args.policy_name == "vllm_default" or "step_model" in parameters, "custom policies require step_model parameters"
    experiment_code_hash = hash_experiment_code()
    # TODO: validate还没有check
    validate_evaluation_inputs(engine_config, parameters, trace_metadata, requests)
    # ------------------------------------------------------ #
    # 3. 创建引擎
    # ------------------------------------------------------ #
    run_started_at = datetime.now(timezone.utc).isoformat()
    driver_start = perf_counter()
    engine, vllm_version = create_engine(engine_config, policy_name=args.policy_name)
    try:
        # 关闭gc，避免在评估过程中触发垃圾回收，影响性能和时间测量
        gc.disable()
        import torch
        from formal_experiment.scheduler_adapter import PolicySchedulerAdapter
        # 记录GPU名称, cuda设备索引和UUID
        gpu_name = torch.cuda.get_device_name()
        cuda_device_index = torch.cuda.current_device()
        gpu_uuid = canonical_gpu_uuid(torch.cuda.get_device_properties(cuda_device_index).uuid)
        # 确认 batch_queue 未启用，调度器使用 PolicySchedulerAdapter，KV 块大小与配置一致。
        core = engine.engine_core.engine_core
        assert core.batch_queue is None
        adapter = core.scheduler
        assert isinstance(adapter, PolicySchedulerAdapter)
        assert adapter.block_size == engine_config.block_size
        # 检查num_gpu_blocks是否已被override
        if engine_config.num_gpu_blocks_override is not None:
            assert adapter.kv_cache_manager.block_pool.num_gpu_blocks == engine_config.num_gpu_blocks_override
        # 根据策略名称和参数创建策略实例，并配置调度器
        policy = get_policy(args.policy_name, parameters, engine_config,
                            block_size=adapter.block_size,
                            usable_kv_blocks=adapter.kv_cache_manager.block_pool.num_gpu_blocks - 1,
                            trace_metadata=trace_metadata)
        adapter.configure(policy, engine_config.prefill_chunk_tokens, int(engine.model_config.max_model_len))
        # 记录metadata
        run_metadata = {
            # policy ralated
            "policy": args.policy_name,
            "policy_parameters": parameters.get("policies", {}).get(args.policy_name, {}),
            "parameters_path": str(args.parameters_path.resolve()) if args.parameters_path is not None else None,
            "parameters_hash": hash_json(parameters),
            # trace related
            "trace_path": str(args.trace_path.resolve()),
            "trace_metadata": trace_metadata,
            # engine related
            "block_size": adapter.block_size,
            "usable_kv_blocks": adapter.kv_cache_manager.block_pool.num_gpu_blocks - 1,
            "engine_config": asdict(engine_config),
            "engine_config_hash": hash_engine_config(engine_config),
            "experiment_code_hash": experiment_code_hash,
            "gpu_name": gpu_name,
            "execution_identity": {
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "hostname": socket.gethostname(),
                "pid": os.getpid(),
                "gpu_uuid": gpu_uuid,
                "cuda_device_index": cuda_device_index,
                "started_monotonic_seconds": driver_start,
            },
            "vllm_version": vllm_version,
            "run_started_at": run_started_at,
        }
        # ------------------------------------------------------ #
        # 4. 执行回放，结束后关闭引擎
        # ------------------------------------------------------ #
        run_evaluation(
            engine=engine,
            adapter=adapter,
            policy=policy,
            requests=requests,
            policy_records_dir=args.policy_records_dir,
            run_metadata=run_metadata,
            driver_start=driver_start,
        )
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
