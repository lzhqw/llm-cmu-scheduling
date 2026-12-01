"""按 reference 的目标负载准备真实或半合成 trace。

到达时刻由公共参考参数确定，任务校准复用这条时间轴。
"""
from __future__ import annotations

from hashlib import sha256
from math import ceil, fsum, isfinite
from pathlib import Path
import random

from formal_experiment.data_types import EngineConfig, RuntimeContext, TraceRequest, TraceMetadata
from formal_experiment.calibration import arrival_scale, peak_rates
from formal_experiment.policies._service_work import service_work
from formal_experiment.utils import (hash_json, hash_file, write_trace, read_json, iter_jsonl,
                                              experiment_path)

SOURCE_BIN_SECONDS = 60
SEED_NAMESPACE = "qwen_bailian_generated"


# reviewed
def _raw_source_path(root, scenario):
    """
    根据 source_manifest.json 中的 scenario 查找数据文件。
    e.g. scenario = "to_b" -> path = (root / "data/qwen_traceB_blksz_16.jsonl").resolve()
    """
    manifest = read_json(root / "data/source_manifest.json")
    source_files = {item["scenario"]: item["file"] for item in manifest["files"]}
    path = (root / "data" / source_files[scenario]).resolve(strict=True)
    if not path.is_relative_to(root / "data"):
        raise ValueError("raw source must remain under data/")
    return path


# reviewed
def _source_rows(root, scenario, filters):
    """返回 (原行号, 时间, s, o, 可选一阶矩, 可选二阶矩)；真实矩留到读 trace 时补齐。"""
    path = _raw_source_path(root, scenario)
    rows = []
    for index, item in enumerate(iter_jsonl(path)):
        timestamp, s, o = float(item["timestamp"]), int(item["input_length"]), int(item["output_length"])
        assert isfinite(timestamp) and timestamp >= 0, (f"invalid timestamp at record {index + 1}: {timestamp}")
        if s > 0 and o > 0 and s + o <= filters["max_model_len"]:
            rows.append((index, timestamp, s, o, item.get("observed_mean_o"), item.get("observed_second_moment_o")))
    if not rows:
        raise ValueError(f"empty eligible source: {scenario}")
    rows.sort(key=lambda row: row[1])
    return rows, hash_file(path), rows[-1][1]


# reviewed
def hash_trace_generation_inputs(config, task, raw_data_hash, reference_context):
    """
    对生成 trace 使用的输入条件计算 SHA256，供写入和复用检查共同使用。

    original 包含数据、引擎、参考模型、目标负载和 prompt_seed；
    synthetic 还使用 GMM 设置、到达种子、目标负载及参考模型等生成条件。
    """
    preparation = config["preparation"]
    # ------------------------------------------------------ #
    # 原始请求按参考工作量缩放一次到达间隔。
    # ------------------------------------------------------ #
    if task["workload"] == "original":
        payload = {
            "raw_data_hash": raw_data_hash,
            "reference": reference_context.parameters["step_model"],
            "capacity_tokens": reference_context.capacity_tokens,
            "engine": config["engine"],
            "target_rho": preparation["target_rho"],
            "prompt_seed": preparation["prompt_seed"],
        }
    # ------------------------------------------------------ #
    # 如果是 synthetic trace, 则还需要
    # 1.engine -> 例如max_model_len影响过滤哪些, prefill_chunk_tokens影响service_work计算
    # 2.reference -> step_model block_size和usable影响service_work计算
    # 3.gmm -> n_components, max_iter, tol影响拟合结果
    # 4.trace_bin_seconds 和 target_rho 影响到达率曲线
    # 5.生成source的时候, 还生成了wait所需的统计结果, wait_window_seconds影响peak_rates计算
    # 6.seed -> 影响采样结果
    # ------------------------------------------------------ #
    elif task["workload"] == "synthetic":
        payload = {
            "raw_data_hash": raw_data_hash,
            "engine": config["engine"],
            "reference": {
                "step_model": reference_context.parameters["step_model"],
                "block_size": reference_context.block_size,
                "usable_kv_blocks": reference_context.usable_kv_blocks,
            },
            "generation": {
                "gmm": preparation["gmm"],
                "prompt_seed": preparation["prompt_seed"],
                "trace_bin_seconds": preparation["trace_bin_seconds"],
                "target_rho": preparation["target_rho"],
                "wait_window_seconds": preparation["wait_window_seconds"],
            },
            "synthetic_seed": task["synthetic_seed"],
        }
    else:
        raise ValueError(f"invalid workload: {task['workload']}")
    return hash_json(payload)


# reviewed
def _fit_gmm_classes(rows, duration, gmm_options, filters, scenario):
    """
    拟合请求长度的 GMM，返回分箱计数、各类数量和整数类中心。
    rows: [(index, timestamp, s, o, mean_o, second_moment_o), ...]
    gmm_options: {"n_components": int, "max_iter": int, "tol": float, ...}
    filters: {"max_model_len": int}
    """
    import numpy as np
    from sklearn.mixture import GaussianMixture
    # ------------------------------------------------------ #
    # 拟合GMM
    # ------------------------------------------------------ #
    # 1. 取出 s, o, 对数化并标准化
    lengths = np.asarray([(row[2], row[3]) for row in rows], dtype=float)
    n_components = gmm_options["n_components"]
    features = np.log1p(lengths)
    # 2. 标准化特征
    feature_mean, feature_scale = features.mean(axis=0), features.std(axis=0)
    feature_scale[feature_scale == 0] = 1
    features = (features - feature_mean) / feature_scale
    # 3. 拟合 GMM
    gmm_model = GaussianMixture(covariance_type="full", init_params="kmeans", **gmm_options)
    print(f"GMM: fit {n_components} classes on {len(rows)} {scenario} requests", flush=True)
    gmm_model.fit(features)
    if not gmm_model.converged_:
        raise ValueError(f"{scenario} GMM did not converge; increase preparation.gmm.max_iter")
    # 4. 去标准化, 并按 s, o 排序, 得到整数类中心
    centers = np.expm1(gmm_model.means_ * feature_scale + feature_mean)
    order = sorted(range(n_components), key=lambda i: (centers[i, 0], centers[i, 1], i))
    # 5. 原始类别 -> 排序后的类别
    sorted_class = np.empty(n_components, dtype=int)
    sorted_class[order] = np.arange(n_components)
    # 6. 得到每个请求的类别, 统计每类数量, 检查是否有空类
    labels = sorted_class[gmm_model.predict(features)]
    counts = np.bincount(labels, minlength=n_components).tolist()
    if not all(counts):
        raise ValueError(f"{scenario} GMM has an empty MAP class; change the GMM fit settings")
    # 7. 将 centers 四舍五入为整数, 检查是否有重复或不合法的类中心
    representatives = [(int(centers[i, 0] + .5), int(centers[i, 1] + .5)) for i in order]
    if len(set(representatives)) != n_components or any(
            s <= 0 or o <= 0 or s + o > filters["max_model_len"]
            for s, o in representatives):
        raise ValueError(f"GMM must provide {n_components} distinct, eligible integer class centers")
    # 8. 统计每个bin每个类的数量, bin大小为 SOURCE_BIN_SECONDS
    bin_counts = np.zeros((ceil(duration / SOURCE_BIN_SECONDS), n_components), dtype=int)
    for row, label in zip(rows, labels, strict=True):
        # 最后一个请求恰好落在 bin 的右边界时，计入最后一个 bin。
        index = min(int(row[1] // SOURCE_BIN_SECONDS), len(bin_counts) - 1)
        bin_counts[index, label] += 1
    bin_counts = bin_counts.tolist()
    return bin_counts, counts, representatives


# reviewed
def _class_seed(synthetic_seed, class_id):
    # e.g. 11:qwen_bailian_generated:class-00
    key = f"{synthetic_seed}:{SEED_NAMESPACE}:{class_id}".encode("ascii")
    return int.from_bytes(sha256(key).digest()[:8], "big")


# reviewed
def _sample_requests(bin_counts, rate_scale, synthetic_seed, prompt_seed,
                     trace_bin_seconds, representatives):
    """Sample class/bin Poisson arrivals with fixed class-center lengths."""
    events = []
    for class_index in range(len(representatives)):
        rng = random.Random(_class_seed(synthetic_seed, f"class-{class_index:02d}"))
        for bin_index, class_counts in enumerate(bin_counts):
            count = class_counts[class_index]
            rate = count * rate_scale / trace_bin_seconds
            if rate <= 0.0:
                continue
            # 当在bin时间内,不断采样指数分布的offset,直到超过bin时间
            offset = rng.expovariate(rate)
            while offset < trace_bin_seconds:
                events.append((bin_index * trace_bin_seconds + offset, class_index))
                offset += rng.expovariate(rate)
    # Example: events = [(0.1, 0), (0.5, 1), (30.2, 0), (30.5, 1), ...]
    events.sort()
    requests = [
        TraceRequest(
            f"event-{index:08d}-class-{class_index:02d}",
            arrival, *representatives[class_index], 1., prompt_seed,
            class_id=f"class-{class_index:02d}",
        )
        for index, (arrival, class_index) in enumerate(events)
    ]
    return requests


# reviewed
def _generate_poisson_trace(preparation, task, class_data, reference_context, source_duration):
    """
    根据类统计和 reference_context 确定到达率，采样请求并构造理论到达率元数据。
    Input Example:
    preparation = {
        "prompt_seed": 42,
        "trace_bin_seconds": 30.0,
        "target_rho": 0.95,
        "wait_window_seconds": 60.0,
    }
    task = {"scenario": "to_b", "synthetic_seed": 11}
    class_data = (
        [[10, 5], [20, 15]],  # bin_counts：每个原始 60 秒 bin 中，各类的请求数
        [30, 20],            # counts：各类总请求数，即 bin_counts 按列求和
        [(128, 32), (512, 64)],  # representatives：各类中心的 (prompt_tokens, output_tokens)
    )
    reference_context：从 reference/p2/parameters.json 加载的 RuntimeContext，例如：
        a_pf=2e-5, a_kv=5e-8, b=0.007,
        block_size=16, usable_kv_blocks=9999,
        engine_config.prefill_chunk_tokens=4096。
    source_duration = 120.0  # 原始数据时长；生成时长为 2 × 30 = 60 秒
    """
    # ------------------------------------------------------ #
    # 1. 解包class_data, 取synthetic_seed, duration, rho
    # ------------------------------------------------------ #
    bin_counts, counts, representatives = class_data
    synthetic_seed = task["synthetic_seed"]
    duration = len(bin_counts) * preparation["trace_bin_seconds"]
    target_rho = preparation["target_rho"]
    # ------------------------------------------------------ #
    # 2. 计算每个类别的平均工作量以及总工作量，计算到达率倍率 rate_scale
    # ------------------------------------------------------ #
    works = [service_work(s, o, o * o,
                          a_pf=reference_context.a_pf, a_kv=reference_context.a_kv, b=reference_context.b,
                          capacity_tokens=reference_context.capacity_tokens,
                          prefill_chunk_tokens=reference_context.engine_config.prefill_chunk_tokens)
             for s, o in representatives]
    total_work = fsum(count * work for count, work in zip(counts, works, strict=True))
    rate_scale = target_rho * duration / total_work
    # ------------------------------------------------------ #
    # 3. 采样请求
    # SOURCE_BIN_SECONDS 决定原始数据每多少秒统计一次各类请求数。
    # trace_bin_seconds 决定生成时每个 bin 持续多久，用来计算采样到达率。
    # 时间轴按 trace_bin_seconds / SOURCE_BIN_SECONDS 缩放。
    # 例如从60秒改为30秒，生成时长减半，保留原来各时段的忙闲变化。
    # ------------------------------------------------------ #
    # NOTE: 如何调整到达率
    # len(bin_counts) * trace_bin_seconds → 生成的总时长 duration。
    # 如果每个 bin 都按原始统计数量生成，总工作量就是 total_work。
    # 现在把每个 bin 的期望请求数乘 rate_scale，那么期望总工作量也变成 total_work * rate_scale。
    # 要使平均负载达到 target_rho，total_work * rate_scale / duration = target_rho。
    # 因此 rate_scale = target_rho * duration / total_work。
    # rate = count * rate_scale / trace_bin_seconds，其中 count/trace_bin_seconds 是原始统计的到达率，rate_scale 是倍率。
    # |20|10|5| (180s) -> |20|10|5| (90s) -> e.g. total_work = 120 -> rate_scale = 0.95 * 90 / 120 = 0.7125
    # -> |14.25|7.125|3.5625| (90s) -> 采样的平均负载就是 rho = 0.95
    # ------------------------------------------------------ #
    requests = _sample_requests(bin_counts=bin_counts,
                                rate_scale=rate_scale,
                                synthetic_seed=synthetic_seed,
                                prompt_seed=preparation["prompt_seed"],
                                trace_bin_seconds=preparation["trace_bin_seconds"],
                                representatives=representatives)
    # ------------------------------------------------------ #
    # 4. 计算理论到达率模型
    # rates: 每个 bin 每个类的到达率，单位为 requests/second shape (bin_count, class_count)
    #   - e.g. [[0.1, 0.05, ...], [0.2, 0.15, ...], ...]
    # peaks: 每个类的滚动峰值到达率，单位为 requests/second e.g. [0.2, 0.15, ...]
    # 这两个参数用于计算WAIT的lambda_j
    # ------------------------------------------------------ #
    rates = [[count * rate_scale / preparation["trace_bin_seconds"] for count in class_counts] for class_counts in
             bin_counts]
    peaks = peak_rates(rates, preparation["trace_bin_seconds"], preparation["wait_window_seconds"])
    # ------------------------------------------------------ #
    # 5. 构造rate_model和trace_metadata
    # classes 单类示例
    # {"class_id": "class-00", "prompt_tokens": 128, "output_tokens": 32,
    #  "source_count": 30, "mean_service_work_seconds": 0.2,
    #  "theoretical_mean_lambda": 0.3, "theoretical_peak_lambda": 0.4}
    # ------------------------------------------------------ #
    classes = [{"class_id": f"class-{i:02d}", "prompt_tokens": s, "output_tokens": o,
                "source_count": counts[i], "mean_service_work_seconds": works[i],
                "theoretical_mean_lambda": counts[i] * rate_scale / duration,
                "theoretical_peak_lambda": peaks[i]}
               for i, (s, o) in enumerate(representatives)]
    rate_model = {"scenario": task["scenario"],
                  "duration_seconds": duration, "source_bin_seconds": SOURCE_BIN_SECONDS,
                  "trace_bin_seconds": preparation["trace_bin_seconds"], "rate_point_count": len(bin_counts),
                  "target_rho": target_rho, "source_native_rho": total_work / source_duration,
                  "unscaled_compressed_rho": total_work / duration, "rate_scale": rate_scale,
                  "classes": classes, "rates": rates, "wait_lambda_source": "per_class_rolling_peak",
                  "wait_window_seconds": preparation["wait_window_seconds"]}
    trace_metadata = TraceMetadata(
        workload="synthetic", duration_seconds=duration,
        class_count=len(representatives), synthetic_seed=synthetic_seed,
        target_rho=target_rho,
        rate_model=rate_model, rate_model_hash=hash_json(rate_model),
    )
    return trace_metadata, requests


# reviewed
def prepare_experiment_inputs(root, config, tasks):
    """生成传入任务的源 trace；本次调用中同一 scenario 共用一次内存拟合。"""
    # ------------------------------------------------------ #
    # 1. 取得实验目录和生成 source 所需的配置
    # ------------------------------------------------------ #
    root = Path(root).resolve()
    preparation = config["preparation"]
    engine_config = config["engine"]
    filters = {"max_model_len": engine_config["max_model_len"]}
    # ------------------------------------------------------ #
    sources = {}
    gmm_classes = {}
    reference_context = None
    report = {"tasks": []}
    # ------------------------------------------------------ #
    # 2. 遍历待生成任务，生成source trace
    # ------------------------------------------------------ #
    for task in tasks:
        # 拿到senario, outpu_dir
        scenario = task["scenario"]
        source_trace_path = experiment_path(root, "task_dir", run_id=config["run_id"],
                                            task_id=task["id"]) / "source.jsonl.gz"
        # 不同task可能使用同一个scenario, 只读取一次原始数据
        if scenario not in sources:
            sources[scenario] = _source_rows(root, scenario, filters)
        raw_rows, raw_data_hash, source_duration = sources[scenario]
        # 沿用原始请求和到达顺序，再统一缩放间隔。
        if reference_context is None:
            reference_parameters_path = experiment_path(root, "stage_dir", run_id=config["run_id"],
                                                        task_id="reference", stage="p2") / "parameters.json"
            reference_context = RuntimeContext.from_parameters_file(reference_parameters_path,
                                                                    EngineConfig(**engine_config))
        if task["workload"] == "original":
            requests = [TraceRequest(request_id=f"source-{row[0]:08d}",
                                     arrival_time=row[1],
                                     prompt_tokens=row[2],
                                     output_tokens=row[3],
                                     observed_mean_o=row[4],
                                     observed_second_moment_o=row[5],
                                     cost=1.,
                                     prompt_seed=preparation["prompt_seed"])
                        for row in raw_rows]
            requests, scaling = arrival_scale(requests, reference_context, source_duration,
                                              target_rho=preparation["target_rho"])
            trace_metadata = TraceMetadata(workload="original", duration_seconds=scaling["duration_seconds"],
                                           interval_scale=scaling["interval_scale"])
        # 合成 trace 用 GMM 拟合请求类别，再生成 Poisson 到达。
        elif task["workload"] == "synthetic":
            # 所有合成任务共用一次读取的参考参数。
            # 对于同一scenario, 只拟合一次GMM, 生成类统计
            if scenario not in gmm_classes:
                gmm_classes[scenario] = _fit_gmm_classes(raw_rows, source_duration, preparation["gmm"],
                                                         filters, scenario=scenario)
            # 对于所有不同的task都要重新采样
            trace_metadata, requests = _generate_poisson_trace(preparation, task, gmm_classes[scenario],
                                                               reference_context, source_duration)
        else:
            raise ValueError(f"invalid workload: {task['workload']}")
        # ------------------------------------------------------ #
        # 3. 更新meta信息, 写入trace文件
        # ------------------------------------------------------ #
        trace_metadata.target_rho = preparation["target_rho"]
        trace_metadata.target_rho_model_stage = "reference/p2"
        trace_metadata.scenario = scenario
        trace_metadata.filters = filters
        trace_metadata.raw_data_hash = raw_data_hash
        trace_metadata.max_num_batched_tokens = engine_config["max_num_batched_tokens"]
        trace_metadata.trace_generation_inputs_hash = hash_trace_generation_inputs(config, task, raw_data_hash,
                                                                                   reference_context)
        if not requests:
            raise ValueError(f"prepared source is empty: {task['id']}")
        trace_metadata = write_trace(source_trace_path, trace_metadata, requests)
        # ------------------------------------------------------ #
        # 4. 记录报告信息
        # ------------------------------------------------------ #
        print(f"{task['id']}: saved {len(requests)} requests; {source_trace_path}", flush=True)
        print(f"{task['id']} trace_requests_hash: {trace_metadata['trace_requests_hash']}", flush=True)
        report["tasks"].append({"id": task["id"], "request_count": len(requests), "source": str(source_trace_path),
                                "trace_requests_hash": trace_metadata["trace_requests_hash"]})
    return report
