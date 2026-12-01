from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, replace
import gzip
from hashlib import file_digest, sha256
from itertools import chain
import json
import os
from pathlib import Path
import random
from typing import Any, Iterable, Iterator

from formal_experiment.data_types import EngineConfig, TraceRequest, TraceMetadata

# ------------------------------------------------------ #
# 带实验变量的目录规则
# ------------------------------------------------------ #
# 目录结构（按需生成）
# runs/
# └── {run_id}/
#     ├── metrics.csv
#     ├── summary.txt
#     ├── reference/                       # 参考校准，task_id="reference"
#     │   └── {stage}/                     # p0、p1、p2
#     │       ├── trace.jsonl.gz
#     │       ├── parameters.json          # p2 的参数供本轮各任务共用
#     │       ├── calibration.json         # 拟合、窗口和缩放报告
#     │       ├── vllm_default.out
#     │       └── vllm_default/             # steps.jsonl、requests.jsonl、run_meta.json
#     └── {task_id}/
#         ├── source.jsonl.gz
#         ├── state.json
#         ├── {stage}/                     # p0、p1、p2、final
#         │   ├── trace.jsonl.gz
#         │   ├── parameters.json          # 仅 p0/p1/p2 生成；final 读取 p2 的参数
#         │   ├── calibration.json         # 仅 p0/p1/p2 生成
#         │   ├── {policy}.out
#         │   └── {policy}/
#         │       ├── steps.jsonl
#         │       ├── requests.jsonl
#         │       └── run_meta.json
#         └── wait_calibration/
#             ├── report.json
#             └── attempt-{attempt:02d}/
#                 ├── trace.jsonl.gz
#                 ├── parameters.json
#                 ├── wait_fractional_paced_safe.out
#                 └── wait_fractional_paced_safe/  # 同样保存三类执行记录
PATH_RULES = {
    "run_dir": "runs/{run_id}",
    "task_dir": "runs/{run_id}/{task_id}",
    "stage_dir": "runs/{run_id}/{task_id}/{stage}",
    "policy_records_dir": "runs/{run_id}/{task_id}/{stage}/{policy_name}",
    "wait_calibration_dir": "runs/{run_id}/{task_id}/wait_calibration",
}


def experiment_path(root: Path, name: str, **fields: str) -> Path:
    """用 run_id、task_id、stage、policy 等变量填充指定路径规则。"""
    return root / PATH_RULES[name].format(**fields)


# reviewed
def canonical_json_bytes(value: Any) -> bytes:
    """Serialize a Python value into deterministic UTF-8 JSON bytes.

    Example:
        canonical_json_bytes({"b": 2, "a": 1}) == b'{"a":1,"b":2}'
        canonical_json_bytes("hello") == b'"hello"'
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def hash_json(value: Any) -> str:
    """Return the SHA256 digest of a Python value's canonical JSON form."""
    return sha256(canonical_json_bytes(value)).hexdigest()


def hash_engine_config(engine_config: EngineConfig) -> str:
    """Return the SHA256 hash of the engine configuration's JSON content."""
    return hash_json(asdict(engine_config))


def read_json(path: str | Path) -> Any:
    """读取一个 JSON 值；业务约束由调用方检查。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


# reviewed
def write_json(path: str | Path, value: Any) -> None:
    """写入 JSON 并创建父目录；已有文件直接覆盖。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            value,
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")


# reviewed
def write_jsonl(
        path: str | Path,
        rows: Iterable[dict[str, Any]],
) -> None:
    """逐行写 JSON 并创建父目录，支持 .gz；已有文件直接覆盖。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as raw:
        stream = (gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0)
                  if target.suffix == ".gz" else nullcontext(raw))
        with stream as handle:
            for row in rows:
                handle.write(canonical_json_bytes(row) + b"\n")

# reviewed
def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """逐行解析并产出 JSON 记录；支持普通文件和 .gz 文件。"""
    target = Path(path)
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


# reviewed
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取全部 JSONL 记录；需要流式处理时直接使用 iter_jsonl()。"""
    return list(iter_jsonl(path))


# reviewed
def resolve_log_path(path: str | Path) -> Path:
    """Return an existing native log or its compressed download copy."""
    path = Path(path)
    if path.suffix == ".jsonl" and not path.exists():
        compressed = path.with_suffix(".jsonl.gz")
        if compressed.is_file():
            return compressed
    assert path.is_file(), f"missing log: {path}"
    return path


# reviewed
def hash_file(path: str | Path) -> str:
    """Return the SHA256 hash of a file without loading it all into memory."""
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def hash_experiment_code(code_root: str | Path | None = None) -> str:
    """Return the SHA256 hash of selected experiment code paths and contents."""
    root = (
        Path(code_root).resolve()
        if code_root is not None else Path(__file__).resolve().parent
    )
    paths = [
        root / "data_types.py",
        *root.glob("__init__.py"),
        root / "utils.py",
        root / "scheduler_adapter.py",
        root / "indexed_waiting_queue.py",
        root / "evaluate_policy.py",
        *root.glob("run_experiment.py"),
        *root.glob("calibration.py"),
        *root.glob("analyze_results.py"),
        *root.glob("validation.py"),
        *root.joinpath("jobs").glob("run_experiment.sbatch"),
        root / "environment" / "requirements.txt",
        *root.joinpath("policies").glob("*.py"),
        *root.joinpath("data").glob("*.py"),
    ]
    value = sha256()
    for path in sorted(paths):
        value.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        value.update(path.read_bytes())
    return value.hexdigest()


# reviewed
def create_engine(
        engine_config: EngineConfig,
        policy_name: str = "vllm_default",
) -> tuple[Any, str]:
    # ------------------------------------------------------ #
    # 1. 关闭独立进程, 禁止request id随机后缀，禁止flashinfer
    # ------------------------------------------------------ #
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    # ------------------------------------------------------ #
    # 2. 导入 vllm
    # ------------------------------------------------------ #
    import vllm
    from vllm import LLMEngine
    from vllm.engine.arg_utils import EngineArgs
    from formal_experiment.scheduler_adapter import PolicySchedulerAdapter
    # ------------------------------------------------------ #
    # 3. 创建vllm引擎
    # ------------------------------------------------------ #
    engine_args = EngineArgs(
        **engine_config.as_engine_kwargs(
            PolicySchedulerAdapter,
            policy_name=policy_name,
        ),
    )
    engine = LLMEngine.from_engine_args(
        engine_args,
        enable_multiprocessing=False,
    )
    return engine, str(vllm.__version__)


# reviewed
def hash_trace_requests(requests: Iterable[TraceRequest]) -> str:
    """对请求内容及预测矩计算 SHA256；不包含 metadata 或补齐的真实观察值。"""
    value = sha256()
    for request in requests:
        value.update(canonical_json_bytes(request.to_dict()) + b"\n")
    return value.hexdigest()


# reviewed
def write_trace(
        trace_path: str | Path,
        trace_metadata: TraceMetadata,
        requests: Iterable[TraceRequest],
) -> dict[str, Any]:
    """刷新请求数量、摘要和 ID 后写 trace；已有文件直接覆盖。"""
    requests = tuple(requests)
    requests_hash = hash_trace_requests(requests)
    updated_trace_metadata = replace(trace_metadata,
                                     request_count=len(requests),
                                     trace_requests_hash=requests_hash,
                                     trace_id=requests_hash[:16])
    serialized = updated_trace_metadata.to_dict()
    write_jsonl(trace_path, chain((serialized,), (request.to_dict() for request in requests)))
    return serialized


# reviewed
def read_trace(
        trace_path: str | Path,
) -> tuple[dict[str, Any], tuple[TraceRequest, ...]]:
    """读取、核对 trace；真实请求读入后才以 O、O² 补齐两个观察矩。"""
    rows = iter_jsonl(trace_path)
    trace_metadata = next(rows, None)
    assert trace_metadata is not None, "empty trace"
    requests = tuple(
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
        for row in rows
    )
    # 请求不能为空, 请求ID必须唯一, 请求数量必须与metadata中的request_count一致, trace_requests_hash 必须匹配, 请求的到达时间必须按升序排列
    assert requests
    assert len({request.request_id for request in requests}) == len(requests)
    assert len(requests) == int(trace_metadata["request_count"])
    assert hash_trace_requests(requests) == trace_metadata["trace_requests_hash"]
    assert tuple(request.arrival_time for request in requests) == tuple(
        sorted(request.arrival_time for request in requests)
    )
    return trace_metadata, tuple(
        replace(request, observed_mean_o=float(request.output_tokens),
                observed_second_moment_o=float(request.output_tokens ** 2))
        if request.observed_mean_o is None else request
        for request in requests
    )


def deterministic_prompt_token_ids(
        prompt_seed: int,
        prompt_tokens: int,
        vocabulary_size: int,
) -> list[int]:
    """Generate deterministic prompt token IDs from a local seeded PRNG."""
    assert vocabulary_size > 512 and prompt_tokens > 0
    rng = random.Random(prompt_seed)
    return [
        rng.randrange(256, vocabulary_size)
        for _ in range(prompt_tokens)
    ]
