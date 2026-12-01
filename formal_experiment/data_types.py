from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any, Literal

REPLAY_CLOCK = "enqueue_check_step_idle"
ACTIVE_STEP_TIME = "active_step_time_seconds"


# reviewed
@dataclass(frozen=True)
class EngineConfig:
    model: str = "meta-llama/Llama-3.1-8B-Instruct"
    dtype: str = "auto"
    seed: int = 0  # vllm的随机种子
    max_model_len: int = 131072
    max_num_batched_tokens: int = 32_768
    prefill_chunk_tokens: int = 2048
    max_num_seqs: int = 8192
    block_size: int = 64
    gpu_memory_utilization: float = 0.90
    num_gpu_blocks_override: int | None = None

    def __post_init__(self) -> None:
        assert isinstance(self.model, str) and self.model
        assert self.max_model_len > 1
        assert self.max_num_batched_tokens > 0
        assert self.prefill_chunk_tokens > 0
        assert self.max_num_seqs > 0 and self.block_size > 0
        blocks = self.num_gpu_blocks_override
        assert blocks is None or (type(blocks) is int and blocks > 1), \
            "engine.num_gpu_blocks_override must be an integer greater than 1 when specified"

    def as_engine_kwargs(
            self,
            scheduler_cls: type[object],
            policy_name: str = "vllm_default",
    ) -> dict[str, Any]:
        assert isinstance(policy_name, str) and policy_name
        model = self.model
        if model.startswith(("./", "../")):
            model = str((Path(__file__).resolve().parent / model).resolve())
        return {
            "model": model,
            "dtype": self.dtype,
            "seed": self.seed,
            "max_model_len": self.max_model_len,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "max_num_seqs": self.max_num_seqs,
            "block_size": self.block_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "num_gpu_blocks_override": self.num_gpu_blocks_override,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "scheduling_policy": "fcfs",
            "scheduler_cls": scheduler_cls,
            "enable_chunked_prefill": True,
            "long_prefill_token_threshold": min(self.prefill_chunk_tokens, self.max_model_len),
            "long_prefill_token_threshold_adaptive": False,
            "scheduler_reserve_full_isl": True,
            "enable_prefix_caching": False,
            "async_scheduling": False,
            "disable_log_stats": True,
            "stream_interval": 1,
        }


@dataclass(frozen=True)
class RuntimeContext:
    """运行时合并的参数、引擎配置和资源；不写回参数文件。"""

    a_pf: float | None
    a_kv: float | None
    b: float | None
    block_size: int
    usable_kv_blocks: int
    engine_config: EngineConfig
    parameters: dict[str, Any]

    @property
    def capacity_tokens(self) -> int:
        return self.block_size * self.usable_kv_blocks

    @classmethod
    def from_parameters(cls, parameters, engine_config, block_size, usable_kv_blocks):
        step_model = parameters.get("step_model")
        runtime_context = cls(
            a_pf=float(step_model["a_pf"]) if step_model is not None else None,
            a_kv=float(step_model["a_kv"]) if step_model is not None else None,
            b=float(step_model["b"]) if step_model is not None else None,
            block_size=block_size,
            usable_kv_blocks=usable_kv_blocks,
            engine_config=engine_config,
            parameters=parameters,
        )
        if step_model is not None:
            assert all(isfinite(coefficient) and coefficient > 0
                       for coefficient in (runtime_context.a_pf, runtime_context.a_kv, runtime_context.b)
                       ), "step model coefficients must be finite and positive"
        assert runtime_context.block_size > 0 and runtime_context.usable_kv_blocks > 0
        return runtime_context

    @classmethod
    def from_parameters_file(cls, parameters_path: str | Path, engine_config: EngineConfig) -> "RuntimeContext":
        """Use the fixed KV allocation or read it from the fitted stage's replay."""
        from formal_experiment.utils import read_json

        parameters = read_json(parameters_path)
        assert "step_model" in parameters, "parameter file requires step_model"
        blocks = engine_config.num_gpu_blocks_override
        if blocks is None:
            stage_dir = Path(parameters_path).parent
            report = read_json(stage_dir / "calibration.json")
            run_metadata_path = stage_dir / report.get("policy", "vllm_default") / "run_meta.json"
            usable_kv_blocks = read_json(run_metadata_path)["usable_kv_blocks"]
        else:
            usable_kv_blocks = blocks - 1
        return cls.from_parameters(parameters, engine_config, block_size=engine_config.block_size,
                                   usable_kv_blocks=usable_kv_blocks)


@dataclass(slots=True)
class RunState:
    path: Path
    status: str = "running"
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    task: dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    scenario: str | None = None
    stage: str | None = None
    completed_policies: list[str] | None = None
    finished_at: str | None = None
    error: str | None = None
    fit_failure: dict[str, Any] | None = None

    def update(self, **changes: Any) -> None:
        """更新状态字段并写入 state.json。"""
        from formal_experiment.utils import write_json

        for name, value in changes.items():
            setattr(self, name, value)
        state = {name: value for name, value in asdict(self).items() if name != "path" and value is not None}
        write_json(self.path, state)


@dataclass
class TraceMetadata:
    """构造 trace 时使用的可变元数据；未使用的可选字段不写入 JSON。"""

    workload: Literal["reference", "original", "synthetic"] | None = None
    scenario: str | None = None
    duration_seconds: float | None = None
    engine_config_hash: str | None = None
    parameters_hash: str | None = None
    max_num_batched_tokens: int | None = None
    target_rho: float | None = None
    target_rho_model_stage: Literal["p1", "reference/p2"] | None = None
    realized_rho: float | None = None
    interval_scale: float | None = None

    # source 的生成条件和 GMM 专用信息。
    filters: dict[str, Any] | None = None
    raw_data_hash: str | None = None
    trace_generation_inputs_hash: str | None = None
    synthetic_seed: int | None = None
    class_count: int | None = None
    rate_model: dict[str, Any] | None = None
    rate_model_hash: str | None = None

    # 从文件读取时可带入；新 trace 的这些字段由 write_trace() 重新生成。
    request_count: int | None = None
    trace_requests_hash: str | None = None
    trace_id: str | None = None

    def update(self, **changes: Any) -> TraceMetadata:
        """清空按文件填写的字段，再用传入的值构造新 trace 的 metadata。"""
        trace_fields: dict[str, Any] = {
            "duration_seconds": None,
            "parameters_hash": None,
            "target_rho": None,
            "target_rho_model_stage": None,
            "realized_rho": None,
            "interval_scale": None,
            "rate_model": None,
            "rate_model_hash": None,
            "request_count": None,
            "trace_requests_hash": None,
            "trace_id": None,
        }
        trace_fields.update(changes)
        return replace(self, **trace_fields)

    def to_dict(self) -> dict[str, Any]:
        return {name: value for name, value in asdict(self).items() if value is not None}


# reviewed
@dataclass(frozen=True)
class TraceRequest:
    """实际请求和两个可选观察矩；真实观察值在 read_trace() 读取后补齐。"""

    request_id: str
    arrival_time: float
    prompt_tokens: int
    output_tokens: int  # 实际 o，决定引擎生成长度和结果核验。
    cost: float
    prompt_seed: int
    class_id: str | None = None
    observed_mean_o: float | None = None
    observed_second_moment_o: float | None = None

    def __post_init__(self) -> None:
        assert isinstance(self.request_id, str) and self.request_id
        assert self.arrival_time >= 0.0
        assert self.prompt_tokens > 0 and self.output_tokens > 0
        assert self.cost > 0.0
        assert isinstance(self.prompt_seed, int)
        assert self.class_id is None or (isinstance(self.class_id, str) and self.class_id)
        assert (self.observed_mean_o is None) == (self.observed_second_moment_o is None)
        if self.observed_mean_o is not None:
            assert isfinite(self.observed_mean_o) and self.observed_mean_o >= 1
            assert (isfinite(self.observed_second_moment_o)
                    and self.observed_second_moment_o >= self.observed_mean_o * self.observed_mean_o)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        if self.class_id is None:
            del row["class_id"]
        # 真实 O、O² 只作为运行时观察值，不重复写入 trace。
        if self.observed_mean_o is None or (self.observed_mean_o == self.output_tokens
                                            and self.observed_second_moment_o == self.output_tokens ** 2):
            del row["observed_mean_o"]
            del row["observed_second_moment_o"]
        return row


@dataclass
class RequestRecord:
    request_id: str
    arrival_time: float
    prompt_tokens: int
    output_tokens: int
    cost: float
    prompt_seed: int
    class_id: str | None = None
    submit_time: float | None = None
    first_admission_time: float | None = None
    first_output_time: float | None = None
    finish_time: float | None = None
    generated_tokens: int = 0
    preemption_count: int = 0
    readmission_count: int = 0
    finish_reason: str | None = None
    observed_mean_o: float | None = None
    observed_second_moment_o: float | None = None
    enqueue_time_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        if self.class_id is None:
            del row["class_id"]
        if self.observed_mean_o is None:
            del row["observed_mean_o"]
            del row["observed_second_moment_o"]
        return row
