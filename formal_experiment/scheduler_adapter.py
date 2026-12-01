from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import isfinite
from time import perf_counter
from typing import Any

from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from formal_experiment.indexed_waiting_queue import IndexedWaitingQueue
from formal_experiment.policies.base import (
    Policy,
    PreemptionMode,
    RequestView,
    StepPlan,
    StepView,
    StepOutcome,
    next_step_tokens,
)


# reviewed
@dataclass(frozen=True)
class RegisteredRequest:
    """Request metadata registered before the request enters vLLM."""

    arrival_seq: int
    prompt_tokens: int
    cost: float
    observed_mean_o: float
    observed_second_moment_o: float
    class_id: str | None = None


# reviewed
@dataclass(frozen=True)
class SchedulerStepRecord:
    """Scheduling decisions and aggregate state for one engine step."""

    step_id: int
    n_prefill: int
    n_kv: int
    kv_usage_before_execute: float
    usable_kv_blocks: int
    # ------------------------------------------------------ #
    running_count: int
    waiting_count: int
    waiting_cost: float
    # ------------------------------------------------------ #
    scheduled_tokens_by_request: dict[str, int]
    partial_prefill_blocks_by_request: dict[str, int]
    # ------------------------------------------------------ #
    admitted_request_ids: tuple[str, ...]
    paused_request_ids: tuple[str, ...]
    preempted_request_ids: tuple[str, ...]
    readmitted_request_ids: tuple[str, ...]
    finished_request_ids: tuple[str, ...]
    # ------------------------------------------------------ #
    policy_decide_time_seconds: float
    scheduler_time_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PolicySchedulerAdapter(Scheduler):
    """Apply policy decisions through the vLLM scheduler and record each step."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._policy: Policy | None = None
        self._prefill_chunk_tokens: int | None = None
        self._max_model_len: int | None = None
        self._registered: dict[str, RegisteredRequest] = {}
        self._prepared: tuple[StepView, StepPlan, float] | None = None  # 储存下一个step的调度计划
        self._step_record: SchedulerStepRecord | None = None
        self._step_id = 0
        self._draining = False
        self.last_enqueue_timing: tuple[str, float] | None = None
        self._policy_decide_stats: dict[str, int | float] = {
            "call_count": 0,
            "total_seconds": 0.0,
            "max_seconds": 0.0,
        }

    # reviewed
    def configure(self, policy: Policy, prefill_chunk_tokens: int, max_model_len: int) -> None:
        assert self._policy is None
        assert isinstance(self.waiting, FCFSRequestQueue) and not self.waiting
        assert len(self.kv_cache_config.kv_cache_groups) == 1
        if not self.scheduler_config.scheduler_reserve_full_isl:
            raise RuntimeError(f"{policy.name} requires scheduler_reserve_full_isl=True")
        # 不使用data parallel
        if self.parallel_config.data_parallel_size != 1:
            raise RuntimeError("formal replay requires data_parallel_size == 1")
        if policy.name != "vllm_default":
            # TODO: need check
            waiting = IndexedWaitingQueue(self._request_view)
            waiting.configure_index(policy.waiting_index_spec())
            self.waiting = waiting
        assert max_model_len > 0
        self._policy = policy
        self._prefill_chunk_tokens = prefill_chunk_tokens
        self._max_model_len = max_model_len

    def _enqueue_waiting_request(self, request: Request) -> None:
        start = perf_counter()
        super()._enqueue_waiting_request(request)
        self.last_enqueue_timing = request.request_id, perf_counter() - start

    # reviewed
    def register_request(
            self,
            request_id: str,
            arrival_seq: int,
            prompt_tokens: int,
            cost: float,
            observed_mean_o: float,
            observed_second_moment_o: float,
            class_id: str | None = None,
    ) -> None:
        assert request_id not in self._registered
        assert class_id is None or (isinstance(class_id, str) and class_id)
        self._registered[request_id] = RegisteredRequest(
            arrival_seq,
            prompt_tokens,
            cost,
            observed_mean_o,
            observed_second_moment_o,
            class_id,
        )

    # reviewed
    def _request_view(self, vllm_request: Request) -> RequestView:
        registered_request = self._registered[vllm_request.request_id]
        return RequestView(
            request_id=vllm_request.request_id,
            arrival_seq=registered_request.arrival_seq,
            prompt_tokens=registered_request.prompt_tokens,
            # 实际长度留在引擎和日志中，不提供给策略。
            observed_mean_o=registered_request.observed_mean_o,
            observed_second_moment_o=registered_request.observed_second_moment_o,
            cost=registered_request.cost,
            computed_tokens=vllm_request.num_computed_tokens,
            generated_tokens=vllm_request.num_output_tokens,
            is_preempted=vllm_request.status is RequestStatus.PREEMPTED,
            class_id=registered_request.class_id,
        )

    # reviewed
    def _step_view(self) -> StepView:
        assert self._prefill_chunk_tokens is not None and self._prefill_chunk_tokens > 0
        assert self._max_model_len is not None
        assert isinstance(self.waiting, IndexedWaitingQueue)
        return StepView(
            # 同一次回放中，策略看到的这六个值固定。两个调度上限在本步临时调整前读取。
            prefill_chunk_tokens=self._prefill_chunk_tokens,
            block_size=self.block_size,
            usable_kv_blocks=self.kv_cache_manager.block_pool.num_gpu_blocks - 1,  # 块池为 null block 预留一块
            max_model_len=self._max_model_len,
            max_num_batched_tokens=self.max_num_scheduled_tokens,
            max_num_seqs=self.max_num_active_reqs,
            running=tuple(self._request_view(request) for request in self.running),
            waiting=self.waiting.view(),
            draining=self._draining,
        )

    # reviewed
    def begin_drain(self) -> None:
        self._draining = True
        self._prepared = None

    # reviewed
    def _prepare(self) -> tuple[StepView, StepPlan, float]:
        assert self._policy is not None
        assert isinstance(self.waiting, IndexedWaitingQueue)
        # 自定义策略只管理 self.waiting；复用缓存计划前也要检查当前队列。
        assert not self.deferred_waiting
        assert not self.kv_holding_waiting
        if self._prepared is None or self._prepared[0].waiting.version != self.waiting.version:
            view = self._step_view()
            decide_start = perf_counter()
            plan = self._policy.decide(view)
            decide_time = perf_counter() - decide_start
            assert decide_time >= 0.0
            self._policy_decide_stats["call_count"] += 1
            self._policy_decide_stats["total_seconds"] += decide_time
            self._policy_decide_stats["max_seconds"] = max(self._policy_decide_stats["max_seconds"], decide_time)
            self._prepared = view, plan, decide_time
        return self._prepared

    # reviewed
    def has_schedulable_work(self) -> bool:
        assert self._policy is not None
        if self._policy.name == "vllm_default":
            return bool(self.running or self.waiting or self.kv_holding_waiting)
        view, plan, _ = self._prepare()
        # running order是None时，表示策略允许所有running request继续执行；否则只允许plan.run_order中的request执行。
        # admission order是None时，表示策略允许所有waiting request继续执行；否则只允许plan.admission_order中的request执行。
        # 因此当running order或admission order为空时，应当返回的是view.running或view.waiting的长度，而不是0。
        running_count = (len(view.running) if plan.run_order is None else len(plan.run_order))
        admission_count = (len(view.waiting) if plan.admission_order is None else len(plan.admission_order))
        # 如果running_count和admission_count都为0，则表示没有可调度的工作。
        return bool(running_count or admission_count)

    # reviewed
    def next_idle_duration(self) -> float | None:
        """Return the next policy wakeup without executing an empty GPU step."""
        assert self._policy is not None
        if self._policy.name == "vllm_default":
            return None
        view, _, _ = self._prepare()
        duration = self._policy.next_idle_duration(view)
        if duration is not None and (not isfinite(duration) or duration <= 0.0):
            raise RuntimeError("policy idle duration must be positive and finite")
        return duration

    # reviewed
    def advance_idle(self, duration_seconds: float) -> None:
        assert self._policy is not None
        assert isfinite(duration_seconds) and duration_seconds >= 0.0
        self._policy.advance_idle(duration_seconds)
        self._prepared = None

    # reviewed
    def _apply_running_order(self, run_order: tuple[str, ...] | None) -> tuple[list[Request], tuple[Request, ...]]:
        # 通过临时将paused request移出self.running, 使得vllm不调度paused request来实现pause
        running = list(self.running)
        if run_order is None:
            return running, ()
        request_by_id = {request.request_id: request for request in running}
        assert len(run_order) == len(set(run_order))
        assert set(run_order) <= set(request_by_id)
        selected = set(run_order)
        paused = tuple(request for request in running if request.request_id not in selected)
        self.running[:] = [request_by_id[request_id] for request_id in run_order]
        return running, paused

    # reviewed
    def _restore_paused(self, running_before: list[Request], paused: tuple[Request, ...]) -> None:
        """恢复self.running的顺序: 保留上一个step的running顺序，排除以完成的，并extend新的running request"""
        active_after_ids = {request.request_id for request in self.running}
        paused_ids = {request.request_id for request in paused}
        original_ids = {request.request_id for request in running_before}
        self.running[:] = ([request for request in running_before
                            if request.request_id in paused_ids or request.request_id in active_after_ids]
                           + [request for request in self.running
                              if request.request_id not in original_ids])

    # reviewed
    def _queued_requests(self) -> tuple[Request, ...]:
        queued = tuple(self.waiting) + tuple(self.kv_holding_waiting)
        assert len({request.request_id for request in queued}) == len(queued)
        return queued

    # reviewing
    def _record_step(
            self,
            output: Any,
            scheduled: dict[str, int],
            admitted: tuple[str, ...],
            readmitted: tuple[str, ...],
            preempted: tuple[str, ...],
            paused: tuple[str, ...],
            computed_before: dict[str, int],
            generated_before: dict[str, int],
            policy_decide_time: float,
    ) -> None:
        # 调度顺序: 调度前 -> schedule
        assert set(computed_before) == set(generated_before) == set(scheduled)
        prefill_by_request = {}
        for request_id, tokens in scheduled.items():
            g = generated_before[request_id]
            c = computed_before[request_id]
            # 恢复时把历史输出计入 prefill；只差最后 1 个 token 时按 decode 计数。
            recovering = g > 0 and c < self._registered[request_id].prompt_tokens + g - 1
            prefill_by_request[request_id] = min(
                tokens, max(self._registered[request_id].prompt_tokens + g * recovering - c, 0)
            )
        queued = self._queued_requests()
        self._step_record = SchedulerStepRecord(
            step_id=self._step_id,
            n_prefill=sum(prefill_by_request.values()),
            n_kv=sum(
                computed_before[request_id] + tokens
                for request_id, tokens in scheduled.items()
            ),
            kv_usage_before_execute=float(self.kv_cache_manager.usage),
            usable_kv_blocks=self.kv_cache_manager.block_pool.num_gpu_blocks - 1,
            running_count=len(self.running),
            waiting_count=len(queued),
            waiting_cost=sum(
                self._registered[request.request_id].cost
                for request in queued
            ),
            paused_request_ids=paused,
            scheduled_tokens_by_request=scheduled,
            partial_prefill_blocks_by_request={
                rid: len(self.kv_cache_manager.get_blocks(rid).blocks[0])
                for rid, tokens in scheduled.items()
                if computed_before[rid] + tokens < self._registered[rid].prompt_tokens + generated_before[rid]
            },
            admitted_request_ids=admitted,
            readmitted_request_ids=readmitted,
            preempted_request_ids=preempted,
            finished_request_ids=tuple(sorted(output.finished_req_ids)),
            policy_decide_time_seconds=policy_decide_time,
        )
        self._step_id += 1

    # reviewing
    def _schedule_vllm_default(self, throttle_prefills: bool) -> Any:
        """Observe one unmodified upstream scheduling step."""

        # ------------------------------------------------------ #
        # 1. 保存调度前每个请求的 status 和 num_computed_tokens
        # ------------------------------------------------------ #
        requests_before = tuple(self.running) + self._queued_requests()
        request_before_by_id = {request.request_id: request for request in requests_before}
        assert len(request_before_by_id) == len(requests_before)
        status_before = {request_id: request.status for request_id, request in request_before_by_id.items()}
        computed_before_all = {
            request_id: request.num_computed_tokens for request_id, request in request_before_by_id.items()
        }

        # ------------------------------------------------------ #
        # 2. 调用 vLLM schedule，从 output 读取 preempted 和 scheduled
        # ------------------------------------------------------ #
        original_budget = self.max_num_scheduled_tokens
        if len(requests_before) == 1:
            self.max_num_scheduled_tokens = min(original_budget, self._prefill_chunk_tokens)
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = original_budget
        preempted = tuple(sorted(output.preempted_req_ids or ()))
        scheduled = {request_id: int(tokens) for request_id, tokens in output.num_scheduled_tokens.items()}
        assert set(scheduled) <= set(request_before_by_id)

        # ------------------------------------------------------ #
        # 3. 根据 status_before 区分本步首次准入和重新准入的请求
        # ------------------------------------------------------ #
        admitted = tuple(
            request_id for request_id in scheduled if status_before[request_id] is RequestStatus.WAITING
        )
        readmitted = tuple(
            request_id for request_id in scheduled if status_before[request_id] is RequestStatus.PREEMPTED
        )

        # ------------------------------------------------------ #
        # 4. 构造 computed_before 和 generated_before，调用 _record_step() 记录本步统计
        # ------------------------------------------------------ #
        computed_before = {request_id: computed_before_all[request_id] for request_id in scheduled}
        # 本步模型尚未执行，此时读取的仍是本步之前已生成的 token 数。
        generated_before = {
            request_id: request_before_by_id[request_id].num_output_tokens
            for request_id in scheduled
        }
        self._record_step(
            output=output,
            scheduled=scheduled,
            admitted=admitted,
            readmitted=readmitted,
            preempted=preempted,
            paused=(),
            computed_before=computed_before,
            generated_before=generated_before,
            policy_decide_time=0.0,
        )
        return output

    # reviewed
    def _schedule_custom(self) -> Any:
        # ------------------------------------------------------ #
        # 1. 通过_prepare 拿到调度计划 plan
        # ------------------------------------------------------ #
        view, plan, policy_decide_time = self._prepare()
        self._prepared = None
        # ------------------------------------------------------ #
        # 2. 按 plan.run_order 调整 self.running，并保存调度前的 num_computed_tokens
        # running_before 保留调整前的 self.running，paused 保存本步暂停的请求。
        # 调度后，self._restore_paused(running_before, paused) 恢复 self.running 的相对顺序。
        # running_computed 保存 running_before 中每个请求的 num_computed_tokens。
        # running_computed 用于构造 computed_before。
        # self._record_step() 用 computed_before 计算 n_prefill、n_kv。
        # paused_ids 用于检查暂停的请求是否出现在 scheduled 中，并写入 paused_request_ids。
        # ------------------------------------------------------ #
        running_before, paused = self._apply_running_order(plan.run_order)
        running_computed = {
            request.request_id: request.num_computed_tokens
            for request in running_before
        }
        paused_ids = tuple(request.request_id for request in paused)
        # ------------------------------------------------------ #
        # 3. 设置本步的准入名单和并发上限
        # 初始化 self.waiting 本步的调度状态。
        # 根据 paused 调整 self.max_num_active_reqs。
        # 根据 plan.admission_order 设置 self.waiting._selection。
        # ------------------------------------------------------ #
        self.waiting.begin_step()
        active_cap = view.max_num_seqs - len(paused)
        if plan.admission_order is not None:
            self.waiting.begin_selection(plan.admission_order)
            # 这里是一个双重保险, 正常来讲通过_selection就已经限制了
            active_cap = min(active_cap, len(self.running) + len(plan.admission_order))
        self.max_num_active_reqs = active_cap
        # ------------------------------------------------------ #
        # 启用 chunked prefill 后，我们期望每个请求按 C、C、C、… 分块，每次调度它时处理一块。
        # C = view.prefill_chunk_tokens。最后剩余的 token 少于 C 时，一次处理完剩余部分。
        # 例如 C=4，A 有 10 个 prompt token，我们期望分三步处理 4、4、2 个。
        # self.max_num_scheduled_tokens 是整个 batch 在一个 step 里最多能调度的 token 数。
        # 若本步上限为 6，前面的请求已分到 4 个，轮到 A 时就只剩 2 个，vLLM 可能把 A 的第一块缩到 2 个。
        #
        # CMU、SVF、MC-SF 先从本步预算中扣除 view.running 的需求；若剩余预算放不下 A 的首块，
        # A 就留在 waiting。准入后，只要请求持续运行，后续每步需求只会持平或减少（如 4、4、2，随后 decode 每步 1）。
        # 因此在总预算固定时，这些策略按上述规则准入的请求不会在后续步骤自行超出预算。
        # WAIT 每步按预算选择 run_order 和 admission_order；限速准入策略只按本步准入名额选请求。
        #
        # 对 CMU、SVF、MC-SF 和 WAIT，按上述规则得到的 selected_running 理论上应在本步 token 预算内。
        # 如果按 plan.run_order 得到的 selected_running 仍然超预算，policy 没有指定此时还应暂停哪些请求。
        # 因此 adapter 在调用 vLLM 前用 assert 检查这些请求的 next_step_tokens 总和是否超过 view.max_num_batched_tokens。
        # plan.admission_order 中哪些请求能实际准入，由 vLLM 决定。调度返回后，再逐个检查 scheduled 中的 token 数
        # 是否等于对应请求的 next_step_tokens，包括本步新准入的请求。
        # ------------------------------------------------------ #
        selected_running = set(plan.run_order) if plan.run_order is not None else {r.request_id for r in view.running}
        assert sum(next_step_tokens(r, view.prefill_chunk_tokens) for r in view.running if
                   r.request_id in selected_running) <= view.max_num_batched_tokens, \
            "fixed prefill chunks exceed the batch token budget"
        # ------------------------------------------------------ #
        # 特殊情况: 当只有一个请求的时候，vllm不使用 chunked prefill (long_prefill_token_threshold)
        # 因此在这种情况下，adapter 将 max_num_scheduled_tokens 降到 prefill_chunk_tokens，以确保 vllm 只调度一块。
        # ------------------------------------------------------ #
        original_token_budget = self.max_num_scheduled_tokens
        admission_count = len(self.waiting) if plan.admission_order is None else len(plan.admission_order)
        if len(self.running) + admission_count == 1:
            self.max_num_scheduled_tokens = min(original_token_budget, view.prefill_chunk_tokens)
        # ------------------------------------------------------ #
        # 4. 调用 vLLM schedule，得到调度结果 output
        # ------------------------------------------------------ #
        try:
            output = super().schedule(False)
        finally:
            # 恢复max_num_scheduled_tokens和max_num_active_reqs，恢复self.running的顺序
            self.max_num_scheduled_tokens = original_token_budget
            if plan.admission_order is not None:
                self.waiting.end_selection()
            self.max_num_active_reqs = view.max_num_seqs
            self._restore_paused(running_before, paused)
        # ------------------------------------------------------ #
        # 5. 从 output 读取抢占和调度结果，核对暂停请求和每个请求的 token 数
        # ------------------------------------------------------ #
        # preempted = ("B",) 表示本步 vLLM 抢占了请求 B。
        # scheduled = {"A": 4, "C": 1} 表示本步 vLLM 给 A 分配了 4 个 token，给 C 分配了 1 个 token。
        # 再举一个没有抢占的 step：调度前 view.running 里只有 A，本步 vLLM 从 self.waiting 取出 D。
        # popped_by_id = {"D": PoppedRequestState("D", RequestStatus.WAITING, 0)}，D 出队时已计算 0 个 token。
        # known = {"A": A 的 RequestView, "D": D 的 RequestView}。循环后 known["D"].computed_tokens 恢复为出队时的 0。
        preempted = tuple(sorted(output.preempted_req_ids or ()))
        scheduled = {request_id: int(tokens) for request_id, tokens in output.num_scheduled_tokens.items()}
        assert not set(paused_ids) & set(scheduled)
        # 本step新admit的request
        popped_by_id = {state.request_id: state for state in self.waiting.popped_states()}
        # 调度前的running + 本步新admit的request，所有scheduled request都在known里
        known = {r.request_id: r for r in view.running} | {
            request_id: self._request_view(self.requests[request_id]) for request_id in popped_by_id
        }
        # 为了检查scheduled的token是否符合预期，需要使用调度前的num_computed_tokens计算next_step_tokens
        # 而调度后 num_computed_tokens 已变化；因此这里要使用PoppedRequestState中的num_computed_tokens
        # 这里是在vllm 修改num_computed_tokens之前记录的
        for request_id, state in popped_by_id.items():
            known[request_id] = replace(known[request_id], computed_tokens=state.computed_tokens)
        assert all(tokens == next_step_tokens(known[request_id], view.prefill_chunk_tokens)
                   for request_id, tokens in
                   scheduled.items()), "vLLM shortened a fixed prefill chunk to fill its budget"
        # ------------------------------------------------------ #
        # 6. 区分新准入和重新准入的请求，核对 plan.admission_order
        # ------------------------------------------------------ #
        admitted = tuple(
            request_id for request_id in scheduled if request_id in popped_by_id
            and popped_by_id[request_id].status is RequestStatus.WAITING
        )
        readmitted = tuple(
            request_id for request_id in scheduled if request_id in popped_by_id
            and popped_by_id[request_id].status is RequestStatus.PREEMPTED
        )
        # 每个准入请求都在admission_oder中
        if plan.admission_order is not None:
            allowed = set(plan.admission_order)
            assert set(admitted) | set(readmitted) <= allowed

        # ------------------------------------------------------ #
        # 7. 将实际调度结果 outcome 交给 policy，更新策略状态
        # e.g. 如果当前调度符合预期，_future_kv将预测推进一步，否则需要重算（加速方法）
        #      WAIT需要根据实际调度的request来扣除对应class的额度
        # ------------------------------------------------------ #
        outcome = StepOutcome(scheduled, admitted, readmitted, preempted)
        self._policy.check_and_commit_step(view, plan, outcome)

        # ------------------------------------------------------ #
        # 8. 构造 computed_before 和 generated_before，调用 _record_step() 记录本步统计
        # ------------------------------------------------------ #
        # Preempted requests may re-enter waiting with existing compute progress.
        popped_computed = {state.request_id: state.computed_tokens for state in popped_by_id.values()}
        computed_before = {
            request_id: (
                running_computed[request_id] if request_id in running_computed else popped_computed[request_id]
            )
            for request_id in scheduled
        }
        generated_before = {request_id: self.requests[request_id].num_output_tokens for request_id in scheduled}
        self._record_step(
            output=output,
            scheduled=scheduled,
            admitted=admitted,
            readmitted=readmitted,
            preempted=preempted,
            paused=paused_ids,
            computed_before=computed_before,
            generated_before=generated_before,
            policy_decide_time=policy_decide_time,
        )
        return output

    # reviewed
    def schedule(self, throttle_prefills: bool = False) -> Any:
        # Keep scheduler and observer time available for the timing breakdown.
        start = perf_counter()
        try:
            assert self._policy is not None
            assert self._step_record is None
            if self._policy.name == "vllm_default":
                return self._schedule_vllm_default(throttle_prefills)
            assert not throttle_prefills, "formal custom policies require throttle_prefills=False"
            return self._schedule_custom()
        finally:
            elapsed = perf_counter() - start
            if self._step_record is not None:
                self._step_record = replace(self._step_record, scheduler_time_seconds=elapsed)

    def _preempt_request(
            self,
            request: Request,
            timestamp: float,
            drop_stale_output: bool = False,
    ) -> None:
        assert self._policy is not None
        if self._policy.preemption_mode is not PreemptionMode.UPSTREAM:
            raise RuntimeError(f"Policy {self._policy.name!r} forbids preemption of request {request.request_id!r}")
        super()._preempt_request(
            request,
            timestamp,
            drop_stale_output=drop_stale_output,
        )

    def take_step_record(self) -> SchedulerStepRecord:
        assert self._step_record is not None
        record = self._step_record
        self._step_record = None
        return record

    def policy_decide_timing(self) -> dict[str, Any]:
        """Return timings for ``Policy.decide(view)`` calls only."""

        return {
            "clock": "time.perf_counter",
            "scope": (
                "Policy.decide(view) only; excludes StepView construction, "
                "adapter/vLLM scheduling, and engine execution"
            ),
            **self._policy_decide_stats,
            "mean_seconds": (
                self._policy_decide_stats["total_seconds"] / self._policy_decide_stats["call_count"]
                if self._policy_decide_stats["call_count"] else 0.0
            ),
        }


__all__ = [
    "PolicySchedulerAdapter",
    "SchedulerStepRecord",
]
