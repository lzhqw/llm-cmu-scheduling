from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Generic, TypeVar

from vllm.v1.core.sched.request_queue import RequestQueue
from vllm.v1.request import Request, RequestStatus

from formal_experiment.policies.base import IndexKey, RequestView, WaitingIndexSpec


# reviewed
@dataclass(frozen=True, slots=True)
class PoppedRequestState:
    request_id: str
    status: RequestStatus
    computed_tokens: int


# reviewed
class _WaitingView:
    """供策略读取 IndexedWaitingQueue 中候选请求的只读视图。

    adapter 调用 self.waiting.view() 创建视图，策略在 decide(view) 中通过 view.waiting 访问它。
    len(view.waiting) 返回等待请求数，view.waiting.version 保存创建视图时的队列版本。

    - 限速准入策略用 view.waiting.iter_fcfs() 按等待队列顺序遍历 RequestView。
    - CMU、SVF、MC-SF 用 `with view.waiting.priority_cursor() as requests`，
      遍历 requests 时按策略优先级逐个得到 RequestView。
    - WAIT 用 `with view.waiting.group_keys_cursor() as keys` 遍历非空组的 key，
      例如 ("X",)。再用 view.waiting.iter_group(key) 遍历该组的 RequestView。
    """

    def __init__(self, queue: "IndexedWaitingQueue") -> None:
        self._queue = queue
        self._version = queue.version

    @property
    def version(self) -> int:
        return self._version

    def _check(self) -> None:
        assert self._version == self._queue.version

    def __len__(self) -> int:
        self._check()
        return len(self._queue)

    def iter_fcfs(self) -> Iterator[RequestView]:
        self._check()
        for request in self._queue._all.values():
            self._check()
            yield self._queue._to_view(request)

    @contextmanager
    def priority_cursor(self) -> Iterator[Iterator[RequestView]]:
        self._check()
        index = self._queue._policy_index
        assert index is not None and index.spec.kind == "priority"
        with index.key_cursor() as keys:
            def ordered() -> Iterator[RequestView]:
                for key in keys:
                    self._check()
                    assert index.count(key) == 1
                    for request in index.iter_key(key):
                        yield self._queue._to_view(request)

            iterator = ordered()
            try:
                yield iterator
            finally:
                iterator.close()

    @contextmanager
    def group_keys_cursor(self) -> Iterator[Iterator[IndexKey]]:
        self._check()
        index = self._queue._policy_index
        assert index is not None and index.spec.kind == "group"
        with index.key_cursor() as keys:
            def checked() -> Iterator[IndexKey]:
                for key in keys:
                    self._check()
                    yield key

            iterator = checked()
            try:
                yield iterator
            finally:
                iterator.close()

    def iter_group(self, key: IndexKey) -> Iterator[RequestView]:
        self._check()
        index = self._queue._policy_index
        assert index is not None and index.spec.kind == "group"
        for request in index.iter_key(key):
            self._check()
            yield self._queue._to_view(request)


# reviewed
class IndexedWaitingQueue(RequestQueue):
    def __init__(
            self,
            to_view: Callable[[Request], RequestView],
    ) -> None:
        self._to_view = to_view
        self._all: OrderedDict[str, Request] = OrderedDict()
        self._index_configured = False
        self._policy_index: PolicyWaitingIndex[Request] | None = None
        self._selection: deque[str] | None = None
        self._popped: list[PoppedRequestState] = []
        self.version = 0

    def configure_index(self, spec: WaitingIndexSpec | None) -> None:
        assert not self._index_configured and not self._all
        self._index_configured = True
        self._policy_index = PolicyWaitingIndex(spec) if spec is not None else None

    def _add(self, request: Request, front: bool) -> None:
        view = self._to_view(request)
        request_id = request.request_id
        assert self._index_configured and request_id not in self._all
        if self._policy_index is not None:
            self._policy_index.add(request_id, view, request, front=front)
        self._all[request_id] = request
        if front:
            self._all.move_to_end(request_id, last=False)
        self.version += 1

    def _remove(self, request: Request) -> None:
        request_id = request.request_id
        assert self._all.get(request_id) is request
        if self._policy_index is not None:
            indexed = self._policy_index.remove(request_id)
            assert indexed is request
        del self._all[request_id]
        self.version += 1

    def view(self) -> _WaitingView:
        return _WaitingView(self)

    def begin_step(self) -> None:
        assert self._selection is None
        self._popped.clear()

    def begin_selection(self, request_ids: tuple[str, ...]) -> None:
        assert self._selection is None
        assert len(request_ids) == len(set(request_ids))
        assert all(request_id in self._all for request_id in request_ids)
        self._selection = deque(request_ids)

    def end_selection(self) -> None:
        self._selection = None

    def popped_states(self) -> tuple[PoppedRequestState, ...]:
        return tuple(self._popped)

    def add_request(self, request: Request) -> None:
        self._add(request, front=False)

    def pop_request(self) -> Request:
        if self._selection is None:
            request = next(iter(self._all.values()))
        else:
            request = self._all[self._selection.popleft()]
        self._popped.append(
            PoppedRequestState(
                request.request_id,
                request.status,
                request.num_computed_tokens,
            )
        )
        self._remove(request)
        return request

    def peek_request(self) -> Request:
        if self._selection is None:
            return next(iter(self._all.values()))
        return self._all[self._selection[0]]

    def prepend_request(self, request: Request) -> None:
        self._add(request, front=True)

    def prepend_requests(self, requests: RequestQueue) -> None:
        for request in requests:
            self.prepend_request(request)

    def remove_request(self, request: Request) -> None:
        self._remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        present: OrderedDict[str, Request] = OrderedDict()
        for request in requests:
            if self._all.get(request.request_id) is request:
                present[request.request_id] = request
        for request in present.values():
            self._remove(request)

    def __bool__(self) -> bool:
        if self._selection is not None:
            return bool(self._selection)
        return bool(self._all)

    def __len__(self) -> int:
        return len(self._all)

    def __iter__(self) -> Iterator[Request]:
        return iter(self._all.values())


# reviewed
class IndexedMinHeap:
    """Min-heap with O(log n) deletion of a known unique key."""

    def __init__(self) -> None:
        self._heap: list[IndexKey] = []
        self._position: dict[IndexKey, int] = {}

    def _swap(self, left: int, right: int) -> None:
        heap = self._heap
        heap[left], heap[right] = heap[right], heap[left]
        self._position[heap[left]] = left
        self._position[heap[right]] = right

    def _sift_up(self, index: int) -> None:
        while index:
            parent = (index - 1) // 2
            if self._heap[parent] <= self._heap[index]:
                break
            self._swap(parent, index)
            index = parent

    def _sift_down(self, index: int) -> None:
        size = len(self._heap)
        while True:
            left = 2 * index + 1
            if left >= size:
                return
            right = left + 1
            child = right if right < size and self._heap[right] < self._heap[left] else left
            if self._heap[index] <= self._heap[child]:
                return
            self._swap(index, child)
            index = child

    def push(self, key: IndexKey) -> None:
        assert key not in self._position
        self._position[key] = len(self._heap)
        self._heap.append(key)
        self._sift_up(len(self._heap) - 1)

    def iter_sorted(self) -> Generator[IndexKey, None, None]:
        """Yield keys in order by comparing the roots of unvisited subtrees."""
        heap = self._heap
        subtree_roots = [(heap[0], 0)] if heap else []
        while subtree_roots:
            key, index = heappop(subtree_roots)
            yield key
            for child in (2 * index + 1, 2 * index + 2):
                if child < len(heap):
                    heappush(subtree_roots, (heap[child], child))

    def remove(self, key: IndexKey) -> None:
        index = self._position.pop(key)
        last = self._heap.pop()
        if index == len(self._heap):
            return
        self._heap[index] = last
        self._position[last] = index
        if index and self._heap[index] < self._heap[(index - 1) // 2]:
            self._sift_up(index)
        else:
            self._sift_down(index)


_Value = TypeVar("_Value")

# reviewed
class PolicyWaitingIndex(Generic[_Value]):
    """Policy-keyed waiting index; the canonical queue owns request state."""

    def __init__(self, spec: WaitingIndexSpec) -> None:
        self.spec = spec
        self._active_keys = IndexedMinHeap()
        self._request_key: dict[str, IndexKey] = {}
        self._buckets: dict[IndexKey, OrderedDict[str, _Value]] = {}
        self._cursor_active = False

    def add(
            self,
            request_id: str,
            request: RequestView,
            value: _Value,
            front: bool,
    ) -> None:
        assert not self._cursor_active
        assert request_id not in self._request_key
        key = self.spec.key(request)
        bucket = self._buckets.get(key)
        if self.spec.kind == "priority" and bucket is not None:
            raise AssertionError("priority index keys must be unique")
        if bucket is None:
            bucket = OrderedDict()
            self._buckets[key] = bucket
            self._active_keys.push(key)
        bucket[request_id] = value
        if front:
            bucket.move_to_end(request_id, last=False)
        self._request_key[request_id] = key

    def remove(self, request_id: str) -> _Value:
        assert not self._cursor_active
        key = self._request_key.pop(request_id)
        bucket = self._buckets[key]
        value = bucket.pop(request_id)
        if not bucket:
            del self._buckets[key]
            self._active_keys.remove(key)
        return value

    def count(self, key: IndexKey) -> int:
        return len(self._buckets.get(key, ()))

    def iter_key(self, key: IndexKey) -> Iterator[_Value]:
        return iter(self._buckets.get(key, {}).values())

    @contextmanager
    def key_cursor(self) -> Iterator[Iterator[IndexKey]]:
        assert not self._cursor_active
        self._cursor_active = True
        iterator = self._active_keys.iter_sorted()
        try:
            yield iterator
        finally:
            iterator.close()
            self._cursor_active = False
