"""分块 CTC 似然与帧伴随（可接 CPU 模型的梯度坐标）。

概率计算全部在 log 域进行（``logaddexp``），前向-后向按帧归一化避免长节目下溢。
帧通过 :class:`~alignment.exchange.ShardStore` 按需回读：

1. 前向按块推进，只保存块边界的前向向量（边界状态数远小于整段路径数）；
2. 后向逐块回读同一区间，在块内重放前向得到每帧 alpha，再算 beta 与帧伴随；
3. 活动工作区只保留当前块的浮点值、边索引与状态，并由 :class:`Workspace` 计量。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .automaton import SuperState, UnionNfa
from .exchange import ShardStore, SymbolTable

NEG_INF = -math.inf


class WorkspaceLimit(RuntimeError):
    """即使只处理单帧也超出工作区预算。"""


@dataclass
class Workspace:
    """活动工作区计量：浮点值、索引与状态各占一个 cell。"""

    budget: int
    peak: int = field(default=0)
    _active: int = field(default=0, init=False)

    def allocate(self, cells: int) -> None:
        self._active += cells
        self.peak = max(self.peak, self._active)
        if self._active > self.budget:
            raise WorkspaceLimit(
                f"活动工作区 {self._active} cells 超过预算 {self.budget}"
            )

    def release(self, cells: int) -> None:
        self._active -= cells
        if self._active < 0:
            raise RuntimeError("工作区计量出现负值")

    @property
    def active(self) -> int:
        return self._active


def stable_log_softmax(logits: np.ndarray) -> np.ndarray:
    """逐帧全符号 log-softmax。"""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def log_sum_exp(values: Sequence[float]) -> float:
    finite = [v for v in values if v != NEG_INF]
    if not finite:
        return NEG_INF
    result = finite[0]
    for value in finite[1:]:
        result = np.logaddexp(result, value)
    return result


@dataclass
class ChunkPlan:
    chunk_width: int
    estimated_cells_per_chunk: int
    per_frame_cells: tuple[int, ...]


class ChunkPlanner:
    """依据工作区预算估计每块最多能放多少帧。

    与 :class:`ChunkedCtc` 的实际计量同口径：每帧活跃量是前向/后向源与目标
    向量 ``4S`` 浮点加块帧 logits/伴随 ``2V`` 浮点；边表与超状态对象在自动机
    构造期落地、只读，不占按帧伸缩的活动工作区。
    """

    def __init__(self, union: UnionNfa, num_symbols: int, workspace: Workspace):
        self.union = union
        self.num_symbols = num_symbols
        self.workspace = workspace

    def _frame_cells(self, frame: int) -> int:
        layer = self.union.layers[frame]
        states = max(len(layer), 1)
        # 安全余量覆盖块内 alpha/beta 同时驻留与边界向量。
        return int((4 * states + 2 * self.num_symbols) * 1.3) + 4

    def plan(self) -> ChunkPlan:
        per_frame = tuple(self._frame_cells(t) for t in range(self.union.total_frames))
        width = max(per_frame, default=0)
        if width > self.workspace.budget:
            raise WorkspaceLimit(
                f"单帧至少需要 {width} cells，超过工作区预算 {self.workspace.budget}"
            )
        running = 0
        widest = 1
        for index, cells in enumerate(per_frame, start=1):
            if running + cells > self.workspace.budget:
                break
            running += cells
            widest = index
        return ChunkPlan(
            chunk_width=max(1, widest),
            estimated_cells_per_chunk=running or width,
            per_frame_cells=per_frame,
        )


@dataclass
class ForwardBackwardResult:
    log_mass: float
    """许可路径总对数概率（并集去重后的质量）。"""
    log_adjoints: np.ndarray
    """每帧每符号的伴随，形状 ``(帧数, 符号数)``，可直接回传 CPU 模型。"""
    read_count: int
    peak_cells: int
    chunk_width: int
    mass_is_zero: bool
    frame_gamma: np.ndarray
    """每帧每符号的路径后验质量 ``gamma``（softmax 雅可比之前的占用质量）。"""


def _layer_index(union: UnionNfa, frame: int):
    states = tuple(union.layers[frame])
    index = {state: i for i, state in enumerate(states)}
    targets = tuple(
        dict.fromkeys(
            edge.target
            for edges in union.layers[frame].values()
            for edge in edges
        )
    )
    target_index = {state: i for i, state in enumerate(targets)}
    return states, index, targets, target_index


class ChunkedCtc:
    """在并集自动机上跑分块前向-后向并产生帧伴随。"""

    def __init__(
        self,
        union: UnionNfa,
        store: ShardStore,
        symbols: SymbolTable,
        workspace: Workspace,
        chunk_width: int | None = None,
    ):
        self.union = union
        self.store = store
        self.symbols = symbols
        self.workspace = workspace
        plan = ChunkPlanner(union, len(symbols.symbols), workspace).plan()
        self.plan = plan
        self.chunk_width = chunk_width or plan.chunk_width
        if self.chunk_width < 1:
            raise ValueError("块宽至少为 1 帧")
        self._states: list[tuple[SuperState, ...]] = []
        self._indexes: list[dict[SuperState, int]] = []
        self._targets: list[tuple[SuperState, ...]] = []
        self._target_indexes: list[dict[SuperState, int]] = []
        for frame in range(union.total_frames):
            states, index, targets, target_index = _layer_index(union, frame)
            self._states.append(states)
            self._indexes.append(index)
            self._targets.append(targets)
            self._target_indexes.append(target_index)

    # -- 单层递推 ---------------------------------------------------------

    def _forward_one(
        self,
        alpha: np.ndarray,
        frame: int,
        log_probs_row: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        states = self._states[frame]
        target_index = self._target_indexes[frame]
        out = np.full(len(target_index), NEG_INF)
        for source, state in enumerate(states):
            base = alpha[source]
            if base == NEG_INF:
                continue
            for edge in self.union.layers[frame][state]:
                value = base + log_probs_row[edge.symbol_id]
                target = target_index[edge.target]
                out[target] = np.logaddexp(out[target], value)
        normalizer = log_sum_exp(list(out))
        if normalizer != NEG_INF:
            out -= normalizer
        return out, normalizer

    def _backward_one(
        self,
        beta_next: np.ndarray,
        frame: int,
        log_probs_row: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        states = self._states[frame]
        target_index = self._target_indexes[frame]
        out = np.full(len(states), NEG_INF)
        for source, state in enumerate(states):
            terms = []
            for edge in self.union.layers[frame][state]:
                terms.append(
                    log_probs_row[edge.symbol_id] + beta_next[target_index[edge.target]]
                )
            out[source] = log_sum_exp(terms)
        normalizer = log_sum_exp(list(out))
        if normalizer != NEG_INF:
            out -= normalizer
        return out, normalizer

    # -- 主流程 -----------------------------------------------------------

    def run_forward_backward(self) -> ForwardBackwardResult:
        t_total = self.union.total_frames
        v_count = len(self.symbols.symbols)

        first_index = self._indexes[0]
        alpha0 = np.full(len(first_index), NEG_INF)
        alpha0[first_index[self.union.start_super]] = 0.0

        chunk = self.chunk_width
        boundary_alpha: dict[int, np.ndarray] = {0: alpha0.copy()}
        boundary_norm: dict[int, float] = {}
        current = alpha0
        self.workspace.allocate(alpha0.size)
        for block_start in range(0, t_total, chunk):
            block_end = min(t_total, block_start + chunk)
            view = self.store.read_range(block_start, block_end)
            log_probs = stable_log_softmax(view.logits)
            self.workspace.allocate(log_probs.size)
            for offset, frame in enumerate(range(block_start, block_end)):
                current, normalizer = self._forward_one(
                    current, frame, log_probs[offset]
                )
                boundary_norm[frame] = normalizer
                if frame + 1 < t_total and (frame + 1) % chunk == 0:
                    boundary_alpha[frame + 1] = current.copy()
                    self.workspace.allocate(current.size)
            self.workspace.release(log_probs.size)
        self.workspace.release(alpha0.size)

        accept = self.union.accepting[t_total - 1]
        final_target_index = self._target_indexes[t_total - 1]
        accept_idx = [final_target_index[s] for s in accept]
        log_mass = (
            sum(v for v in boundary_norm.values() if v != NEG_INF)
            + log_sum_exp([current[i] for i in accept_idx])
        )
        mass_is_zero = log_mass == NEG_INF

        log_adjoints = np.zeros((t_total, v_count))
        frame_gamma = np.zeros((t_total, v_count))
        # beta 生活在每层的目标索引空间；末层目标就是接受超状态。
        beta_next = np.full(len(final_target_index), NEG_INF)
        for i in accept_idx:
            beta_next[i] = 0.0
        self.workspace.allocate(beta_next.size)

        blocks = list(range(0, t_total, chunk))
        for block_start in reversed(blocks):
            block_end = min(t_total, block_start + chunk)
            view = self.store.read_range(block_start, block_end)
            log_probs = stable_log_softmax(view.logits)
            self.workspace.allocate(log_probs.size)
            width = block_end - block_start
            # 块内重放前向（只在本块活动区内）：边界向量由前向阶段计量，
            # 块内每帧新产生的 alpha/beta 各申请一次，块末统一释放。
            alphas: list[np.ndarray] = []
            alpha = boundary_alpha[block_start].copy()
            block_allocated = 0
            for offset in range(width):
                alphas.append(alpha)
                next_alpha, _ = self._forward_one(
                    alpha, block_start + offset, log_probs[offset]
                )
                alpha = next_alpha
                if offset < width - 1:
                    self.workspace.allocate(alpha.size)
                    block_allocated += alpha.size
            betas: list = [None] * (width + 1)
            betas[width] = beta_next
            for offset in range(width - 1, -1, -1):
                beta, _ = self._backward_one(
                    betas[offset + 1], block_start + offset, log_probs[offset]
                )
                betas[offset] = beta
                if offset > 0:
                    self.workspace.allocate(beta.size)
                    block_allocated += beta.size
            for offset in range(width):
                frame = block_start + offset
                states = self._states[frame]
                target_index = self._target_indexes[frame]
                log_gamma = np.full(v_count, NEG_INF)
                for source, state in enumerate(states):
                    a = alphas[offset][source]
                    if a == NEG_INF:
                        continue
                    for edge in self.union.layers[frame][state]:
                        value = (
                            a
                            + log_probs[offset, edge.symbol_id]
                            + betas[offset + 1][target_index[edge.target]]
                        )
                        log_gamma[edge.symbol_id] = np.logaddexp(
                            log_gamma[edge.symbol_id], value
                        )
                if not mass_is_zero:
                    log_gamma -= log_mass
                gamma = np.where(np.isneginf(log_gamma), 0.0, np.exp(log_gamma))
                probs = np.exp(log_probs[offset])
                frame_gamma[frame] = gamma
                log_adjoints[frame] = gamma - probs * gamma.sum()
            self.workspace.release(block_allocated)
            self.workspace.release(log_probs.size)
            beta_next = betas[0]
        self.workspace.release(len(final_target_index))

        return ForwardBackwardResult(
            log_mass=log_mass,
            log_adjoints=log_adjoints,
            read_count=self.store.read_count,
            peak_cells=self.workspace.peak,
            chunk_width=chunk,
            mass_is_zero=mass_is_zero,
            frame_gamma=frame_gamma,
        )
