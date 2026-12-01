"""CTC 分层 NFA 与多转写并集。

路径语义（与交换格式一致）：

* 每个 NFA 状态对应一帧可能发出的符号：偶数状态 ``2i`` 发空白，奇数状态 ``2i+1``
  发第 ``i`` 个字位符号；
* 相邻同符号的两个字位不能直接相连，必须经过中间空白状态——逐帧贪心把一次拖长
  发声当成两个字的问题由此在路径层面排除；
* 同一字位可以占用多个连续帧，且进入该字位状态的每一帧都必须落在它的半开窗口内；
* 多条转写记录的 NFA 做并集后确定化，同一条发射序列即使被多行记录同时许可，
  在并集自动机里也只有一个超状态、质量只计一次。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from .exchange import Entry, SymbolTable

BLANK_BIT = 0  # 偶数状态：空白


@dataclass(frozen=True)
class Edge:
    """一层上的一条边：发射 ``symbol_id`` 后进入 ``target`` 状态。"""

    target: int
    symbol_id: int


class EntryNfa:
    """单行转写的 CTC NFA。

    状态数为 ``2L+1``：``2i`` 是字位 ``i`` 前的空白态，``2i+1`` 是字位 ``i``
    的发射态。空文本（``L=0``）只剩一个空白态，只许可全空白解释。
    """

    def __init__(self, entry: Entry, symbols: SymbolTable):
        self.entry = entry
        self.symbols = symbols
        self.label_ids = tuple(symbols.id_of(s) for s in entry.text)
        self.num_labels = len(entry.text)
        self.num_states = 2 * self.num_labels + 1
        self.start_state = 0
        self.final_states = frozenset(
            {2 * self.num_labels, 2 * self.num_labels - 1}
            if self.num_labels
            else {0}
        )
        # 结构身份只依赖符号序列与窗口，与条目 ID/录入顺序无关。
        self.structural_key = (self.label_ids, entry.windows)
        self._layer_cache: dict[int, tuple[Edge, ...]] = {}

    def _window_allows(self, label_index: int, frame: int) -> bool:
        window = self.entry.windows[label_index]
        if window is None:
            return True
        lo, hi = window
        return lo <= frame < hi

    def outgoing(self, frame: int) -> tuple[Edge, ...]:
        """帧 ``frame`` 上该 NFA 的全部出边。"""
        cached = self._layer_cache.get(frame)
        if cached is not None:
            return cached
        edges: list[Edge] = []
        blank_id = self.symbols.blank_id
        for state in range(self.num_states):
            # 停留：发射当前状态自己的符号。
            if state % 2 == BLANK_BIT:
                edges.append(Edge(state, blank_id))
            else:
                label_index = state // 2
                if self._window_allows(label_index, frame):
                    edges.append(Edge(state, self.label_ids[label_index]))
            # 前进一个状态。
            nxt = state + 1
            if nxt < self.num_states:
                if nxt % 2 == BLANK_BIT:
                # 进入空白态：空白不受字位窗口限制。
                    edges.append(Edge(nxt, blank_id))
                else:
                    label_index = nxt // 2
                    if self._window_allows(label_index, frame):
                        edges.append(Edge(nxt, self.label_ids[label_index]))
            # 前进两个状态：只能从字位态跳过中间空白，且相邻字位符号不同。
            jump = state + 2
            if jump < self.num_states and state % 2 == 1 and jump % 2 == 1:
                left = state // 2
                right = jump // 2
                if self.label_ids[left] != self.label_ids[right]:
                    if self._window_allows(right, frame):
                        edges.append(Edge(jump, self.label_ids[right]))
        result = tuple(edges)
        self._layer_cache[frame] = result
        return result

    def reachable_states(self, frame: int) -> frozenset[int]:
        return frozenset({edge.target for edge in self.outgoing(frame)})


SuperState = frozenset[tuple[tuple, int]]  # (NFA 结构键, NFA 内状态)


class UnionNfa:
    """若干条转写 NFA 的并集，按帧逐层确定化。

    超状态是 ``{(条目 NFA 结构键, 条目内状态), ...}``；同一发射序列在多行记录下
    汇合到同一个超状态，因此许可质量天然去重。
    """

    def __init__(self, nfas: Sequence[EntryNfa], total_frames: int):
        if not nfas:
            raise ValueError("并集至少需要一条转写记录")
        self.nfas = tuple(nfas)
        self.total_frames = total_frames
        self._by_key = {nfa.structural_key: nfa for nfa in nfas}
        self.layers: list[dict[SuperState, tuple[Edge, ...]]] = []
        self.accepting: list[frozenset[SuperState]] = []
        self._build()

    @property
    def start_super(self) -> SuperState:
        return frozenset(
            (nfa.structural_key, nfa.start_state) for nfa in self.nfas
        )

    def _build(self) -> None:
        current = {self.start_super}
        for frame in range(self.total_frames):
            layer: dict[SuperState, list[Edge]] = {}
            next_layer: set[SuperState] = set()
            accepting: set[SuperState] = set()
            for super_state in current:
                grouped: dict[int, set[tuple, int]] = {}
                for key, state in super_state:
                    nfa = self._by_key[key]
                    for edge in nfa.outgoing(frame):
                        grouped.setdefault(edge.symbol_id, set()).add(
                            (key, edge.target)
                        )
                edges: list[Edge] = []
                for symbol_id, components in grouped.items():
                    target = frozenset(components)
                    edges.append(Edge(target, symbol_id))
                    next_layer.add(target)
                layer[super_state] = tuple(edges)
            for super_state in next_layer:
                for key, state in super_state:
                    if state in self._by_key[key].final_states:
                        accepting.add(super_state)
                        break
            if frame == self.total_frames - 1:
                # 末层只保留「落点仍可接受」的边，并给接受超状态补空白自环：
                # 接受后的尾部空白仍属于该路径，也让最后一帧的帧伴随有定义。
                blank_id = self.nfas[0].symbols.blank_id
                final_layer: dict[SuperState, list[Edge]] = {}
                for super_state, edges in layer.items():
                    kept = [edge for edge in edges if edge.target in accepting]
                    if kept:
                        final_layer[super_state] = kept
                for super_state in accepting:
                    existing_edges = list(final_layer.get(super_state, ()))
                    if not any(edge.symbol_id == blank_id for edge in existing_edges):
                        existing_edges.append(Edge(super_state, blank_id))
                    final_layer[super_state] = tuple(existing_edges)
                layer = final_layer
                next_layer = set(accepting)
            self.layers.append(layer)
            self.accepting.append(frozenset(accepting))
            current = next_layer

    def max_super_states(self) -> int:
        return max((len(layer) for layer in self.layers), default=0)

    def layer_edges(self, frame: int) -> dict[SuperState, tuple[Edge, ...]]:
        return self.layers[frame]

    def is_accepting(self, frame: int, super_state: SuperState) -> bool:
        return super_state in self.accepting[frame]

    # -- 路径集合身份 -----------------------------------------------------

    def fingerprint(self) -> tuple:
        """许可路径集合的规范指纹。

        只依赖自动机结构（符号、窗口、帧数），与条目顺序、条目 ID、分片名、
        概率值均无关；两个版本指纹相同当且仅当许可的发射序列集合完全相同。
        规范化方式：每层把超状态与边转成可 JSON 序列化的有序结构后排序。
        """
        layer_tokens = []
        for frame, layer in enumerate(self.layers):
            edge_tokens = []
            for super_state, edges in layer.items():
                state_token = json.dumps(
                    sorted(
                        [list(component) for component in super_state],
                        key=lambda item: json.dumps(item, ensure_ascii=False),
                    ),
                    ensure_ascii=False,
                )
                edge_token = sorted(
                    (
                        edge.symbol_id,
                        json.dumps(
                            sorted(
                                [list(component) for component in edge.target],
                                key=lambda item: json.dumps(item, ensure_ascii=False),
                            ),
                            ensure_ascii=False,
                        ),
                    )
                    for edge in edges
                )
                edge_tokens.append((state_token, edge_token))
            accepts = sorted(
                json.dumps(
                    sorted(
                        [list(component) for component in super_state],
                        key=lambda item: json.dumps(item, ensure_ascii=False),
                    ),
                    ensure_ascii=False,
                )
                for super_state in self.accepting[frame]
            )
            layer_tokens.append((sorted(edge_tokens), accepts))
        return (self.total_frames, tuple(layer_tokens))

    def language_witness(self, other: "UnionNfa") -> dict | None:
        """当 ``self`` 与 ``other`` 集合不等价时，返回首个分歧的层级。"""
        if self.total_frames != other.total_frames:
            return {
                "reason": "frame_count",
                "frame_count": (self.total_frames, other.total_frames),
            }
        for frame in range(self.total_frames):
            mine = self._layer_token(frame)
            theirs = other._layer_token(frame)
            if mine != theirs:
                return {
                    "reason": "reachable_super_state_or_edges",
                    "frame": frame,
                    "current_super_states": len(self.layers[frame]),
                    "other_super_states": len(other.layers[frame]),
                }
        return None

    def _layer_token(self, frame: int) -> tuple:
        states = sorted(
            json.dumps(
                sorted(
                    [list(c) for c in super_state],
                    key=lambda item: json.dumps(item, ensure_ascii=False),
                ),
                ensure_ascii=False,
            )
            for super_state in self.layers[frame]
        )
        accepts = sorted(
            json.dumps(
                sorted(
                    [list(c) for c in super_state],
                    key=lambda item: json.dumps(item, ensure_ascii=False),
                ),
                ensure_ascii=False,
            )
            for super_state in self.accepting[frame]
        )
        return tuple(states), tuple(accepts)

    def covers_entry_nfa(self, nfa: EntryNfa) -> bool:
        """并集许可的路径集合是否完全覆盖单条 NFA 的全部路径。

        在「条目 NFA 状态集合 × 并集超状态」的积自动机上逐层 BFS，每个产品对应
        一条发射序列历史：条目沿该历史能发射的每个符号，并集同历史超状态上都必须
        有对应边，且条目下一状态是并集目标的子集；帧末条目状态必须是接受态且被
        并集接受。窗口差异通过包含关系体现，不要求结构键（含窗口）相同。
        """
        anchor = next(
            (member for member in self.nfas if member.label_ids == nfa.label_ids),
            None,
        )
        if anchor is None:
            return False
        anchor_key = anchor.structural_key
        products: set[tuple[frozenset[int], SuperState]] = {
            (frozenset({nfa.start_state}), self.start_super)
        }
        for frame in range(self.total_frames):
            next_products: set[tuple[frozenset[int], SuperState]] = set()
            for entry_states, super_state in products:
                if not {(anchor_key, s) for s in entry_states}.issubset(super_state):
                    return False
                union_edges = self.layers[frame].get(super_state, ())
                by_symbol = {edge.symbol_id: edge.target for edge in union_edges}
                # 按发射符号分组条目下一状态；不同符号对应不同发射历史，
                # 必须分裂成不同产品，不能合并。
                grouped: dict[int, set[int]] = {}
                for state in entry_states:
                    for edge in nfa.outgoing(frame):
                        grouped.setdefault(edge.symbol_id, set()).add(edge.target)
                for symbol_id, targets in grouped.items():
                    union_target = by_symbol.get(symbol_id)
                    if union_target is None:
                        return False
                    union_inner = {s for k, s in union_target if k == anchor_key}
                    if not targets.issubset(union_inner):
                        return False
                    next_products.add((frozenset(targets), union_target))
            products = next_products
            if not products:
                return False
        for entry_states, super_state in products:
            if not {(anchor_key, s) for s in entry_states}.issubset(super_state):
                return False
            # 该发射历史下条目至少要有一个可达接受态，且并集同样接受该历史。
            accepted_states = entry_states.intersection(nfa.final_states)
            if not accepted_states:
                continue
            if not self.is_accepting(self.total_frames - 1, super_state):
                return False
        return True


def build_union(entries: Iterable[Entry], symbols: SymbolTable, total_frames: int) -> UnionNfa:
    nfas = [EntryNfa(entry, symbols) for entry in entries]
    return UnionNfa(nfas, total_frames)


def filter_union(union: UnionNfa, predicate) -> UnionNfa:
    """按条目谓词过滤并集（用于同文本分组、前缀受限训练集合）。"""
    kept = [nfa for nfa in union.nfas if predicate(nfa.entry)]
    if not kept:
        raise ValueError("过滤后没有剩余转写记录")
    return UnionNfa(kept, union.total_frames)
