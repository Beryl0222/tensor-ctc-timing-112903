"""字幕端：质量门槛前缀与字位占用时间承诺。

质量计算复用并集确定化语义，在超状态上额外携带两个装饰：

* ``text``：该发射序列压缩相邻同符号、丢弃空白后的文字（用于前缀分组）；
* ``occupancy``：每个字位已占用帧的 ``[首帧, 末帧]``（用于定时承诺）。

同一超状态的装饰由发射序列唯一决定，因此多行重叠标注仍只计一份。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .automaton import UnionNfa, build_union
from .exchange import (
    AnnotationBook,
    MissingFramesError,
    ShardStore,
    SymbolTable,
)
from .likelihood import NEG_INF, log_sum_exp, stable_log_softmax

Decoration = tuple[tuple[int, ...], tuple[tuple[int, int] | None, ...]]


@dataclass(frozen=True)
class PositionTime:
    position: int
    symbol: str
    interval_frames: tuple[int, int] | None
    interval_ms: tuple[int, int] | None
    conditional_mass: float
    committed: bool

    def to_dict(self) -> dict:
        return {
            "position": self.position,
            "symbol": self.symbol,
            "interval_frames": list(self.interval_frames)
            if self.interval_frames
            else None,
            "interval_ms": list(self.interval_ms) if self.interval_ms else None,
            "conditional_mass": self.conditional_mass,
            "committed": self.committed,
        }


@dataclass(frozen=True)
class SubtitleResult:
    prefix_symbols: tuple[str, ...]
    prefix_mass: float
    total_licensed_mass: float
    meets_threshold: bool
    candidate_prefixes: tuple[dict, ...]
    positions: tuple[PositionTime, ...]
    annotation_version: str
    shard_version: str
    frames_used: tuple[int, ...]
    annotation_definitions: tuple[dict, ...]
    missing_frames: tuple[int, ...]
    reason: str | None

    def to_dict(self) -> dict:
        return {
            "prefix_symbols": list(self.prefix_symbols),
            "prefix_mass": self.prefix_mass,
            "total_licensed_mass": self.total_licensed_mass,
            "meets_threshold": self.meets_threshold,
            "candidate_prefixes": list(self.candidate_prefixes),
            "positions": [p.to_dict() for p in self.positions],
            "annotation_version": self.annotation_version,
            "shard_version": self.shard_version,
            "frames_used": list(self.frames_used),
            "annotation_definitions": list(self.annotation_definitions),
            "missing_frames": list(self.missing_frames),
            "reason": self.reason,
        }


@dataclass
class _PublishedSubtitle:
    published_id: str
    annotation_version: str
    shard_version: str
    prefix_symbols: tuple[str, ...]
    positions: tuple[PositionTime, ...]
    frames_used: tuple[int, ...]
    annotation_definitions: tuple[dict, ...]


class DecoratedForward:
    """在并集自动机上携带文字/占用装饰的前向。

    键为 ``(超状态, 压缩后文字, 各字位占用区间, 上一发射符号)``。CTC 语义下连续
    相邻的同符号是同一次发声的自环，不新增字位——这正是逐帧贪心会把一次拖长发
    声误判成两个字、而许可路径不会的原因。同一超状态的装饰由发射序列唯一决定，
    因此多行重叠标注仍只计一份。
    """

    def __init__(self, union: UnionNfa, symbols: SymbolTable):
        self.union = union
        self.symbols = symbols
        self.blank_id = symbols.blank_id

    def run(self, log_probs: np.ndarray):
        """返回每帧的装饰前向表与帧末接受装饰质量。"""
        t_total = self.union.total_frames
        # 状态键：(超状态, 压缩文字, 占用区间, 上一非空白符号或 None)
        alpha: dict[tuple, float] = {
            (self.union.start_super, (), (), None): 0.0
        }
        per_frame: list[dict[tuple, float]] = []
        for frame in range(t_total):
            next_alpha: dict[tuple, float] = {}
            layer = self.union.layers[frame]
            for (super_state, text, occupancy, last_symbol), mass in alpha.items():
                if mass == NEG_INF:
                    continue
                for edge in layer[super_state]:
                    weight = mass + log_probs[frame, edge.symbol_id]
                    if edge.symbol_id == self.blank_id:
                        new_key = (edge.target, text, occupancy, None)
                    elif edge.symbol_id == last_symbol:
                        # 同符号自环：同一次发声延续，扩展当前字位占用区间。
                        new_occupancy = list(occupancy)
                        lo, _hi = new_occupancy[-1]
                        new_occupancy[-1] = (lo, frame)
                        new_key = (
                            edge.target,
                            text,
                            tuple(new_occupancy),
                            last_symbol,
                        )
                    else:
                        # 新字位（与上一符号不同，或上一帧是空白）。
                        new_occupancy = occupancy + ((frame, frame),)
                        new_key = (
                            edge.target,
                            text + (edge.symbol_id,),
                            new_occupancy,
                            edge.symbol_id,
                        )
                    next_alpha[new_key] = np.logaddexp(
                        next_alpha.get(new_key, NEG_INF), weight
                    )
            per_frame.append(next_alpha)
            alpha = next_alpha
        # 帧末接受质量，按 (压缩文字, 占用区间) 聚合。
        accepted: dict[tuple, float] = {}
        accept = self.union.accepting[t_total - 1]
        for (super_state, text, occupancy, _last), mass in alpha.items():
            if super_state in accept:
                key = (text, occupancy)
                accepted[key] = np.logaddexp(accepted.get(key, NEG_INF), mass)
        return per_frame, accepted


class SubtitleService:
    """字幕端查询服务，维护已发字幕台账。"""

    def __init__(
        self,
        symbols: SymbolTable,
        store: ShardStore,
        book: AnnotationBook,
        config: dict,
    ):
        self.symbols = symbols
        self.store = store
        self.book = book
        self.prefix_mass = float(config["subtitles"]["prefix_mass"])
        self.time_mass = float(config["subtitles"]["time_mass"])
        self.max_interval_ms = float(config["subtitles"]["max_interval_ms"])
        self.frame_ms = store.frame_ms
        self._ledger: dict[str, _PublishedSubtitle] = {}

    # -- 质量 -------------------------------------------------------------

    def _union_for(self, annotation_version: str) -> UnionNfa:
        entries = self.book.version(annotation_version)
        return build_union(entries, self.symbols, self.store.total_frames)

    def masses(self, annotation_version: str) -> dict:
        """返回许可总质量、按完整文本分组质量与帧末装饰质量。"""
        union = self._union_for(annotation_version)
        view = self.store.read_all()
        log_probs = stable_log_softmax(view.logits)
        _frames, accepted = DecoratedForward(union, self.symbols).run(log_probs)
        total_log = log_sum_exp(list(accepted.values()))
        by_text: dict[tuple[int, ...], float] = {}
        for (text, occupancy), mass in accepted.items():
            by_text[text] = np.logaddexp(by_text.get(text, NEG_INF), mass)
        return {
            "union": union,
            "log_probs": log_probs,
            "accepted": accepted,
            "total_log_mass": total_log,
            "by_text_log": by_text,
        }

    def _prefix_candidates(
        self, by_text_log: dict[tuple[int, ...], float], total_log: float
    ) -> tuple[list[dict], tuple[int, ...], float]:
        if total_log == NEG_INF:
            return [], (), 0.0
        # 按前缀聚合（不同完整文本的路径语言互不相交，可直接按文本质量相加）。
        prefix_log: dict[tuple[int, ...], float] = {}
        for text, mass in by_text_log.items():
            for length in range(len(text) + 1):
                prefix = text[:length]
                prefix_log[prefix] = np.logaddexp(
                    prefix_log.get(prefix, NEG_INF), mass
                )
        total_mass = math.exp(total_log)
        candidates = []
        for prefix, log_mass in prefix_log.items():
            # 分母是完整许可路径质量（对数域相减后取指数）。
            share = math.exp(log_mass - total_log)
            candidates.append(
                {
                    "prefix": tuple(self.symbols.symbols[i] for i in prefix),
                    "prefix_ids": prefix,
                    "mass_share": share,
                    "meets": share >= self.prefix_mass,
                }
            )
        candidates.sort(
            key=lambda item: (
                -len(item["prefix_ids"]),
                tuple(self.symbols.utf8_rank(s) for s in item["prefix"]),
            )
        )
        eligible = [c for c in candidates if c["meets"]]
        if not eligible:
            return candidates, (), 0.0
        chosen = eligible[0]
        return candidates, chosen["prefix_ids"], chosen["mass_share"]

    def _position_times(
        self,
        prefix_ids: tuple[int, ...],
        accepted: dict[tuple, float],
        total_prefix_log: float,
    ) -> tuple[PositionTime, ...]:
        result = []
        for position, symbol_id in enumerate(prefix_ids):
            # 条件质量：已取前缀内，按该位完整占用区间聚合。
            interval_log: dict[tuple[int, int], float] = {}
            for (text, occupancy), mass in accepted.items():
                if len(text) <= position or text[: len(prefix_ids)] != prefix_ids:
                    continue
                span = occupancy[position]
                if span is None:
                    continue
                interval_log[span] = np.logaddexp(
                    interval_log.get(span, NEG_INF), mass
                )
            conditional_total = log_sum_exp(list(interval_log.values()))
            # 条件质量的分母是「已取前缀」的总质量；所有进入 interval_log 的
            # 路径都满足该前缀，因此这里恒为 1.0，仍保留计算以兼容未来过滤。
            conditional_mass = (
                math.exp(conditional_total - total_prefix_log)
                if conditional_total != NEG_INF and total_prefix_log != NEG_INF
                else 0.0
            )
            chosen = self._shortest_interval(interval_log, conditional_total)
            if chosen is None:
                result.append(
                    PositionTime(
                        position=position,
                        symbol=self.symbols.symbols[symbol_id],
                        interval_frames=None,
                        interval_ms=None,
                        conditional_mass=conditional_mass,
                        committed=False,
                    )
                )
                continue
            lo, hi = chosen
            interval_ms = (lo * self.frame_ms, hi * self.frame_ms)
            # 半开区间 [lo, hi) 的实际时长按帧数 hi-lo 折算。
            within_limit = (hi - lo) * self.frame_ms <= self.max_interval_ms
            result.append(
                PositionTime(
                    position=position,
                    symbol=self.symbols.symbols[symbol_id],
                    interval_frames=(lo, hi),
                    interval_ms=interval_ms,
                    conditional_mass=conditional_mass,
                    committed=within_limit,
                )
            )
        return tuple(result)

    def _shortest_interval(
        self,
        interval_log: dict[tuple[int, int], float],
        conditional_total: float,
    ) -> tuple[int, int] | None:
        """寻找完整包围足够条件质量的最短整帧半开区间 ``[L, R)``。

        「包含该位完整占用区间」指实际占用跨度 ``(lo, hi)`` 满足
        ``L <= lo`` 且 ``hi <= R``。候选边界取全部实际跨度的端点；
        同长区间取较早者。
        """
        if conditional_total == NEG_INF or not interval_log:
            return None
        spans = sorted(interval_log)
        lo_bounds = sorted({lo for lo, _hi in spans})
        hi_bounds = sorted({hi for _lo, hi in spans})
        best: tuple[int, int] | None = None
        best_key = None
        for left in lo_bounds:
            for right in hi_bounds:
                if right <= left:
                    continue
                enclosed = [
                    span for span in spans if span[0] >= left and span[1] <= right
                ]
                if not enclosed:
                    continue
                enclosed_mass = math.exp(
                    log_sum_exp([interval_log[span] for span in enclosed])
                    - conditional_total
                )
                if enclosed_mass + 1e-12 < self.time_mass:
                    continue
                key = (right - left, left, right)
                if best_key is None or key < best_key:
                    best_key = key
                    best = (left, right)
        return best

    # -- 对外查询 ---------------------------------------------------------

    def query(
        self,
        annotation_version: str,
        shard_version: str | None = None,
    ) -> SubtitleResult:
        missing: tuple[int, ...] = ()
        reason = None
        if shard_version is not None and shard_version != self.store.version_id:
            raise ValueError(
                "帧库已绑定分片版本，请用 load_bundle(..., shard_version=...) 重建服务"
            )
        try:
            mass_info = self.masses(annotation_version)
        except MissingFramesError as exc:
            missing = exc.missing
            reason = str(exc)
            union = self._union_for(annotation_version)
            return SubtitleResult(
                prefix_symbols=(),
                prefix_mass=0.0,
                total_licensed_mass=0.0,
                meets_threshold=False,
                candidate_prefixes=(),
                positions=(),
                annotation_version=annotation_version,
                shard_version=self.store.version_id,
                frames_used=self.store.frames_used(),
                annotation_definitions=tuple(
                    self.book.definition_snapshot(annotation_version)
                ),
                missing_frames=missing,
                reason=reason,
            )
        union = mass_info["union"]
        candidates, prefix_ids, share = self._prefix_candidates(
            mass_info["by_text_log"], mass_info["total_log_mass"]
        )
        total_licensed = (
            math.exp(mass_info["total_log_mass"])
            if mass_info["total_log_mass"] != NEG_INF
            else 0.0
        )
        # 已取前缀的条件质量分母。
        prefix_log = NEG_INF
        for text, mass in mass_info["by_text_log"].items():
            if text[: len(prefix_ids)] == prefix_ids:
                prefix_log = np.logaddexp(prefix_log, mass)
        positions = self._position_times(
            prefix_ids, mass_info["accepted"], prefix_log
        )
        return SubtitleResult(
            prefix_symbols=tuple(self.symbols.symbols[i] for i in prefix_ids),
            prefix_mass=share,
            total_licensed_mass=total_licensed,
            meets_threshold=bool(prefix_ids) and share >= self.prefix_mass,
            candidate_prefixes=tuple(candidates),
            positions=positions,
            annotation_version=annotation_version,
            shard_version=self.store.version_id,
            frames_used=self.store.frames_used(),
            annotation_definitions=tuple(
                self.book.definition_snapshot(annotation_version)
            ),
            missing_frames=missing,
            reason=reason,
        )

    def publish(
        self,
        published_id: str,
        annotation_version: str,
    ) -> SubtitleResult:
        result = self.query(annotation_version)
        if result.missing_frames:
            raise MissingFramesError(
                result.missing_frames, result.shard_version,
                self.store.total_frames,
            )
        self._ledger[published_id] = _PublishedSubtitle(
            published_id=published_id,
            annotation_version=annotation_version,
            shard_version=result.shard_version,
            prefix_symbols=result.prefix_symbols,
            positions=result.positions,
            frames_used=result.frames_used,
            annotation_definitions=result.annotation_definitions,
        )
        return result

    def lookup_published(self, published_id: str) -> dict:
        """换标注后，已发字幕仍可查到当时采用的帧范围与标注定义。"""
        record = self._ledger[published_id]
        return {
            "published_id": record.published_id,
            "annotation_version": record.annotation_version,
            "shard_version": record.shard_version,
            "prefix_symbols": list(record.prefix_symbols),
            "positions": [p.to_dict() for p in record.positions],
            "frames_used": list(record.frames_used),
            "annotation_definitions": list(record.annotation_definitions),
        }

    def dependencies(self, annotation_version: str) -> dict:
        """字幕端查询它依赖过的帧身份与标注定义。"""
        return {
            "shard_version": self.store.version_id,
            "frames_used": list(self.store.frames_used()),
            "shards": list(self.store.visible_shards),
            "annotation_version": annotation_version,
            "annotation_definitions": self.book.definition_snapshot(annotation_version),
        }
