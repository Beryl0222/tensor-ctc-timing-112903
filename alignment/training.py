"""训练端：按已确认的文字前缀领取梯度，并以许可路径集合为凭据身份。

凭据记录的是「该前缀在当时标注下实际许可的路径集合」。换标注复核时：

* 路径集合结构指纹相同（等价）——旧凭据沿用，可继续在新帧上领梯度；
* 仅分片改名/帧不变重分片，或旧限制被其他许可标注完全覆盖——允许沿用；
* 集合不等价（即使整句同样能通过文字门槛，新增或删掉一条可行路径也算）——凭据失效；
* 缺帧——无法判断，显式返回 ``undecidable`` 并说明原因。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .automaton import UnionNfa, build_union, filter_union
from .exchange import (
    AnnotationBook,
    Entry,
    ShardStore,
    SymbolTable,
)
from .likelihood import (
    ChunkedCtc,
    ForwardBackwardResult,
    Workspace,
)


@dataclass(frozen=True)
class TrainingClaim:
    claim_id: str
    text_prefix: tuple[str, ...]
    annotation_version: str
    shard_version: str
    log_loss: float
    adjoints: np.ndarray
    fingerprint: tuple
    supporting_entry_ids: tuple[str, ...]
    frames_used: tuple[int, ...]
    read_count: int
    peak_cells: int
    chunk_width: int
    missing_frames: tuple[int, ...] = ()
    status: str = "ok"
    reason: str | None = None
    witness: dict | None = None

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "text_prefix": list(self.text_prefix),
            "annotation_version": self.annotation_version,
            "shard_version": self.shard_version,
            "log_loss": self.log_loss,
            "adjoints": self.adjoints.tolist(),
            "fingerprint": _jsonable(self.fingerprint),
            "supporting_entry_ids": list(self.supporting_entry_ids),
            "frames_used": list(self.frames_used),
            "read_count": self.read_count,
            "peak_cells": self.peak_cells,
            "chunk_width": self.chunk_width,
            "missing_frames": list(self.missing_frames),
            "status": self.status,
            "reason": self.reason,
            "witness": self.witness,
        }


def _jsonable(value):
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (frozenset, set)):
        return sorted(_jsonable(v) for v in value)
    return value


@dataclass
class _Credential:
    claim_id: str
    text_prefix: tuple[str, ...]
    annotation_version: str
    shard_version: str
    fingerprint: tuple
    union: UnionNfa
    supporting_entry_ids: tuple[str, ...]
    frames_used: tuple[int, ...]
    annotation_definitions: tuple[dict, ...]


class TrainingService:
    def __init__(
        self,
        symbols: SymbolTable,
        store: ShardStore,
        book: AnnotationBook,
        workspace_budget: int,
        log_tolerance: float = 1e-8,
    ):
        self.symbols = symbols
        self.store = store
        self.book = book
        self.workspace_budget = int(workspace_budget)
        self.log_tolerance = float(log_tolerance)
        self._credentials: dict[str, _Credential] = {}

    # -- 自动机构造 -------------------------------------------------------

    def _prefix_union(
        self, entries: Sequence[Entry], text_prefix: Sequence[str]
    ) -> UnionNfa:
        prefix_ids = tuple(self.symbols.id_of(s) for s in text_prefix)

        def accepts_prefix(entry: Entry) -> bool:
            label_ids = tuple(self.symbols.id_of(s) for s in entry.text)
            return label_ids[: len(prefix_ids)] == prefix_ids

        union = build_union(entries, self.symbols, self.store.total_frames)
        return filter_union(union, accepts_prefix)

    def _supporting_ids(self, union: UnionNfa) -> tuple[str, ...]:
        return tuple(nfa.entry.entry_id for nfa in union.nfas)

    # -- 领取 -------------------------------------------------------------

    def claim(
        self,
        claim_id: str,
        text_prefix: Sequence[str],
        annotation_version: str,
        chunk_width: int | None = None,
    ) -> TrainingClaim:
        prefix_tuple = tuple(text_prefix)
        missing: tuple[int, ...] = tuple(self.store.missing_frames())
        definitions = tuple(self.book.definition_snapshot(annotation_version))
        if missing:
            return TrainingClaim(
                claim_id=claim_id,
                text_prefix=prefix_tuple,
                annotation_version=annotation_version,
                shard_version=self.store.version_id,
                log_loss=float("nan"),
                adjoints=np.zeros((0, len(self.symbols.symbols))),
                fingerprint=(),
                supporting_entry_ids=(),
                frames_used=self.store.frames_used(),
                read_count=self.store.read_count,
                peak_cells=0,
                chunk_width=0,
                missing_frames=missing,
                status="undecidable",
                reason=(
                    f"分片版本 {self.store.version_id!r} 缺帧 {list(missing)}，"
                    "无法计算完整似然/梯度，也无法复核路径集合"
                ),
            )
        entries = self.book.version(annotation_version)
        union = self._prefix_union(entries, prefix_tuple)
        workspace = Workspace(self.workspace_budget)
        engine = ChunkedCtc(
            union, self.store, self.symbols, workspace, chunk_width=chunk_width
        )
        result: ForwardBackwardResult = engine.run_forward_backward()
        if result.mass_is_zero:
            raise RuntimeError(
                f"前缀 {list(prefix_tuple)} 的许可质量为零，无有效梯度"
            )
        credential = _Credential(
            claim_id=claim_id,
            text_prefix=prefix_tuple,
            annotation_version=annotation_version,
            shard_version=self.store.version_id,
            fingerprint=union.fingerprint(),
            union=union,
            supporting_entry_ids=self._supporting_ids(union),
            frames_used=self.store.frames_used(),
            annotation_definitions=definitions,
        )
        self._credentials[claim_id] = credential
        return TrainingClaim(
            claim_id=claim_id,
            text_prefix=prefix_tuple,
            annotation_version=annotation_version,
            shard_version=self.store.version_id,
            log_loss=-result.log_mass,
            adjoints=result.log_adjoints,
            fingerprint=credential.fingerprint,
            supporting_entry_ids=credential.supporting_entry_ids,
            frames_used=credential.frames_used,
            read_count=result.read_count,
            peak_cells=result.peak_cells,
            chunk_width=result.chunk_width,
        )

    # -- 凭据复核 ---------------------------------------------------------

    def revalidate(
        self,
        claim_id: str,
        annotation_version: str,
    ) -> dict:
        """换标注后复核旧凭据覆盖的许可路径集合是否等价。"""
        old = self._credentials[claim_id]
        missing = tuple(self.store.missing_frames())
        if missing:
            return {
                "claim_id": claim_id,
                "status": "undecidable",
                "reason": (
                    f"分片版本 {self.store.version_id!r} 缺帧 {list(missing)}，"
                    "当前无法判断路径集合等价性"
                ),
                "missing_frames": list(missing),
                "old_annotation_version": old.annotation_version,
                "new_annotation_version": annotation_version,
            }
        entries = self.book.version(annotation_version)
        new_union = self._prefix_union(entries, old.text_prefix)
        witness = old.union.language_witness(new_union)
        if witness is None and old.union.fingerprint() == new_union.fingerprint():
            return {
                "claim_id": claim_id,
                "status": "equivalent",
                "reason": "许可路径集合结构指纹一致，旧凭据沿用",
                "old_annotation_version": old.annotation_version,
                "new_annotation_version": annotation_version,
                "supporting_entry_ids": list(
                    self._supporting_ids(new_union)
                ),
            }
        # 覆盖豁免：旧集合的每条条目路径都被新并集完全覆盖，
        # 且新增限制只是分片变化或被其他许可标注完全覆盖。
        if self._fully_covered(old.union, new_union):
            return {
                "claim_id": claim_id,
                "status": "reused_with_coverage",
                "reason": "旧限制被新许可标注完全覆盖，允许沿用凭据",
                "old_annotation_version": old.annotation_version,
                "new_annotation_version": annotation_version,
                "supporting_entry_ids": list(
                    self._supporting_ids(new_union)
                ),
            }
        return {
            "claim_id": claim_id,
            "status": "invalid",
            "reason": "该前缀实际许可路径集合发生变化（新增或删除可行路径），旧凭据失效",
            "witness": witness,
            "old_annotation_version": old.annotation_version,
            "new_annotation_version": annotation_version,
            "old_supporting_entry_ids": list(old.supporting_entry_ids),
            "new_supporting_entry_ids": list(
                self._supporting_ids(new_union)
            ),
        }

    def _fully_covered(self, old_union: UnionNfa, new_union: UnionNfa) -> bool:
        return all(new_union.covers_entry_nfa(nfa) for nfa in old_union.nfas)

    # -- 溯源 -------------------------------------------------------------

    def dependencies(self, claim_id: str) -> dict:
        """训练端查询该凭据依赖过的帧身份与标注定义。"""
        old = self._credentials[claim_id]
        return {
            "claim_id": claim_id,
            "text_prefix": list(old.text_prefix),
            "annotation_version": old.annotation_version,
            "shard_version": old.shard_version,
            "frames_used": list(old.frames_used),
            "supporting_entry_ids": list(old.supporting_entry_ids),
            "annotation_definitions": list(old.annotation_definitions),
            "fingerprint": _jsonable(old.fingerprint),
        }

    def credential(self, claim_id: str) -> _Credential:
        return self._credentials[claim_id]
