"""交换包解释层。

交换格式（见 ``交换格式.md``）中的实体在这里变成纯 Python 对象：

* 帧身份是全局帧号 ``t``，帧覆盖半开时间 ``[t*frame_ms, (t+1)*frame_ms)``；
* 每帧携带全符号表的 logits，按帧内 softmax 归一化为概率；
* 分片只决定帧的存放/可见性，``resplit`` 用帧号引用基础分片，``shard_versions``
  决定某一版本实际可见哪些分片；
* 转写条目的 ``windows`` 为 ``None``/``null`` 表示所有字位不限，空文本允许全空白解释；
* 编辑在指定版本之上替换某个条目某字位的窗口，版本按顺序累积。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


class ExchangeError(ValueError):
    """交换包本身不符合格式约定。"""


class MissingFramesError(RuntimeError):
    """当前分片版本缺帧，无法给出完整似然或梯度。"""

    def __init__(self, missing: Sequence[int], version_id: str, total_frames: int):
        self.missing = tuple(missing)
        self.version_id = version_id
        self.total_frames = total_frames
        super().__init__(
            f"分片版本 {version_id!r} 缺帧 {list(self.missing)}（共 {total_frames} 帧），"
            "资料不足以计算完整似然或梯度，当前无法判断"
        )


@dataclass(frozen=True)
class SymbolTable:
    """全符号表，空白符号单独记录。"""

    symbols: tuple[str, ...]
    blank: str

    @classmethod
    def from_bundle(cls, bundle: dict) -> "SymbolTable":
        symbols = tuple(bundle["symbols"])
        blank = bundle["blank"]
        if blank not in symbols:
            raise ExchangeError(f"空白符号 {blank!r} 不在符号表中")
        if len(set(symbols)) != len(symbols):
            raise ExchangeError("符号表存在重复符号")
        return cls(symbols, blank)

    @property
    def blank_id(self) -> int:
        return self.symbols.index(self.blank)

    def id_of(self, symbol: str) -> int:
        try:
            return self.symbols.index(symbol)
        except ValueError as exc:
            raise ExchangeError(f"符号 {symbol!r} 不在符号表中") from exc

    def utf8_rank(self, symbol: str) -> bytes:
        """符号的 UTF-8 排序键（并列时按符号 UTF-8 顺序）。"""
        return symbol.encode("utf-8")


@dataclass(frozen=True)
class Entry:
    """一行转写记录：文本符号序列与每个字位的半开帧窗口。

    ``windows[i]`` 为 ``None`` 表示该字位不限（与整行 ``null`` 等价）。
    空文本（``text == ()``）允许全空白解释。
    """

    entry_id: str
    text: tuple[str, ...]
    windows: tuple[tuple[int, int] | None, ...]

    @classmethod
    def from_bundle(cls, raw: dict) -> "Entry":
        text = tuple(raw["text"])
        raw_windows = raw["windows"]
        if raw_windows is None:
            windows: tuple[tuple[int, int] | None, ...] = tuple(
                None for _ in text
            )
        else:
            if len(raw_windows) != len(text):
                raise ExchangeError(
                    f"转写 {raw['id']!r} 的窗口数与文字位数不一致"
                )
            windows = tuple(
                None if w is None else (int(w[0]), int(w[1])) for w in raw_windows
            )
        for index, window in enumerate(windows):
            if window is not None and not (0 <= window[0] < window[1]):
                raise ExchangeError(
                    f"转写 {raw['id']!r} 字位 {index} 的窗口 {window} 不是合法半开区间"
                )
        return cls(entry_id=raw["id"], text=text, windows=windows)

    def with_window_replaced(self, position: int, window: tuple[int, int]) -> "Entry":
        if not 0 <= position < len(self.windows):
            raise ExchangeError(
                f"条目 {self.entry_id!r} 没有字位 {position}（共 {len(self.windows)} 位）"
            )
        lo, hi = window
        if not 0 <= lo < hi:
            raise ExchangeError(f"替换窗口 {window} 不是合法半开区间")
        new_windows = list(self.windows)
        new_windows[position] = (int(lo), int(hi))
        return Entry(self.entry_id, self.text, tuple(new_windows))


@dataclass(frozen=True)
class FrameView:
    """一次回读到的连续帧。

    ``frame_ids[t - start]`` 给出局部行对应的全局帧号，``logits`` 形状
    为 ``(宽度, 符号数)``，与 :class:`SymbolTable` 的符号顺序一致。
    """

    start: int
    frame_ids: tuple[int, ...]
    logits: "object"  # numpy.ndarray，避免模块级导入类型注解困难

    @property
    def end(self) -> int:
        return self.start + len(self.frame_ids)

    def local_index(self, frame_id: int) -> int:
        offset = frame_id - self.start
        if offset < 0 or offset >= len(self.frame_ids) or self.frame_ids[offset] != frame_id:
            raise KeyError(frame_id)
        return offset


class ShardStore:
    """帧库：基础分片按交换包落地，重分片按帧号回指基础分片。

    长节目无法把所有帧摆在活动工作区，因此所有读取都走 :meth:`read_range`，
    调用方可以反复回读同一区间；:attr:`read_count` 记录发生了多少次实际回读。
    """

    def __init__(
        self,
        symbols: SymbolTable,
        shards: dict[str, dict[int, list[float]]],
        resplit: dict[str, list[int]],
        visible: Sequence[str],
        version_id: str,
        frame_ms: int,
        total_frames: int,
    ):
        self.symbols = symbols
        self._shards = dict(shards)
        self._resplit = dict(resplit)
        self.version_id = version_id
        self.frame_ms = frame_ms
        self.total_frames = total_frames
        visible_set = set(visible)
        unknown = visible_set.difference(self._shards).difference(self._resplit)
        if unknown:
            raise ExchangeError(f"分片版本 {version_id!r} 引用未知分片 {sorted(unknown)}")
        # 可见分片覆盖的帧；同一帧在多个可见分片出现时身份必须一致。
        covered: dict[int, str] = {}
        for shard_id in visible:
            for frame_id in self._frames_of(shard_id):
                if frame_id in covered and covered[frame_id] != shard_id:
                    raise ExchangeError(
                        f"帧 {frame_id} 在可见分片 {covered[frame_id]!r} 与 {shard_id!r} 中重复"
                    )
                covered.setdefault(frame_id, shard_id)
        self._visible = tuple(visible)
        self._covered = covered
        self.read_count = 0
        self.bytes_read = 0
        self._missing = tuple(
            t for t in range(total_frames) if t not in covered
        )
        extra = sorted(set(covered).difference(range(total_frames)))
        if extra:
            raise ExchangeError(f"分片出现超出总帧数的帧号 {extra}")

    @property
    def is_complete(self) -> bool:
        return not self._missing

    def _frames_of(self, shard_id: str) -> list[int]:
        if shard_id in self._shards:
            return sorted(self._shards[shard_id])
        return list(self._resplit[shard_id])

    def _row_of(self, frame_id: int) -> list[float]:
        for shard_id in self._visible:
            if shard_id in self._shards:
                rows = self._shards[shard_id]
                if frame_id in rows:
                    return rows[frame_id]
            elif frame_id in self._resplit[shard_id]:
                return self._base_row(frame_id)
        raise KeyError(frame_id)

    def _base_row(self, frame_id: int) -> list[float]:
        for rows in self._shards.values():
            if frame_id in rows:
                return rows[frame_id]
        raise KeyError(frame_id)

    @property
    def visible_shards(self) -> tuple[str, ...]:
        return self._visible

    def missing_frames(self) -> tuple[int, ...]:
        return self._missing

    def frames_used(self) -> tuple[int, ...]:
        """该版本实际依赖的帧身份（按帧号排序）。"""
        return tuple(sorted(self._covered))

    def shard_of_frame(self, frame_id: int) -> str | None:
        return self._covered.get(frame_id)

    def read_range(self, start: int, end: int) -> FrameView:
        """回读全局帧号区间 ``[start, end)``，帧身份随视图一起返回。

        区间内若有当前分片版本缺失的帧，抛出 :class:`MissingFramesError`：
        缺帧时没有足够资料给出完整似然或梯度。
        """
        import numpy as np

        if not 0 <= start <= end <= self.total_frames:
            raise IndexError(f"回读区间 [{start}, {end}) 超出 0..{self.total_frames}")
        wanted_missing = [t for t in self._missing if start <= t < end]
        if wanted_missing:
            raise MissingFramesError(
                wanted_missing, self.version_id, self.total_frames
            )
        frame_ids: list[int] = []
        rows: list[list[float]] = []
        for frame_id in range(start, end):
            row = self._row_of(frame_id)
            if len(row) != len(self.symbols.symbols):
                raise ExchangeError(
                    f"帧 {frame_id} 的 logits 长度 {len(row)} 与符号表 {len(self.symbols.symbols)} 不符"
                )
            frame_ids.append(frame_id)
            rows.append(row)
        logits = np.asarray(rows, dtype=np.float64).reshape(
            len(rows), len(self.symbols.symbols)
        )
        if rows:
            self.read_count += 1
            self.bytes_read += logits.size * logits.dtype.itemsize
        return FrameView(
            start=start, frame_ids=tuple(frame_ids), logits=logits
        )

    def read_all(self) -> FrameView:
        return self.read_range(0, self.total_frames)


@dataclass
class AnnotationBook:
    """转写与编辑的累积版本台账。"""

    entries: dict[str, Entry]
    edits: list[dict]
    frame_ms: int
    total_frames: int

    def version_ids(self) -> tuple[str, ...]:
        return tuple(edit["id"] for edit in self.edits)

    def version(self, version_id: str) -> tuple[Entry, ...]:
        """取某编辑版本下的全部转写条目（顺序与交换包录入顺序一致）。

        编辑按交换包顺序累积：每个版本在前一版之上替换一个录入项某字位的窗口，
        ``v0`` 的 changes 为空即原始录入。
        """
        current: dict[str, Entry] = dict(self.entries)
        seen = False
        for edit in self.edits:
            for change in edit.get("changes", []):
                entry = current[change["entry"]]
                window = change["window"]
                current[change["entry"]] = entry.with_window_replaced(
                    int(change["position"]), (int(window[0]), int(window[1]))
                )
            if edit["id"] == version_id:
                seen = True
                break
        if not seen:
            raise KeyError(f"未知编辑版本 {version_id!r}")
        return tuple(current[entry_id] for entry_id in self.entries)

    def definition_snapshot(self, version_id: str) -> list[dict]:
        """字幕/训练溯源用：该版本下每条标注的完整定义。"""
        return [
            {
                "id": entry.entry_id,
                "text": list(entry.text),
                "windows": [
                    None if w is None else [w[0], w[1]] for w in entry.windows
                ],
            }
            for entry in self.version(version_id)
        ]


def _build_basic_shards(bundle: dict, width: int) -> dict[str, dict[int, list[float]]]:
    shards: dict[str, dict[int, list[float]]] = {}
    for shard in bundle["shards"]:
        rows: dict[int, list[float]] = {}
        for frame_id, row in shard["frames"]:
            frame_id = int(frame_id)
            if not 0 <= frame_id < width:
                raise ExchangeError(f"帧 {frame_id} 超出帧总数 {width}")
            if frame_id in rows:
                raise ExchangeError(f"分片 {shard['id']!r} 内帧 {frame_id} 重复")
            rows[frame_id] = [float(x) for x in row]
        shards[shard["id"]] = rows
    return shards


def load_bundle(path: str | Path, shard_version: str | None = None) -> tuple[
    SymbolTable, ShardStore, AnnotationBook, dict
]:
    """解析交换包，返回符号表、指定分片版本的帧库、标注台账与原始配置。

    缺帧版本会在构造 :class:`ShardStore` 时抛出 :class:`MissingFramesError`，
    调用方可以捕获后改读其他版本；标注台账不受影响，仍可查询定义。
    """
    path = Path(path)
    bundle = json.loads(path.read_text(encoding="utf-8"))
    symbols = SymbolTable.from_bundle(bundle)

    basic = _build_basic_shards(bundle, _total_frames(bundle))
    resplit = {
        part["id"]: [int(frame_id) for frame_id in part["use"]]
        for part in bundle.get("resplit", [])
    }
    for shard_id, frame_ids in resplit.items():
        if shard_id in basic:
            raise ExchangeError(f"重分片 {shard_id!r} 与基础分片重名")
        if sorted(frame_ids) != frame_ids or len(set(frame_ids)) != len(frame_ids):
            raise ExchangeError(f"重分片 {shard_id!r} 必须是不重复的有序帧号")
        for frame_id in frame_ids:
            if not any(frame_id in rows for rows in basic.values()):
                raise ExchangeError(f"重分片 {shard_id!r} 引用了不存在的帧 {frame_id}")

    versions = {version["id"]: version for version in bundle["shard_versions"]}
    if shard_version is None:
        shard_version = bundle["shard_versions"][-1]["id"]
    if shard_version not in versions:
        raise ExchangeError(f"未知分片版本 {shard_version!r}")

    total_frames = _total_frames(bundle)
    store = ShardStore(
        symbols=symbols,
        shards=basic,
        resplit=resplit,
        visible=versions[shard_version]["visible"],
        version_id=shard_version,
        frame_ms=int(bundle["frame_ms"]),
        total_frames=total_frames,
    )

    entries = {raw["id"]: Entry.from_bundle(raw) for raw in bundle["transcriptions"]}
    for edit in bundle["edits"]:
        for change in edit.get("changes", []):
            if change["entry"] not in entries:
                raise ExchangeError(
                    f"编辑 {edit['id']!r} 引用未知转写 {change['entry']!r}"
                )
    book = AnnotationBook(
        entries=entries,
        edits=bundle["edits"],
        frame_ms=int(bundle["frame_ms"]),
        total_frames=total_frames,
    )
    return symbols, store, book, bundle


def _total_frames(bundle: dict) -> int:
    frame_ids = sorted(
        int(frame_id)
        for shard in bundle["shards"]
        for frame_id, _row in shard["frames"]
    )
    if frame_ids != list(range(len(frame_ids))):
        raise ExchangeError("基础分片的帧号必须从 0 起连续无重复")
    widths = {
        len(row)
        for shard in bundle["shards"]
        for _frame_id, row in shard["frames"]
    }
    if len(widths) != 1:
        raise ExchangeError("所有帧的 logits 宽度不一致")
    return len(frame_ids)
