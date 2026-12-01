# 语音导览字幕对齐

离线播放器的声学帧、备选文本和后续编辑均可用交换包表达。帧号按节目时序排列。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。
解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## 包结构

`alignment/` 把交换包解释成可接 CPU 模型的分块 CTC 对齐系统：

| 模块 | 职责 |
| --- | --- |
| `exchange.py` | 符号表、帧身份、全符号 logits、基础分片/重分片、缺帧版本、转写与累积编辑 |
| `automaton.py` | 单转写 CTC 分层 NFA、多转写并集确定化（重叠路径只计一份）、结构指纹与覆盖判定 |
| `likelihood.py` | 分块前向-后向、对数似然、帧伴随（softmax 雅可比后的 logits 梯度）、工作区计量与回读 |
| `subtitles.py` | 质量门槛最长共同前缀、字位最短可靠占用区间、已发字幕台账 |
| `training.py` | 已确认前缀的梯度领取、凭据路径集合等价性复核、缺帧不可判定与依赖溯源 |

## 核心语义

- **重复符号**：连续相同文本符号之间必须经过空白状态，逐帧最高分会把一次拖长发声
  误判成两个字，许可路径不会；同符号无空白的连续发射只扩展同一字位占用。
- **多标注并集**：同一发射序列被多行转写许可时，在确定化超状态中只计一份质量；
  空文本转写只许可全空白解释。
- **字位窗口**：每个字位的全部占用帧必须落入其半开窗口，`null` 表示不限。
- **缺帧**：分片版本缺帧时可以构造帧库并查询定义，但任何回读都会抛
  `MissingFramesError`；字幕返回带原因的空结果，训练返回 `undecidable` 凭据。
- **分块**：前向只保存块边界向量，后向回读同一区间并重放块内前向，活动工作区
  由 `Workspace` 按浮点值、索引与状态计量，`ChunkPlanner` 按预算选择块宽。

## 典型用法

```python
from alignment.exchange import load_bundle, MissingFramesError
from alignment.subtitles import SubtitleService
from alignment.training import TrainingService

symbols, store, book, bundle = load_bundle("inputs/exchange.json", "s1")

# 字幕端：门槛前缀与字位定时资格；换标注后新请求显示当前文字。
subtitles = SubtitleService(symbols, store, book, bundle)
result = subtitles.query("v1")
subtitles.publish("pub-1", "v1")
history = subtitles.lookup_published("pub-1")  # 已发字幕当时的帧范围与标注定义

# 训练端：按已确认前缀领取梯度，凭据身份是该前缀实际许可的路径集合。
training = TrainingService(
    symbols, store, book,
    workspace_budget=bundle["limits"]["workspace_cells"],
)
claim = training.claim("one-line", ["到"], annotation_version="v1")
review = training.revalidate("one-line", annotation_version="v2")
# review["status"] 为 equivalent / reused_with_coverage / invalid / undecidable。
deps = training.dependencies("one-line")  # 依赖过的帧身份与标注定义
```

`shard_versions` 中的 `s1-resplit` 与 `s1` 帧身份和数值完全相同、仅分片名不同，
因此凭据结构指纹一致；`s0` 缺少中间帧，用于演示缺帧时的不可判定行为。
