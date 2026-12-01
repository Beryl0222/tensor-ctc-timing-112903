"""景区离线语音导览的 CTC 分块对齐包。

模块划分：

* :mod:`alignment.exchange`：交换包解析（符号表、帧身份、分片/重分片、转写、字位窗口、编辑）。
* :mod:`alignment.automaton`：单转写 CTC 分层 NFA、多转写并集确定化与许可路径身份。
* :mod:`alignment.likelihood`：分块 CTC 前向-后向、对数似然与帧伴随（梯度），工作区预算与回读。
* :mod:`alignment.subtitles`：字幕端——质量门槛前缀、字位占用时间承诺与已发字幕台账。
* :mod:`alignment.training`：训练端——已确认前缀的梯度领取与凭据等价性复核。
"""

from .exchange import (
    AnnotationBook,
    Entry,
    FrameView,
    ShardStore,
    SymbolTable,
    load_bundle,
)
from .subtitles import SubtitleService, SubtitleResult
from .training import TrainingClaim, TrainingService

__all__ = [
    "AnnotationBook",
    "Entry",
    "FrameView",
    "ShardStore",
    "SymbolTable",
    "SubtitleResult",
    "SubtitleService",
    "TrainingClaim",
    "TrainingService",
    "load_bundle",
]
