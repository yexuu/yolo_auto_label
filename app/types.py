"""模块间共用的数据类型。

坐标约定：框为归一化 xyxy（0~1），多边形为归一化 [x1, y1, x2, y2, ...]。
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

MODEL_NAMES = ("locate_anything", "vlx_seek")
TASK_TYPES = ("detect", "segment")

Box = Tuple[float, float, float, float]


@dataclass
class Instance:
    """一个识别出的目标。"""

    class_id: int
    box: Box
    polygon: Optional[List[float]] = None


@dataclass
class ImageResult:
    """一张图的识别结果。"""

    instances: List[Instance] = field(default_factory=list)
    warning: Optional[str] = None
