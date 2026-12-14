"""LocateAnything-3B 适配器：每个关键词单独查询，只出框、无置信度。

模型代码与权重都在 la_model_dir（含 batch_utils/），以只读方式引用。
"""
import logging
import os
import re
import sys
from typing import List, Sequence, Tuple

from PIL import Image

from app.config import get_settings
from app.types import Box, ImageResult, Instance

logger = logging.getLogger(__name__)

_BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")
_END_TOKEN = "<|im_end|>"
_COORD_SCALE = 1000.0       # 模型输出坐标范围 0~1000
MIN_SIDE = 0.004            # 宽或高小于图像 0.4% 的退化框丢弃
DEDUP_IOU = 0.5             # 同一关键词内重叠框去重阈值
TRUNCATED_WARNING = "模型输出被截断，结果可能不完整"


def box_iou(a: Box, b: Box) -> float:
    """计算两个 xyxy 框的 IoU。"""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def parse_response(raw: str) -> Tuple[List[Box], bool]:
    """解析模型输出。

    Args:
        raw: 形如 <ref>x</ref><box><x1><y1><x2><y2></box>...<|im_end|>。

    Returns:
        (归一化 xyxy 框列表, 输出是否被截断)。
    """
    boxes: List[Box] = []
    for match in _BOX_RE.finditer(raw):
        a, b, c, d = (int(v) / _COORD_SCALE for v in match.groups())
        boxes.append((min(a, c), min(b, d), max(a, c), max(b, d)))
    truncated = not raw.rstrip().endswith(_END_TOKEN)
    return boxes, truncated


def clean_boxes(boxes: Sequence[Box]) -> List[Box]:
    """丢弃退化框；重叠框只保留面积较小的那个。"""
    valid = [b for b in boxes
             if b[2] - b[0] >= MIN_SIDE and b[3] - b[1] >= MIN_SIDE]
    valid.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    kept: List[Box] = []
    for box in valid:
        if all(box_iou(box, other) < DEDUP_IOU for other in kept):
            kept.append(box)
    return kept


class LocateAnythingDetector:
    """LocateAnything 推理封装。"""

    def __init__(self) -> None:
        """加载模型。

        Raises:
            RuntimeError: 模型目录不完整或加载失败。
        """
        settings = get_settings()
        model_dir = str(settings.la_model_dir)
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        os.environ["LA_FLASH_MODEL"] = model_dir
        os.environ.setdefault("LA_FLASH_ATTN", "sdpa")
        try:
            from batch_utils import generate_batch_hybrid, hybrid_runtime
        except ImportError as exc:
            raise RuntimeError(
                f"导入 LocateAnything 代码失败（la_model_dir={model_dir}）："
                f"{exc}") from exc
        logger.info("加载 LocateAnything 模型 %s", model_dir)
        hybrid_runtime.load()
        self._runtime = hybrid_runtime
        self._generate = generate_batch_hybrid
        self._max_dim = int(hybrid_runtime.MAX_DIM)
        self._max_new_tokens = settings.la_max_new_tokens

    def _shrink(self, image: Image.Image) -> Image.Image:
        """长边超过模型上限时等比缩小（输出是相对坐标，不受影响）。"""
        width, height = image.size
        longest = max(width, height)
        if longest <= self._max_dim:
            return image
        scale = self._max_dim / longest
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return image.resize(size, Image.LANCZOS)

    def predict(self, image: Image.Image,
                keywords: Sequence[str]) -> ImageResult:
        """识别一张图，类别 ID 即关键词下标。

        Args:
            image: RGB 图片。
            keywords: 关键词列表。

        Returns:
            只有框的识别结果。

        Raises:
            RuntimeError: 推理失败（含显存不足）。
        """
        small = self._shrink(image)
        texts = self._generate(
            [(small, kw) for kw in keywords],
            temperature=0.0, max_new_tokens=self._max_new_tokens)
        instances: List[Instance] = []
        truncated_any = False
        for class_id, raw in enumerate(texts):
            boxes, truncated = parse_response(raw)
            truncated_any = truncated_any or truncated
            instances.extend(Instance(class_id, b) for b in clean_boxes(boxes))
        return ImageResult(
            instances, TRUNCATED_WARNING if truncated_any else None)

    def close(self) -> None:
        """释放模型：它存在 hybrid_runtime 的模块全局变量里，需手动置空。"""
        self._runtime._tok = None
        self._runtime._proc = None
        self._runtime._model = None
        logger.info("已释放 LocateAnything 模型")
