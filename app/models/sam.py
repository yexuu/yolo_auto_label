"""SAM 2.1（ultralytics）：以框为提示生成掩码，给只出框的模型补分割。"""
import logging
from functools import lru_cache
from typing import Any, List, Optional, Sequence

from PIL import Image

from app.config import get_settings
from app.labels import mask_to_polygon
from app.types import Box, Instance

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load() -> Any:
    """加载 SAM 模型（只读本地权重，不联网下载）。

    Raises:
        RuntimeError: 权重文件不存在。
    """
    from ultralytics import SAM

    path = get_settings().sam_weight
    if not path.is_file():
        raise RuntimeError(f"SAM 权重不存在：{path}")
    logger.info("加载 SAM 模型 %s", path)
    return SAM(str(path))


def boxes_to_polygons(
    image: Image.Image, boxes: Sequence[Box]
) -> List[Optional[List[float]]]:
    """为每个框生成一条归一化多边形。

    Args:
        image: RGB 图片。
        boxes: 归一化 xyxy 框。

    Returns:
        与 boxes 等长；某个框得不到有效掩码时对应位置为 None。

    Raises:
        RuntimeError: 模型加载或推理失败。
    """
    if not boxes:
        return []
    width, height = image.size
    pixel_boxes = [
        [b[0] * width, b[1] * height, b[2] * width, b[3] * height]
        for b in boxes
    ]
    result = _load()(image, bboxes=pixel_boxes, verbose=False)[0]
    if result.masks is None:
        return [None] * len(boxes)
    masks = result.masks.data.cpu().numpy()
    polygons = [mask_to_polygon(mask) for mask in masks]
    # 掩码数与框数不一致属于异常情况，对不上的位置视为无掩码
    polygons += [None] * (len(boxes) - len(polygons))
    return polygons[:len(boxes)]


def add_polygons(
    image: Image.Image, instances: Sequence[Instance]
) -> List[Instance]:
    """为目标补上多边形；得不到多边形的目标丢弃并记警告日志。

    Args:
        image: RGB 图片。
        instances: 只有框的目标，polygon 会被原地写入。

    Returns:
        成功得到多边形的目标。
    """
    polygons = boxes_to_polygons(image, [i.box for i in instances])
    kept: List[Instance] = []
    for inst, polygon in zip(instances, polygons):
        if polygon is None:
            logger.warning("框 %s 未得到有效掩码，已丢弃", inst.box)
            continue
        inst.polygon = polygon
        kept.append(inst)
    return kept
