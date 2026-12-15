"""YOLO 标注生成：关键词解析、掩码转多边形、标注行格式化、数据集打包。

任务数据集目录结构（每个模型一份标注，图片共用）：
    images/<名>.<后缀>          原图（EXIF 已摆正，仅供页面预览）
    <模型>/labels/<名>.txt      每行 detect: "cls xc yc w h"；
                                segment: "cls x1 y1 x2 y2 ..."（均归一化）
    <模型>/data.yaml            train/val/nc/names（无 path，按 yaml 所在目录解析）
    <模型>/classes.txt          每行一个类别名
下载的 zip 不含图片：把图片放进 <模型>/images/ 即可直接用于 ultralytics 训练。
"""
import logging
import re
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np

from app.types import Box, Instance

logger = logging.getLogger(__name__)

_SPLIT_RE = re.compile(r"[,，;；\n]+")
MIN_POLY_POINTS = 3
# 多边形简化强度：轮廓周长的比例，越大点越少
POLY_EPSILON = 0.002


def parse_keywords(text: str) -> List[str]:
    """把用户输入拆成去重后的关键词列表，顺序即类别 ID。

    Args:
        text: 以中英文逗号、分号或换行分隔的关键词。

    Returns:
        关键词列表。

    Raises:
        ValueError: 没有有效关键词。
    """
    words: List[str] = []
    for raw in _SPLIT_RE.split(text):
        word = raw.strip()
        if word and word not in words:
            words.append(word)
    if not words:
        raise ValueError("请至少输入一个关键词")
    return words


def mask_to_polygon(mask: np.ndarray) -> Optional[List[float]]:
    """把二值掩码的最大外轮廓转成归一化多边形。

    Args:
        mask: HxW 掩码，非零为前景。

    Returns:
        [x1, y1, x2, y2, ...]；掩码为空或点数不足时返回 None。
    """
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    epsilon = POLY_EPSILON * cv2.arcLength(contour, True)
    points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(points) < MIN_POLY_POINTS:
        return None
    height, width = binary.shape
    out: List[float] = []
    for x, y in points:
        out.append(min(max(x / width, 0.0), 1.0))
        out.append(min(max(y / height, 0.0), 1.0))
    return out


def _clip_box(box: Box) -> Box:
    """把归一化框裁剪到 [0, 1]。"""
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in box)
    return x1, y1, x2, y2


def format_label_lines(
    instances: Sequence[Instance], task: str
) -> List[str]:
    """把目标格式化为 YOLO 标注行。

    Args:
        instances: 识别结果。
        task: "detect" 或 "segment"；segment 时跳过没有多边形的目标。

    Returns:
        标注行列表（不含换行符）。
    """
    lines: List[str] = []
    for inst in instances:
        if task == "segment":
            if not inst.polygon:
                continue
            coords = " ".join(f"{v:.6f}" for v in inst.polygon)
            lines.append(f"{inst.class_id} {coords}")
            continue
        x1, y1, x2, y2 = _clip_box(inst.box)
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        lines.append(
            f"{inst.class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
            f"{w:.6f} {h:.6f}")
    return lines


def write_text(path: Path, text: str) -> None:
    """写 UTF-8 文本并回读校验。

    Raises:
        IOError: 写入后内容不一致。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if path.read_text(encoding="utf-8") != text:
        raise IOError(f"写入校验失败：{path}")


def data_yaml(classes: Sequence[str]) -> str:
    """生成 ultralytics 数据集描述文件内容。

    不写 path 键：ultralytics 此时以 yaml 所在目录为数据集根目录，解压到任意
    位置都能直接训练（写 "path: ." 会被解析为当前工作目录）。
    """
    lines = [
        "# 由 yolo_auto_label 自动生成；train 与 val 同为全部图片，",
        "# 正式训练前请自行划分验证集；图片放入同目录 images/，",
        "# 文件名（不含后缀）与 labels/ 下的标注一一对应",
        "train: images",
        "val: images",
        f"nc: {len(classes)}",
        "names:",
    ]
    for idx, name in enumerate(classes):
        escaped = name.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'  {idx}: "{escaped}"')
    return "\n".join(lines) + "\n"


def build_zip(
    dataset_dir: Path, zip_path: Path, stems: Dict[str, Iterable[str]]
) -> int:
    """把各模型的标注打成 zip（不含图片）。

    zip 内结构：<模型>/data.yaml、<模型>/classes.txt、<模型>/labels/<名>.txt。

    Args:
        dataset_dir: 任务数据集目录，其下每个模型一个子目录。
        zip_path: 输出 zip 路径。
        stems: 模型名 → 要打包的图片名（不含后缀）；未列出的图片
            （如推理失败）不打包，以免空标注被当作负样本。

    Returns:
        打包的标注文件数。

    Raises:
        IOError: 写 zip 失败或校验失败。
    """
    count = 0
    tmp = zip_path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for model, names in stems.items():
            root = dataset_dir / model
            for name in ("data.yaml", "classes.txt"):
                zf.write(root / name, f"{model}/{name}")
            for stem in sorted(set(names)):
                zf.write(root / "labels" / f"{stem}.txt",
                         f"{model}/labels/{stem}.txt")
                count += 1
    with zipfile.ZipFile(tmp) as zf:
        bad = zf.testzip()
    if bad is not None:
        raise IOError(f"zip 校验失败，损坏条目：{bad}")
    tmp.replace(zip_path)
    logger.info("已打包 %d 个标注文件到 %s", count, zip_path)
    return count
