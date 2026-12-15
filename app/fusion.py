"""两个模型识别结果的融合：只保留两个模型都检出的目标（交集）。

两个模型都不输出置信度，只能按几何重叠判断是否为同一目标：
同类别且 IoU >= FUSE_IOU 的框一一配对（按 IoU 从高到低贪心匹配），
配对成功的两个框取坐标平均作为融合框；未配对的框只有一个模型检出，丢弃。

用法：
    from app.fusion import fuse_instances
    fused = fuse_instances(la_instances, vlx_instances)
"""
from typing import List, Sequence, Tuple

from app.models.locate_anything import box_iou
from app.types import Instance

FUSED = "fused"         # 融合结果在任务、数据集目录、zip 中使用的名字
FUSE_IOU = 0.5          # 判定为同一目标的最小 IoU


def _candidate_pairs(
    a: Sequence[Instance], b: Sequence[Instance], iou_thr: float
) -> List[Tuple[float, int, int]]:
    """列出同类别且 IoU 达标的 (IoU, a 下标, b 下标)，按 IoU 降序。"""
    pairs = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x.class_id != y.class_id:
                continue
            iou = box_iou(x.box, y.box)
            if iou >= iou_thr:
                pairs.append((iou, i, j))
    return sorted(pairs, reverse=True)


def fuse_instances(
    a: Sequence[Instance], b: Sequence[Instance],
    iou_thr: float = FUSE_IOU,
) -> List[Instance]:
    """融合两个模型对同一张图的结果，只保留两者都检出的目标。

    Args:
        a: 模型 A 的目标（只用 class_id 与 box）。
        b: 模型 B 的目标。
        iou_thr: 判定为同一目标的最小 IoU。

    Returns:
        融合后的目标（框为配对两框的坐标平均，无多边形），
        按类别、坐标排序，保证输出稳定。
    """
    used_a, used_b = set(), set()
    fused: List[Instance] = []
    for _, i, j in _candidate_pairs(a, b, iou_thr):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        box = tuple((p + q) / 2 for p, q in zip(a[i].box, b[j].box))
        fused.append(Instance(a[i].class_id, box))
    return sorted(fused, key=lambda inst: (inst.class_id, inst.box))
