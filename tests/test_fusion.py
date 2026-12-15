"""融合规则测试：只保留两个模型都检出（同类、IoU 达标）的目标。"""
import pytest

from app.fusion import fuse_instances
from app.types import Instance


def test_matched_boxes_are_averaged():
    a = [Instance(0, (0.1, 0.1, 0.5, 0.5))]
    b = [Instance(0, (0.1, 0.1, 0.5, 0.7))]      # IoU = 2/3
    fused = fuse_instances(a, b)
    assert len(fused) == 1
    assert fused[0].box == pytest.approx((0.1, 0.1, 0.5, 0.6))


@pytest.mark.parametrize("b", [
    [Instance(1, (0.1, 0.1, 0.5, 0.5))],          # 类别不同
    [Instance(0, (0.3, 0.3, 0.7, 0.7))],          # IoU ≈ 0.14 不达标
    [],                                           # 另一模型没检出
])
def test_unmatched_boxes_are_dropped(b):
    assert fuse_instances([Instance(0, (0.1, 0.1, 0.5, 0.5))], b) == []


def test_pairs_are_one_to_one_best_iou_first():
    a = [Instance(0, (0.0, 0.0, 0.4, 0.4)), Instance(0, (0.02, 0.0, 0.42, 0.4))]
    b = [Instance(0, (0.02, 0.0, 0.42, 0.4))]
    fused = fuse_instances(a, b)
    # b 只能配一个：配 IoU 最高的 a[1]（完全重合），a[0] 被丢弃
    assert len(fused) == 1
    assert fused[0].box == pytest.approx((0.02, 0.0, 0.42, 0.4))
