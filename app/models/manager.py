"""模型管理：同一时间只常驻一个识别模型，切换时先释放旧模型的显存。

为什么只常驻一个：VLX-Seek 约 20G、LocateAnything 约 7G 显存，32G 的开发卡
放不下两者；DGX Spark 显存虽大，与系统共享内存，常驻两个也会挤占系统。
调用方（任务队列）是单线程串行的，这里仍加锁防止误用。
"""
import gc
import logging
import threading
from typing import Callable, Dict, Optional, Protocol, Sequence

from PIL import Image

from app.models import sam
from app.types import ImageResult


class Detector(Protocol):
    """识别模型接口。"""

    def predict(self, image: Image.Image,
                keywords: Sequence[str]) -> ImageResult:
        """识别一张图，返回只有框的结果。"""
        ...

    def close(self) -> None:
        """释放模型。"""
        ...


logger = logging.getLogger(__name__)


def _make_la() -> Detector:
    """创建 LocateAnything 实例（延迟导入，避免启动时加载 torch）。"""
    from app.models.locate_anything import LocateAnythingDetector
    return LocateAnythingDetector()


def _make_vlx() -> Detector:
    """创建 VLX-Seek 实例（启动子进程）。"""
    from app.models.vlx_seek import VlxSeekDetector
    return VlxSeekDetector()


FACTORIES: Dict[str, Callable[[], Detector]] = {
    "locate_anything": _make_la,
    "vlx_seek": _make_vlx,
}


def _free_cuda() -> None:
    """回收 Python 对象并清空 CUDA 缓存。"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        logger.warning("未安装 torch，跳过显存回收")


class ModelManager:
    """按需加载 / 切换识别模型。"""

    def __init__(self, factories: Dict[str, Callable[[], Detector]]) -> None:
        """Args:
            factories: 模型名到构造函数的映射。
        """
        self._factories = factories
        self._lock = threading.Lock()
        self._name: Optional[str] = None
        self._model: Optional[Detector] = None

    @property
    def active(self) -> Optional[str]:
        """当前已加载的模型名。"""
        return self._name

    def _ensure(self, name: str) -> Detector:
        """确保指定模型已加载（调用方持锁）。

        Raises:
            ValueError: 未知模型名。
            RuntimeError: 加载失败。
        """
        if name not in self._factories:
            raise ValueError(f"未知模型：{name}")
        if self._name == name and self._model is not None:
            return self._model
        self.release_locked()
        logger.info("加载模型 %s", name)
        self._model = self._factories[name]()
        self._name = name
        return self._model

    def release_locked(self) -> None:
        """释放当前模型（调用方持锁）。"""
        if self._model is None:
            return
        logger.info("释放模型 %s", self._name)
        try:
            self._model.close()
        finally:
            self._model, self._name = None, None
            _free_cuda()

    def release(self) -> None:
        """释放当前模型（服务退出时调用）。"""
        with self._lock:
            self.release_locked()

    def predict(self, name: str, image: Image.Image,
                keywords: Sequence[str], task: str) -> ImageResult:
        """用指定模型识别一张图；segment 时用 SAM 把框补成多边形。

        Args:
            name: 模型名。
            image: RGB 图片。
            keywords: 关键词，下标即类别 ID。
            task: "detect" 或 "segment"。

        Returns:
            识别结果。

        Raises:
            ValueError: 未知模型名。
            RuntimeError: 模型加载或推理失败。
        """
        with self._lock:
            model = self._ensure(name)
            try:
                result = model.predict(image, keywords)
            except RuntimeError:
                # 子进程已崩溃的模型不能复用，释放后下次请求会重新拉起
                if not getattr(model, "alive", lambda: True)():
                    logger.warning("模型 %s 已失效，释放后下次重新加载", name)
                    self.release_locked()
                raise
            if task == "segment" and result.instances:
                result.instances = sam.add_polygons(image, result.instances)
            return result
