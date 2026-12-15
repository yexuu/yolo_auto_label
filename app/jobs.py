"""标注任务：保存上传图片、排队推理、写 YOLO 标注、打包下载。

并发选择：GPU 推理是独占资源，用单线程 ThreadPoolExecutor 串行执行任务；
HTTP 请求由 uvicorn 事件循环处理，提交任务后立即返回，前端轮询进度。

任务目录 <data_dir>/jobs/<job_id>/：
    dataset/              见 app/labels.py 的数据集结构
    result.json           每张图的识别结果（供页面预览）
    dataset.zip           任务完成后生成，只含标注，不含图片
一个任务可选多个模型：按模型依次跑完全部图片（只切换一次模型），
每个模型各出一份标注；选了两个模型时最后再生成一份融合结果（fused，
只保留两个模型都检出的目标，见 app/fusion.py）。
推理失败的图片不进入 zip（空标注会被训练当作负样本）。
"""
import json
import logging
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

from app.fusion import FUSED, fuse_instances
from app.labels import build_zip, data_yaml, format_label_lines, write_text
from app.models import sam
from app.models.manager import ModelManager
from app.types import ImageResult, Instance

logger = logging.getLogger(__name__)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
_UNSAFE_RE = re.compile(r"[^\w\-.]+", re.UNICODE)
JPEG_QUALITY = 95


@dataclass
class ImageRecord:
    """一张图的处理状态与结果。"""

    name: str                       # 数据集内文件名
    width: int = 0
    height: int = 0
    status: str = "pending"         # pending / done / failed
    instances: List[dict] = field(default_factory=list)
    warning: Optional[str] = None
    error: Optional[str] = None
    model: str = ""                 # 识别该图所用模型


@dataclass
class Job:
    """一个标注任务。"""

    job_id: str
    models: List[str]
    task: str
    keywords: List[str]
    images: List[ImageRecord]
    status: str = "queued"          # queued / running / done / failed
    error: Optional[str] = None
    created: float = field(default_factory=time.time)

    def summary(self) -> dict:
        """供接口返回的任务快照。"""
        done = sum(r.status != "pending" for r in self.images)
        return {
            "job_id": self.job_id, "models": self.models, "task": self.task,
            "keywords": self.keywords, "status": self.status,
            "error": self.error, "total": len(self.images), "done": done,
            "failed": sum(r.status == "failed" for r in self.images),
            "images": [asdict(r) for r in self.images],
        }


def safe_name(filename: str, used: set) -> str:
    """生成数据集内唯一且安全的文件名（保留原后缀，小写）。

    Raises:
        ValueError: 后缀不是支持的图片格式。
    """
    base = Path(filename or "image").name
    stem, ext = Path(base).stem, Path(base).suffix.lower()
    if ext not in IMAGE_EXTS:
        raise ValueError(f"不支持的文件类型：{base}")
    stem = _UNSAFE_RE.sub("_", stem).strip("._") or "image"
    candidate, idx = stem, 1
    while candidate.lower() in used:
        candidate = f"{stem}_{idx}"
        idx += 1
    used.add(candidate.lower())
    return candidate + ext


def save_image(data: bytes, dest: Path) -> Tuple[int, int]:
    """校验并保存图片；带 EXIF 旋转的图片摆正后重新编码保存。

    标注坐标基于摆正后的图，保存摆正后的图可保证训练时坐标一致。

    Returns:
        (宽, 高)。

    Raises:
        ValueError: 不是有效图片。
    """
    import io
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            upright = ImageOps.exif_transpose(img)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"无法解析图片 {dest.name}：{exc}") from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    if upright is img:
        dest.write_bytes(data)
    else:
        params = {"quality": JPEG_QUALITY} if dest.suffix in (
            ".jpg", ".jpeg") else {}
        upright.save(dest, **params)
    if not dest.is_file() or dest.stat().st_size == 0:
        raise IOError(f"图片写入失败：{dest}")
    return upright.size


class JobManager:
    """任务注册表与执行队列。"""

    def __init__(self, data_dir: Path, models: ModelManager,
                 ttl_hours: float) -> None:
        """Args:
            data_dir: 数据根目录，任务放在其下 jobs/。
            models: 模型管理器。
            ttl_hours: 任务结果保留时长（小时）。
        """
        self._root = data_dir / "jobs"
        self._root.mkdir(parents=True, exist_ok=True)
        self._models = models
        self._ttl = ttl_hours * 3600
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")

    def job_dir(self, job_id: str) -> Path:
        """任务目录。"""
        return self._root / job_id

    def get(self, job_id: str) -> Optional[Job]:
        """按 ID 取任务。"""
        with self._lock:
            return self._jobs.get(job_id)

    def submit(self, files: Sequence[Tuple[str, bytes]], keywords: List[str],
               models: List[str], task: str) -> Job:
        """保存图片并排队。

        Args:
            files: (原文件名, 内容) 列表。
            keywords: 关键词，下标即类别 ID。
            models: 模型名列表（已去重），按顺序依次执行。
            task: "detect" 或 "segment"。

        Returns:
            新任务；images 按模型分组，每个模型一组完整图片记录。

        Raises:
            ValueError: 图片无效。
        """
        self.cleanup()
        job_id = uuid.uuid4().hex[:12]
        ds = self.job_dir(job_id) / "dataset"
        used: set = set()
        saved: List[Tuple[str, int, int]] = []
        try:
            for filename, data in files:
                name = safe_name(filename, used)
                saved.append((name, *save_image(data, ds / "images" / name)))
            # 两个模型时追加融合结果，放在最后：执行时两个模型已跑完
            views = models + [FUSED] if len(models) > 1 else models
            for view in views:
                write_text(ds / view / "data.yaml", data_yaml(keywords))
                write_text(ds / view / "classes.txt",
                           "\n".join(keywords) + "\n")
        except (ValueError, OSError):
            shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
            raise
        records = [ImageRecord(name, w, h, model=v)
                   for v in views for name, w, h in saved]
        job = Job(job_id, models, task, keywords, records)
        with self._lock:
            self._jobs[job_id] = job
        logger.info("任务 %s 已排队：%d 张图，模型 %s，类型 %s，关键词 %s",
                    job_id, len(saved), models, task, keywords)
        self._pool.submit(self._run, job)
        return job

    def _fuse(self, job: Job, rec: ImageRecord,
              image: Image.Image) -> ImageResult:
        """融合两个模型对同一张图的结果；segment 时用 SAM 为融合框重新生成多边形。

        Raises:
            ValueError: 参与融合的模型中有该图推理失败。
        """
        srcs = [r for r in job.images
                if r.name == rec.name and r.model in job.models]
        failed = [r.model for r in srcs if r.status != "done"]
        if failed:
            raise ValueError(f"模型 {', '.join(failed)} 推理失败，无法融合")
        a, b = ([Instance(i["class_id"], tuple(i["box"]))
                 for i in r.instances] for r in srcs)
        fused = fuse_instances(a, b)
        if job.task == "segment" and fused:
            fused = sam.add_polygons(image, fused)
        return ImageResult(fused)

    def _process_one(self, job: Job, rec: ImageRecord, ds: Path) -> None:
        """推理（或融合）一张图并写标注；失败只记录到该图，不中断任务。"""
        try:
            with Image.open(ds / "images" / rec.name) as img:
                image = img.convert("RGB")
            if rec.model == FUSED:
                result = self._fuse(job, rec, image)
            else:
                result = self._models.predict(
                    rec.model, image, job.keywords, job.task)
            lines = format_label_lines(result.instances, job.task)
            write_text(ds / rec.model / "labels" / f"{Path(rec.name).stem}.txt",
                       "\n".join(lines) + ("\n" if lines else ""))
            rec.instances = [asdict(i) for i in result.instances]
            rec.warning = result.warning
            rec.status = "done"
        except (RuntimeError, OSError, ValueError) as exc:
            logger.error("任务 %s 模型 %s 图片 %s 推理失败：%s", job.job_id,
                         rec.model, rec.name, exc, exc_info=True)
            rec.error = str(exc)
            rec.status = "failed"

    def _run(self, job: Job) -> None:
        """执行任务（运行在 GPU 线程）；兜底捕获，保证任务状态终结。"""
        job.status = "running"
        ds = self.job_dir(job.job_id) / "dataset"
        start = time.time()
        try:
            for rec in job.images:
                self._process_one(job, rec, ds)
            ok: Dict[str, List[str]] = {}
            for r in job.images:
                if r.status == "done":
                    ok.setdefault(r.model, []).append(Path(r.name).stem)
            if ok:
                build_zip(ds, self.job_dir(job.job_id) / "dataset.zip", ok)
            write_text(self.job_dir(job.job_id) / "result.json",
                       json.dumps(job.summary(), ensure_ascii=False))
            job.status = "done" if ok else "failed"
            if not ok:
                job.error = "全部图片推理失败，请查看单张图片的错误信息"
        except Exception as exc:  # noqa: BLE001  线程兜底，防止任务永远 running
            logger.exception("任务 %s 异常终止", job.job_id)
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
        logger.info("任务 %s 结束：%s，用时 %.1f 秒", job.job_id, job.status,
                    time.time() - start)

    def cleanup(self) -> None:
        """删除超过保留期且已结束的任务目录与记录。"""
        cutoff = time.time() - self._ttl
        with self._lock:
            expired = [jid for jid, j in self._jobs.items()
                       if j.created < cutoff and j.status in ("done", "failed")]
            for jid in expired:
                del self._jobs[jid]
            active = set(self._jobs)
        for path in self._root.iterdir():
            if path.name in active or not path.is_dir():
                continue
            if path.stat().st_mtime < cutoff:
                shutil.rmtree(path, ignore_errors=True)
                logger.info("已清理过期任务目录 %s", path)

    def shutdown(self) -> None:
        """停止接收任务并释放模型。"""
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._models.release()
