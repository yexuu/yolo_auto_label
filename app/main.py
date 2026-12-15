"""yolo_auto_label Web 服务：上传图片 + 关键词，自动生成 YOLO 标注并下载。

用法：
    # 本机运行（配置默认取 config/config.ini，可用 APP_CONFIG 指定其他 ini）
    python3 -m app.main
    APP_CONFIG=/path/to/config.ini python3 -m app.main
    # 浏览器打开 http://<IP>:<port>/

接口：
    POST /api/jobs                 表单：files（多张）、keywords、
                                   model（可重复，多个模型各出一份标注）、task
    GET  /api/jobs/{id}            任务进度与每张图的结果
    GET  /api/jobs/{id}/images/{n} 预览原图
    GET  /api/jobs/{id}/download   下载 YOLO 标注 zip（不含图片）
    GET  /api/health               健康检查
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, List, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import PROJECT_ROOT, get_settings
from app.jobs import Job, JobManager
from app.labels import parse_keywords
from app.models.manager import FACTORIES, ModelManager
from app.types import MODEL_NAMES, TASK_TYPES

logger = logging.getLogger(__name__)

STATIC_DIR = PROJECT_ROOT / "static"
READ_CHUNK = 1024 * 1024
_jobs: Optional[JobManager] = None


def setup_logging(log_dir: Path) -> None:
    """日志同时输出到控制台与 <data_dir>/logs/app.log。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(log_dir / "app.log", encoding="utf-8")])


def jobs() -> JobManager:
    """返回全局任务管理器。"""
    if _jobs is None:
        raise RuntimeError("服务尚未初始化")
    return _jobs


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """启动时创建任务管理器，退出时释放模型。"""
    global _jobs
    settings = get_settings()
    _jobs = JobManager(settings.data_dir, ModelManager(FACTORIES),
                       settings.ttl_hours)
    logger.info("服务启动，数据目录 %s", settings.data_dir)
    yield
    _jobs.shutdown()


app = FastAPI(title="yolo_auto_label", lifespan=lifespan)


async def read_upload(upload: UploadFile, limit: int) -> bytes:
    """分块读取上传文件，超过大小上限立即拒绝。

    Raises:
        HTTPException: 文件超限（413）。
    """
    chunks: List[bytes] = []
    size = 0
    while True:
        chunk = await upload.read(READ_CHUNK)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise HTTPException(
                413, f"{upload.filename} 超过 {limit // 1024 // 1024}MB 上限")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/jobs")
async def create_job(
    files: List[UploadFile] = File(...),
    keywords: str = Form(...),
    model: List[str] = Form(...),
    task: str = Form(...),
) -> dict:
    """创建标注任务；model 可提交多个，每个模型各出一份标注。"""
    settings = get_settings()
    models = list(dict.fromkeys(model))     # 去重并保持顺序
    if not models or any(m not in MODEL_NAMES for m in models):
        raise HTTPException(400, f"model 只能是 {MODEL_NAMES}")
    if task not in TASK_TYPES:
        raise HTTPException(400, f"task 只能是 {TASK_TYPES}")
    if len(files) > settings.max_images:
        raise HTTPException(400, f"单次最多上传 {settings.max_images} 张图片")
    try:
        words = parse_keywords(keywords)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    limit = settings.max_file_mb * 1024 * 1024
    payload = [(f.filename or "image", await read_upload(f, limit))
               for f in files]
    try:
        job = jobs().submit(payload, words, models, task)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        logger.error("保存上传图片失败：%s", exc, exc_info=True)
        raise HTTPException(500, f"保存图片失败：{exc}") from exc
    return {"job_id": job.job_id}


def _job_or_404(job_id: str) -> Job:
    """按 ID 取任务。

    Raises:
        HTTPException: 任务不存在或已过期（404）。
    """
    job = jobs().get(job_id)
    if job is None:
        raise HTTPException(404, "任务不存在或已过期")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    """查询任务进度与结果。"""
    return _job_or_404(job_id).summary()


@app.get("/api/jobs/{job_id}/images/{name}")
def get_image(job_id: str, name: str) -> FileResponse:
    """返回任务中的图片（只允许任务内登记过的文件名）。"""
    job = _job_or_404(job_id)
    if name not in {r.name for r in job.images}:
        raise HTTPException(404, "图片不存在")
    return FileResponse(jobs().job_dir(job_id) / "dataset" / "images" / name)


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str) -> FileResponse:
    """下载 YOLO 标注 zip（不含图片）。"""
    job = _job_or_404(job_id)
    path = jobs().job_dir(job_id) / "dataset.zip"
    if job.status != "done" or not path.is_file():
        raise HTTPException(409, "任务尚未完成或没有可下载的结果")
    return FileResponse(path, media_type="application/zip",
                        filename=f"yolo_{job.task}_labels_{job_id}.zip")


@app.get("/api/health")
def health() -> dict:
    """健康检查。"""
    return {"status": "ok"}


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


def main() -> None:
    """命令行入口：按配置启动 uvicorn（单进程：任务与模型都在进程内存里）。"""
    settings = get_settings()
    setup_logging(settings.data_dir / "logs")
    uvicorn.run(app, host=settings.host, port=settings.port, workers=1)


if __name__ == "__main__":
    main()
