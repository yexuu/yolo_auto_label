"""VLX-Seek 适配器：在独立子进程里推理，本进程只负责收发与结果映射。

为什么用子进程：VLX-Seek 要求 transformers 5.x，LocateAnything 依赖
transformers 4.57，两者装不进同一个环境。子进程用配置项 vlx_python
指向的解释器运行 vlx_worker.py，协议见该文件。
"""
import json
import logging
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import IO, List, Optional, Sequence

from PIL import Image

from app.config import get_settings
from app.types import ImageResult, Instance

logger = logging.getLogger(__name__)

WORKER_SCRIPT = Path(__file__).with_name("vlx_worker.py")
CLOSE_TIMEOUT = 15          # 秒，等子进程自行退出的上限
LOG_TAIL_CHARS = 800
TRUNCATED_WARNING = "模型输出被截断，结果可能不完整"


def pick_lang(texts: Sequence[str]) -> str:
    """关键词里有中文就用中文提示模板，否则用英文。"""
    has_cjk = any("一" <= ch <= "鿿" for t in texts for ch in t)
    return "zh" if has_cjk else "en"


def _build_command() -> List[str]:
    """按配置构造子进程命令。

    Raises:
        RuntimeError: 解释器、代码或权重路径不存在。
    """
    s = get_settings()
    for path in (s.vlx_python, s.vlx_repo_dir, s.vlx_model_dir,
                 s.vlx_wedetect):
        if not path.exists():
            raise RuntimeError(f"VLX-Seek 配置路径不存在：{path}")
    return [str(s.vlx_python), str(WORKER_SCRIPT),
            "--repo", str(s.vlx_repo_dir),
            "--model-dir", str(s.vlx_model_dir),
            "--wedetect", str(s.vlx_wedetect)]


class VlxSeekDetector:
    """VLX-Seek 推理封装；构造时启动子进程并等它加载完模型。"""

    def __init__(self, command: Optional[List[str]] = None) -> None:
        """启动子进程并等待就绪。

        Args:
            command: 子进程命令；None 时按配置构造（测试可注入假进程）。

        Raises:
            RuntimeError: 配置缺失、启动失败或加载超时。
        """
        settings = get_settings()
        self._request_timeout = settings.vlx_request_timeout
        command = command or _build_command()
        self._log_path = settings.data_dir / "vlx_worker.log"
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log: IO[bytes] = open(self._log_path, "ab")
        # 关闭进度条，避免日志与错误信息被刷屏
        env = dict(os.environ, TQDM_DISABLE="1",
                   HF_HUB_DISABLE_PROGRESS_BARS="1")
        logger.info("启动 VLX-Seek 子进程：%s", " ".join(command))
        try:
            self._proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._log, env=env)
        except OSError as exc:
            self._log.close()
            raise RuntimeError(f"启动 VLX-Seek 子进程失败：{exc}") from exc
        self._lines: "queue.Queue[Optional[bytes]]" = queue.Queue()
        threading.Thread(
            target=self._pump, name="vlx-reader", daemon=True).start()
        try:
            self._read(settings.vlx_ready_timeout)
        except RuntimeError:
            self.close()
            raise
        logger.info("VLX-Seek 子进程就绪")

    def _pump(self) -> None:
        """读线程：把子进程回复逐行放入队列，管道关闭时放入 None。"""
        for line in self._proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _log_tail(self) -> str:
        """返回子进程日志末尾，用于拼进错误信息。"""
        if not self._log.closed:
            self._log.flush()
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-LOG_TAIL_CHARS:].strip()

    def _dead(self) -> RuntimeError:
        """构造“子进程已退出”的异常，带退出码与日志末尾。"""
        try:
            code = self._proc.wait(timeout=CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            code = None
        return RuntimeError(
            f"VLX-Seek 子进程已退出（退出码 {code}）：{self._log_tail()}")

    def _read(self, timeout: float) -> dict:
        """读一条回复。

        Raises:
            RuntimeError: 超时、子进程退出或回复不是合法 JSON。
        """
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self._proc.kill()
            raise RuntimeError(
                f"VLX-Seek 子进程 {timeout:.0f} 秒内无回复，已终止") from None
        if line is None:
            self._lines.put(None)       # 之后的请求同样要报已退出
            raise self._dead()
        try:
            return json.loads(line)
        except ValueError as exc:
            raise RuntimeError(f"VLX-Seek 回复无法解析：{line!r}") from exc

    def _request(self, header: dict, data: bytes) -> dict:
        """发送一张图并取回结果。

        Raises:
            RuntimeError: 子进程已退出、超时或推理报错。
        """
        if self._proc.poll() is not None:
            raise self._dead()
        payload = json.dumps(header, ensure_ascii=False).encode("utf-8")
        try:
            self._proc.stdin.write(payload + b"\n" + data)
            self._proc.stdin.flush()
        except OSError as exc:
            raise self._dead() from exc
        reply = self._read(self._request_timeout)
        if "error" in reply:
            raise RuntimeError(f"VLX-Seek 推理失败：{reply['error']}")
        return reply

    def predict(self, image: Image.Image,
                keywords: Sequence[str]) -> ImageResult:
        """识别一张图：全部关键词一次查询，按返回的类别名映射回类别 ID。

        Args:
            image: RGB 图片。
            keywords: 关键词列表，下标即类别 ID。

        Returns:
            只有框的识别结果。

        Raises:
            RuntimeError: 子进程不可用或推理失败。
        """
        width, height = image.size
        header = {"width": width, "height": height,
                  "categories": list(keywords), "lang": pick_lang(keywords)}
        reply = self._request(header, image.tobytes())
        by_label = {kw.strip().lower(): cid for cid, kw in enumerate(keywords)}
        instances: List[Instance] = []
        strangers: List[str] = []
        for item in reply["boxes"]:
            label = item["label"].strip()
            class_id = by_label.get(label.lower())
            if class_id is None:
                if label not in strangers:
                    strangers.append(label)
                continue
            x1, y1, x2, y2 = item["box"]
            instances.append(Instance(
                class_id, (x1 / width, y1 / height, x2 / width, y2 / height)))
        warnings: List[str] = []
        if reply.get("truncated"):
            warnings.append(TRUNCATED_WARNING)
        if strangers:
            warnings.append("已丢弃未请求的类别：" + "、".join(strangers))
        return ImageResult(instances, "；".join(warnings) or None)

    def alive(self) -> bool:
        """子进程是否仍在运行。"""
        return self._proc.poll() is None

    def close(self) -> None:
        """结束子进程，释放其显存；可重复调用。"""
        if self._proc.poll() is None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass                    # 管道已断，子进程正在退出
            try:
                self._proc.wait(timeout=CLOSE_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.warning("VLX-Seek 子进程未按时退出，强制终止")
                self._proc.kill()
                self._proc.wait()
            logger.info("VLX-Seek 子进程已退出")
        self._log.close()
