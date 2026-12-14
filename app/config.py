"""读取 ini 配置文件。

配置文件路径取环境变量 APP_CONFIG，未设置时用 <项目根>/config/config.ini。
ini 中的相对路径都相对项目根目录解析。
"""
import configparser
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.ini"


@dataclass(frozen=True)
class Settings:
    """服务运行所需的全部配置项。"""

    host: str
    port: int
    data_dir: Path
    la_model_dir: Path
    vlx_repo_dir: Path
    vlx_model_dir: Path
    vlx_wedetect: Path
    vlx_python: Path
    sam_weight: Path
    vlx_ready_timeout: float
    vlx_request_timeout: float
    la_max_new_tokens: int
    max_images: int
    max_file_mb: int
    ttl_hours: float


def _path(parser: configparser.ConfigParser, section: str, key: str) -> Path:
    """读取一个路径项，相对路径按项目根目录解析。

    不用 Path.resolve()：它会跟随软链接，把 venv 的 bin/python 解析成系统
    解释器，导致 VLX-Seek 子进程用错环境。
    """
    raw = Path(parser.get(section, key)).expanduser()
    return Path(os.path.normpath(PROJECT_ROOT / raw))


def load_settings(config_path: Path) -> Settings:
    """解析 ini 文件为 Settings。

    Args:
        config_path: ini 文件路径。

    Returns:
        配置对象。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 缺少配置项或数值格式错误。
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    parser = configparser.ConfigParser()
    parser.read(config_path, encoding="utf-8")
    try:
        return Settings(
            host=parser.get("server", "host"),
            port=parser.getint("server", "port"),
            data_dir=_path(parser, "paths", "data_dir"),
            la_model_dir=_path(parser, "paths", "la_model_dir"),
            vlx_repo_dir=_path(parser, "paths", "vlx_repo_dir"),
            vlx_model_dir=_path(parser, "paths", "vlx_model_dir"),
            vlx_wedetect=_path(parser, "paths", "vlx_wedetect"),
            vlx_python=_path(parser, "paths", "vlx_python"),
            sam_weight=_path(parser, "paths", "sam_weight"),
            vlx_ready_timeout=parser.getfloat("vlx", "ready_timeout"),
            vlx_request_timeout=parser.getfloat("vlx", "request_timeout"),
            la_max_new_tokens=parser.getint("infer", "la_max_new_tokens"),
            max_images=parser.getint("jobs", "max_images"),
            max_file_mb=parser.getint("jobs", "max_file_mb"),
            ttl_hours=parser.getfloat("jobs", "ttl_hours"),
        )
    except (configparser.Error, ValueError) as exc:
        raise ValueError(f"配置文件 {config_path} 有误：{exc}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回全局配置（首次调用时加载）。"""
    path = Path(os.environ.get("APP_CONFIG", str(DEFAULT_CONFIG)))
    settings = load_settings(path)
    logger.info("已加载配置 %s", path)
    return settings
