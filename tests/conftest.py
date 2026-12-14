"""测试公共夹具：生成指向临时目录的配置，并清空配置缓存。"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402

INI = """
[server]
host = 127.0.0.1
port = 8000
[paths]
data_dir = {data}
la_model_dir = {data}/la
vlx_repo_dir = {data}/vlx
vlx_model_dir = {data}/vlx/model
vlx_wedetect = {data}/vlx/w.pth
vlx_python = {data}/python
sam_weight = {data}/sam.pt
[vlx]
ready_timeout = 5
request_timeout = 5
[infer]
la_max_new_tokens = 64
[jobs]
max_images = 3
max_file_mb = 1
ttl_hours = 1
"""


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """写临时 ini 并让 get_settings 读取它。"""
    ini = tmp_path / "config.ini"
    ini.write_text(INI.format(data=tmp_path / "data"), encoding="utf-8")
    monkeypatch.setenv("APP_CONFIG", str(ini))
    config.get_settings.cache_clear()
    yield config.get_settings()
    config.get_settings.cache_clear()
