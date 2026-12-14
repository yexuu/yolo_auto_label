# yolo_auto_label 镜像（由 package.sh build 调用，构建上下文为项目根目录）
#
# 基础镜像为多架构 CUDA 运行时（经 docker.1ms.run 加速拉取 Docker Hub）：
# 在 DGX Spark（arm64 / GB10）上构建即得 arm64 镜像。torch 从 pip 源安装 CUDA 13 版本。
# 两套 Python 环境共用系统 Python 的 torch：
#   系统 Python      主服务：Web + LocateAnything + SAM（transformers 4.57）
#   /opt/vlx_venv    VLX-Seek 子进程（transformers 5.13，继承系统包后覆盖）
# 模型不进镜像，运行时只读挂载到 /models；容器内不联网（HF / YOLO 离线模式）。
ARG BASE_IMAGE=docker.1ms.run/nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04
FROM ${BASE_IMAGE}

ARG PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple/
# apt 镜像站主机名（替换 Ubuntu 官方源），置空则保持官方源
ARG APT_MIRROR=mirrors.cloud.tencent.com
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ENV PIP_INDEX_URL=${PIP_INDEX_URL} PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive

RUN if [ -n "$APT_MIRROR" ]; then \
      find /etc/apt \( -name '*.list' -o -name '*.sources' \) -exec sed -i -E \
        "s#(archive|security|ports)\.ubuntu\.com#$APT_MIRROR#g" {} +; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv python3-dev libgl1 libglib2.0-0 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# torch：必须是 CUDA 13 版本且含 sm_120 内核（GB10 的 sm_121 与之二进制兼容）
RUN python3 -m pip install --timeout 120 --retries 5 \
      torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
    && python3 -c "import torch; f = torch._C._cuda_getArchFlags(); \
print('torch', torch.__version__, 'cuda', torch.version.cuda, f); \
assert torch.version.cuda and torch.version.cuda.startswith('13'), 'torch 不是 CUDA 13 版本'; \
assert 'sm_120' in f, 'torch 不含 sm_120 内核，不支持 GB10'" \
    && python3 -m pip list --format=freeze | grep -E '^(torch|torchvision)==' \
      > /opt/constraints.txt

WORKDIR /app
COPY requirements.txt requirements-vlx.txt ./
# LocateAnything 代码要求能导入 decord；官方无 arm64 轮子，用同名模块的 decord2
RUN python3 -m pip install --timeout 120 --retries 5 \
      -c /opt/constraints.txt -r requirements.txt decord2==3.4.0 \
    && python3 -c "import torch, transformers, ultralytics, decord, lmdb, peft, cv2"

RUN python3 -m venv --system-site-packages /opt/vlx_venv \
    && /opt/vlx_venv/bin/pip install --timeout 120 --retries 5 \
      -c /opt/constraints.txt -r requirements-vlx.txt \
    && /opt/vlx_venv/bin/python -c \
      "import transformers.models.qwen3_5, timm, einops; print(transformers.__version__)"

COPY app/ ./app/
COPY static/ ./static/
COPY third_party/ ./third_party/
COPY config/config.docker.ini ./config/config.ini

ENV APP_CONFIG=/app/config/config.ini HF_HOME=/app/data/hf \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    YOLO_CONFIG_DIR=/app/data/ultralytics YOLO_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
# 只能单进程：任务状态与已加载的模型都在进程内存里
CMD ["python3", "-m", "app.main"]
