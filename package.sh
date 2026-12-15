#!/usr/bin/env bash
# yolo_auto_label 打包 / 离线部署工具
#
# 用法（联网构建机，推荐直接用一台联网的 DGX Spark，产出 arm64 镜像）：
#   ./package.sh build                        构建镜像 yolo_auto_label:<版本>
#   ./package.sh pack [--with-models DIR]     构建并导出离线部署包到 dist/
#        DIR 为模型根目录，LocateAnything(-3B)/、VLX-Seek-1.5-10B/、
#        wedetect_base_uni.pth、sam2.1_b.pt 可平铺或放在 vlx_seek/、segment/ 下（约 27G）
#
# 用法（离线目标机，在解压后的部署包目录内执行）：
#   ./package.sh deploy                       导入镜像（如未导入）并启动容器
#   ./package.sh start | stop | restart | status | logs
#
# 所有宿主机参数（端口、模型目录、数据目录、容器名）取自 config/config.ini 的
# [deploy] 段；修改后执行 ./package.sh restart 生效。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP=yolo_auto_label
VERSION="$(cat "$ROOT/VERSION")"
IMAGE="$APP:$VERSION"
HEALTH_TIMEOUT=180          # 秒，等待容器健康检查通过的上限

log()  { echo "[$(date '+%F %T')] [INFO] $*"; }
warn() { echo "[$(date '+%F %T')] [WARNING] $*" >&2; }
die()  { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

# 读取 ini 配置项：ini_get <section> <key> <file>
ini_get() {
    awk -F '=' -v s="[$1]" -v k="$2" '
        /^[[:space:]]*[;#]/ { next }
        /^[[:space:]]*\[/ { in_s = ($0 ~ "^[[:space:]]*\\" s "[[:space:]]*$"); next }
        in_s && $1 ~ "^[[:space:]]*" k "[[:space:]]*$" {
            sub(/^[^=]*=[[:space:]]*/, ""); sub(/[[:space:]]+$/, ""); print; exit }
    ' "$3"
}

# 相对路径按部署包目录解析
abs_path() { case "$1" in /*) echo "$1" ;; *) echo "$ROOT/${1#./}" ;; esac; }

need_docker() {
    command -v docker >/dev/null || die "未安装 docker"
    docker info >/dev/null 2>&1 || die "无法连接 docker（权限不足可用 sudo 执行或加入 docker 组）"
}

cmd_build() {
    need_docker
    [[ -f "$ROOT/docker/Dockerfile" ]] || die "缺少 docker/Dockerfile，build 需在源码目录执行"
    log "构建镜像 $IMAGE（架构 $(uname -m)）"
    docker build -t "$IMAGE" -f "$ROOT/docker/Dockerfile" \
        ${BASE_IMAGE:+--build-arg BASE_IMAGE="$BASE_IMAGE"} \
        ${PIP_INDEX_URL:+--build-arg PIP_INDEX_URL="$PIP_INDEX_URL"} "$ROOT"
    log "镜像构建完成：$IMAGE"
}

# 在模型根目录下按候选相对路径依次查找，输出第一个存在的路径
find_model() {
    local src="$1" p
    shift
    for p in "$@"; do
        [[ -e "$src/$p" ]] && { echo "$src/$p"; return 0; }
    done
    return 1
}

# 定位 4 个模型，兼容 wdm/weights 嵌套结构和平铺结构；结果存入 M_* 全局变量
locate_models() {
    local src="$1" f
    command -v rsync >/dev/null || die "拷贝模型需要 rsync"
    f="$(find_model "$src" LocateAnything/config.json \
        LocateAnything-3B/config.json)" \
        || die "$src 下找不到 LocateAnything/ 或 LocateAnything-3B/（含 config.json）"
    M_LA="$(dirname "$f")"
    f="$(find_model "$src" vlx_seek/VLX-Seek-1.5-10B/config.json \
        VLX-Seek-1.5-10B/config.json)" \
        || die "$src 下找不到 VLX-Seek-1.5-10B/（含 config.json）"
    M_VLX="$(dirname "$f")"
    M_WD="$(find_model "$src" vlx_seek/wedetect_base_uni.pth \
        wedetect_base_uni.pth)" || die "$src 下找不到 wedetect_base_uni.pth"
    M_SAM="$(find_model "$src" segment/sam2.1_b.pt sam2.1_b.pt)" \
        || die "$src 下找不到 segment/sam2.1_b.pt"
    log "模型定位：$M_LA | $M_VLX | $M_WD | $M_SAM"
}

# 拷贝模型到部署包（统一为容器所需结构），跳过演示视频、结果图和日志
copy_models() {
    local dst="$1"
    mkdir -p "$dst/vlx_seek" "$dst/segment"
    log "拷贝 LocateAnything"
    rsync -a --exclude '*.jpg' --exclude '*.log' --exclude 'video*' \
        --exclude 'pic' --exclude 'assets' --exclude '.cache' --exclude '.claude' \
        --exclude '__pycache__' --exclude 'training_args.bin' \
        "$M_LA/" "$dst/LocateAnything/"
    log "拷贝 VLX-Seek（约 19G）"
    rsync -a --exclude '.cache' "$M_VLX/" "$dst/vlx_seek/VLX-Seek-1.5-10B/"
    cp "$M_WD" "$dst/vlx_seek/"
    cp "$M_SAM" "$dst/segment/"
}

cmd_pack() {
    local models_src=""
    if [[ "${1:-}" == "--with-models" ]]; then
        models_src="${2:?--with-models 需要模型根目录}"
        [[ -d "$models_src" ]] || die "模型目录不存在：$models_src"
        locate_models "$models_src"   # 构建前先校验，避免构建导出后才失败
    fi
    [[ -e "$ROOT/dist/${APP}_${VERSION}_$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')" ]] \
        && die "输出目录已存在，请先移走：$ROOT/dist/（上次失败的残留可直接删除）"
    cmd_build
    local arch out
    arch="$(docker image inspect -f '{{.Architecture}}' "$IMAGE")"
    out="$ROOT/dist/${APP}_${VERSION}_${arch}"
    [[ -e "$out" ]] && die "输出目录已存在，请先移走：$out"
    mkdir -p "$out/image" "$out/config" "$out/models" "$out/data"
    log "导出镜像到 $out/image（约 10～20G，需数分钟）"
    docker save "$IMAGE" | gzip -1 > "$out/image/$APP-$VERSION.tar.gz"
    (cd "$out/image" && sha256sum "$APP-$VERSION.tar.gz" > SHA256SUMS)
    cp "$ROOT/package.sh" "$ROOT/VERSION" "$ROOT/README.md" "$out/"
    cp "$ROOT/config/config.docker.ini" "$out/config/config.ini"
    [[ -n "$models_src" ]] && copy_models "$out/models"
    log "部署包已生成：$out"
    log "把整个目录拷到目标机后执行：cd $(basename "$out") && ./package.sh deploy"
}

load_image() {
    if docker image inspect "$IMAGE" >/dev/null 2>&1; then
        log "镜像 $IMAGE 已存在，跳过导入"
        return
    fi
    local tarball="$ROOT/image/$APP-$VERSION.tar.gz"
    [[ -f "$tarball" ]] || die "找不到镜像文件 $tarball"
    log "校验镜像文件"
    (cd "$ROOT/image" && sha256sum -c SHA256SUMS) || die "镜像文件校验失败，请重新拷贝"
    log "导入镜像（需数分钟）"
    gunzip -c "$tarball" | docker load
}

check_models() {
    local m="$1" missing=0 f
    for f in LocateAnything/config.json vlx_seek/VLX-Seek-1.5-10B/config.json \
             vlx_seek/wedetect_base_uni.pth segment/sam2.1_b.pt; do
        [[ -e "$m/$f" ]] || { warn "缺少模型文件：$m/$f"; missing=1; }
    done
    [[ $missing -eq 0 ]] || die "模型不完整，请按 README 放置模型后重试"
}

cmd_start() {
    need_docker
    local cfg="$ROOT/config/config.ini" name port models data
    [[ -f "$cfg" ]] || die "缺少配置文件 $cfg"
    name="$(ini_get deploy container_name "$cfg")"
    port="$(ini_get deploy host_port "$cfg")"
    models="$(abs_path "$(ini_get deploy models_dir "$cfg")")"
    data="$(abs_path "$(ini_get deploy data_dir "$cfg")")"
    [[ -n "$name" && -n "$port" ]] || die "config.ini [deploy] 缺少 container_name / host_port"
    check_models "$models"
    mkdir -p "$data"
    docker rm -f "$name" >/dev/null 2>&1 || true
    log "启动容器 $name（端口 $port，模型 $models，数据 $data）"
    docker run -d --name "$name" --restart unless-stopped --init \
        --gpus all --ipc=host -p "$port:8000" \
        -v "$models:/models:ro" -v "$data:/app/data" \
        -v "$cfg:/app/config/config.ini:ro" "$IMAGE" >/dev/null
    wait_healthy "$name" "$port"
}

wait_healthy() {
    local name="$1" port="$2" waited=0 state
    while (( waited < HEALTH_TIMEOUT )); do
        state="$(docker inspect -f '{{.State.Health.Status}}' "$name" 2>/dev/null || echo missing)"
        case "$state" in
            healthy) log "服务已就绪：http://<本机IP>:$port/"; return ;;
            missing) die "容器已退出，查看日志：docker logs $name" ;;
        esac
        sleep 5; waited=$((waited + 5))
    done
    die "${HEALTH_TIMEOUT} 秒内健康检查未通过，查看日志：docker logs $name"
}

container_name() { ini_get deploy container_name "$ROOT/config/config.ini"; }

case "${1:-}" in
    build)   cmd_build ;;
    pack)    shift; cmd_pack "$@" ;;
    deploy)  need_docker; load_image; cmd_start ;;
    start|restart) cmd_start ;;
    stop)    need_docker; docker stop "$(container_name)" && log "已停止" ;;
    status)  need_docker; docker ps -a --filter "name=^$(container_name)$" ;;
    logs)    need_docker; docker logs -f --tail 200 "$(container_name)" ;;
    *)       sed -n '2,17p' "$0"; exit 1 ;;
esac
