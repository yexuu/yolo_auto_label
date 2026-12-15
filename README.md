# yolo_auto_label —— 关键词自动标注，生成 YOLO 训练数据

在网页上传一张或多张图片、输入关键词，选择模型（LocateAnything-3B / VLX-Seek-1.5-10B，默认全选）
和识别类型（detect / segment），自动识别目标并生成 ultralytics 格式的标注 zip（不含图片）。

## 1. 工作流程

```
浏览器 ──上传图片+关键词──▶ FastAPI ──排队──▶ GPU 单线程
                                          ├─ LocateAnything（本进程，transformers 4.57）
                                          └─ VLX-Seek（子进程 /opt/vlx_venv，transformers 5.13）
                                          segment：框 ──▶ SAM 2.1-b ──▶ 多边形
                                          ──▶ <模型>/labels/*.txt + data.yaml ──▶ zip
```

- 关键词以逗号、分号或换行分隔，**顺序即类别 ID**，类别名就是关键词本身（中文也可）。
- 选中多个模型时，按模型依次跑完全部图片，**每个模型各出一份标注**，页面按模型标签页展示。
- 两个模型都选时，另生成一份**融合结果**（`fused`，页面默认显示）：同类别且 IoU ≥ 0.5 的框
  一一配对、坐标取平均，**只保留两个模型都检出的目标**（误检少，但只有一个模型检出的目标会被丢弃）；
  segment 时用 SAM 为融合框重新生成多边形。任一模型对某图推理失败，该图的融合结果记为失败。
- 同一时刻只常驻一个识别模型，切换模型时释放旧模型的显存（多模型任务只切换一次）。
- 推理失败的图片不打进 zip，避免空标注被当成负样本。

## 2. 下载的标注结构（不含图片）

```
locate_anything/                # 每个选中的模型一个目录
├── data.yaml                   # nc / names / train / val（不写 path，按 yaml 所在目录解析）
├── classes.txt
└── labels/*.txt                # detect: cls xc yc w h；segment: cls x1 y1 x2 y2 ...（均归一化）
vlx_seek/
└── ...（同上）
fused/                          # 仅两个模型都选时：融合结果，结构同上
└── ...
```

训练前把图片放进对应模型目录的 `images/`（与 `labels/` 同级），再
`yolo train data=locate_anything/data.yaml model=yolo11n.pt`（segment 用 `-seg` 模型）。

- 标注文件名 = 页面上显示的图片名（不含后缀）。原文件名中的空格和特殊字符会被替换成 `_`，
  重名会加 `_1` 等后缀，这种图片要按页面上的名字重命名后再放入 `images/`。
- 坐标基于 EXIF 摆正后的图片；ultralytics 读图时同样按 EXIF 摆正，直接用原图即可。
- train 和 val 是同一批图片，正式训练前请自行划分验证集。

## 3. 本机运行（开发）

```bash
# 主环境（Python 3.12，torch 2.11 + CUDA）
pip install --user --break-system-packages -r requirements.txt
# VLX-Seek 独立环境（继承系统 torch）
python3 -m venv --system-site-packages .venv_vlx
.venv_vlx/bin/pip install -r requirements-vlx.txt
# 按需修改 config/config.ini 中的模型路径和端口，然后启动
python3 -m app.main
# 运行测试（不需要 GPU）
python3 -m pytest -q tests
```

## 4. Docker 离线部署（DGX Spark）

**第一步：在联网的 DGX Spark 上打包**（arm64 镜像必须在 arm64 机器上构建）

```bash
./package.sh pack --with-models /path/to/weights   # 带模型（约 27G），部署时无需另放模型
./package.sh pack                                  # 不带模型，模型单独拷到目标机
```

产物在 `dist/yolo_auto_label_<版本>_arm64/`：

```
image/yolo_auto_label-<版本>.tar.gz  + SHA256SUMS
config/config.ini                    # 容器配置 + [deploy] 宿主机参数
models/                              # 仅 --with-models：统一整理为嵌套结构，跳过演示视频/图片、日志、training_args.bin
data/  package.sh  VERSION  README.md
```

模型目录由 `config/config.ini` 的 `[deploy] models_dir` 指定（默认 `./models`，即带模型打包时的
部署包内 `models/`；不带模型时改成目标机上的模型目录）。打包和 `deploy` 前都会先校验模型
（缺失直接报出缺的文件），`deploy` 时逐个挂载到容器。支持两种结构：

```
# 平铺结构                                  # 嵌套结构
LocateAnything-3B/（或 LocateAnything/）    LocateAnything/
VLX-Seek-1.5-10B/                           vlx_seek/VLX-Seek-1.5-10B/
wedetect_base_uni.pth                       vlx_seek/wedetect_base_uni.pth
segment/sam2.1_b.pt（或 sam2.1_b.pt）       segment/sam2.1_b.pt
```

可用环境变量覆盖构建参数：`BASE_IMAGE`（默认 `docker.1ms.run/nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04`）、
`PIP_INDEX_URL`（默认 `https://mirrors.cloud.tencent.com/pypi/simple/`）。

**第二步：把整个目录拷到离线 Spark（不带模型打包时先改 `config/config.ini` 的 `models_dir`），执行**

```bash
cd yolo_auto_label_<版本>_arm64
./package.sh deploy        # 校验并导入镜像、检查模型、启动容器、等待健康检查
./package.sh status | logs | stop | restart
```

浏览器打开 `http://<Spark IP>:<host_port>/`。前置条件：Docker 24+、nvidia-container-toolkit
（DGX OS 自带）。

## 5. 配置说明（ini）

| 段 | 键 | 说明 |
|---|---|---|
| server | host / port | 监听地址；容器内固定 8000 |
| paths | data_dir | 任务结果、日志（`logs/app.log`、`vlx_worker.log`） |
| paths | la_model_dir / vlx_model_dir / vlx_wedetect / sam_weight | 模型路径 |
| paths | vlx_repo_dir / vlx_python | VLX-Seek 代码目录与独立环境解释器 |
| vlx | ready_timeout / request_timeout | 子进程加载 / 单张推理超时（秒） |
| infer | la_max_new_tokens | LocateAnything 单关键词最大输出长度，目标多时调大 |
| jobs | max_images / max_file_mb / ttl_hours | 单次图片数、单图大小上限、结果保留时长 |
| deploy | container_name / host_port / models_dir / data_dir | 仅 package.sh 使用（宿主机侧） |

## 6. 预计执行时间

```
⏱ 预计执行时间
├─ 正常情况：LocateAnything 约 1～3 秒/张/关键词组；VLX-Seek 约 2～20 秒/张；segment 另加 <1 秒/张
├─ 首次运行：模型加载 LocateAnything 约 10～30 秒，VLX-Seek 约 30～120 秒（19G 权重，冷盘更慢）
├─ 打包：首次 build 约 10～30 分钟（取决于网络），导出镜像约 5～10 分钟，--with-models 拷贝模型约 5～15 分钟
└─ 超时判断：deploy 超过 3 分钟未就绪、或单张图超过 request_timeout，按第 7 节排查
```

## 7. 注意事项

- **LocateAnything 建议用英文关键词**；VLX-Seek 中英文均可，含中文时自动用中文提示模板。
- 两个模型都没有置信度，结果会有漏检和误检，下载后建议抽查。
- VLX-Seek 子进程崩溃（如显存不足）后，下一次请求会自动重新拉起；看 `data/vlx_worker.log`。
- 镜像不含 flash_attn 和 causal_conv1d：VLX-Seek 自动改用 sdpa 和 PyTorch 原生实现，速度稍慢，但不会因为扩展 ABI 不匹配而段错误。
- 任务状态保存在内存里，服务重启后旧任务无法再下载（目录在 ttl 到期后清理）。
- 服务没有登录鉴权，只应在内网使用；容器以 root 运行，data/ 下文件属主为 root。
