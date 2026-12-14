"""VLX-Seek 推理子进程：常驻加载模型，经标准输入输出逐张应答。

用法（由 app/models/vlx_seek.py 启动，不手工运行；必须用装有 VLX-Seek
依赖（transformers 5.x）的解释器，本文件不依赖 app 包）：
    <vlx_python> vlx_worker.py --repo <vlx_repo_dir> \
        --model-dir <VLX-Seek-1.5-10B 目录> --wedetect <wedetect_base_uni.pth>

协议（二进制管道）：
    启动    加载完成后输出一行 {"ready": true}
    请求    一行 JSON {"width", "height", "categories": [..], "lang"}，
            紧跟 width*height*3 字节的 RGB 像素
    回复    一行 JSON {"boxes": [{"label", "box": [x1, y1, x2, y2]}],
            "truncated": bool}，坐标为原图像素；出错时为 {"error": "..."}
    退出    标准输入关闭即退出

流程与官方 inference.py 一致：WeDetect-Base-Uni 出 100 个候选框，
VLX-Seek 从中挑出属于各类别的框。
"""
import argparse
import importlib
import importlib.util
import json
import logging
import os
import sys
from typing import Any, BinaryIO

logger = logging.getLogger("vlx_worker")

MAX_NEW_TOKENS = 1024
NUM_PROPOSALS = 100
# 候选框检测器权重里 bbox_head 各层的改名规则（同官方 inference.py）
_HEAD_RENAMES = (
    ("0.2.", "0.6."), ("1.2.", "1.6."), ("2.2.", "2.6."),
    ("1.bn", "4"), ("1.conv", "3"), ("0.bn", "1"), ("0.conv", "0"),
)


def take_stdout() -> BinaryIO:
    """独占协议通道：返回原标准输出，并把 fd 1 改指向标准错误。

    模型库会往标准输出打印内容，混进协议会让主进程解析失败。

    Returns:
        只供协议使用的二进制输出流。
    """
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    return channel


def use_repo(repo: str) -> None:
    """把导入路径与工作目录切到 VLX-Seek 仓库。

    本脚本目录默认排在导入路径首位，其中的 vlx_seek.py 会顶替仓库里同名的
    vlx_seek 包，所以先把它移出导入路径。

    Args:
        repo: VLX-Seek 仓库目录（绝对路径）。
    """
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [
        p for p in sys.path if os.path.abspath(p or os.getcwd()) != here]
    sys.path.insert(0, repo)
    os.chdir(repo)


def _rename_state(state: dict) -> dict:
    """把 WeDetect 官方权重的键名改成 SimpleYOLOWorldDetector 的键名。"""
    state = state.get("state_dict", state)
    for key in list(state.keys()):
        if "backbone" in key:
            state[key.replace(
                "backbone.image_model.model.", "backbone.")] = state.pop(key)
    for key in list(state.keys()):
        if "bbox_head" in key:
            new = key.replace("bbox_head.head_module.", "bbox_head.")
            for old, rep in _HEAD_RENAMES:
                new = new.replace(old, rep)
            state[new] = state.pop(key)
    return state


def load_detector(repo: str, ckpt: str, device: Any) -> Any:
    """加载候选框检测器 WeDetect-Base-Uni（只读本地权重）。

    Raises:
        FileNotFoundError: 权重不存在。
    """
    import torch

    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"WeDetect 权重不存在：{ckpt}")
    sys.path.insert(0, os.path.join(repo, "detect_tools", "WeDetect"))
    module = importlib.import_module("generate_proposal")
    model = module.SimpleYOLOWorldDetector(
        backbone_size="base", prompt_dim=768, num_prompts=256,
        num_proposals=NUM_PROPOSALS)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(_rename_state(state), strict=False)
    return model.to(device).eval()


def fallback_attention() -> None:
    """未安装 flash_attn 时把注意力实现改为 sdpa。

    官方代码在 CUDA 上固定使用 flash_attention_2；NGC 基础镜像自带
    flash_attn，本机开发环境未必有，缺失时退回 PyTorch 自带的 sdpa。
    """
    if importlib.util.find_spec("flash_attn") is not None:
        return
    from vlx_seek.models.vlx_seek_1_5 import builder

    logger.warning("未安装 flash_attn，VLX-Seek 注意力改用 sdpa")
    builder.attention_implementation = lambda device: "sdpa"


def handle(worker: Any, detector: Any, header: dict, data: bytes) -> dict:
    """处理一张图。

    Raises:
        ValueError: 像素字节数与宽高不符。
        RuntimeError: 推理失败（含显存不足）。
    """
    import torch
    from PIL import Image

    image = Image.frombytes("RGB", (header["width"], header["height"]), data)
    with torch.inference_mode():
        boxes = detector([image])[0]["bboxes"].float().cpu().tolist()
    if not boxes:
        return {"boxes": [], "truncated": False}
    result = worker.detect(
        image, boxes, list(header["categories"]), lang=header["lang"],
        max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
    found = [
        {"label": b["label"],
         "box": [b["xmin"], b["ymin"], b["xmax"], b["ymax"]]}
        for b in result["result_bbox_list"]
    ]
    truncated = result["completion_tokens"] >= MAX_NEW_TOKENS
    return {"boxes": found, "truncated": truncated}


def serve(worker: Any, detector: Any, channel: BinaryIO) -> None:
    """循环应答请求，直到标准输入关闭；单张图出错只回复错误，不退出。"""
    stdin = sys.stdin.buffer
    while True:
        line = stdin.readline()
        if not line:
            logger.info("标准输入已关闭，退出")
            return
        header = json.loads(line)
        data = stdin.read(header["width"] * header["height"] * 3)
        try:
            reply = handle(worker, detector, header, data)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            logger.exception("推理失败")
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        channel.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
        channel.write(b"\n")
        channel.flush()


def main() -> None:
    """入口：加载模型，发就绪信号，进入应答循环。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="VLX-Seek 代码目录")
    parser.add_argument("--model-dir", required=True, help="VLX-Seek 权重目录")
    parser.add_argument("--wedetect", required=True, help="WeDetect 权重文件")
    args = parser.parse_args()
    channel = take_stdout()
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    repo = os.path.abspath(args.repo)
    use_repo(repo)
    import torch
    from vlx_seek_worker import VLXSeekWorker

    fallback_attention()
    device = torch.device("cuda")
    detector = load_detector(repo, os.path.abspath(args.wedetect), device)
    worker = VLXSeekWorker(os.path.abspath(args.model_dir), device=device)
    logger.info("模型加载完成，显存占用 %.1f GB",
                torch.cuda.memory_allocated() / 1e9)
    channel.write(b'{"ready": true}\n')
    channel.flush()
    serve(worker, detector, channel)


if __name__ == "__main__":
    main()
