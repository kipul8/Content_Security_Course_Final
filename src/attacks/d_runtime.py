"""模块 D 攻击运行时辅助：配置装配、设备解析、落盘路径与可选社交信道。

本文件属于模块 D 内部辅助模块，不修改受保护契约（src/attacks/base.py、
src/common/*、configs/*.yaml、src/*/__init__.py）。社交退化优先复用模块 C 的
`SocialChannel`；若 C 尚未合入 `main`，则按 `configs/eval_protocol.yaml` 做本地等价实现，
保证 LoRA / SD2.1 迁移脚本可以独立开发与单测。
"""

from __future__ import annotations

import gc
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from src.attacks.base import AttackConfig
from src.common.io_utils import ensure_dir, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "configs" / "eval_protocol.yaml"
SD15_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD21_ID = "stabilityai/stable-diffusion-2-1-base"
SD21_PUBLIC_MIRROR = "Manojb/stable-diffusion-2-1-base"

METHOD_MODE_DEFAULTS = {
    "clean": "default",
    "photoguard": "light",
    "void": "light",
    "void_id": "balanced",
    "void_eot": "balanced",
    "void_guard": "balanced",
}


def resolve_device(device: str | Any | None = None) -> str:
    """解析运行设备字符串，默认优先 CUDA。"""
    if device is not None:
        return str(device)
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def model_dtype(device: str, cfg: AttackConfig | None = None, fallback: str = "float16"):
    """攻击推理 / LoRA 训练使用混合精度；CPU 强制 float32。"""
    import torch

    if str(device).startswith("cpu"):
        return torch.float32
    name = fallback
    if cfg is not None:
        name = str(cfg.extra.get("dtype", fallback))
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype '{name}'")
    return mapping[name]


def clear_cuda_cache() -> None:
    """释放 CUDA 缓存，降低演示与批处理连续点击时的 OOM 风险。"""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    """读取统一评测协议。"""
    return load_yaml(path or PROTOCOL_PATH)


def default_mode_for_method(method: str, mode: str | None = None) -> str:
    """按工作文档 §5.1 回填各 method 的默认 mode。"""
    if mode:
        return mode
    if method not in METHOD_MODE_DEFAULTS:
        raise ValueError(f"Unknown method '{method}'")
    return METHOD_MODE_DEFAULTS[method]


def build_attack_config(
    attack_type: str,
    protocol: dict[str, Any] | None = None,
    extra_overrides: dict[str, Any] | None = None,
) -> AttackConfig:
    """从 eval_protocol.yaml 装配 AttackConfig，transfer 缺省复用 inpaint 提示词。"""
    protocol = protocol or load_protocol()
    if attack_type not in protocol.get("attacks", {}):
        raise KeyError(f"Unknown attack_type '{attack_type}'")
    settings = dict(protocol["attacks"][attack_type])
    prompts = settings.pop("prompts", None) or settings.pop("eval_prompts", None)
    if not prompts and attack_type == "transfer_blackbox":
        prompts = protocol["attacks"]["inpaint_sdedit"].get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"No prompts for {attack_type}")
    attrs = {
        key: settings.pop(key)
        for key in ("num_inference_steps", "guidance_scale", "strength")
        if key in settings
    }
    extra = dict(settings)
    if extra_overrides:
        extra.update(extra_overrides)
    return AttackConfig(
        attack_type=attack_type,
        prompts=list(prompts),
        seed=int(protocol.get("seed", 42)),
        extra=extra,
        **attrs,
    )


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    """真实 JPEG 编解码往返（与社交平台压缩同族）。"""
    if not 1 <= int(quality) <= 100:
        raise ValueError("JPEG quality must be in [1, 100]")
    with BytesIO() as buffer:
        image.convert("RGB").save(buffer, format="JPEG", quality=int(quality), subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def _fallback_channel(image: Image.Image, cfg: dict[str, Any]) -> Image.Image:
    """模块 C 未合入时的本地社交信道实现，语义对齐 eval_protocol.yaml。"""
    kind = cfg["type"]
    rgb = image.convert("RGB")
    if kind == "identity":
        return rgb.copy()
    if kind == "jpeg":
        return jpeg_roundtrip(rgb, int(cfg["quality"]))
    if kind == "resize":
        size = tuple(max(1, round(d * float(cfg["scale"]))) for d in rgb.size)
        return rgb.resize(size, Image.Resampling.BILINEAR).resize(rgb.size, Image.Resampling.BILINEAR)
    if kind == "gaussian_blur":
        sigma = float(cfg["sigma"])
        size = int(cfg["kernel_size"])
        if size not in (3, 5) or sigma <= 0:
            raise ValueError("Expected positive sigma and 3x3 or 5x5 kernel")
        radius = size // 2
        axis = np.arange(-radius, radius + 1)
        weights = np.exp(-(axis**2) / (2 * sigma**2))
        kernel = np.outer(weights, weights)
        padded = Image.fromarray(np.pad(np.asarray(rgb), ((radius, radius), (radius, radius), (0, 0)), mode="reflect"))
        blurred = padded.filter(ImageFilter.Kernel((size, size), kernel.ravel().tolist()))
        return blurred.crop((radius, radius, radius + rgb.width, radius + rgb.height))
    if kind == "combo":
        out = rgb
        for step in cfg["steps"]:
            out = _fallback_channel(out, step)
        return out
    raise ValueError(f"Unknown channel type {kind}")


def apply_social_channel(
    image: Image.Image,
    channel_name: str,
    protocol: dict[str, Any] | None = None,
) -> Image.Image:
    """对发布图施加指定社交信道；优先调用模块 C，否则走本地等价实现。"""
    protocol = protocol or load_protocol()
    try:
        from src.evaluation.social_purify import build_social_channel

        return build_social_channel(channel_name, protocol).apply(image.convert("RGB"))
    except ModuleNotFoundError as exc:
        if exc.name not in {"src.evaluation.social_purify", "src.evaluation"}:
            raise
    channels = protocol.get("social_channels", {})
    if channel_name not in channels:
        raise KeyError(f"Unknown channel '{channel_name}'")
    return _fallback_channel(image, channels[channel_name])


def list_identity_images(
    root: str | Path,
    identity_id: str | None = None,
) -> list[tuple[str, Path]]:
    """扫描 `id_xx/img_yy.png` 结构，返回 (identity_id, path) 列表。"""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(base)
    id_dirs = sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("id_"))
    if identity_id is not None:
        id_dirs = [p for p in id_dirs if p.name == identity_id]
    items: list[tuple[str, Path]] = []
    for id_dir in id_dirs:
        images = sorted(
            p
            for p in id_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"} and not p.stem.endswith("_diff10x")
        )
        for path in images:
            items.append((id_dir.name, path))
    return items


def protected_image_dir(
    output_root: str | Path,
    method: str,
    mode: str,
    identity_id: str,
) -> Path:
    """受保护图像目录：outputs/protected/{method}/{mode}/{identity_id}/。"""
    return Path(output_root) / "protected" / method / mode / identity_id


def attack_output_dir(
    output_root: str | Path,
    attack_type: str,
    channel: str,
    method: str,
    mode: str,
    identity_id: str,
) -> Path:
    """攻击生成图目录，严格对齐工作文档 §5.1。"""
    return (
        Path(output_root)
        / "attacks"
        / attack_type
        / channel
        / method
        / mode
        / identity_id
    )


def lora_weight_dir(
    output_root: str | Path,
    channel: str,
    method: str,
    mode: str,
    identity_id: str,
) -> Path:
    """LoRA 权重缓存目录。"""
    return Path(output_root) / "attacks" / "lora_weights" / channel / method / mode / identity_id


def save_png(image: Image.Image, path: str | Path) -> Path:
    """原子风格落盘 PNG。"""
    target = Path(path)
    ensure_dir(target.parent)
    image.convert("RGB").save(target, format="PNG")
    return target


def write_json(payload: dict[str, Any], path: str | Path) -> Path:
    """写入 UTF-8 JSON 元信息。"""
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def load_rgb(path: str | Path) -> Image.Image:
    """读取 RGB 图像。"""
    with Image.open(path) as image:
        return image.convert("RGB")


def resolve_pretrained_source(model_id: str) -> list[str]:
    """返回按优先级排列的权重来源。

    官方 SD 2.1 仓库当前可能返回 401。优先使用环境变量或本地
    `weights/stable-diffusion-2-1-base`，否则依次尝试协议 ID 与公开镜像。
    """
    sources: list[str] = []
    if model_id == SD15_ID:
        override = os.environ.get("VOID_SD15_MODEL", "").strip()
        if override:
            sources.append(override)
    if model_id in {SD21_ID, SD21_PUBLIC_MIRROR}:
        override = os.environ.get("VOID_SD21_MODEL", "").strip()
        if override:
            sources.append(override)
        local = REPO_ROOT / "weights" / "stable-diffusion-2-1-base"
        if local.is_dir():
            sources.append(str(local))
        sources.append(SD21_ID)
        sources.append(SD21_PUBLIC_MIRROR)
    else:
        sources.append(model_id)
    ordered: list[str] = []
    for item in sources:
        if item and item not in ordered:
            ordered.append(item)
    return ordered


def load_pretrained_pipeline(pipeline_cls: Any, model_id: str, pretrained_kwargs: dict[str, Any]) -> Any:
    """按 resolve_pretrained_source 依次加载，全部失败时抛出最后一次异常。"""
    last_error: Exception | None = None
    for source in resolve_pretrained_source(model_id):
        try:
            return pipeline_cls.from_pretrained(source, **pretrained_kwargs)
        except Exception as exc:  # noqa: BLE001 - 需要换下一个公开来源继续尝试
            last_error = exc
            try:
                return pipeline_cls.from_pretrained(source, torch_dtype=pretrained_kwargs.get("torch_dtype"))
            except Exception as retry_exc:  # noqa: BLE001
                last_error = retry_exc
    assert last_error is not None
    raise last_error


def disable_safety_checker(pretrained_kwargs: dict[str, Any]) -> dict[str, Any]:
    """评测提示词均为固定学术良性文本；关闭默认 safety checker 避免崩坏图被误杀中断。"""
    pretrained_kwargs.setdefault("safety_checker", None)
    pretrained_kwargs.setdefault("requires_safety_checker", False)
    return pretrained_kwargs
