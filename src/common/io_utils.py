"""统一图像张量 I/O、随机种子与输出路径规范。

全局张量契约（见 技术文档.md §4.2）：
- 形状：[B, 3, 512, 512]
- 类型：torch.float32
- 值域：[0.0, 1.0]
- 通道顺序：RGB
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from PIL import Image

if TYPE_CHECKING:
    import torch


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保障实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在并返回 Path 对象。"""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 UTF-8 YAML 配置文件。"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def pil_to_tensor(
    image: Image.Image,
    image_size: int = 512,
    device: str | Any = "cpu",
) -> "torch.Tensor":
    """将 PIL RGB 图像转换为统一契约张量 [1, 3, H, W], float32, [0.0, 1.0]。"""
    import torch

    rgb = image.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor.to(device=device, dtype=torch.float32)


def tensor_to_pil(tensor: "torch.Tensor") -> Image.Image:
    """将 [1, 3, H, W] 或 [3, H, W] 的 [0, 1] RGB 张量转换回 PIL 图像。"""
    x = tensor.detach().cpu().float()
    if x.ndim == 4:
        x = x[0]
    x = x.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    arr = np.round(x * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def make_perturbation_vis(
    clean_image: Image.Image,
    protected_image: Image.Image,
    amplify: float = 10.0,
) -> Image.Image:
    """生成放大后的扰动差分可视化图（默认 10x 放大）。"""
    clean_arr = np.asarray(clean_image.convert("RGB"), dtype=np.float32)
    prot_arr = np.asarray(protected_image.convert("RGB"), dtype=np.float32)
    diff = np.abs(prot_arr - clean_arr) * amplify
    vis = np.clip(diff, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(vis, mode="RGB")


def build_protected_path(
    output_root: str | Path,
    method: str,
    mode: str,
    identity_id: str,
    image_name: str,
) -> Path:
    """生成统一受保护图像落盘路径，便于多分支并行实验无覆盖冲突。"""
    stem = Path(image_name).stem
    return Path(output_root) / "protected" / method / mode / identity_id / f"{stem}.png"
