"""社交变换采样。JPEG 前向真实编解码，反向使用 STE。"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from src.common.io_utils import load_yaml
from src.evaluation.social_purify import jpeg_roundtrip


def _jpeg_ste(x: torch.Tensor, quality: int) -> torch.Tensor:
    # 公共 tensor_to_pil 只取第一张图，这里需要保留整个 batch。
    with torch.no_grad():
        data = x.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        images = [np.asarray(jpeg_roundtrip(Image.fromarray(arr), quality)) for arr in data]
        y = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(x).div_(255)
    return y + (x - x.detach())


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    axis = torch.arange(-1, 2, device=x.device, dtype=x.dtype)
    k = torch.softmax(-axis.square() / (2 * sigma**2), 0)
    weights = torch.outer(k, k).expand(3, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), weights, groups=3)


class SocialEoTTransform:
    def __init__(self, eot_cfg: dict | None = None, seed: int | None = None) -> None:
        path = Path(__file__).resolve().parents[2] / "configs/void_guard_modes.yaml"
        defaults = load_yaml(path)["modes"]["balanced"]["eot"]
        self.cfg = {**defaults, **(eot_cfg or {})}
        self.rng = random.Random(seed) if seed is not None else random
        for key in ("clean_prob", "resize_prob", "blur_prob", "jpeg_prob"):
            if not 0 <= self.cfg[key] <= 1:
                raise ValueError(key)
        for key in ("resize_scale_range", "blur_sigma_range"):
            low, high = self.cfg[key]
            if not 0 < low <= high:
                raise ValueError(key)
        qs = self.cfg["jpeg_qualities"]
        if not qs or not all(isinstance(q, int) and 1 <= q <= 100 for q in qs):
            raise ValueError("jpeg_qualities")

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3 or not x.shape[0] or min(x.shape[-2:]) < 2:
            raise ValueError("Expected non-empty [B,3,H,W], H,W >= 2")
        if x.dtype != torch.float32:
            raise TypeError("Expected float32 RGB in [0,1]")
        cfg, rng = self.cfg, self.rng
        if not cfg["enabled"] or rng.random() < cfg["clean_prob"]:
            return x
        if rng.random() < cfg["resize_prob"]:
            shape = x.shape[-2:]
            scale = rng.uniform(*cfg["resize_scale_range"])
            small = tuple(max(1, round(d * scale)) for d in shape)
            x = F.interpolate(x, size=small, mode="bilinear", align_corners=False)
            x = F.interpolate(x, size=shape, mode="bilinear", align_corners=False)
        if rng.random() < cfg["blur_prob"]:
            x = _blur(x, rng.uniform(*cfg["blur_sigma_range"]))
        if rng.random() < cfg["jpeg_prob"]:
            x = _jpeg_ste(x, rng.choice(cfg["jpeg_qualities"]))
        return x.clamp(0, 1)

    def sample_batch(self, x: torch.Tensor, num_samples: int = 2) -> list[torch.Tensor]:
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        return [self.apply(x) for _ in range(num_samples)]
