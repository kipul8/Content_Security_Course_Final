"""Face-Aware HGPM：保持与模块 A 一致的 TD-JND，局部补充羽化软掩膜。"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from src.common.face_align import FaceBoxMeta


@torch.no_grad()
def compute_td_jnd_map(image_tensor: torch.Tensor) -> torch.Tensor:
    if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
        raise ValueError("Expected [B,3,H,W] RGB images")
    x = image_tensor.float().clamp(0, 1)
    y = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True) * 255
    mode = "reflect" if min(y.shape[-2:]) > 2 else "replicate"
    kernel = x.new_full((1, 1, 5, 5), 1 / 25)

    def average(t):
        return F.conv2d(F.pad(t, (2, 2, 2, 2), mode), kernel)

    bg = average(y)
    luminance = 3 + torch.where(bg <= 127, 17 * (1 - (bg / 127).sqrt()), 3 * (bg - 127) / 128)
    sobel = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    diagonal = x.new_tensor([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]])
    filters = torch.stack([sobel, sobel.T, diagonal, diagonal.flip(0)])[:, None] / 4
    grad = F.conv2d(F.pad(y, (1, 1, 1, 1), mode), filters).abs()
    mag = grad.amax(1, keepdim=True)
    std = ((average(y * y) - bg * bg).clamp_min(0) + 1e-6).sqrt()
    complexity = (
        average(grad.mean(1, keepdim=True))
        + 0.5 * std
        - 0.15 * grad.std(1, unbiased=False, keepdim=True)
    )
    power = complexity.clamp_min(0).pow(1.6)
    texture = 1.84 * mag.pow(2.4) / (mag.square() + 26**2) * (1 + 1.5 * power / (power + 12**1.6))
    return (luminance + texture - 0.3 * torch.minimum(luminance, texture)).clamp_min(0)


FACE_POLICIES = ("fixed", "adaptive", "floor", "both")


def _add_face(mask, jnd, box, gamma, residual=False, policy="fixed"):
    h, w = mask.shape[-2:]
    left, top, right, bottom = box
    x0, y0 = max(0, math.floor(left)), max(0, math.floor(top))
    x1, y1 = min(w, math.ceil(right)), min(h, math.ceil(bottom))
    if x1 <= x0 or y1 <= y0:
        return
    region = jnd[..., y0:y1, x0:x1]
    low = region.amin((-2, -1), keepdim=True)
    span = region.amax((-2, -1), keepdim=True) - low
    if residual:
        # 原最大值多已被硬掩膜选走，用仍可补充的前景区域确定动态范围。
        hard = mask[..., y0:y1, x0:x1] == 1
        span = (region - low).masked_fill(hard, 0).amax((-2, -1), keepdim=True)
    local = ((region - low) / span.clamp_min(1e-6)).clamp_max(1)

    def feather(length):
        pos = torch.arange(length, device=mask.device) + 0.5
        return (torch.minimum(pos, length - pos) / max(1.0, 0.1 * length)).clamp_max(1)

    vertical, horizontal = feather(y1 - y0)[:, None], feather(x1 - x0)
    if residual and policy != "fixed":
        # 只看原始硬掩膜和当前脸的 JND，避免多脸叠加时依赖处理顺序。
        # 按脸框平均有效权重估计覆盖不足程度，不依赖身份标签或黑盒反馈。
        potential = local * vertical * horizontal * gamma
        mass = torch.where(hard, 1.0, potential).mean((-2, -1), keepdim=True)
        if policy in ("adaptive", "both"):
            # 权重低于 0.5 时，连续抬升低纹理区域，仍保留局部排序和 γ 上限。
            exponent = (mass / 0.5).square().clamp(0.35, 1.0)
            local = local.pow(exponent)
        if policy in ("floor", "both"):
            # 仅在有纹理的脸上给中心区域设权重下限；羽化后边缘仍平滑过渡。
            local = torch.where(span > 1e-6, local.clamp_min(0.40), local)
    soft = local * vertical * horizontal * gamma
    # 硬掩膜只有 0/1，取 max 等价于裁剪相加，重叠人脸也不会重复增益。
    patch = mask[..., y0:y1, x0:x1]
    patch.copy_(torch.maximum(patch, soft))


def build_face_aware_mask(
    image_tensor: torch.Tensor,
    meta: FaceBoxMeta | list[FaceBoxMeta] | None = None,
    top_ratio: float = 0.50,
    gamma: float = 0.50,
    use_face_aware: bool = True,
    *,
    residual: bool = False,
    policy: str = "fixed",
) -> torch.Tensor:
    if policy not in FACE_POLICIES or (policy != "fixed" and (not residual or gamma == 1)):
        raise ValueError("Experimental face policies require residual=True and gamma < 1")
    if not 0 <= top_ratio <= 1 or not 0 <= gamma <= 1:
        raise ValueError("top_ratio and gamma must be in [0,1]")
    jnd = compute_td_jnd_map(image_tensor)
    scores = jnd.flatten(1)
    k = max(1, round(scores.size(1) * top_ratio)) if top_ratio else 0
    mask = torch.zeros_like(scores).scatter_(1, scores.topk(k, sorted=False).indices, 1.0).view_as(jnd)
    if use_face_aware and gamma:
        for face in meta if isinstance(meta, list) else [meta]:
            if face and face.face_detected and face.bbox_xyxy is not None:
                _add_face(mask, jnd, face.bbox_xyxy, gamma, residual, policy)
    return mask
