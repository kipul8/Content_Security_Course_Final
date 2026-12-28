"""模块 A 共享辅助工具（TD-JND 感知掩膜、视觉保真指标与设备工具）。

本文件属于模块 A 内部辅助模块，不修改受保护契约（src/defenses/base.py、
src/common/*、src/*/__init__.py），供 photoguard_baseline.py 与 void_wrapper.py 复用。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_LPIPS_CACHE: dict[tuple[str, str], Any] = {}


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """解析运行设备，默认优先使用 CUDA。"""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_sd_range(x: torch.Tensor) -> torch.Tensor:
    """将统一契约张量 [0.0, 1.0] 映射至 Stable Diffusion VAE 所需的 [-1.0, 1.0]。"""
    return x * 2.0 - 1.0


def compute_td_jnd_map(image_tensor: torch.Tensor) -> torch.Tensor:
    """计算基于亮度自适应与纹理/模式复杂度的空间感知阈值图（TD-JND）。

    参考 Wu et al. (IEEE TIP 2017, Pattern Complexity JND) 与 VOID HGPM 思想：
    - 亮度自适应项 J_LA：刻画暗区与亮区的韦伯-费希纳亮度掩蔽阈值；
    - 对比度与模式复杂度掩蔽项 J_CM：结合四方向梯度幅值与局部梯度方差/方向复杂度，
      在发丝、眉眼、衣领等高频复杂纹理处赋予高阈值，在脸颊/额头等光滑皮肤区保持低阈值；
    - 通过非线性加性模型（NAMM）融合两项。

    Args:
        image_tensor: 形状为 [B, 3, H, W]、float32、值域 [0.0, 1.0] 的 RGB 图像张量。

    Returns:
        形状为 [B, 1, H, W]、float32 的非负 TD-JND 感知冗余图。
    """
    if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
        raise ValueError(f"Expected image_tensor of shape [B, 3, H, W], got {tuple(image_tensor.shape)}")

    x = image_tensor.detach().float().clamp(0.0, 1.0)
    device = x.device
    dtype = x.dtype

    # 1. BT.601 亮度通道 Y ∈ [0, 255]
    rgb_weights = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=dtype).view(1, 3, 1, 1)
    y = (x * rgb_weights).sum(dim=1, keepdim=True) * 255.0

    # 2. 背景平均亮度 B_avg (5x5 局部均值，Chou & Li / Wu et al. 分段亮度自适应)
    avg_kernel = torch.ones((1, 1, 5, 5), device=device, dtype=dtype) / 25.0
    bg_lum = F.conv2d(F.pad(y, (2, 2, 2, 2), mode="reflect"), avg_kernel)

    j_la_dark = 17.0 * (1.0 - torch.sqrt((bg_lum / 127.0).clamp(min=0.0))) + 3.0
    j_la_bright = (3.0 / 128.0) * (bg_lum - 127.0) + 3.0
    j_la = torch.where(bg_lum <= 127.0, j_la_dark, j_la_bright)

    # 3. 四方向梯度幅值（水平、垂直、双对角）与局部纹理/模式复杂度
    kernels = torch.tensor(
        [
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],  # horizontal
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],  # vertical
            [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]],  # diag 45
            [[-2.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 2.0]],  # diag 135
        ],
        device=device,
        dtype=dtype,
    ).unsqueeze(1) / 4.0

    grad_4 = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="reflect"), kernels)
    grad_abs = grad_4.abs()
    grad_mag = grad_abs.amax(dim=1, keepdim=True)

    # 局部方向复杂度：衡量 5x5 窗口内不同梯度方向响应的离散程度与局部强度方差
    # 复杂纹理区（发丝/织物/五官细节）各方向梯度均活跃且分布不规则，光滑皮肤区接近 0
    grad_mean_dir = grad_abs.mean(dim=1, keepdim=True)
    grad_std_dir = grad_abs.std(dim=1, keepdim=True, unbiased=False)
    # 方向均衡度：在规则单一边缘上 max >> mean，在复杂纹理上多方向共同激活
    local_dir_energy = F.conv2d(F.pad(grad_mean_dir, (2, 2, 2, 2), mode="reflect"), avg_kernel)
    local_lum_sq = F.conv2d(F.pad(y * y, (2, 2, 2, 2), mode="reflect"), avg_kernel)
    local_std = torch.sqrt((local_lum_sq - bg_lum * bg_lum).clamp(min=0.0) + 1e-6)

    # 模式复杂度因子 P_c ∈ [1.0, 2.5]
    pattern_complexity = local_dir_energy + 0.5 * local_std - 0.15 * grad_std_dir
    pattern_complexity = pattern_complexity.clamp(min=0.0)
    p_c = 1.0 + 1.5 * (pattern_complexity.pow(1.6) / (pattern_complexity.pow(1.6) + 12.0**1.6))

    # 对比度掩蔽响应 L_c(G)
    l_c = 0.115 * (16.0 * grad_mag.pow(2.4)) / (grad_mag.pow(2.0) + 26.0**2 + 1e-6)
    j_cm = l_c * p_c

    # 4. NAMM 非线性加性融合
    jnd = j_la + j_cm - 0.3 * torch.minimum(j_la, j_cm)
    return jnd.clamp(min=0.0)


def build_hgpm_mask(
    image_tensor: torch.Tensor,
    top_ratio: float = 0.50,
) -> torch.Tensor:
    """构造 VOID 原版 HGPM 硬二值感知掩膜 M_HVS ∈ {0, 1}^[B, 1, H, W]。

    选取每张图像 TD-JND 排名前 top_ratio（默认 50%）的高感知冗余像素置 1，其余置 0。
    使用 torch.topk 确保即使存在局部平坦相等像素，掩膜覆盖比例依然精确等于 top_ratio。
    """
    if not (0.0 <= top_ratio <= 1.0):
        raise ValueError(f"top_ratio must be in [0.0, 1.0], got {top_ratio}")

    bsz, _, height, width = image_tensor.shape
    device = image_tensor.device

    if top_ratio >= 1.0:
        return torch.ones((bsz, 1, height, width), device=device, dtype=torch.float32)
    if top_ratio <= 0.0:
        return torch.zeros((bsz, 1, height, width), device=device, dtype=torch.float32)

    jnd = compute_td_jnd_map(image_tensor)
    num_pixels = height * width
    k = max(1, min(num_pixels, int(round(num_pixels * top_ratio))))

    masks = torch.zeros((bsz, num_pixels), device=device, dtype=torch.float32)
    flat_jnd = jnd.view(bsz, num_pixels)
    topk_indices = torch.topk(flat_jnd, k=k, dim=1, largest=True, sorted=False).indices
    masks.scatter_(1, topk_indices, 1.0)
    return masks.view(bsz, 1, height, width)


def _get_lpips_model(net: str = "alex", device: str | torch.device = "cpu") -> Any | None:
    """按 (net, device) 懒加载并缓存 LPIPS 模型；若环境未安装 lpips 则返回 None。"""
    key = (net, str(device))
    if key in _LPIPS_CACHE:
        return _LPIPS_CACHE[key]
    try:
        import lpips  # type: ignore[import-untyped]
    except ImportError:
        return None

    model = lpips.LPIPS(net=net).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _LPIPS_CACHE[key] = model
    return model


def compute_visual_metrics(
    clean_image: Image.Image,
    protected_image: Image.Image,
    compute_lpips: bool = True,
    lpips_net: str = "alex",
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """计算受保护图像相对原图的视觉保真指标（PSNR ↑ / SSIM ↑ / LPIPS ↓）。

    Args:
        clean_image: 原始图像（PIL RGB）。
        protected_image: 受保护图像（PIL RGB，若尺寸不同会自动对齐到 clean_image 尺寸）。
        compute_lpips: 是否计算 LPIPS（未安装 lpips 或禁用时返回 NaN）。
        lpips_net: LPIPS 骨干网络（默认 'alex'）。
        device: LPIPS 推理设备。

    Returns:
        {"psnr": float, "ssim": float, "lpips": float}
    """
    clean_rgb = clean_image.convert("RGB")
    prot_rgb = protected_image.convert("RGB")
    if prot_rgb.size != clean_rgb.size:
        prot_rgb = prot_rgb.resize(clean_rgb.size, Image.Resampling.BICUBIC)

    clean_arr = np.asarray(clean_rgb, dtype=np.float32)
    prot_arr = np.asarray(prot_rgb, dtype=np.float32)

    # PSNR
    mse = float(np.mean((clean_arr - prot_arr) ** 2))
    if mse <= 1e-12:
        psnr_val = float("inf")
    else:
        psnr_val = float(10.0 * np.log10((255.0**2) / mse))

    # SSIM
    try:
        from skimage.metrics import structural_similarity

        win_size = min(7, min(clean_arr.shape[0], clean_arr.shape[1]))
        if win_size % 2 == 0:
            win_size = max(3, win_size - 1)
        ssim_val = float(
            structural_similarity(
                clean_arr,
                prot_arr,
                channel_axis=2,
                data_range=255.0,
                win_size=win_size,
            )
        )
    except ImportError:
        # 轻量 NumPy 兜底（全局亮度/对比度/结构近似）
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        mu_x = clean_arr.mean()
        mu_y = prot_arr.mean()
        var_x = clean_arr.var()
        var_y = prot_arr.var()
        cov_xy = np.mean((clean_arr - mu_x) * (prot_arr - mu_y))
        ssim_val = float(
            ((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2))
            / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2))
        )

    # LPIPS
    lpips_val = float("nan")
    if compute_lpips:
        dev = resolve_device(device)
        lpips_model = _get_lpips_model(net=lpips_net, device=dev)
        if lpips_model is not None:
            t_clean = torch.from_numpy(clean_arr / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev) * 2.0 - 1.0
            t_prot = torch.from_numpy(prot_arr / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev) * 2.0 - 1.0
            with torch.no_grad():
                lpips_val = float(lpips_model(t_clean, t_prot).item())

    return {
        "psnr": psnr_val,
        "ssim": ssim_val,
        "lpips": lpips_val,
    }
