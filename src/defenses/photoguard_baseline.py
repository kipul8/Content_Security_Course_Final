"""PhotoGuard 经典对比基线实现（Encoder Attack, Salman et al., ICML 2023）。

对应任务：工作文档.md T1.4 / T3.2（模块 A）。
原理概述（见 技术文档.md §2.1）：
    针对 Stable Diffusion VAE 编码器 E，采用投影梯度下降（PGD）优化肉眼不可察觉的
    L_inf 有界扰动 δ，使受保护图像 x + δ 的 VAE 潜空间均值编码逼近纯灰靶标图像
    x_target = 0.5 的潜空间表示，从而在恶意局部重绘时诱发潜空间语义失真。

工程约束（见 技术文档.md §4.2–4.3）：
    - 严格继承 BaseDefense，统一返回 ProtectionResult；
    - 图像张量严格遵循 [B, 3, 512, 512]、float32、[0.0, 1.0]、RGB；
    - 优化阶段强制使用 float32，防止 1/255 级别微小扰动在 fp16 下梯度下溢；
    - 支持依赖注入（传入预加载或轻量 Mock VAE）以便显存复用与离线单测。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from PIL import Image

from src.common.io_utils import (
    make_perturbation_vis,
    pil_to_tensor,
    set_seed,
    tensor_to_pil,
)
from src.defenses._baseline_utils import (
    compute_visual_metrics,
    resolve_device,
    to_sd_range,
)
from src.defenses.base import BaseDefense, ProtectionResult, ProtectorConfig


class PhotoGuardDefense(BaseDefense):
    """PhotoGuard Encoder Attack 主动免疫对比基线（兼容别名 PhotoGuardBaseline）。"""

    name: str = "photoguard"

    def __init__(
        self,
        device: str | torch.device | None = None,
        sd_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        target_mode: Literal["gray", "zero_latent"] = "gray",
        image_size: int = 512,
        compute_lpips: bool = True,
        clear_cache: bool = True,
        cache_dir: str | Path | None = None,
        vae: Any | None = None,
    ) -> None:
        if target_mode not in ("gray", "zero_latent"):
            raise ValueError(f"Unsupported target_mode '{target_mode}'. Expected 'gray' or 'zero_latent'.")

        self.sd_model_id = sd_model_id
        self.device = resolve_device(device)
        self.target_mode = target_mode
        self.image_size = int(image_size)
        self.compute_lpips = bool(compute_lpips)
        self.clear_cache = bool(clear_cache)
        self.cache_dir = str(cache_dir) if cache_dir is not None else None

        self._vae: Any | None = vae
        self._vae_loaded_id: str | None = sd_model_id if vae is not None else None
        if self._vae is not None:
            self._prepare_vae(self._vae)

    def _prepare_vae(self, vae: Any) -> None:
        """冻结 VAE 参数、切至 float32 eval 模式并尽可能开启 slicing 降显存。"""
        if hasattr(vae, "to"):
            vae.to(device=self.device, dtype=torch.float32)
        if hasattr(vae, "eval"):
            vae.eval()
        if hasattr(vae, "requires_grad_"):
            vae.requires_grad_(False)
        elif hasattr(vae, "parameters"):
            for param in vae.parameters():
                param.requires_grad_(False)
        if hasattr(vae, "enable_slicing"):
            try:
                vae.enable_slicing()
            except Exception:
                pass

    def _ensure_vae(self, sd_model_id: str) -> Any:
        """按需懒加载 Stable Diffusion VAE（float32）。"""
        if self._vae is not None and (self._vae_loaded_id == sd_model_id or self._vae_loaded_id is None):
            return self._vae

        try:
            from diffusers import AutoencoderKL
        except ImportError as exc:
            raise ImportError(
                "PhotoGuardBaseline requires `diffusers` to load AutoencoderKL. "
                "Install dependencies via `pip install -r requirements.txt` or inject a custom `vae`."
            ) from exc

        kwargs: dict[str, Any] = {
            "subfolder": "vae",
            "torch_dtype": torch.float32,
        }
        if self.cache_dir is not None:
            kwargs["cache_dir"] = self.cache_dir

        vae = AutoencoderKL.from_pretrained(sd_model_id, **kwargs)
        self._prepare_vae(vae)
        self._vae = vae
        self._vae_loaded_id = sd_model_id
        return self._vae

    @staticmethod
    def _encode_mean(vae: Any, x_sd: torch.Tensor) -> torch.Tensor:
        """提取 VAE 潜空间均值分支 μ_E(x)（兼容 Diffusers 与轻量 Mock VAE）。"""
        encoded = vae.encode(x_sd)
        if hasattr(encoded, "latent_dist"):
            latent_dist = encoded.latent_dist
            if hasattr(latent_dist, "mean"):
                return latent_dist.mean
            if hasattr(latent_dist, "mode"):
                return latent_dist.mode()
        if isinstance(encoded, torch.Tensor):
            return encoded
        raise TypeError(f"Unsupported VAE encode output type: {type(encoded).__name__}")

    def protect(self, image: Image.Image, cfg: ProtectorConfig) -> ProtectionResult:
        """执行 PhotoGuard Encoder Attack，返回标准化 ProtectionResult。"""
        t_start = time.perf_counter()
        set_seed(cfg.seed)

        surrogate_cfg = cfg.extra.get("surrogate", {}) if isinstance(cfg.extra, dict) else {}
        sd_model_id = str(surrogate_cfg.get("sd_model_id", self.sd_model_id))
        img_size = int(surrogate_cfg.get("image_size", self.image_size))
        target_mode = str(cfg.extra.get("target_mode", self.target_mode)) if isinstance(cfg.extra, dict) else self.target_mode
        random_start = bool(cfg.extra.get("random_start", False)) if isinstance(cfg.extra, dict) else False

        vae = self._ensure_vae(sd_model_id)

        clean_rgb = image.convert("RGB")
        if clean_rgb.size != (img_size, img_size):
            clean_rgb = clean_rgb.resize((img_size, img_size), Image.Resampling.BICUBIC)

        x = pil_to_tensor(clean_rgb, image_size=img_size, device=self.device)

        # 构造纯灰靶标潜变量 z_target（与原图同分辨率）
        with torch.no_grad():
            if target_mode == "gray":
                x_target = torch.full_like(x, 0.5)
                z_target = self._encode_mean(vae, to_sd_range(x_target)).detach()
            elif target_mode == "zero_latent":
                z_ref = self._encode_mean(vae, to_sd_range(x))
                z_target = torch.zeros_like(z_ref).detach()
            else:
                raise ValueError(f"Unsupported target_mode '{target_mode}'.")

        eps = float(cfg.eps)
        step_size = float(cfg.step_size)
        num_steps = max(0, int(cfg.num_steps))

        if random_start and eps > 0.0:
            delta = torch.empty_like(x).uniform_(-eps, eps)
            delta = (x + delta).clamp(0.0, 1.0) - x
        else:
            delta = torch.zeros_like(x)

        best_delta = delta.detach().clone()
        best_loss = float("inf")
        initial_loss = float("nan")
        final_loss = float("nan")
        nonfinite_grad_steps = 0

        for step in range(num_steps):
            delta_var = delta.detach().clone().requires_grad_(True)
            x_adv = (x + delta_var).clamp(0.0, 1.0)
            z_adv = self._encode_mean(vae, to_sd_range(x_adv))
            loss = F.mse_loss(z_adv, z_target)

            loss_val = float(loss.detach().item())
            if step == 0:
                initial_loss = loss_val
            if loss_val < best_loss:
                best_loss = loss_val
                best_delta = delta_var.detach().clone()

            grad = torch.autograd.grad(loss, delta_var, retain_graph=False, create_graph=False)[0]
            if not torch.isfinite(grad).all():
                nonfinite_grad_steps += 1
                grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)

            with torch.no_grad():
                delta = delta - step_size * grad.sign()
                delta = delta.clamp(-eps, eps)
                delta = (x + delta).clamp(0.0, 1.0) - x

        # 评估最后一步更新后的扰动，避免遗漏末轮改进
        with torch.no_grad():
            x_last = (x + delta).clamp(0.0, 1.0)
            z_last = self._encode_mean(vae, to_sd_range(x_last))
            final_loss = float(F.mse_loss(z_last, z_target).item())
            if num_steps == 0:
                initial_loss = final_loss
            if final_loss <= best_loss:
                best_loss = final_loss
                best_delta = delta.detach().clone()

            x_prot = (x + best_delta).clamp(0.0, 1.0)
            linf_actual = float((x_prot - x).abs().max().item())

        protected_image = tensor_to_pil(x_prot)
        perturbation_vis = make_perturbation_vis(clean_rgb, protected_image, amplify=10.0)
        vis_metrics = compute_visual_metrics(
            clean_rgb,
            protected_image,
            compute_lpips=self.compute_lpips,
            device=self.device,
        )
        elapsed_sec = time.perf_counter() - t_start

        if self.clear_cache and self.device.type == "cuda":
            torch.cuda.empty_cache()

        return ProtectionResult(
            protected_image=protected_image,
            perturbation_vis=perturbation_vis,
            metrics={
                "psnr": vis_metrics["psnr"],
                "ssim": vis_metrics["ssim"],
                "lpips": vis_metrics["lpips"],
                "elapsed_sec": float(elapsed_sec),
                "initial_loss": float(initial_loss),
                "final_loss": float(final_loss),
                "best_loss": float(best_loss),
                "linf_actual": linf_actual,
            },
            meta={
                "method": self.name,
                "mode": cfg.mode,
                "caption": "",
                "face_detected": bool(cfg.extra.get("face_detected", False)) if isinstance(cfg.extra, dict) else False,
                "sd_model_id": sd_model_id,
                "target_mode": target_mode,
                "nonfinite_grad_steps": nonfinite_grad_steps,
                "config": cfg.to_dict(),
            },
        )


# 向后兼容别名
PhotoGuardBaseline = PhotoGuardDefense


def _cli_main() -> int:
    import argparse

    from scripts.run_baseline_defenses import build_default_defense, run_batch_baseline

    parser = argparse.ArgumentParser(description="Batch PhotoGuard baseline defense (Module A).")
    parser.add_argument("--input-dir", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--config", type=Path, default=Path("configs/void_base.yaml"))
    parser.add_argument("--mode", choices=["light", "balanced", "strong"], default="light")
    parser.add_argument("--metrics-csv", type=Path, default=Path("outputs/metrics/visual_metrics_a.csv"))
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-ids", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = ProtectorConfig.from_yaml(args.config, mode=args.mode)
    if args.num_steps is not None:
        cfg.num_steps = int(args.num_steps)

    run_batch_baseline(
        methods=["photoguard"],
        cfg=cfg,
        input_dir=args.input_dir,
        output_root=args.output_root,
        metrics_csv=args.metrics_csv,
        max_ids=args.max_ids,
        skip_existing=(not args.overwrite) and args.skip_existing,
        save_vis=True,
        defense_factory=lambda m: build_default_defense(m, device=args.device),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
