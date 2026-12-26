"""VOID 原版基座复现与封装（USENIX Security 2026, arXiv:2606.12263）。

对应任务：工作文档.md T1.4 / T3.2（模块 A）。
核心机理（严格对齐 技术文档.md §3.2 & §3.5 与 configs/void_base.yaml）：
    1. 盲字幕代理提示词（Shadow Condition）：利用 BLIP 为原图生成客观描述 c_hat；
    2. 编码不确定性放大损失（EUA）：最大化 VAE 编码器方差分支标准差 Σ σ_E(x_tilde)；
    3. 引导信号反制损失（GSC）：最小化 U-Net 条件与无条件噪声预测差值 Δε_t 的标准差；
    4. 人类视觉感知掩膜（HGPM）：基于 TD-JND 选取 Top-50% 高纹理冗余像素限制扰动分布；
    5. 时间步分区最优选择（TPOS）：将扩散时间轴 [t_min, t_max) 均分为 K 个分区，
       仅在当前目标值刷新对应分区记录时更新最优扰动快照 δ*。

联合目标（最大化）：
    max_δ  J(δ) = λ_1 * L_EUA(x_tilde) - λ_2 * L_GSC(x_tilde)
    s.t.   x_tilde = Clip(x + M_HVS ⊙ δ, 0, 1),  ||δ||_∞ ≤ ε

同时提供 `inspect_official_void_repo()` 辅助检查从 Zenodo (10.5281/zenodo.20233998)
下载至 `third_party/VOID_official/` 的官方复现包结构与依赖冲突风险。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Literal

import torch
from PIL import Image

from src.common.io_utils import (
    make_perturbation_vis,
    pil_to_tensor,
    set_seed,
    tensor_to_pil,
)
from src.defenses._baseline_utils import (
    build_hgpm_mask,
    compute_visual_metrics,
    resolve_device,
    to_sd_range,
)
from src.defenses.base import BaseDefense, ProtectionResult, ProtectorConfig


def inspect_official_void_repo(repo_dir: str | Path = "third_party/VOID_official") -> dict[str, Any]:
    """检查本地解压的 Zenodo VOID 官方复现包目录与依赖版本（辅助 T1.2）。"""
    root = Path(repo_dir)
    if not root.exists():
        return {
            "exists": False,
            "repo_dir": str(root),
            "python_files": [],
            "requirements_files": [],
            "pinned_packages": {},
        }

    py_files = sorted(str(p.relative_to(root)) for p in root.rglob("*.py"))[:100]
    req_files = sorted(p for p in root.rglob("*requirements*.txt"))
    pinned: dict[str, str] = {}
    watch_keys = ("torch", "diffusers", "transformers", "accelerate", "peft", "xformers")
    for req_path in req_files:
        try:
            lines = req_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            low = line.lower()
            for key in watch_keys:
                if low.startswith(key) and (len(low) == len(key) or low[len(key)] in "=<>!~ "):
                    pinned[f"{req_path.name}:{key}"] = line
                    break

    return {
        "exists": True,
        "repo_dir": str(root),
        "python_files": py_files,
        "requirements_files": [str(p.relative_to(root)) for p in req_files],
        "pinned_packages": pinned,
    }


class VoidDefense(BaseDefense):
    """VOID 原版主动免疫封装器（实现 BaseDefense 统一接口契约，兼容别名 VOIDWrapper）。"""

    name: str = "void"

    def __init__(
        self,
        device: str | torch.device | None = None,
        void_repo_dir: str | Path = "third_party/VOID_official",
        sd_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        blip_model_id: str = "Salesforce/blip-image-captioning-base",
        image_size: int = 512,
        eua_reduction: Literal["sum", "mean"] = "sum",
        normalize_loss_terms: bool = True,
        offload_blip: bool = True,
        sequential_cfg: bool = False,
        enable_grad_checkpointing: bool = True,
        compute_lpips: bool = True,
        clear_cache: bool = True,
        cache_dir: str | Path | None = None,
        vae: Any | None = None,
        unet: Any | None = None,
        text_encoder: Any | None = None,
        tokenizer: Any | None = None,
        scheduler: Any | None = None,
        captioner: Callable[[Image.Image], str] | None = None,
    ) -> None:
        if eua_reduction not in ("sum", "mean"):
            raise ValueError(f"Unsupported eua_reduction '{eua_reduction}'. Expected 'sum' or 'mean'.")

        self.void_repo_dir = Path(void_repo_dir)
        self.sd_model_id = sd_model_id
        self.blip_model_id = blip_model_id
        self.device = resolve_device(device)
        self.image_size = int(image_size)
        self.eua_reduction = eua_reduction
        self.normalize_loss_terms = bool(normalize_loss_terms)
        self.offload_blip = bool(offload_blip)
        self.sequential_cfg = bool(sequential_cfg)
        self.enable_grad_checkpointing = bool(enable_grad_checkpointing)
        self.compute_lpips = bool(compute_lpips)
        self.clear_cache = bool(clear_cache)
        self.cache_dir = str(cache_dir) if cache_dir is not None else None

        self._vae: Any | None = vae
        self._unet: Any | None = unet
        self._text_encoder: Any | None = text_encoder
        self._tokenizer: Any | None = tokenizer
        self._scheduler: Any | None = scheduler
        self._captioner: Callable[[Image.Image], str] | None = captioner
        self._sd_loaded_id: str | None = sd_model_id if all(
            m is not None for m in (vae, unet, text_encoder, tokenizer, scheduler)
        ) else None

        self._blip_processor: Any | None = None
        self._blip_model: Any | None = None
        self._blip_loaded_id: str | None = None

        self._prepare_loaded_sd_components()

    def _freeze_module(self, module: Any) -> None:
        """将代理模型置于 float32 eval 模式并冻结参数梯度（仅保留输入张量梯度回传）。"""
        if module is None:
            return
        if hasattr(module, "to"):
            module.to(device=self.device, dtype=torch.float32)
        if hasattr(module, "eval"):
            module.eval()
        if hasattr(module, "requires_grad_"):
            module.requires_grad_(False)
        elif hasattr(module, "parameters"):
            for param in module.parameters():
                param.requires_grad_(False)

    def _prepare_loaded_sd_components(self) -> None:
        """配置已加载/注入的 SD 组件显存优化选项。"""
        self._freeze_module(self._vae)
        self._freeze_module(self._unet)
        self._freeze_module(self._text_encoder)

        if self._vae is not None and hasattr(self._vae, "enable_slicing"):
            try:
                self._vae.enable_slicing()
            except Exception:
                pass
        if self._unet is not None and self.enable_grad_checkpointing and hasattr(self._unet, "enable_gradient_checkpointing"):
            try:
                self._unet.enable_gradient_checkpointing()
            except Exception:
                pass

    def _ensure_sd_components(self, sd_model_id: str) -> None:
        """按需懒加载 SD v1.5 的 VAE / U-Net / CLIP TextEncoder / Tokenizer / DDPM Scheduler。"""
        all_present = all(
            m is not None
            for m in (self._vae, self._unet, self._text_encoder, self._tokenizer, self._scheduler)
        )
        if all_present and (self._sd_loaded_id == sd_model_id or self._sd_loaded_id is None):
            return

        try:
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
            from transformers import CLIPTextModel, CLIPTokenizer
        except ImportError as exc:
            raise ImportError(
                "VOIDWrapper requires `diffusers` and `transformers` to load Stable Diffusion components. "
                "Install dependencies via `pip install -r requirements.txt` or inject mock/custom components."
            ) from exc

        common_kwargs: dict[str, Any] = {}
        if self.cache_dir is not None:
            common_kwargs["cache_dir"] = self.cache_dir

        if self._vae is None or self._sd_loaded_id != sd_model_id:
            self._vae = AutoencoderKL.from_pretrained(
                sd_model_id, subfolder="vae", torch_dtype=torch.float32, **common_kwargs
            )
        if self._unet is None or self._sd_loaded_id != sd_model_id:
            self._unet = UNet2DConditionModel.from_pretrained(
                sd_model_id, subfolder="unet", torch_dtype=torch.float32, **common_kwargs
            )
        if self._text_encoder is None or self._sd_loaded_id != sd_model_id:
            self._text_encoder = CLIPTextModel.from_pretrained(
                sd_model_id, subfolder="text_encoder", torch_dtype=torch.float32, **common_kwargs
            )
        if self._tokenizer is None or self._sd_loaded_id != sd_model_id:
            self._tokenizer = CLIPTokenizer.from_pretrained(
                sd_model_id, subfolder="tokenizer", **common_kwargs
            )
        if self._scheduler is None or self._sd_loaded_id != sd_model_id:
            self._scheduler = DDPMScheduler.from_pretrained(
                sd_model_id, subfolder="scheduler", **common_kwargs
            )

        self._sd_loaded_id = sd_model_id
        self._prepare_loaded_sd_components()

    def generate_caption(
        self,
        image: Image.Image,
        blip_model_id: str | None = None,
        max_new_tokens: int = 30,
    ) -> str:
        """调用 BLIP 为原图生成盲字幕代理提示词 c_hat。"""
        if self._captioner is not None:
            return str(self._captioner(image))

        model_id = blip_model_id or self.blip_model_id
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor
        except ImportError as exc:
            raise ImportError(
                "BLIP shadow captioning requires `transformers`. "
                "Provide `captioner` or `cfg.extra['caption_override']` if running offline."
            ) from exc

        common_kwargs: dict[str, Any] = {}
        if self.cache_dir is not None:
            common_kwargs["cache_dir"] = self.cache_dir

        if self._blip_processor is None or self._blip_loaded_id != model_id:
            self._blip_processor = BlipProcessor.from_pretrained(model_id, **common_kwargs)
        if self._blip_model is None or self._blip_loaded_id != model_id:
            self._blip_model = BlipForConditionalGeneration.from_pretrained(model_id, **common_kwargs)
            self._blip_model.eval()
            for param in self._blip_model.parameters():
                param.requires_grad_(False)
            self._blip_loaded_id = model_id

        self._blip_model.to(self.device)
        inputs = self._blip_processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self._blip_model.generate(**inputs, max_new_tokens=max_new_tokens)
        caption = self._blip_processor.decode(output_ids[0], skip_special_tokens=True).strip()

        if self.offload_blip and self.device.type == "cuda":
            self._blip_model.to("cpu")
            torch.cuda.empty_cache()

        return caption or "a photo of a person"

    def _encode_prompt(self, prompt: str) -> torch.Tensor:
        """将文本提示词编码为 CLIP 隐藏状态（float32，无梯度）。"""
        assert self._tokenizer is not None and self._text_encoder is not None
        max_len = getattr(self._tokenizer, "model_max_length", 77)
        tokens = self._tokenizer(
            [prompt],
            padding="max_length",
            max_length=max_len,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.device)
        with torch.no_grad():
            out = self._text_encoder(input_ids)
        hidden = out[0] if isinstance(out, (tuple, list)) else getattr(out, "last_hidden_state", out)
        return hidden.to(device=self.device, dtype=torch.float32).detach()

    def _predict_noise_pair(
        self,
        z_t: torch.Tensor,
        t_tensor: torch.Tensor,
        cond_embeds: torch.Tensor,
        uncond_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算条件与无条件 U-Net 噪声预测 (ε_θ(z_t, t, c_hat), ε_θ(z_t, t, ∅))。"""
        assert self._unet is not None
        if not self.sequential_cfg:
            z_in = torch.cat([z_t, z_t], dim=0)
            t_in = torch.cat([t_tensor, t_tensor], dim=0)
            emb_in = torch.cat([cond_embeds, uncond_embeds], dim=0)
            out = self._unet(z_in, t_in, encoder_hidden_states=emb_in)
            eps_pred = out.sample if hasattr(out, "sample") else out
            eps_cond, eps_uncond = eps_pred.chunk(2, dim=0)
            return eps_cond, eps_uncond

        out_cond = self._unet(z_t, t_tensor, encoder_hidden_states=cond_embeds)
        out_uncond = self._unet(z_t, t_tensor, encoder_hidden_states=uncond_embeds)
        eps_cond = out_cond.sample if hasattr(out_cond, "sample") else out_cond
        eps_uncond = out_uncond.sample if hasattr(out_uncond, "sample") else out_uncond
        return eps_cond, eps_uncond

    def _add_noise(
        self,
        z_0: torch.Tensor,
        noise: torch.Tensor,
        t_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """前向扩散加噪 z_t = sqrt(α_bar_t) * z_0 + sqrt(1 - α_bar_t) * ε。"""
        assert self._scheduler is not None
        return self._scheduler.add_noise(z_0, noise, t_tensor)

    def protect(self, image: Image.Image, cfg: ProtectorConfig) -> ProtectionResult:
        """执行原版 VOID 语义破坏加盾，返回标准化 ProtectionResult。"""
        t_start = time.perf_counter()
        set_seed(cfg.seed)

        extra = cfg.extra if isinstance(cfg.extra, dict) else {}
        surrogate_cfg = extra.get("surrogate", {}) if isinstance(extra.get("surrogate", {}), dict) else {}

        sd_model_id = str(surrogate_cfg.get("sd_model_id", self.sd_model_id))
        blip_model_id = str(surrogate_cfg.get("blip_model_id", self.blip_model_id))
        img_size = int(surrogate_cfg.get("image_size", self.image_size))

        use_hgpm = bool(extra.get("use_hgpm", True))
        timestep_min = int(extra.get("timestep_min", 1))
        timestep_max = int(extra.get("timestep_max", 1000))
        eua_reduction = str(extra.get("eua_reduction", self.eua_reduction))
        normalize_loss_terms = bool(extra.get("normalize_loss_terms", self.normalize_loss_terms))
        caption_override = extra.get("caption_override", None)
        log_grad_norms = bool(extra.get("log_grad_norms", False))

        clean_rgb = image.convert("RGB")
        if clean_rgb.size != (img_size, img_size):
            clean_rgb = clean_rgb.resize((img_size, img_size), Image.Resampling.BICUBIC)

        # 1. 盲字幕代理提示词（先于 SD 大模型执行以便按需卸载 BLIP 节省显存）
        caption = (
            str(caption_override)
            if caption_override is not None
            else self.generate_caption(clean_rgb, blip_model_id=blip_model_id)
        )

        # 2. 加载并预编码文本条件
        self._ensure_sd_components(sd_model_id)
        assert self._vae is not None and self._scheduler is not None
        cond_embeds = self._encode_prompt(caption)
        uncond_embeds = self._encode_prompt("")

        # 3. 构造统一契约张量 [1, 3, H, W] & HGPM 感知掩膜
        x = pil_to_tensor(clean_rgb, image_size=img_size, device=self.device)
        if use_hgpm:
            mask = build_hgpm_mask(x, top_ratio=float(cfg.jnd_top_ratio))
        else:
            mask = torch.ones((1, 1, img_size, img_size), device=self.device, dtype=torch.float32)

        eps = float(cfg.eps)
        step_size = float(cfg.step_size)
        num_steps = max(0, int(cfg.num_steps))
        lambda_eua = float(cfg.lambda_eua)
        lambda_gsc = float(cfg.lambda_gsc)
        num_partitions = max(1, int(cfg.tpos_partitions))

        num_train_timesteps = int(
            getattr(getattr(self._scheduler, "config", None), "num_train_timesteps", 1000)
        )
        t_low = max(0, min(timestep_min, num_train_timesteps - 1))
        t_high = max(t_low + 1, min(timestep_max, num_train_timesteps))
        scaling_factor = float(
            getattr(getattr(self._vae, "config", None), "scaling_factor", 0.18215)
        )

        delta = torch.zeros_like(x)
        best_delta = torch.zeros_like(x)
        j_best = [float("-inf")] * num_partitions
        tpos_updates = 0
        nonfinite_grad_steps = 0

        last_eua = float("nan")
        last_gsc = float("nan")
        last_j = float("nan")
        grad_norm_diag: dict[str, float] = {}

        # 4. PGD 梯度上升 + HGPM 掩膜投影 + TPOS 分区选优
        for step in range(num_steps):
            t_int = int(torch.randint(t_low, t_high, (1,), device=self.device).item())
            part_idx = min(
                num_partitions - 1,
                int((t_int - t_low) * num_partitions // max(1, t_high - t_low)),
            )
            t_tensor = torch.tensor([t_int], device=self.device, dtype=torch.long)

            delta_var = delta.detach().clone().requires_grad_(True)
            x_tilde = (x + mask * delta_var).clamp(0.0, 1.0)

            # 支路 1：EUA（放大 VAE 编码不确定性 σ）
            latent_dist = self._vae.encode(to_sd_range(x_tilde)).latent_dist
            mu = latent_dist.mean
            sigma = latent_dist.std
            loss_eua = sigma.sum() if eua_reduction == "sum" else sigma.mean()

            # 支路 2：GSC（压制 U-Net CFG 引导向量方向方差）
            eps_0 = torch.randn_like(mu)
            z_0 = (mu + sigma * eps_0) * scaling_factor
            noise = torch.randn_like(z_0)
            z_t = self._add_noise(z_0, noise, t_tensor)

            eps_cond, eps_uncond = self._predict_noise_pair(z_t, t_tensor, cond_embeds, uncond_embeds)
            delta_eps = eps_cond - eps_uncond
            loss_gsc = delta_eps.std(unbiased=False)

            # 联合目标（最大化；默认采用 Zenodo VOID 官方相对幅值归一化，防止 EUA 吞没 GSC）
            eps_div = 1e-20
            if normalize_loss_terms:
                j_grad_obj = (
                    lambda_eua * loss_eua / (loss_eua.detach().abs() + eps_div)
                    - lambda_gsc * loss_gsc / (loss_gsc.detach().abs() + eps_div)
                )
            else:
                j_grad_obj = lambda_eua * loss_eua - lambda_gsc * loss_gsc
            j_score = lambda_eua * loss_eua - lambda_gsc * loss_gsc

            if log_grad_norms and step == 0:
                g_eua = torch.autograd.grad(loss_eua, delta_var, retain_graph=True)[0]
                g_gsc = torch.autograd.grad(loss_gsc, delta_var, retain_graph=True)[0]
                g_eua_norm = float(g_eua.abs().sum().item())
                g_gsc_norm = float(g_gsc.abs().sum().item())
                grad_norm_diag = {
                    "step0_grad_l1_eua": g_eua_norm,
                    "step0_grad_l1_gsc": g_gsc_norm,
                    "step0_rel_grad_l1_eua": g_eua_norm / (float(loss_eua.detach().abs().item()) + eps_div),
                    "step0_rel_grad_l1_gsc": g_gsc_norm / (float(loss_gsc.detach().abs().item()) + eps_div),
                    "step0_loss_eua": float(loss_eua.detach().item()),
                    "step0_loss_gsc": float(loss_gsc.detach().item()),
                }

            grad = torch.autograd.grad(j_grad_obj, delta_var, retain_graph=False, create_graph=False)[0]
            if not torch.isfinite(grad).all():
                nonfinite_grad_steps += 1
                grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)

            last_eua = float(loss_eua.detach().item())
            last_gsc = float(loss_gsc.detach().item())
            last_j = float(j_score.detach().item())

            with torch.no_grad():
                delta_new = (delta + step_size * grad.sign()).clamp(-eps, eps) * mask
                delta_new = ((x + delta_new).clamp(0.0, 1.0) - x) * mask
                delta = delta_new

                if last_j > j_best[part_idx]:
                    j_best[part_idx] = last_j
                    best_delta = delta.detach().clone()
                    tpos_updates += 1

        with torch.no_grad():
            x_prot = (x + mask * best_delta).clamp(0.0, 1.0)
            linf_actual = float((x_prot - x).abs().max().item())
            mask_coverage = float(mask.mean().item())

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
                "last_loss_eua": last_eua,
                "last_loss_gsc": last_gsc,
                "last_objective": last_j,
                "linf_actual": linf_actual,
            },
            meta={
                "method": self.name,
                "mode": cfg.mode,
                "caption": caption,
                "face_detected": bool(extra.get("face_detected", False)),
                "sd_model_id": sd_model_id,
                "blip_model_id": blip_model_id,
                "void_repo_dir": str(self.void_repo_dir),
                "use_hgpm": use_hgpm,
                "mask_coverage": mask_coverage,
                "eua_reduction": eua_reduction,
                "tpos_updates": tpos_updates,
                "tpos_j_best": [v if v != float("-inf") else None for v in j_best],
                "nonfinite_grad_steps": nonfinite_grad_steps,
                "grad_norm_diag": grad_norm_diag,
                "config": cfg.to_dict(),
            },
        )


# 向后兼容别名
VOIDWrapper = VoidDefense


def _cli_main() -> int:
    import argparse

    from scripts.run_baseline_defenses import build_default_defense, run_batch_baseline

    parser = argparse.ArgumentParser(description="Batch VOID original baseline defense (Module A).")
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
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    args = parser.parse_args()

    cfg = ProtectorConfig.from_yaml(args.config, mode=args.mode)
    if args.num_steps is not None:
        cfg.num_steps = int(args.num_steps)

    run_batch_baseline(
        methods=["void"],
        cfg=cfg,
        input_dir=args.input_dir,
        output_root=args.output_root,
        metrics_csv=args.metrics_csv,
        max_ids=args.max_ids,
        skip_existing=(not args.overwrite) and args.skip_existing,
        save_vis=True,
        defense_factory=lambda m: build_default_defense(
            m,
            device=args.device,
            enable_grad_checkpointing=not args.no_grad_checkpointing,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
