"""VOID-Guard 集成与跑批：python -m src.defenses.void_guard --help。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import (
    build_protected_path,
    make_perturbation_vis,
    pil_to_tensor,
    set_seed,
    tensor_to_pil,
)
from src.defenses._guard_sd import GuardSurrogate, configure_runtime
from src.defenses.base import BaseDefense, ProtectionResult, ProtectorConfig
from src.defenses.face_align_impl import MTCNNFaceAligner
from src.defenses.id_loss import AlignmentViews, MultiProxyIDLoss, proxy_direction
from src.defenses.jnd_mask import FACE_POLICIES, build_face_aware_mask

try:
    from src.defenses.eot_transforms import SocialEoTTransform
except ModuleNotFoundError as exc:
    if exc.name != "src.defenses.eot_transforms":
        raise
    SocialEoTTransform = None


def _channel(cfg):
    if not cfg.use_eot:
        return None
    if SocialEoTTransform is None:
        warnings.warn("模块 C 未合入：EoT 降级为恒等直通，本次不能作为抗压缩实验结果。", RuntimeWarning)
        return None
    return SocialEoTTransform(cfg.extra.get("eot"), seed=cfg.seed)


@lru_cache(maxsize=1)
def _alexnet():
    import lpips

    return lpips.LPIPS(net="alex").eval().requires_grad_(False)


@torch.no_grad()
def _visual(clean, protected, compute_lpips):
    # 与模块 C 一致：在实际发布的 8 位 RGB 图上计算，而非量化前的扰动。
    from skimage.metrics import structural_similarity

    a, b = [np.asarray(im, dtype=np.float32) / 255 for im in (clean, protected)]
    mse = float(np.mean((a - b) ** 2, dtype=np.float64))
    distance = math.nan
    if compute_lpips:
        pair = [torch.from_numpy(v).permute(2, 0, 1)[None] * 2 - 1 for v in (a, b)]
        distance = float(_alexnet()(*pair).mean())
    return {
        "psnr": -10 * math.log10(mse) if mse else math.inf,
        "ssim": float(structural_similarity(a, b, data_range=1.0, channel_axis=-1)),
        "lpips": distance,
        "linf_actual": float(np.abs(a - b).max()),
    }


def _gradient_terms(eua, gsc, similarity, normalize):
    """与模块 A 的梯度归一化一致；不要对可过零的 ID 余弦做相对归一化。"""
    if normalize:
        eua = eua / (eua.detach().abs() + 1e-20)
        gsc = gsc / (gsc.detach().abs() + 1e-20)
    return eua, gsc, similarity


def _residual_mask(cfg):
    return cfg.extra.get("residual_mask", False) or cfg.extra.get("combined_id", False)


def _project_delta(x, delta, mask, cfg):
    if not _residual_mask(cfg):
        # 保留旧实验的重复投影以便复现。
        return (x + mask * delta).clamp(0, 1) - x
    # delta 是未乘掩膜的变量，current 和最终图像各自在读取时乘一次。
    # 在变量空间直接限制像素边界，不能在迭代中反复乘软系数。
    safe = mask.clamp_min(1e-12)
    bounded = torch.maximum(-x / safe, torch.minimum(delta, (1 - x) / safe))
    return torch.where(mask > 0, bounded, 0.0)


def _valid_floor(psnr, ssim):
    return math.isfinite(psnr) and psnr > 0 and 0 < ssim < 1


def _face_priority_map(x, faces):
    """仅用于画质投影，不改变掩膜或 L∞ 上限。脸框边缘内侧 10% 线性羽化。"""
    h, w = x.shape[-2:]
    result = torch.zeros_like(x[:, :1])

    def feather(length, start, end):
        center = torch.arange(length, device=x.device, dtype=x.dtype) + 0.5
        distance = torch.minimum(center - start, end - center)
        return (distance / max(1.0, 0.1 * (end - start))).clamp(0, 1)

    for face in faces:
        if not face.face_detected or not face.bbox_xyxy:
            continue
        left, top, right, bottom = face.bbox_xyxy
        if not all(map(math.isfinite, face.bbox_xyxy)):
            raise ValueError("Invalid face box")
        region = feather(h, top, bottom)[:, None] * feather(w, left, right)[None, :]
        result = torch.maximum(result, region)
    if not result.any():
        raise ValueError("Face-priority projection requires a valid face box")
    return result


def _quality_project(clean, x, mask, delta, floor, *, priority=None):
    """在 PNG 像素空间检查画质；只缩小扰动，不二次叠加软掩膜。"""
    psnr, ssim = floor
    if not _valid_floor(psnr, ssim):
        raise ValueError("Invalid quality floor")
    for attempt in range(8):
        image = tensor_to_pil((x + mask * delta).clamp(0, 1))
        m = _visual(clean, image, False)
        if m["psnr"] >= psnr and m["ssim"] >= ssim:
            return delta, attempt > 0
        # PSNR 给出均方误差缩放比；SSIM 比例仅作初猜，量化后必须再次实测。
        scale = min(
            10 ** (min(0, m["psnr"] - psnr) / 20), math.sqrt((1 - ssim) / max(1 - m["ssim"], 1e-12))
        )
        if priority is not None and attempt < 2:
            # 前两轮优先收缩背景，脸中心仅承担 1/4 的收缩量。仍不达标则回退全局收缩。
            factor = scale * (0.98 if not attempt else 0.90)
            delta = delta * (factor + (1 - factor) * 0.75 * priority)
        else:
            delta = delta * scale * (0.98 if not attempt else 0.90)
    raise ValueError("Cannot satisfy quantized image quality floor")


def _optimize(x, mask, cfg, sd, text, identity, references, channel, *, on_step=None):
    """按时间分区记录最优目标；每个 EoT 样本独立反传，避免同时留存多个 U-Net 图。"""
    delta = torch.zeros_like(x)
    snapshot = delta
    best = [-math.inf] * cfg.tpos_partitions
    weights = (cfg.lambda_eua, -cfg.lambda_gsc, -cfg.lambda_id)
    normalize = cfg.extra.get("normalize_loss_terms", True)
    diagnostics = {}
    updates = snapshot_step = projections = 0
    floor = cfg.extra.get("quality_floor")
    clean = tensor_to_pil(x) if floor is not None else None
    combined = cfg.extra.get("combined_id", False)
    if combined and (not cfg.use_id_loss or cfg.use_eot != (channel is not None) or cfg.eot_samples < 2):
        raise ValueError("combined_id requires ID, two views and the requested EoT state")
    priority = None
    if cfg.extra.get("face_priority", False):
        if not combined or floor is None:
            raise ValueError("Face priority requires combined_id and a quality floor")
        priority = _face_priority_map(x, [face for face, _ in references])
    jitter = AlignmentViews(cfg.seed) if combined and references else None
    for step in range(cfg.num_steps):
        t = torch.randint(sd.timesteps, (1,), device=x.device)
        partition = int(t.item()) * len(best) // sd.timesteps
        delta.requires_grad_(True)
        current = (x + mask * delta).clamp(0, 1)
        if channel is not None:
            samples = channel.sample_batch(current, cfg.eot_samples)
        else:
            # void_id 只消融社交变换；保留两次 SD 采样与第二个身份对齐视角。
            samples = [current] * (cfg.eot_samples if combined else 1)
        gradient = torch.zeros_like(current)
        score = x.new_zeros(())
        # 零扰动且直通时余弦在极值点，第二步也记录，避免用 0 梯度标定。
        calibrate = step < 2 and cfg.extra.get("record_grad_norms", True)
        partials = [torch.zeros_like(current) for _ in weights] if calibrate else []
        # 单独求取跨视角平衡后的 ID 更新；共享的 EoT 图仍需供 SD 逐视角反传。
        id_grad = None
        if jitter is not None:
            id_grad, _, raw = proxy_direction(
                identity, samples, references, x, delta, jitter=jitter, balance=True, retain_graph=True
            )
            score += weights[2] * raw
        for sample in samples:
            eua, gsc = sd.losses(sample, t, text)
            similarity = sample.new_zeros(())
            if references and id_grad is None:
                similarity = torch.stack(
                    [identity(sample, ref, face) for face, ref in references]
                ).mean()
            # TPOS 用未归一化目标；把接近常数的相对损失用于选优会丢掉分区信息。
            score += sum(w * v.detach() for w, v in zip(weights, (eua, gsc, similarity))) / len(samples)
            terms = _gradient_terms(eua, gsc, similarity, normalize)
            objective = sum(w * loss for w, loss in zip(weights, terms)) / len(samples)
            if calibrate:
                for part, term in zip(partials, terms):
                    if term.requires_grad:
                        part.add_(
                            torch.autograd.grad(term, current, retain_graph=True)[0] / len(samples)
                        )
            gradient.add_(torch.autograd.grad(objective, current)[0])
        if calibrate:
            norms = {
                name: float(torch.autograd.grad(current, delta, part, retain_graph=True)[0].abs().sum())
                for name, part in zip(("eua", "gsc", "id"), partials)
            }
            if id_grad is not None:
                norms["id"] = float(id_grad.abs().sum())
            diagnostics[str(step)] = norms
            print(f"[VOID-Guard] step={step} grad_L1={norms}")
        grad = torch.autograd.grad(current, delta, gradient)[0]
        if id_grad is not None:
            grad.add_(id_grad, alpha=weights[2])
        if not torch.isfinite(grad).all() or not torch.isfinite(score):
            raise FloatingPointError(f"Non-finite loss/gradient at step {step}; try float32")
        with torch.no_grad():
            delta = (delta + cfg.step_size * grad.sign()).clamp(-cfg.eps, cfg.eps)
            delta = _project_delta(x, delta, mask, cfg)
            if floor is not None:
                delta, adjusted = _quality_project(clean, x, mask, delta, floor, priority=priority)
                projections += int(adjusted)
            if score.item() > best[partition]:
                best[partition] = score.item()
                snapshot = delta.clone()
                updates += 1
                snapshot_step = step + 1
            if on_step is not None:
                on_step(step + 1, snapshot_step, (x + mask * snapshot).clamp(0, 1), projections)
    return (x + mask * snapshot).clamp(0, 1), {
        "grad_l1": diagnostics,
        "normalize_loss_terms": normalize,
        "tpos_updates": updates,
        "snapshot_step": snapshot_step,
        "quality_projections": projections,
        "tpos_j_best": [v if math.isfinite(v) else None for v in best],
    }


class VoidGuardDefense(BaseDefense):
    name: str = "void_guard"

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.aligner = MTCNNFaceAligner(device)
        self._sd = self._identity = None
        self._sd_config = self._id_config = None

    def protect(self, image: Image.Image, cfg: ProtectorConfig) -> ProtectionResult:
        return self._protect(image, cfg, None)

    @torch.enable_grad()
    def _protect(self, image, cfg, cached_face, *, on_step=None):
        if min(cfg.num_steps, cfg.eot_samples, cfg.tpos_partitions) < 1 or not (
            0 <= cfg.eps <= 1 and cfg.step_size > 0
        ):
            raise ValueError("Invalid step count, partitions, EoT samples or perturbation budget")
        start = time.perf_counter()
        set_seed(cfg.seed)
        surrogate = cfg.extra.get("surrogate", {})
        x = pil_to_tensor(image, surrogate.get("image_size", 512), self.device)
        clean = tensor_to_pil(x)
        if cached_face is not None:
            faces = [cached_face] if cached_face.face_detected else []
        else:
            faces = self.aligner.detect_all(clean)
        mask = build_face_aware_mask(
            x,
            faces,
            cfg.jnd_top_ratio,
            cfg.face_gamma,
            cfg.use_face_aware_mask,
            residual=_residual_mask(cfg),
            policy=cfg.extra.get("face_policy", "fixed"),
        )
        channel = _channel(cfg)
        refs = []
        proxies = cfg.extra.get("id_proxies", {})
        if cfg.use_id_loss and faces and proxies.get("enabled", True):
            if self._identity is None or proxies != self._id_config:
                self._identity = MultiProxyIDLoss(self.device, proxies, self.aligner)
                self._id_config = cfg.to_dict()["extra"].get("id_proxies", {})
            refs = [(face, self._identity.encode_clean(x, face)) for face in faces]
        if self._sd is None or surrogate != self._sd_config:
            self._sd = GuardSurrogate(self.device, surrogate)
            self._sd_config = surrogate.copy()
        caption, text = self._sd.prepare(clean)
        # 权重懒加载也可能消耗随机数；固定首图和续跑时的扩散采样序列。
        set_seed(cfg.seed)
        result, info = _optimize(
            x, mask, cfg, self._sd, text, self._identity, refs, channel, on_step=on_step
        )
        protected = tensor_to_pil(result)
        metrics = _visual(clean, protected, cfg.extra.get("compute_lpips", True))
        metrics["elapsed_sec"] = time.perf_counter() - start
        meta = dict(
            info,
            caption=caption,
            face_detected=bool(faces),
            face_count=len(faces),
            method=self.name,
            mode=cfg.mode,
            config=cfg.to_dict(),
            eot_active=channel is not None,
            id_active=bool(refs),
            mask_mean=float(mask.mean()),
        )
        return ProtectionResult(protected, make_perturbation_vis(clean, protected), metrics, meta)


def _load_cache(root):
    for filename in ("landmarks.json", "landmarks_cache.json"):
        path = root / filename
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8-sig"))
    return {}


def _input_signature(path, record):
    # 在新的 Colab 虚拟机解压同一份 ZIP 时 mtime 会变化，用原图和关键点内容判断是否可复用。
    digest = hashlib.sha256(path.read_bytes())
    digest.update(json.dumps(record, sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def _complete(paths, cfg, signature):
    if not all(p.is_file() and p.stat().st_size for p in paths):
        return False
    try:
        meta = json.loads(paths[2].read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    if meta.get("input_sha256") != signature:
        return False
    if meta.get("normalize_loss_terms", False) != cfg.extra.get("normalize_loss_terms", True):
        return False
    return meta.get("config") == cfg.to_dict() and meta.get("eot_active") == (
        cfg.use_eot and SocialEoTTransform is not None
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--config", default="configs/void_guard_modes.yaml")
    parser.add_argument("--mode", choices=["light", "balanced", "strong"], default="balanced")
    parser.add_argument(
        "--method-name", choices=["void_guard", "void_id", "void_eot"], default="void_guard"
    )
    parser.add_argument(
        "--residual-mask", action="store_true", help="实验：面部剩余区域归一化和单次软掩膜"
    )
    parser.add_argument(
        "--combined-id",
        action="store_true",
        help="void_guard 或 void_id：单次剩余区域软掩膜、配对平移、代理梯度平衡",
    )
    parser.add_argument(
        "--face-gamma",
        type=float,
        choices=(0.4, 0.5, 0.6, 0.7),
        help="仅限 --combined-id 的面部增益对照；不改公共 YAML",
    )
    parser.add_argument(
        "--face-policy",
        choices=FACE_POLICIES,
        default="fixed",
        help="仅 combined 实验：固定、自适应、权重下限或两者组合",
    )
    parser.add_argument(
        "--quality-floor",
        type=float,
        nargs=2,
        metavar=("PSNR", "SSIM"),
        help="仅 combined 实验：每步限制 8 位发布图画质，例如 33 0.92",
    )
    parser.add_argument("--face-priority", action="store_true", help="画质约束实验：优先收缩背景扰动")
    parser.add_argument("--low-vram", action="store_true", help="CPU 文本条件与 GPU 梯度检查点")
    parser.add_argument("--joint-model-root", type=Path, help="本地 sd15/、blip/ 的父目录")
    parser.add_argument("--no-eot", action="store_true")
    parser.add_argument("--no-id-loss", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, help="调试用；请另设 --output-root 隔离结果")
    parser.add_argument("--loss-weights", type=float, nargs=3, metavar=("EUA", "GSC", "ID"))
    parser.add_argument("--require-eot", action="store_true", help="正式实验禁止降级")
    args = parser.parse_args(argv)
    cfg = ProtectorConfig.from_yaml(args.config, mode=args.mode)
    configure_runtime(cfg, low_vram=args.low_vram, model_root=args.joint_model_root)
    method = args.method_name
    if method != "void_guard" and cfg.mode != "balanced":
        parser.error("消融方法只允许 balanced 档")
    cfg.use_id_loss &= not args.no_id_loss and method != "void_eot"
    cfg.use_eot &= not args.no_eot and method != "void_id"
    if (cfg.use_id_loss, cfg.use_eot) != (method != "void_eot", method != "void_id"):
        parser.error("开关与 --method-name 不一致，避免消融结果被错误标记")
    if args.face_policy != "fixed":
        if not args.combined_id or not cfg.use_face_aware_mask:
            parser.error("实验掩膜策略要求 --combined-id 和人脸掩膜")
        cfg.extra["face_policy"] = args.face_policy
    if args.face_gamma is not None:
        if not args.combined_id:
            parser.error("--face-gamma 需要 --combined-id")
        cfg.face_gamma = args.face_gamma
    if args.face_priority:
        if args.quality_floor is None:
            parser.error("--face-priority 需要 --quality-floor")
        cfg.extra["face_priority"] = True
    if args.quality_floor is not None:
        if not args.combined_id or not _valid_floor(*args.quality_floor):
            parser.error("--quality-floor 需要 --combined-id、PSNR > 0 和 0 < SSIM < 1")
        cfg.extra["quality_floor"] = args.quality_floor
        cfg.extra["record_grad_norms"] = False
    if args.combined_id:
        if not cfg.use_id_loss or cfg.eot_samples < 2 or (cfg.use_eot and SocialEoTTransform is None):
            parser.error("--combined-id 需要身份项和至少两个视角；开启 EoT 时必须使用真实变换")
        cfg.extra["combined_id"] = True
    if args.residual_mask and cfg.use_id_loss:
        cfg.extra["residual_mask"] = True
    if method == "void_eot":
        # 与 C 的 make_void_eot 对齐：只研究 EoT，不引入人脸掩膜增益。
        cfg.use_face_aware_mask = False
    if args.require_eot and cfg.use_eot and SocialEoTTransform is None:
        parser.error("正式 EoT 实验需要先集成模块 C")
    if args.steps is not None:
        cfg.num_steps = args.steps
    if args.loss_weights is not None:
        cfg.lambda_eua, cfg.lambda_gsc, cfg.lambda_id = args.loss_weights
    if not cfg.use_id_loss:
        cfg.lambda_id = 0.0
    inputs = sorted(args.input_dir.glob("id_[0-9][0-9]/img_[0-9][0-9].png"))
    if not inputs:
        parser.error(f"{args.input_dir} 下未找到 id_xx/img_yy.png")
    cache = _load_cache(args.input_dir)
    guard = VoidGuardDefense(args.device)
    for path in inputs:
        out = build_protected_path(args.output_root, method, cfg.mode, path.parent.name, path.name)
        diff = out.with_name(out.stem + "_diff10x.png")
        meta = out.with_name(out.stem + "_meta.json")
        record = cache.get(path.relative_to(args.input_dir).as_posix())
        signature = _input_signature(path, record)
        if args.skip_existing and _complete((out, diff, meta), cfg, signature):
            continue
        face = FaceBoxMeta(**record) if record is not None else None
        with Image.open(path) as image:
            if image.size != (cfg.extra["surrogate"].get("image_size", 512),) * 2:
                face = None  # 原图缩放后，不复用旧坐标
            result = guard._protect(image, cfg, face)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.meta["method"] = method
        result.meta["input_sha256"] = signature
        metrics = {k: v if math.isfinite(v) else None for k, v in result.metrics.items()}
        payload = json.dumps(
            dict(result.meta, metrics=metrics), ensure_ascii=False, allow_nan=False, indent=2
        )
        # 元数据最后写入，续跑不跳过中断的样本。
        result.protected_image.save(out)
        result.perturbation_vis.save(diff)
        meta.write_text(payload, encoding="utf-8")
        print(f"{path} -> {out} ({metrics['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
