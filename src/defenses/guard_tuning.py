"""模块 B 受控消融：只用代理选择，独立 ID 与黑盒只用于最终验证。"""

from __future__ import annotations

import csv
import json
from statistics import mean

import torch

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import pil_to_tensor, set_seed, tensor_to_pil
from src.defenses.base import ProtectorConfig
from src.defenses.guard_experiment import (
    CONFIG,
    PAIR,
    _write_csv,
    alignment_stability,
    blackbox,
    read,
)
from src.defenses.id_loss import AlignmentViews, MultiProxyIDLoss, proxy_direction
from src.defenses.jnd_mask import build_face_aware_mask
from src.defenses.void_guard import _visual

STEPS = 50
HOLDOUT = ("id_03/img_01.png", "id_04/img_01.png")
VARIANTS = (
    "base",
    "jitter",
    "balanced_grad",
    "repeat_mask",
    "jitter_grad",
    "residual",
    "residual_repeat",
    "residual_jitter",
    "combined",
)


def _trajectory(model, x, face, refs, mask, cfg, name, checkpoints, traces=None, key=None):
    """同一随机轨迹按指定步数读取发布图，不从量化 PNG 恢复优化变量。"""
    from src.defenses.eot_transforms import SocialEoTTransform

    set_seed(cfg.seed)
    channel = SocialEoTTransform(cfg.extra["eot"], seed=cfg.seed)
    jitter = (
        AlignmentViews(cfg.seed)
        if name in ("jitter", "jitter_grad", "residual_jitter", "combined")
        else None
    )
    delta = torch.empty_like(x).uniform_(-1 / 255, 1 / 255)
    for step in range(max(checkpoints)):
        delta.requires_grad_(True)
        current = (x + mask * delta).clamp(0, 1)
        views = channel.sample_batch(current, cfg.eot_samples)
        grad, norms, _ = proxy_direction(
            model,
            views,
            [(face, refs)],
            x,
            delta,
            jitter=jitter,
            balance=name in ("balanced_grad", "jitter_grad", "combined"),
            trace=step in (0, 1, 9, 24, 49),
        )
        if not grad.isfinite().all() or not grad.abs().sum() > 0:
            raise FloatingPointError((key, step))
        if traces is not None and step in (0, 1, 9, 24, 49):
            for proxy, l1 in norms.items():
                traces.append(
                    {
                        "sample": key,
                        "step": step + 1,
                        "proxy": proxy,
                        "weighted_l1": l1,
                        "share": l1 / sum(norms.values()),
                    }
                )
        delta = (delta.detach() - cfg.step_size * grad.sign()).clamp(-cfg.eps, cfg.eps)
        if name in ("repeat_mask", "residual_repeat"):
            delta = (x + mask * delta).clamp(0, 1) - x
        if step + 1 in checkpoints:
            yield step + 1, tensor_to_pil(x + mask * delta)


def run_variant(clean, out, name, device="cpu", keys=PAIR):
    if name not in VARIANTS:
        raise ValueError(name)
    cfg = ProtectorConfig.from_yaml(CONFIG)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8"))
    model = MultiProxyIDLoss(device, cfg.extra["id_proxies"])
    rows = []
    traces = []
    for key in keys:
        face = FaceBoxMeta(**cache[key])
        image = read(clean / key)
        x = pil_to_tensor(image, device=device)
        refs = model.encode_clean(x, face)
        if len(refs) != 3:
            raise ValueError(key)
        mask = build_face_aware_mask(
            x,
            face,
            cfg.jnd_top_ratio,
            cfg.face_gamma,
            residual=name.startswith("residual") or name == "combined",
        )
        soft = (mask > 0) & (mask < 1)
        _, result = next(_trajectory(model, x, face, refs, mask, cfg, name, (STEPS,), traces, key))
        metrics = _visual(image, result, False)
        metrics.pop("lpips")
        if metrics["linf_actual"] > cfg.eps + 1e-6:
            raise ValueError("budget exceeded")
        changed = (pil_to_tensor(result, device=device) != x).any(dim=1, keepdim=True)
        row = {
            "sample": key,
            "variant": name,
            "steps": STEPS,
            **metrics,
            "soft_pixels": int(soft.sum()),
            "soft_changed": int((soft & changed).sum()),
        }
        target = out / name / key
        target.parent.mkdir(exist_ok=True, parents=True)
        result.save(target)
        print(row, flush=True)
        rows.append(row)
    _write_csv(rows, out / f"{name}.csv")
    _write_csv(traces, out / "gradients" / f"{name}.csv")
    return rows


def summarize(visual, stability):
    """沿用第一轮均值门槛，按两信道四个非零偏移的代理均值排序。"""
    rows = []
    for name in VARIANTS:
        samples = visual[name]
        psnr = mean(float(r["psnr"]) for r in samples)
        ssim = mean(float(r["ssim"]) for r in samples)
        if name == "base":
            floor = max(33.0, psnr - 1.0)
        shifted = [r for r in stability if r["group"] == name and (r["dx"] or r["dy"])]
        raw, combo = [
            mean(r["proxy"] for r in shifted if r["channel"] == c) for c in ("clean", "social_combo")
        ]
        rows.append(
            {
                "variant": name,
                "psnr": psnr,
                "ssim": ssim,
                "shift_clean": raw,
                "shift_combo": combo,
                "objective": (raw + combo) / 2,
                "eligible": psnr >= floor
                and ssim >= 0.92
                and name not in ("repeat_mask", "residual_repeat"),
                "soft_changes": sum(int(r["soft_changed"]) for r in samples),
                "soft_total": sum(int(r["soft_pixels"]) for r in samples),
            }
        )
    return rows


def select(clean, out, visual, device="cpu"):
    groups = {name: out / name for name in VARIANTS}
    scores = alignment_stability(clean, groups, out / "alignment.csv", device)
    rows = summarize(visual, scores)
    _write_csv(rows, out / "selection.csv")
    # 如果基线最优，仍验证最好的合格挑战者，不能宣称已经超越基线。
    eligible = [r for r in rows if r["eligible"] and r["variant"] != "base"]
    if not eligible:
        raise ValueError("No eligible challenger")
    candidate = min(eligible, key=lambda r: r["objective"])["variant"]
    record = {
        "candidate": candidate,
        "dev": PAIR,
        "holdout": HOLDOUT,
        "seed": ProtectorConfig.from_yaml(CONFIG).seed,
        "steps": STEPS,
        "det_size": 512,
    }
    (out / "frozen.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Frozen before black-box evaluation:", record, flush=True)
    return candidate


def verify_holdout(clean, out, device="cpu"):
    cfg = json.loads((out / "frozen.json").read_text(encoding="utf-8"))
    candidate = cfg["candidate"]
    if candidate not in VARIANTS or candidate == "base":
        raise ValueError("Invalid frozen challenger")
    if (tuple(cfg["dev"]), tuple(cfg["holdout"]), cfg["seed"], cfg["steps"], cfg["det_size"]) != (
        PAIR,
        HOLDOUT,
        ProtectorConfig.from_yaml(CONFIG).seed,
        STEPS,
        512,
    ):
        raise ValueError("Frozen protocol changed; rerun selection")
    for name in ("base", candidate):
        run_variant(clean, out / "holdout", name, device, HOLDOUT)
    for split, folder, keys in [("dev", out, PAIR), ("holdout", out / "holdout", HOLDOUT)]:
        groups = {"clean": clean, "base": folder / "base", candidate: folder / candidate}
        records = blackbox(clean, groups, out / f"{split}_ism.csv", det_size=512, keys=keys)
        print(split, "detected", sum(r["face_detected"] for r in records), "/", len(records), flush=True)


def report_tuning(out):
    """选参结束后汇总发布图诊断。漏检时保留计数，绝不以零代替相似度。"""

    def load(path):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    baselines = load(out / "a_baselines_ism.csv")
    summary = []
    for split, folder, keys in [("dev", out, PAIR), ("holdout", out / "holdout", HOLDOUT)]:
        rows = load(out / f"{split}_ism.csv")
        if split == "dev":
            rows.extend(load(out / "dev_ablation_ism.csv"))
        rows.extend(r for r in baselines if r["sample"] in keys)
        for group in sorted({r["group"] for r in rows}):
            entry = {
                "split": split,
                "group": group,
                "det_size": 512,
                "n_images": len(keys),
                "id_eot_steps": STEPS if group in VARIANTS else None,
                "psnr": None,
                "ssim": None,
            }
            if group in VARIANTS:
                visual = load(folder / f"{group}.csv")
                for metric in ("psnr", "ssim"):
                    entry[metric] = mean(float(r[metric]) for r in visual)
            for channel in ("clean", "jpeg75", "social_combo"):
                records = [r for r in rows if r["group"] == group and r["channel"] == channel]
                if sorted(r["sample"] for r in records if r["det_size"] == "512") != sorted(keys):
                    raise ValueError((split, group, channel))
                valid = [float(r["ism"]) for r in records if r["face_detected"] == "True"]
                entry[f"n_{channel}"] = len(valid)
                entry[f"ism_{channel}"] = mean(valid) if valid else None
            summary.append(entry)
    _write_csv(summary, out / "id_eot_summary.csv")
    return summary


def tune(clean, out, device="cpu", *, baselines=None):
    """固定实验流程：不在优化阶段查询黑盒，也不按留出集结果回选。"""
    visual = {name: run_variant(clean, out, name, device) for name in VARIANTS}
    candidate = select(clean, out, visual, device)
    verify_holdout(clean, out, device)
    if baselines is not None:
        # 额外归因和 A 的同预算对照不得介入候选选择。
        groups = {name: out / name for name in VARIANTS if name not in ("base", candidate)}
        blackbox(clean, groups, out / "dev_ablation_ism.csv", keys=PAIR)
        groups = {name: baselines / name / "balanced" for name in ("photoguard", "void")}
        blackbox(clean, groups, out / "a_baselines_ism.csv", keys=PAIR + HOLDOUT)
        report_tuning(out)
