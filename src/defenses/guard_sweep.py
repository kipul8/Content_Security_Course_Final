"""B：固定 combined 的两组单因素实验；先冻结代理选择，再复核新身份。"""

import csv
import json
from statistics import mean

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import pil_to_tensor
from src.defenses.base import ProtectorConfig
from src.defenses.guard_experiment import (
    CONFIG,
    PAIR,
    _write_csv,
    alignment_stability,
    blackbox,
    read,
)
from src.defenses.guard_tuning import _trajectory
from src.defenses.id_loss import MultiProxyIDLoss
from src.defenses.jnd_mask import build_face_aware_mask
from src.defenses.void_guard import _visual

CHECKPOINTS = (50, 100, 200, 300)
GAMMAS = (0.4, 0.5, 0.6, 0.7)
REFERENCE = (0.5, 50)
FRESH = ("id_05/img_01.png", "id_06/img_01.png")
DEV_GRID = tuple((0.5, n) for n in CHECKPOINTS) + tuple((g, 50) for g in GAMMAS if g != 0.5)


def label(gamma, steps):
    return f"g{round(gamma * 10):02}_s{steps:03}"


def generate(clean, out, keys, grid, device="cpu"):
    cfg = ProtectorConfig.from_yaml(CONFIG)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf8"))
    model = MultiProxyIDLoss(device, cfg.extra["id_proxies"])
    for key in keys:
        face = FaceBoxMeta(**cache[key])
        image = read(clean / key)
        x = pil_to_tensor(image, device=device)
        refs = model.encode_clean(x, face)
        if len(refs) != 3:
            raise ValueError(key)
        for gamma in dict.fromkeys(g for g, _ in grid):
            steps = sorted({n for g, n in grid if g == gamma})
            mask = build_face_aware_mask(x, face, cfg.jnd_top_ratio, gamma, residual=True)
            for n, result in _trajectory(model, x, face, refs, mask, cfg, "combined", steps, key=key):
                target = out / label(gamma, n) / key
                target.parent.mkdir(exist_ok=True, parents=True)
                result.save(target)
                print("saved", key, gamma, n, flush=True)


def visual_rows(clean, out, keys, grid):
    eps = ProtectorConfig.from_yaml(CONFIG).eps
    rows = []
    for gamma, steps in grid:
        name = label(gamma, steps)
        for key in keys:
            metrics = _visual(read(clean / key), read(out / name / key), False)
            metrics.pop("lpips")
            if not 0 < metrics["linf_actual"] <= eps + 1e-6:
                raise ValueError(f"Invalid perturbation budget: {name} {key}")
            rows.append({"group": name, "sample": key, **metrics})
    return rows


def select_dev(visual, scores):
    """只按开发集选参，沿用上一轮画质下限。允许保持原方案。"""
    rows = []
    for g, n in DEV_GRID:
        name = label(g, n)
        pair = [r for r in visual if r["group"] == name]
        if sorted(r["sample"] for r in pair) != list(PAIR):
            raise ValueError(f"Incomplete visual pair: {name}")
        values = {}
        for channel in ("clean", "social_combo"):
            shifted = [
                r
                for r in scores
                if r["group"] == name and r["channel"] == channel and (r["dx"] or r["dy"])
            ]
            expected = {(key, dx, dy) for key in PAIR for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3))}
            if (
                len(shifted) != len(expected)
                or {(r["sample"], r["dx"], r["dy"]) for r in shifted} != expected
            ):
                raise ValueError(f"Incomplete proxy scores: {name}")
            values[channel] = mean(r["proxy"] for r in shifted)
        rows.append(
            {
                "group": name,
                "gamma": g,
                "steps": n,
                "psnr": mean(r["psnr"] for r in pair),
                "ssim": mean(r["ssim"] for r in pair),
                "proxy_clean": values["clean"],
                "proxy_combo": values["social_combo"],
                "objective": mean(values.values()),
            }
        )
    floor = max(33.0, next(r["psnr"] for r in rows if r["group"] == label(*REFERENCE)) - 1.0)
    for r in rows:
        r["eligible"] = r["psnr"] >= floor and r["ssim"] >= 0.92
    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        raise ValueError("No eligible candidate")
    best = min(eligible, key=lambda r: (r["objective"], r["steps"], abs(r["gamma"] - 0.5)))
    return rows, (best["gamma"], best["steps"])


def freeze(clean, out, device="cpu"):
    if (out / "frozen.json").exists():
        raise FileExistsError("Selection already frozen")
    visual = visual_rows(clean, out, PAIR, DEV_GRID)
    _write_csv(visual, out / "dev_visual.csv")
    groups = {label(*p): out / label(*p) for p in DEV_GRID}
    scores = alignment_stability(clean, groups, out / "alignment.csv", device)
    rows, candidate = select_dev(visual, scores)
    cfg = ProtectorConfig.from_yaml(CONFIG)
    record = {
        "candidate": candidate,
        "reference": REFERENCE,
        "dev": PAIR,
        "holdout": FRESH,
        "seed": cfg.seed,
        "eps": cfg.eps,
        "step_size": cfg.step_size,
        "eot_samples": cfg.eot_samples,
        "det_size": 512,
    }
    _write_csv(rows, out / "selection.csv")
    # 同一路径不可在查看新身份后重新选参。
    with (out / "frozen.json").open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2)
    print("Frozen:", record, flush=True)
    return candidate


def held_grid(out):
    record = json.loads((out / "frozen.json").read_text(encoding="utf8"))
    candidate = tuple(record["candidate"])
    cfg = ProtectorConfig.from_yaml(CONFIG)
    if (
        candidate not in DEV_GRID
        or tuple(record["reference"]) != REFERENCE
        or tuple(record["dev"]) != PAIR
        or tuple(record["holdout"]) != FRESH
        or record["det_size"] != 512
        or any(record[k] != getattr(cfg, k) for k in ("seed", "eps", "step_size", "eot_samples"))
    ):
        raise ValueError("Frozen protocol mismatch")
    return tuple(dict.fromkeys((REFERENCE, candidate)))


def summarize_ism(split, records, keys, visual):
    rows = []
    for group in sorted({r["group"] for r in records}):
        subset = [r for r in visual if r["group"] == group]
        row = {"split": split, "group": group, "n_images": len(keys), "det_size": 512}
        for metric in ("psnr", "ssim"):
            row[metric] = mean(r[metric] for r in subset) if subset else None
        values = []
        for channel in ("clean", "jpeg75", "social_combo"):
            group_rows = [r for r in records if r["group"] == group and r["channel"] == channel]
            if sorted(r["sample"] for r in group_rows) != sorted(keys) or any(
                r["det_size"] != 512 for r in group_rows
            ):
                raise ValueError((group, channel))
            valid = [r["ism"] for r in group_rows if r["ism"] is not None]
            row["n_" + channel] = len(valid)
            row["ism_" + channel] = mean(valid) if valid else None
            values.extend(valid)
        row["mean_ism"] = mean(values) if len(values) == len(keys) * 3 else None
        rows.append(row)
    return rows


def evaluate(clean, out, baselines=None):
    grid = held_grid(out)
    report = []
    for split, keys, points in [("dev", PAIR, DEV_GRID), ("holdout", FRESH, grid)]:
        visual = visual_rows(clean, out, keys, points)
        _write_csv(visual, out / f"{split}_visual.csv")
        groups = {label(*p): out / label(*p) for p in points}
        if split == "holdout" and baselines is not None:
            groups.update({name: baselines / name / "balanced" for name in ("photoguard", "void")})
            groups["original"] = clean
        records = blackbox(clean, groups, out / f"{split}_ism.csv", det_size=512, keys=keys)
        report.extend(summarize_ism(split, records, keys, visual))
        print(split, "detected", sum(r["face_detected"] for r in records), "/", len(records), flush=True)
    _write_csv(report, out / "summary.csv")
    return report


def sweep(clean, out, device="cpu", *, baselines=None):
    if (out / "frozen.json").exists():
        raise FileExistsError("Use a new directory for a new experiment")
    generate(clean, out, PAIR, DEV_GRID, device)
    freeze(clean, out, device)
    return finish_sweep(clean, out, device, baselines=baselines)


def finish_sweep(clean, out, device="cpu", *, baselines=None):
    """断点恢复只读取已冻结参数，不重新运行开发集或选参。"""
    grid = held_grid(out)
    for key in FRESH:
        if not all((out / label(*p) / key).is_file() for p in grid):
            generate(clean, out, [key], grid, device)
    return evaluate(clean, out, baselines)


def inspect_faces(clean, previous, report, device="cpu"):
    """以第二轮同一方案的四张 PNG 比较面部扰动和代理迁移；不导出嵌入。"""
    import math

    import torch

    from src.defenses.guard_tuning import HOLDOUT
    from src.evaluation.social_purify import build_social_channel

    cfg = ProtectorConfig.from_yaml(CONFIG)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf8"))
    model = MultiProxyIDLoss(device, cfg.extra["id_proxies"])
    rows = []
    for key in PAIR + HOLDOUT:
        folder = previous if key in PAIR else previous / "holdout"
        face = FaceBoxMeta(**cache[key])
        image = read(clean / key)
        x = pil_to_tensor(image, device=device)
        left, top, right, bottom = face.bbox_xyxy
        box = (
            ...,
            slice(max(0, math.floor(top)), min(x.shape[-2], math.ceil(bottom))),
            slice(max(0, math.floor(left)), min(x.shape[-1], math.ceil(right))),
        )
        for group in ("base", "combined"):
            png = read(folder / group / key)
            y = pil_to_tensor(png, device=device)
            mask = build_face_aware_mask(
                x, face, cfg.jnd_top_ratio, cfg.face_gamma, residual=group == "combined"
            )[box]
            soft = (mask > 0) & (mask < 1)
            changed = (x[box] != y[box]).any(1, keepdim=True)
            row = {
                "sample": key,
                "group": group,
                "bbox_pixels": mask.numel(),
                "hard_fraction": float((mask == 1).float().mean()),
                "soft_fraction": float(soft.float().mean()),
                "soft_mean": float(mask[soft].mean()) if soft.any() else None,
                "soft_changed_fraction": float(changed[soft].float().mean()) if soft.any() else None,
                "face_mae_255": float((x[box] - y[box]).abs().mean() * 255),
            }
            for channel in ("clean", "social_combo"):
                transform = build_social_channel(channel)
                a, b = [
                    model.encode_clean(pil_to_tensor(transform.apply(im), device=device), face)
                    for im in (image, png)
                ]
                for name in a:
                    row[f"{channel}_{name}"] = float(torch.sum(a[name] * b[name]))
            rows.append(row)
    _write_csv(rows, report)
    return rows


def revisit(clean, out, device="cpu", *, generate_images=True):
    """复核上轮两张已知样本；独立于 FRESH 的汇总，不重新排序或选参。"""
    from src.defenses.guard_tuning import HOLDOUT

    grid = held_grid(out)
    if generate_images:
        generate(clean, out, HOLDOUT, grid, device)
    visual = visual_rows(clean, out, HOLDOUT, grid)
    _write_csv(visual, out / "revisit_visual.csv")
    groups = {label(*p): out / label(*p) for p in grid}
    records = blackbox(clean, groups, out / "revisit_ism.csv", det_size=512, keys=HOLDOUT)
    report = summarize_ism("revisit", records, HOLDOUT, visual)
    _write_csv(report, out / "revisit_summary.csv")
    return report


def followup_grid(out):
    """冻结后只在开发集延长候选 γ 的轨迹，不参与原来的选择。"""
    gamma = held_grid(out)[-1][0]
    if gamma == REFERENCE[0]:
        return ()  # 开发集已有 γ=0.5 的完整轨迹
    return tuple((gamma, n) for n in CHECKPOINTS)


def followup(clean, out, device="cpu", *, generate_images=True):
    grid = followup_grid(out)
    if not grid:
        return []
    folder = out / "followup"
    if generate_images:
        generate(clean, folder, PAIR, grid, device)
    # 只在此独立子目录中复跑。记录 50 步锚点是否一致，CUDA 可能有非确定性。
    name = label(*grid[0])
    matched = all(
        read(out / name / key).tobytes() == read(folder / name / key).tobytes() for key in PAIR
    )
    visual = visual_rows(clean, folder, PAIR, grid)
    _write_csv(visual, folder / "visual.csv")
    groups = {label(*p): folder / label(*p) for p in grid}
    records = blackbox(clean, groups, folder / "ism.csv", det_size=512, keys=PAIR)
    rows = summarize_ism("dev_followup", records, PAIR, visual)
    for row in rows:
        row["same_anchor"] = matched
    _write_csv(rows, folder / "summary.csv")
    return rows


def export_summary(out, target):
    """仅导出分组指标；预先选参、旧身份复核和事后长轨迹分开报告。"""
    grid = followup_grid(out)
    paths = [out / "summary.csv", out / "revisit_summary.csv"]
    if grid:
        paths.append(out / "followup" / "summary.csv")
    points = {label(*p): p for p in DEV_GRID + grid}
    rows = []
    for path in paths:
        with path.open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                gamma, steps = points.get(row["group"], (None, None))
                rows.append(
                    {"gamma": gamma, "id_eot_steps": steps, **row, "same_anchor": row.get("same_anchor")}
                )
    _write_csv(rows, target)
    return rows
