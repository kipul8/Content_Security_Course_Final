"""B：同预算人脸软权重消融。开发集选参后，以同身份的另一张照片验证。"""

import json
import math
from statistics import mean, median

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import pil_to_tensor
from src.defenses.base import ProtectorConfig
from src.defenses.guard_experiment import (
    CONFIG,
    _write_csv,
    alignment_stability,
    blackbox,
    read,
)
from src.defenses.guard_sweep import summarize_ism
from src.defenses.guard_tuning import STEPS, _trajectory
from src.defenses.id_loss import MultiProxyIDLoss
from src.defenses.jnd_mask import FACE_POLICIES, build_face_aware_mask
from src.defenses.void_guard import _visual

DEV = tuple(f"id_{i:02}/img_01.png" for i in (1, 2, 3, 4))
TEST = tuple(f"id_{i:02}/img_02.png" for i in range(1, 7))
FOLLOWUP = tuple(f"id_{i:02}/img_{j:02}.png" for j in (3, 4) for i in range(1, 7))
GAMMA = 0.7


def render(clean, out, keys, policies, device="cpu"):
    cfg = ProtectorConfig.from_yaml(CONFIG)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf8"))
    model = MultiProxyIDLoss(device, cfg.extra["id_proxies"])
    for key in keys:
        face = FaceBoxMeta(**cache[key])
        x = pil_to_tensor(read(clean / key), device=device)
        refs = model.encode_clean(x, face)
        if len(refs) != 3 or not face.bbox_xyxy:
            raise ValueError(key)
        previous = []
        for policy in policies:
            mask = build_face_aware_mask(x, face, cfg.jnd_top_ratio, GAMMA, residual=True, policy=policy)
            for other, png in previous:
                if mask.equal(other):
                    break
            else:
                _, png = next(
                    _trajectory(model, x, face, refs, mask, cfg, "combined", (STEPS,), key=key)
                )
                previous.append((mask, png))
            path = out / policy / key
            path.parent.mkdir(parents=True, exist_ok=True)
            png.save(path)
            print(key, policy, "saved", flush=True)


def measure(clean, out, keys, policies, device="cpu"):
    cfg = ProtectorConfig.from_yaml(CONFIG)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf8"))
    rows = []
    for key in keys:
        face = FaceBoxMeta(**cache[key])
        image = read(clean / key)
        x = pil_to_tensor(image, device=device)
        left, top, right, bottom = face.bbox_xyxy
        box = (
            ...,
            slice(max(0, math.floor(top)), min(x.shape[-2], math.ceil(bottom))),
            slice(max(0, math.floor(left)), min(x.shape[-1], math.ceil(right))),
        )
        reference = build_face_aware_mask(x, face, cfg.jnd_top_ratio, GAMMA, residual=True)
        for policy in policies:
            mask = build_face_aware_mask(x, face, cfg.jnd_top_ratio, GAMMA, residual=True, policy=policy)
            png = read(out / policy / key)
            delta = (pil_to_tensor(png, device=device) - x).abs() * 255
            metrics = _visual(image, png, False)
            metrics.pop("lpips")
            if (
                not 0 < metrics["linf_actual"] <= cfg.eps + 1e-6
                or (delta > mask * cfg.eps * 255 + 0.501).any()
            ):
                raise ValueError(f"Budget exceeded: {policy} {key}")
            if (mask < reference - 1e-6).any():
                raise ValueError("Mask decreased")
            rows.append(
                {
                    "sample": key,
                    "group": policy,
                    **metrics,
                    "mask_mean": float(mask[box].mean()),
                    "face_mae_255": float(delta[box].mean()),
                    "face_changed": float((delta[box].amax(1) > 0.5).float().mean()),
                    "face_ge3": float((delta[box].amax(1) > 2.5).float().mean()),
                }
            )
    return rows


def rank_candidates(visual, scores, groups, keys, *, extra_metrics=()):
    """不查询黑盒。开发集均值与最难图各占一半，画质同时设平均和逐图门槛。"""
    rows = []
    ref = {r["sample"]: r for r in visual if r["group"] == groups[0]}
    for policy in groups:
        images = [r for r in visual if r["group"] == policy]
        if sorted(r["sample"] for r in images) != sorted(keys):
            raise ValueError("Incomplete development images")
        proxy = []
        for key in keys:
            shifted = [
                r for r in scores if r["group"] == policy and r["sample"] == key and (r["dx"] or r["dy"])
            ]
            expected = {
                (c, dx, dy)
                for c in ("clean", "social_combo")
                for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3))
            }
            if len(shifted) != 8 or {(r["channel"], r["dx"], r["dy"]) for r in shifted} != expected:
                raise ValueError("Missing or duplicate views")
            if not all(math.isfinite(r["proxy"]) for r in shifted):
                raise ValueError("Non-finite proxy score")
            proxy.append(mean(r["proxy"] for r in shifted))
        averages = {k: mean(r[k] for r in images) for k in ("psnr", "ssim", *extra_metrics)}
        eligible = averages["ssim"] >= 0.92 and all(
            r["psnr"] >= max(33.0, ref[r["sample"]]["psnr"] - 1.0)
            and r["ssim"] >= ref[r["sample"]]["ssim"] - 0.015
            for r in images
        )
        rows.append(
            {
                "group": policy,
                "n_images": len(images),
                **averages,
                "proxy_mean": mean(proxy),
                "proxy_worst": max(proxy),
                "objective": (mean(proxy) + max(proxy)) / 2,
                "eligible": eligible,
            }
        )
    if not rows[0]["eligible"]:
        raise ValueError("Reference did not pass quality checks")
    return rows, min((r for r in rows if r["eligible"]), key=lambda r: r["objective"])["group"]


def choose(visual, scores):
    return rank_candidates(
        visual,
        scores,
        FACE_POLICIES,
        DEV,
        extra_metrics=("mask_mean", "face_mae_255", "face_changed", "face_ge3"),
    )


def _protocol():
    cfg = ProtectorConfig.from_yaml(CONFIG)
    return {
        "dev": list(DEV),
        "test": list(TEST),
        "seed": cfg.seed,
        "eps": cfg.eps,
        "step_size": cfg.step_size,
        "steps": STEPS,
        "gamma": GAMMA,
        "eot_samples": cfg.eot_samples,
        "det_size": 512,
    }


def freeze(clean, out, device="cpu"):
    if (out / "frozen.json").exists():
        raise FileExistsError("Already selected; use a separate directory")
    visual = measure(clean, out, DEV, FACE_POLICIES, device)
    _write_csv(visual, out / "dev_visual.csv")
    scores = alignment_stability(
        clean, {p: out / p for p in FACE_POLICIES}, out / "alignment.csv", device, keys=DEV
    )
    rows, candidate = choose(visual, scores)
    _write_csv(rows, out / "selection.csv")
    with (out / "frozen.json").open("x", encoding="utf8") as f:
        json.dump({"candidate": candidate, **_protocol()}, f, indent=2)
    print("Frozen before black-box evaluation:", candidate, flush=True)
    return candidate


def frozen_policies(out):
    record = json.loads((out / "frozen.json").read_text(encoding="utf8"))
    candidate = record.pop("candidate")
    if record != _protocol() or candidate not in FACE_POLICIES:
        raise ValueError("Frozen policy or protocol mismatch")
    return tuple(dict.fromkeys(("fixed", candidate)))


def summarize(split, records, keys, visual):
    """按图配对，避免把三个信道当作三个独立样本。任一侧漏检则略过整张图的配对。"""
    rows = summarize_ism(split, records, keys, visual)
    per_image = {}
    for row in rows:
        group = row["group"]
        for key in keys:
            scores = [r["ism"] for r in records if r["group"] == group and r["sample"] == key]
            if None not in scores:
                per_image[group, key] = mean(scores)
    for row in rows:
        group = row["group"]
        images = [r for r in visual if r["group"] == group]
        for k in ("face_mae_255", "face_changed", "face_ge3", "mask_mean"):
            row[k] = mean(r[k] for r in images)
        row["n_ism_lt_030"] = sum(
            1 for r in records if r["group"] == group and r["ism"] is not None and r["ism"] < 0.3
        )
        row["n_psnr_lt_33"] = sum(r["psnr"] < 33 for r in images)
        diffs = [
            per_image[group, key] - per_image["fixed", key]
            for key in keys
            if (group, key) in per_image and ("fixed", key) in per_image
        ]
        row["n_paired"] = len(diffs)
        row["n_lower_ism_vs_fixed"] = sum(d < 0 for d in diffs)
        row["median_delta_ism"] = median(diffs) if diffs else None
    return rows


def evaluate(clean, out, split, device="cpu"):
    selected = frozen_policies(out)
    keys, policies = {"dev": (DEV, FACE_POLICIES), "test": (TEST, selected)}[split]
    visual = measure(clean, out, keys, policies, device)
    _write_csv(visual, out / f"{split}_visual.csv")
    records = blackbox(
        clean, {p: out / p for p in policies}, out / f"{split}_ism.csv", keys=keys, det_size=512
    )
    rows = summarize(split, records, keys, visual)
    _write_csv(rows, out / f"{split}_summary.csv")
    return rows


def compare_baselines(clean, out, baselines):
    """冻结后补测 A 的同图发布副本；不参与选择，也不视为攻击后指标。"""
    frozen_policies(out)
    groups = {name: baselines / name / "balanced" for name in ("photoguard", "void")}
    visual = []
    for group, folder in groups.items():
        for key in TEST:
            metrics = _visual(read(clean / key), read(folder / key), False)
            visual.append({"group": group, "psnr": metrics["psnr"], "ssim": metrics["ssim"]})
    records = blackbox(
        clean, {"original": clean, **groups}, out / "baseline_ism.csv", keys=TEST, det_size=512
    )
    rows = summarize_ism("test", records, TEST, visual)
    for row in rows:
        group = row["group"]
        row["n_ism_lt_030"] = sum(
            1 for r in records if r["group"] == group and r["ism"] is not None and r["ism"] < 0.3
        )
        if group != "original":
            row["n_psnr_lt_33"] = sum(r["psnr"] < 33 for r in visual if r["group"] == group)
    return rows


def experiment(clean, out, device="cpu", *, baselines=None):
    if not (out / "frozen.json").exists():
        render(clean, out, DEV, FACE_POLICIES, device)
        freeze(clean, out, device)
    policies = frozen_policies(out)
    missing = [key for key in TEST if not all((out / p / key).is_file() for p in policies)]
    if missing:
        render(clean, out, missing, policies, device)
    rows = evaluate(clean, out, "dev", device) + evaluate(clean, out, "test", device)
    if baselines is not None:
        rows.extend(compare_baselines(clean, out, baselines))
    _write_csv(rows, out / "summary.csv")
    return rows


def followup_summary(visual, records, device):
    """在预留的第 3、4 张上复核；以身份为单位做逐一剔除敏感性分析。"""
    policies = {"fixed", "both"}
    if {r["group"] for r in records} != policies or {r["group"] for r in visual} != policies:
        raise ValueError("Expected fixed and both")
    for group in policies:
        if sorted(r["sample"] for r in visual if r["group"] == group) != sorted(FOLLOWUP):
            raise ValueError("Missing or duplicate follow-up image")
    rows = summarize("followup", records, FOLLOWUP, visual)
    for row in rows:
        row["device"] = device
        row["n_lower_ids_vs_fixed"] = None
        row["mean_delta_without_best_image"] = None
        row["worst_leave_one_id_out_delta"] = None
        if row["n_paired"] != len(FOLLOWUP) or row["group"] == "fixed":
            continue

        def score(group, key):
            return mean(r["ism"] for r in records if r["group"] == group and r["sample"] == key)

        delta = {key: score(row["group"], key) - score("fixed", key) for key in FOLLOWUP}
        identities = sorted({k.split("/")[0] for k in FOLLOWUP})
        by_id = [
            mean(d for k, d in delta.items() if k.startswith(person + "/")) for person in identities
        ]
        row["n_lower_ids_vs_fixed"] = sum(d < 0 for d in by_id)
        row["mean_delta_without_best_image"] = mean(sorted(delta.values())[1:])
        row["worst_leave_one_id_out_delta"] = mean(sorted(by_id)[1:])
    return rows


def followup(clean, frozen, out, device="cuda"):
    """不重新选参，不覆盖上一轮；黑盒仅在生成全部配对 PNG 后运行。"""
    policies = frozen_policies(frozen)
    if policies != ("fixed", "both"):
        raise ValueError("Follow-up requires the frozen both candidate")
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "keys": list(FOLLOWUP),
        "policies": list(policies),
        "device": device,
        "frozen": json.loads((frozen / "frozen.json").read_text(encoding="utf8")),
    }
    path = out / "plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != plan:
            raise ValueError("Follow-up protocol changed")
    else:
        if any(out.iterdir()):
            raise FileExistsError("Use a new directory for follow-up")
        path.write_text(json.dumps(plan, indent=2), encoding="utf8")
    missing = [key for key in FOLLOWUP if not all((out / p / key).is_file() for p in policies)]
    if missing:
        render(clean, out, missing, policies, device)
    visual = measure(clean, out, FOLLOWUP, policies, device)
    _write_csv(visual, out / "visual.csv")
    records = blackbox(
        clean, {p: out / p for p in policies}, out / "ism.csv", keys=FOLLOWUP, det_size=512
    )
    rows = followup_summary(visual, records, device)
    _write_csv(rows, out / "summary.csv")
    return rows
