"""模块 B：固定开发对的真实 SD 联合短跑。原图、保护图与逐样本结果仅保留在本地。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from src.common.face_align import FaceBoxMeta
from src.defenses._guard_sd import configure_runtime
from src.defenses.base import ProtectorConfig
from src.defenses.guard_adaptive import rank_candidates
from src.defenses.guard_calibration import check_calibration
from src.defenses.guard_experiment import (
    CONFIG,
    PAIR,
    _validate_baseline,
    _write_csv,
    alignment_stability,
    blackbox,
    read,
)
from src.defenses.guard_sweep import summarize_ism
from src.defenses.void_guard import (
    SocialEoTTransform,
    VoidGuardDefense,
    _input_signature,
    _visual,
)

WEIGHTS = (1, 25, 55, 100)
SHORT = 10


def config(calibrations, policy, weight, steps, model_root):
    if policy not in ("fixed", "both") or weight not in WEIGHTS or steps not in (SHORT, 300):
        raise ValueError("Unknown joint experiment")
    return calibrated_config(calibrations, policy, weight, steps, model_root)


def calibrated_config(calibrations, policy, weight, steps, model_root):
    cfg = ProtectorConfig.from_yaml(CONFIG)
    cfg.extra["combined_id"] = True
    cfg.face_gamma = 0.7
    if policy != "fixed":
        cfg.extra["face_policy"] = policy
        calibrations = calibrations / policy
    configure_runtime(cfg, low_vram=True, model_root=model_root)
    check_calibration(calibrations / "low_vram/calibration.json", cfg)
    cfg.extra.update(compute_lpips=False, record_grad_norms=False)
    cfg.num_steps = steps
    cfg.lambda_id = weight
    return cfg


def render(clean, root, arms, *, steps=SHORT, model_root=Path("weights/b_joint")):
    if SocialEoTTransform is None:
        raise RuntimeError("Real module C EoT required")
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    defense = VoidGuardDefense("cuda")
    for policy, weight in arms:
        cfg = config(root, policy, weight, steps, model_root)
        group = f"{policy}_{weight}"
        for key in PAIR:
            target = root / f"joint_{steps}" / group / key
            record = target.with_suffix(".json")
            signature = _input_signature(clean / key, cache[key])
            if record.exists():
                prior = json.loads(record.read_text(encoding="utf8"))
                if (
                    prior["config"] != cfg.to_dict()
                    or prior["input"] != signature
                    or prior["png"] != hashlib.sha256(target.read_bytes()).hexdigest()
                ):
                    raise ValueError("Stale experiment: " + str(record))
                continue
            image = read(clean / key)
            face = FaceBoxMeta(**cache[key])
            if not face.face_detected or not face.bbox_xyxy or len(face.landmarks_5pt) != 5:
                raise ValueError("Invalid input or cached alignment")
            print("Start", group, key, steps, flush=True)
            result = defense._protect(image, cfg, face)
            if not all(result.meta[k] for k in ("id_active", "eot_active", "normalize_loss_terms")):
                raise ValueError("Inactive branch")
            metrics = {k: v for k, v in result.metrics.items() if k != "lpips"}
            if (
                not all(map(math.isfinite, metrics.values()))
                or not 0 < metrics["linf_actual"] <= cfg.eps + 1e-6
                or result.protected_image.size != image.size
            ):
                raise ValueError("Invalid joint output")
            target.parent.mkdir(exist_ok=True, parents=True)
            result.protected_image.save(target)
            payload = {
                "config": cfg.to_dict(),
                "input": signature,
                "png": hashlib.sha256(target.read_bytes()).hexdigest(),
                "snapshot_step": result.meta["snapshot_step"],
                "metrics": metrics,
            }
            tmp = record.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
            tmp.replace(record)
            print("Done", group, key, payload["snapshot_step"], metrics, flush=True)


P0 = tuple(("both", w) for w in WEIGHTS)


def _groups(out, arms):
    return {f"{policy}_{weight}": out / f"{policy}_{weight}" for policy, weight in arms}


def _read_pair(clean, groups, steps, model_root):
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    visual = []
    for group, folder in groups.items():
        policy, weight = group.split("_")
        cfg = config(folder.parent.parent, policy, int(weight), steps, model_root)
        for key in PAIR:
            path = folder / key
            data = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            if (
                data["config"] != cfg.to_dict()
                or data["input"] != _input_signature(clean / key, cache[key])
                or data["png"] != hashlib.sha256(path.read_bytes()).hexdigest()
                or not 1 <= data["snapshot_step"] <= steps
            ):
                raise ValueError("Invalid experiment: " + str(path))
            metrics = _visual(read(clean / key), read(path), False)
            metrics.pop("lpips")
            if not 0 < metrics["linf_actual"] <= cfg.eps + 1e-6 or not all(
                map(math.isfinite, metrics.values())
            ):
                raise ValueError("Invalid published PNG")
            visual.append(
                dict(
                    sample=key,
                    group=group,
                    **metrics,
                    snapshot_step=data["snapshot_step"],
                    png=data["png"],
                )
            )
    return visual


def _selection(clean, out, phase, arms, model_root, *, freeze=False):
    # 第一组是画质参照：P0 对比 both_1；P1 对比同权重的 fixed。
    path = out / f"{phase}_frozen.json"
    groups = _groups(out, arms)
    visual = _read_pair(clean, groups, SHORT, model_root)
    if freeze:
        if path.exists():
            raise FileExistsError("Selection already frozen: " + phase)
        scores = alignment_stability(clean, groups, out / f"{phase}_alignment.csv", device="cuda")
        rows, candidate = rank_candidates(visual, scores, list(groups), PAIR)
        _write_csv(rows, out / f"{phase}_selection.csv")
        with path.open("x", encoding="utf8") as f:
            json.dump(
                {"candidate": candidate, "rows": rows, "visual": visual}, f, allow_nan=False, indent=2
            )
        print(phase, rows, "Selected:", candidate, flush=True)
    saved = json.loads(path.read_text(encoding="utf8"))
    rows = saved["rows"]
    best = min((r for r in rows if r["eligible"]), key=lambda r: r["objective"])["group"]
    if (
        [r["group"] for r in rows] != list(groups)
        or saved["visual"] != visual
        or saved["candidate"] != best
    ):
        raise ValueError("Frozen selection mismatch: " + phase)
    return best, rows


def evaluate(clean, root, arms, model_root, *, steps=SHORT, baselines=None):
    """仅做发布图黑盒诊断；不与正式换脸/重绘后的 ISM 混合。"""
    out = root / f"joint_{steps}"
    groups = _groups(out, arms)
    visual = _read_pair(clean, groups, steps, model_root)
    if baselines is not None:
        groups["original"] = clean
        for name in ("photoguard", "void"):
            groups[name] = baselines / name / "balanced"
            for key in PAIR:
                png = groups[name] / key
                meta = png.with_name(png.stem + "_meta.json")
                _validate_baseline(
                    json.loads(meta.read_text(encoding="utf8")), str(meta), name, "balanced", key
                )
                metrics = _visual(read(clean / key), read(png), False)
                visual.append(
                    {"group": name, "sample": key, "psnr": metrics["psnr"], "ssim": metrics["ssim"]}
                )
    records = blackbox(clean, groups, out / "ism.csv", det_size=512)
    if {r["group"] for r in records} != set(groups):
        raise ValueError("Missing black-box group")
    if any(r["ism"] is not None and not math.isfinite(r["ism"]) for r in records):
        raise ValueError("Non-finite ISM")
    rows = summarize_ism("dev_joint", records, PAIR, visual)
    for row in rows:
        group = row["group"]
        snapshots = [v["snapshot_step"] for v in visual if v["group"] == group and "snapshot_step" in v]
        images = [v for v in visual if v["group"] == group]
        cfg = ProtectorConfig.from_yaml(CONFIG)
        row.update(
            steps=steps if snapshots else (0 if group == "original" else 300),
            seed=cfg.seed if snapshots else None,
            gamma=0.7 if snapshots else None,
            eot_samples=cfg.eot_samples if snapshots else None,
            lambda_id=int(group.split("_")[1]) if snapshots else None,
            psnr_min=min((v["psnr"] for v in images), default=None),
            linf_max_255=round(255 * max(v["linf_actual"] for v in images)) if snapshots else None,
            snapshot_min=min(snapshots, default=None),
            snapshot_max=max(snapshots, default=None),
            n_lt_030=sum(
                r["ism"] is not None and r["ism"] < 0.30 for r in records if r["group"] == group
            ),
        )
    _write_csv(rows, out / "summary.csv")
    print(rows, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("p0", "select-weight", "p1", "select-mask", "score", "long", "score-long")
    )
    parser.add_argument("--root", type=Path, default=Path("outputs/b_dev/combined_joint/gamma_0.7"))
    parser.add_argument("--clean", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--model-root", type=Path, default=Path("weights/b_joint"))
    args = parser.parse_args()
    clean, root, model_root, stage = args.clean, args.root, args.model_root, args.stage
    out = root / f"joint_{SHORT}"
    if stage == "p0":
        return render(clean, root, P0, model_root=model_root)
    selected, _ = _selection(clean, out, "p0", P0, model_root, freeze=stage == "select-weight")
    if stage == "select-weight":
        return
    w = int(selected.split("_")[1])
    pair = (("fixed", w), ("both", w))
    if stage == "p1":
        return render(clean, root, pair[:1], model_root=model_root)
    candidate, _ = _selection(clean, out, "p1", pair, model_root, freeze=stage == "select-mask")
    if stage == "select-mask":
        return
    if stage == "score":
        return evaluate(clean, root, P0 + pair[:1], model_root, baselines=Path("outputs/protected"))
    arm = ((candidate.split("_")[0], w),)
    if stage == "long":
        return render(clean, root, arm, steps=300, model_root=model_root)
    return evaluate(clean, root, arm, model_root, steps=300)


if __name__ == "__main__":
    main()
