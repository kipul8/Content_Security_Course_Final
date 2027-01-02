"""B: 第五张照片复核固定权重；原开发对单独消融人脸优先投影。"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from src.defenses import guard_quality as q
from src.defenses.guard_experiment import (
    PAIR,
    _validate_baseline,
    _write_csv,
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

VALIDATION = tuple(f"id_{i:02}/img_05.png" for i in range(1, 7))
WEIGHTS = (200, 300)
STEPS = (50,)


def _config(root, weight, priority, model_root):
    cfg = q.config(root, weight, model_root)
    cfg.num_steps = STEPS[-1]
    if priority:
        cfg.extra["face_priority"] = True
    return cfg


def _folder(root, priority, followup):
    if followup and not priority:
        raise ValueError("Follow-up requires face priority")
    return root / (
        "priority_validation" if followup else "priority_dev" if priority else "quality_validation"
    )


def render(clean, root, *, priority=False, followup=False, model_root=q.MODEL_ROOT):
    if SocialEoTTransform is None:
        raise RuntimeError("Real module C EoT required")
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    defense = VoidGuardDefense("cuda")
    out = _folder(root, priority, followup)
    for key in PAIR if priority and not followup else VALIDATION:
        for weight in (300,) if priority else WEIGHTS:
            cfg = _config(root, weight, priority, model_root)
            q._trajectory(defense, clean, out, key, cfg, cache[key], steps=STEPS)


def _regional_mae(clean, image, box):
    """按原图缓存脸框划分区域，单位为 8 位 RGB 灰阶；框外不等同于分割背景。"""
    delta = np.abs(np.asarray(image, dtype=np.float32) - np.asarray(clean, dtype=np.float32))
    left, top, right, bottom = box
    h, w = delta.shape[:2]
    x0, y0 = max(0, math.floor(left)), max(0, math.floor(top))
    x1, y1 = min(w, math.ceil(right)), min(h, math.ceil(bottom))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Empty face region")
    inside = np.zeros((h, w), dtype=bool)
    inside[y0:y1, x0:x1] = True
    return {
        "face_mae_255": float(delta[inside].mean()),
        "outside_mae_255": float(delta[~inside].mean()) if not inside.all() else None,
    }


def _collect(clean, root, priority, model_root, *, followup=False):
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    visual = []
    groups = {}
    keys = PAIR if priority and not followup else VALIDATION
    # 开发对的全局对照直接复用上轮 100 步轨迹在第 50 步时保存的快照。
    arms = [(300, False), (300, True)] if priority else [(w, False) for w in WEIGHTS]
    for weight, regional in arms:
        reuse = priority and not regional and not followup
        folder = root / "quality" if reuse else _folder(root, regional, regional and followup)
        cfg = (
            q.config(root, weight, model_root) if reuse else _config(root, weight, regional, model_root)
        )
        name = ("face_" if regional else "global_") + str(weight)
        groups[name] = folder / q.label(weight, STEPS[0])
        for key in keys:
            signature = _input_signature(clean / key, cache[key])
            points = q._load(folder, key, cfg, signature, steps=q.STEPS if reuse else STEPS)
            point = next(p for p in points if p["step"] == STEPS[0])
            original, image = read(clean / key), read(groups[name] / key)
            visual.append(
                {
                    "group": name,
                    "sample": key,
                    "snapshot": point["snapshot"],
                    **q.check_image(original, image, cfg),
                    **_regional_mae(original, image, cache[key]["bbox_xyxy"]),
                }
            )
    return groups, visual


def _summarize(records, visual, keys, priority, *, followup=False):
    expected = (
        {"global_300", "face_300"}
        if priority
        else {"global_200", "global_300", "original", "photoguard", "void"}
    )
    if {r["group"] for r in records} != expected or len(records) != len(expected) * len(keys) * 3:
        raise ValueError("Incomplete group grid")
    if any(r["ism"] is not None and not math.isfinite(r["ism"]) for r in records):
        raise ValueError("Invalid ISM")
    split = "photo5_priority" if followup else "dev_priority" if priority else "photo5_validation"
    rows = summarize_ism(split, records, keys, visual)
    reference = "global_300"

    def means(group):
        result = {}
        for key in keys:
            values = [r["ism"] for r in records if r["group"] == group and r["sample"] == key]
            if len(values) == 3 and None not in values:
                result[key] = mean(values)
        return result

    refs = means(reference)
    for row in rows:
        name = row["group"]
        images = [r for r in visual if r["group"] == name]
        if name != "original" and sorted(v["sample"] for v in images) != sorted(keys):
            raise ValueError("Incomplete visual grid")
        ours = name.startswith(("global_", "face_"))
        vals = means(name)
        pairs = [vals[k] - refs[k] for k in keys if k in vals and k in refs]
        scores = [r for r in records if r["group"] == name]
        row.update(
            steps=STEPS[0] if ours else (0 if name == "original" else 300),
            lambda_id=int(name.split("_")[-1]) if ours else None,
            snapshot_min=min(v["snapshot"] for v in images) if ours else None,
            snapshot_max=max(v["snapshot"] for v in images) if ours else None,
            psnr_min=min((v["psnr"] for v in images), default=None),
            ssim_min=min((v["ssim"] for v in images), default=None),
            linf_max_255=round(255 * max(v["linf_actual"] for v in images)) if images else None,
            n_lt_030=sum(r["ism"] is not None and r["ism"] < 0.3 for r in scores),
            n_all_lt_030=sum(
                all(r["ism"] is not None and r["ism"] < 0.3 for r in scores if r["sample"] == key)
                for key in keys
            ),
            n_complete=len(vals),
            worst_image_mean=max(vals.values()) if len(vals) == len(keys) else None,
            n_pairs_vs_global300=len(pairs),
            n_lower_vs_global300=sum(d < 0 for d in pairs),
            delta_vs_global300=mean(pairs) if pairs else None,
        )
        for field in ["face_mae_255", "outside_mae_255"]:
            row[field] = (
                mean(v[field] for v in images)
                if ours and all(v[field] is not None for v in images)
                else None
            )
    return rows


def score(
    clean,
    root,
    *,
    priority=False,
    followup=False,
    model_root=q.MODEL_ROOT,
    baselines=Path("outputs/protected"),
):
    out = _folder(root, priority, followup)
    groups, visual = _collect(clean, root, priority, model_root, followup=followup)
    keys = PAIR if priority and not followup else VALIDATION
    if not priority:
        groups["original"] = clean
        for name in ("photoguard", "void"):
            groups[name] = baselines / name / "balanced"
            for key in keys:
                path = groups[name] / key
                meta = path.with_name(path.stem + "_meta.json")
                _validate_baseline(
                    json.loads(meta.read_text(encoding="utf8")), str(meta), name, "balanced", key
                )
                metrics = _visual(read(clean / key), read(path), False)
                metrics.pop("lpips")
                visual.append({"group": name, "sample": key, **metrics})
    _write_csv([r for r in visual if "snapshot" in r], out / "visual.csv")
    records = blackbox(clean, groups, out / "ism.csv", keys=keys, det_size=512)
    rows = _summarize(records, visual, keys, priority, followup=followup)
    _write_csv(rows, out / "summary.csv")
    for r in rows:
        print(
            r["group"],
            r["mean_ism"],
            r["n_lt_030"],
            r["n_complete"],
            r["n_lower_vs_global300"],
            flush=True,
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "score"))
    parser.add_argument("--priority", action="store_true", help="人脸优先消融，默认使用开发对")
    parser.add_argument("--followup", action="store_true", help="用第 5 张照片复核已固定的人脸优先投影")
    parser.add_argument("--root", type=Path, default=Path("outputs/b_dev/combined_joint/gamma_0.7"))
    parser.add_argument("--clean", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--model-root", type=Path, default=q.MODEL_ROOT)
    args = parser.parse_args()
    action = render if args.stage == "render" else score
    action(
        args.clean, args.root, priority=args.priority, followup=args.followup, model_root=args.model_root
    )
