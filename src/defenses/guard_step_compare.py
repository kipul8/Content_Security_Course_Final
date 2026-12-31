"""B: 在同一条优化轨迹上比较 50/300 步，避免对不同的随机视角和输入做比较。"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from src.defenses import guard_quality as q
from src.defenses.guard_experiment import _write_csv, blackbox, read
from src.defenses.guard_quality_validation import VALIDATION
from src.defenses.guard_sweep import summarize_ism
from src.defenses.void_guard import (
    SocialEoTTransform,
    VoidGuardDefense,
    _input_signature,
)

STEPS = (50, 300)
WEIGHT = 300
ROOT = Path("outputs/b_dev/combined_joint/gamma_0.7")
CLEAN = Path("data/clean_faces")


def config(root, model_root):
    cfg = q.config(root, WEIGHT, model_root)
    cfg.extra["face_priority"] = True
    cfg.num_steps = STEPS[-1]
    return cfg


def render(clean=CLEAN, root=ROOT, model_root=q.MODEL_ROOT):
    if SocialEoTTransform is None:
        raise RuntimeError("Real module C EoT required")
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    cfg = config(root, model_root)
    defense = VoidGuardDefense("cuda")
    out = root / "step_compare"
    for key in VALIDATION:
        q._trajectory(defense, clean, out, key, cfg, cache[key], steps=STEPS, timed=True)
        previous = root / "priority_validation" / q.label(WEIGHT, STEPS[0]) / key
        if previous.exists():
            same = q._digest(previous) == q._digest(out / q.label(WEIGHT, STEPS[0]) / key)
            print(key, "previous 50-step PNG identical:", same, flush=True)


def _collect(clean, root, model_root):
    cfg = config(root, model_root)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    out = root / "step_compare"
    groups = {q.label(WEIGHT, n): out / q.label(WEIGHT, n) for n in STEPS}
    visual = []
    for key in VALIDATION:
        signature = _input_signature(clean / key, cache[key])
        points = q._load(out, key, cfg, signature, steps=STEPS)
        original = read(clean / key)
        elapsed = 0.0
        for point in points:
            name = q.label(WEIGHT, point["step"])
            duration = point["elapsed_sec"]
            if not math.isfinite(duration) or duration <= elapsed:
                raise ValueError("Invalid cumulative time: " + key)
            elapsed = duration
            image = read(groups[name] / key)
            visual.append(
                {"sample": key, "group": name, **point, **q.check_image(original, image, cfg)}
            )
    return groups, visual


def _summarize(records, visual, keys):
    """只对三信道均检出的同一张原图计算配对差值，漏检不计作成功。"""
    names = [q.label(WEIGHT, n) for n in STEPS]
    expected = {(g, k) for g in names for k in keys}
    if len(visual) != len(expected) or {(r["group"], r["sample"]) for r in visual} != expected:
        raise ValueError("Missing or duplicate snapshots")
    if len(records) != len(expected) * 3 or {r["group"] for r in records} != set(names):
        raise ValueError("Incomplete diagnostic grid")
    if any(r["ism"] is not None and not math.isfinite(r["ism"]) for r in records):
        raise ValueError("Non-finite ISM")
    rows = summarize_ism("photo5_step_compare", records, keys, visual)
    paired = {}
    for group, key in expected:
        values = [r["ism"] for r in records if r["group"] == group and r["sample"] == key]
        if None not in values:
            paired[group, key] = mean(values)
    common = [k for k in keys if all((g, k) in paired for g in names)]
    for row in rows:
        name = row["group"]
        images = [v for v in visual if v["group"] == name]
        diffs = [paired[name, k] - paired[names[0], k] for k in common]
        row.update(
            steps=STEPS[names.index(name)],
            lambda_id=WEIGHT,
            snapshot_min=min(v["snapshot"] for v in images),
            snapshot_max=max(v["snapshot"] for v in images),
            psnr_min=min(v["psnr"] for v in images),
            ssim_min=min(v["ssim"] for v in images),
            linf_max_255=round(255 * max(v["linf_actual"] for v in images)),
            mean_cumulative_sec=mean(v["elapsed_sec"] for v in images),
            n_lt_030=sum(
                r["group"] == name and r["ism"] is not None and r["ism"] < 0.30 for r in records
            ),
            n_paired=len(common),
            n_lower_vs_50=sum(d < 0 for d in diffs),
            paired_delta_vs_50=mean(diffs) if diffs else None,
        )
    return rows


def score(clean=CLEAN, root=ROOT, model_root=q.MODEL_ROOT, *, export=None):
    out = root / "step_compare"
    groups, visual = _collect(clean, root, model_root)
    _write_csv(visual, out / "visual.csv")
    records = blackbox(clean, groups, out / "ism.csv", keys=VALIDATION, det_size=512)
    rows = _summarize(records, visual, VALIDATION)
    _write_csv(rows, out / "summary.csv")
    if export is not None:
        _write_csv(rows, export)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "score"))
    parser.add_argument("--clean", type=Path, default=CLEAN)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model-root", type=Path, default=q.MODEL_ROOT)
    parser.add_argument("--export", type=Path, help="仅导出两行匿名汇总，不包含照片或身份编号")
    args = parser.parse_args()
    if args.stage == "render":
        render(args.clean, args.root, args.model_root)
    else:
        score(args.clean, args.root, args.model_root, export=args.export)
