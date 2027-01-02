"""B: 逐步约束量化画质的高身份权重实验。先 render，再 freeze，最后 score。"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import tensor_to_pil
from src.defenses.guard_adaptive import rank_candidates
from src.defenses.guard_experiment import (
    PAIR,
    _write_csv,
    alignment_stability,
    blackbox,
    read,
)
from src.defenses.guard_joint_sweep import calibrated_config
from src.defenses.guard_sweep import summarize_ism
from src.defenses.void_guard import (
    SocialEoTTransform,
    VoidGuardDefense,
    _input_signature,
    _visual,
)

WEIGHTS = (100, 150, 200, 300)
STEPS = (20, 30, 50, 80, 100)
FLOOR = (33.0, 0.92)
MODEL_ROOT = Path("weights/b_joint")


def config(root, weight, model_root):
    if weight not in WEIGHTS:
        raise ValueError("Unknown quality experiment")
    cfg = calibrated_config(root, "both", weight, max(STEPS), model_root)
    cfg.extra["quality_floor"] = list(FLOOR)
    return cfg


def label(weight, step):
    return f"w{weight}_s{step:03}"


def check_image(clean, image, cfg):
    m = _visual(clean, image, False)
    m.pop("lpips")
    psnr, ssim = cfg.extra["quality_floor"]
    if not (
        all(map(math.isfinite, m.values()))
        and m["psnr"] >= psnr
        and m["ssim"] >= ssim
        and 0 < m["linf_actual"] <= cfg.eps + 1e-6
    ):
        raise ValueError("Budget or quality violation on published PNG")
    return m


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(out, key, cfg, signature, *, steps=STEPS, final_only=False):
    record = out / f"w{cfg.lambda_id}" / Path(key).with_suffix(".json")
    info = json.loads(record.read_text(encoding="utf8"))
    # 正式跑批只认证最后一步，不依赖开发期保存的中间图片；对照评分仍校验完整轨迹。
    if final_only:
        steps = (cfg.num_steps,)
    points = info["points"][-1:] if final_only else info["points"]
    if info["input"] != signature or info["config"] != cfg.to_dict() or len(points) != len(steps):
        raise ValueError("Stale or incomplete quality trajectory")
    for step, point in zip(steps, points):
        path = out / label(cfg.lambda_id, step) / key
        if (
            point["step"] != step
            or not 1 <= point["snapshot"] <= step
            or not 0 <= point["projections"] <= step
            or point["png"] != _digest(path)
        ):
            raise ValueError("Invalid snapshot: " + str(path))
    return points


def _trajectory(defense, clean, out, key, cfg, landmarks, *, steps=STEPS, timed=False):
    if not steps or tuple(sorted(set(steps))) != steps or steps[0] < 1 or steps[-1] != cfg.num_steps:
        raise ValueError("Checkpoints must increase through the final step")
    signature = _input_signature(clean / key, landmarks)
    record = out / f"w{cfg.lambda_id}" / Path(key).with_suffix(".json")
    if record.exists():
        _load(out, key, cfg, signature, steps=steps)
        return
    face = FaceBoxMeta(**landmarks)
    if not face.face_detected or not face.bbox_xyxy or len(face.landmarks_5pt) != 5:
        raise ValueError("Missing face alignment")
    original = read(clean / key)
    points = []

    def save(step, snapshot, tensor, projections):
        if timed:
            elapsed = time.perf_counter() - start
            if step == 1 or step in steps or step % 10 == 0:
                print(f"{key} step={step}/{steps[-1]} elapsed={elapsed:.1f}s", flush=True)
        if step not in steps:
            return
        path = out / label(cfg.lambda_id, step) / key
        path.parent.mkdir(exist_ok=True, parents=True)
        image = tensor_to_pil(tensor)
        m = check_image(original, image, cfg)
        image.save(path)
        points.append(
            {"step": step, "snapshot": snapshot, "projections": projections, "png": _digest(path)}
        )
        if timed:
            points[-1]["elapsed_sec"] = elapsed
        print(cfg.lambda_id, key, step, "TPOS", snapshot, "projected", projections, m, flush=True)

    print("Start", cfg.lambda_id, key, flush=True)
    start = time.perf_counter()
    result = defense._protect(original, cfg, face, on_step=save)
    if not all(result.meta[k] for k in ("id_active", "eot_active", "normalize_loss_terms")):
        raise ValueError("Inactive joint branch")
    if (
        len(points) != len(steps)
        or result.protected_image.tobytes()
        != read(out / label(cfg.lambda_id, max(steps)) / key).tobytes()
    ):
        raise ValueError("Incomplete trajectory or mismatched final snapshot")
    record.parent.mkdir(exist_ok=True, parents=True)
    tmp = record.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"config": cfg.to_dict(), "input": signature, "points": points}, allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(record)


def render(clean, root, model_root=MODEL_ROOT):
    if SocialEoTTransform is None:
        raise RuntimeError("Real module C EoT required")
    out = root / "quality"
    if (out / "frozen.json").exists():
        raise FileExistsError("Selection already frozen")
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    defense = VoidGuardDefense("cuda")
    for weight in WEIGHTS:
        cfg = config(root, weight, model_root)
        for key in PAIR:
            _trajectory(defense, clean, out, key, cfg, cache[key])


def _collect(clean, root, model_root):
    out = root / "quality"
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    visual = []
    for weight in WEIGHTS:
        cfg = config(root, weight, model_root)
        for key in PAIR:
            points = _load(out, key, cfg, _input_signature(clean / key, cache[key]))
            original = read(clean / key)
            for point in points:
                name = label(weight, point["step"])
                metrics = check_image(original, read(out / name / key), cfg)
                visual.append({"sample": key, "group": name, "lambda_id": weight, **point, **metrics})
    # 同分时优先短轨迹，其次选择较低的权重。首组用作相对画质参照。
    groups = {label(w, s): out / label(w, s) for s in STEPS for w in WEIGHTS}
    return groups, visual


def freeze(clean, root, model_root=MODEL_ROOT):
    out = root / "quality"
    path = out / "frozen.json"
    if path.exists():
        raise FileExistsError("Selection already frozen")
    groups, visual = _collect(clean, root, model_root)
    scores = alignment_stability(clean, groups, out / "alignment.csv", device="cuda")
    rows, candidate = rank_candidates(visual, scores, list(groups), PAIR)
    with path.open("x", encoding="utf8") as f:
        json.dump({"candidate": candidate, "rows": rows, "visual": visual}, f, allow_nan=False, indent=2)
    print("Frozen before black-box scoring:", candidate, flush=True)
    return candidate


def _summary(records, visual, selection):
    rows = summarize_ism("dev_quality", records, PAIR, visual)
    by_group = {r["group"]: r for r in selection["rows"]}
    if set(by_group) != {r["group"] for r in rows} or any(
        r["ism"] is not None and not math.isfinite(r["ism"]) for r in records
    ):
        raise ValueError("Missing group or invalid ISM")
    for row in rows:
        name = row["group"]
        pair = [v for v in visual if v["group"] == name]
        scores = [r for r in records if r["group"] == name]
        selected = by_group[name]
        row.update(
            lambda_id=pair[0]["lambda_id"],
            steps=pair[0]["step"],
            snapshot_min=min(v["snapshot"] for v in pair),
            snapshot_max=max(v["snapshot"] for v in pair),
            projections_total=sum(v["projections"] for v in pair),
            psnr_min=min(v["psnr"] for v in pair),
            ssim_min=min(v["ssim"] for v in pair),
            linf_max_255=round(255 * max(v["linf_actual"] for v in pair)),
            proxy_mean=selected["proxy_mean"],
            proxy_worst=selected["proxy_worst"],
            objective=selected["objective"],
            eligible=selected["eligible"],
            selected=selection["candidate"] == name,
            n_lt_030=sum(r["ism"] is not None and r["ism"] < 0.30 for r in scores),
            n_images_all_lt_030=sum(
                all(r["ism"] is not None and r["ism"] < 0.30 for r in scores if r["sample"] == key)
                for key in PAIR
            ),
        )
    return rows


def score(clean, root, model_root=MODEL_ROOT):
    out = root / "quality"
    selection = json.loads((out / "frozen.json").read_text(encoding="utf8"))
    groups, visual = _collect(clean, root, model_root)
    rows = selection["rows"]
    best = min((r for r in rows if r["eligible"]), key=lambda r: r["objective"])["group"]
    if (
        [r["group"] for r in rows] != list(groups)
        or selection["visual"] != visual
        or selection["candidate"] != best
    ):
        raise ValueError("Frozen selection mismatch")
    records = blackbox(clean, groups, out / "ism.csv", det_size=512)
    report = _summary(records, visual, selection)
    _write_csv(report, out / "summary.csv")
    print("Frozen candidate:", next(r for r in report if r["selected"]), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"render": render, "freeze": freeze, "score": score}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--clean", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--root", type=Path, default=Path("outputs/b_dev/combined_joint/gamma_0.7"))
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    args = parser.parse_args()
    stages[args.stage](args.clean, args.root, args.model_root)
