"""B 正式跑批：python -m src.defenses.guard_batch check / run / verify。

在项目根目录运行；run 需要模块 C 的真实 EoT、三代理、SD/BLIP 和 AlexNet LPIPS。
先输出 balanced，再输出消融和其他档。只接收完整 36 图输入，元数据最后落盘。
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import build_protected_path, load_yaml, make_perturbation_vis
from src.defenses import guard_quality as q
from src.defenses._guard_sd import configure_runtime
from src.defenses.base import ProtectorConfig
from src.defenses.guard_experiment import CONFIG, KEYS, _write_csv, read
from src.defenses.guard_quality_validation import VALIDATION
from src.defenses.void_guard import (
    SocialEoTTransform,
    VoidGuardDefense,
    _input_signature,
    _visual,
)

JOBS = (
    ("void_guard", "balanced"),
    ("void_id", "balanced"),
    ("void_guard", "light"),
    ("void_guard", "strong"),
)
FORMAL_STEPS = 300
FORMAL_LAMBDA_ID = 300


def formal_config(method, mode, model_root=q.MODEL_ROOT):
    """只覆盖 B 的运行副本。各档保留原有 ε、步长和信道分布，消融仅关 EoT。"""
    if (method, mode) not in JOBS:
        raise ValueError("Not a module B batch")
    cfg = ProtectorConfig.from_yaml(CONFIG, mode)
    configure_runtime(cfg, low_vram=True, model_root=model_root)
    cfg.num_steps = FORMAL_STEPS
    cfg.use_eot = method == "void_guard"
    cfg.face_gamma = 0.7
    cfg.lambda_id = FORMAL_LAMBDA_ID
    cfg.extra.update(
        combined_id=True,
        face_policy="both",
        face_priority=True,
        # light 额外满足文档中的 >34 dB 目标。LPIPS 在最终 PNG 上统一算一次。
        quality_floor=[34.1, q.FLOOR[1]] if mode == "light" else list(q.FLOOR),
        record_grad_norms=False,
        compute_lpips=False,
    )
    if not (
        cfg.seed == 42
        and cfg.use_id_loss
        and cfg.use_face_aware_mask
        and cfg.eot_samples == 2
        and (cfg.lambda_eua, cfg.lambda_gsc) == (10, 1)
    ):
        raise ValueError("Unexpected identity, mask or loss configuration")
    return cfg


def preflight(clean):
    protocol = load_yaml("configs/eval_protocol.yaml")
    manifest = json.loads((clean / "manifest.json").read_text(encoding="utf-8-sig"))
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    if (
        protocol["image_size"] != 512
        or protocol["seed"] != 42
        or manifest["image_size"] != 512
        or sorted(r["relative_path"] for r in manifest["records"]) != KEYS
    ):
        raise ValueError("Expected the 36-image, 512px evaluation protocol")
    for key in KEYS:
        face = FaceBoxMeta(**cache[key])
        if not (face.face_detected and face.bbox_xyxy and len(face.landmarks_5pt) == 5):
            raise ValueError("Invalid face cache: " + key)
        read(clean / key)
    return cache


def _paths(root, method, mode, key):
    path = build_protected_path(root, method, mode, *key.split("/"))
    return (
        path,
        path.with_name(path.stem + "_diff10x.png"),
        path.with_name(path.stem + "_meta.json"),
    )


def _validate(meta, method, cfg, signature):
    m = meta["metrics"]
    floor = cfg.extra["quality_floor"]
    if not (
        cfg.num_steps == FORMAL_STEPS
        and meta["method"] == method
        and meta["mode"] == cfg.mode
        and meta["config"] == cfg.to_dict()
        and meta["input_sha256"] == signature
        and meta["id_active"]
        and meta["face_detected"]
        and meta["eot_active"] == cfg.use_eot
        and meta["normalize_loss_terms"]
        and 1 <= meta["snapshot_step"] <= cfg.num_steps
        and 0 <= meta["quality_projections"] <= cfg.num_steps
        and all(
            math.isfinite(m[k]) for k in ("psnr", "ssim", "lpips", "linf_actual", "elapsed_sec")
        )
        and m["psnr"] >= floor[0]
        and m["ssim"] >= floor[1]
        and 0 < m["linf_actual"] <= cfg.eps + 1e-6
        and m["elapsed_sec"] > 0
    ):
        raise ValueError("Wrong configuration, inactive branch or invalid image quality")


def _read_complete(paths, method, cfg, signature):
    image, diff, record = paths
    meta = json.loads(record.read_text(encoding="utf8"))
    _validate(meta, method, cfg, signature)
    if meta["png_sha256"] != q._digest(image) or meta["diff_sha256"] != q._digest(diff):
        raise ValueError("Output hash mismatch: " + str(image))
    return meta["metrics"]


def _save(paths, original, protected, info, method, cfg, signature):
    image, diff, record = paths
    metrics = _visual(original, protected, True)
    meta = dict(
        info,
        method=method,
        input_sha256=signature,
        metrics=dict(metrics, elapsed_sec=info["metrics"]["elapsed_sec"]),
    )
    _validate(meta, method, cfg, signature)
    image.parent.mkdir(exist_ok=True, parents=True)
    for path, pixels in ((image, protected), (diff, make_perturbation_vis(original, protected))):
        tmp = path.with_suffix(".png.tmp")
        pixels.save(tmp, format="PNG")
        tmp.replace(path)
    meta.update(png_sha256=q._digest(image), diff_sha256=q._digest(diff))
    tmp = record.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(record)
    return meta["metrics"]


def _reuse(folder, key, cfg, signature):
    # _trajectory 已在写记录前验证最终发布图与算法返回值一致，且 ID、EoT、归一化均启用。
    if cfg.num_steps != FORMAL_STEPS or cfg.mode != "balanced" or not cfg.use_eot:
        raise ValueError("Only the final balanced trajectory can be reused")
    point = q._load(folder, key, cfg, signature, final_only=True)[0]
    image = read(folder / q.label(cfg.lambda_id, cfg.num_steps) / key)
    info = {
        "mode": cfg.mode,
        "config": cfg.to_dict(),
        "face_detected": True,
        "id_active": True,
        "eot_active": True,
        "normalize_loss_terms": True,
        "snapshot_step": point["snapshot"],
        "quality_projections": point["projections"],
        "source": "step_compare_final",
        "metrics": {"elapsed_sec": point["elapsed_sec"]},
    }
    return image, info


def _progress(label, steps):
    def log(step, snapshot, tensor, projections):
        if step == 1 or step % 30 == 0:
            print(f"{label} {step}/{steps} TPOS={snapshot}", flush=True)

    return log


def run(clean, root, model_root, *, stage, reuse=None):
    if stage not in ("check", "run", "verify"):
        raise ValueError(stage)
    cache = preflight(clean)
    if stage == "run" and SocialEoTTransform is None:
        raise RuntimeError("Module C SocialEoTTransform required; refusing identity fallback")
    guard = None
    summary = []
    # 先按每人第一张、第二张的顺序产出，便于 C 提前跑单图实验。
    ordered = sorted(KEYS, key=lambda k: (k.split("/")[1], k))
    for method, mode in JOBS:
        cfg = formal_config(method, mode, model_root)
        print(
            f"{method}/{mode}: {cfg.num_steps} steps, eps={round(cfg.eps * 255)}/255, "
            f"ID={cfg.lambda_id}, EoT={cfg.use_eot}, floor={cfg.extra['quality_floor']}",
            flush=True,
        )
        rows = []
        ready = set()
        if reuse is not None and (method, mode) == JOBS[0]:
            ready = {
                key
                for key in VALIDATION
                if (reuse / f"w{cfg.lambda_id}" / Path(key).with_suffix(".json")).is_file()
            }
        for key in sorted(ordered, key=lambda k: k not in ready):
            signature = _input_signature(clean / key, cache[key])
            paths = _paths(root, method, mode, key)
            if paths[-1].exists() or stage == "verify":
                metrics = _read_complete(paths, method, cfg, signature)
            elif stage == "check":
                continue
            else:
                original = read(clean / key)
                if key in ready:
                    protected, info = _reuse(reuse, key, cfg, signature)
                else:
                    if guard is None:
                        guard = VoidGuardDefense("cuda")

                    result = guard._protect(
                        original,
                        cfg,
                        FaceBoxMeta(**cache[key]),
                        on_step=_progress(f"{method}/{mode} {key}", cfg.num_steps),
                    )
                    protected, info = (
                        result.protected_image,
                        dict(result.meta, metrics=result.metrics),
                    )
                metrics = _save(paths, original, protected, info, method, cfg, signature)
                print(f"{len(rows) + 1}/{len(KEYS)} {method}/{mode} {key}: {metrics}", flush=True)
            rows.append(metrics)
        print(f"Verified {len(rows)}/{len(KEYS)} {method}/{mode}", flush=True)
        if stage != "check":
            summary.append(
                dict(
                    method=method,
                    mode=mode,
                    n_images=len(rows),
                    steps=cfg.num_steps,
                    lambda_id=cfg.lambda_id,
                    eps_255=round(255 * cfg.eps),
                    **{k: mean(m[k] for m in rows) for k in rows[0]},
                )
            )
    if summary:
        _write_csv(summary, root / "metrics/b_formal_300.csv")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run", "verify"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--model-root", type=Path, default=q.MODEL_ROOT)
    parser.add_argument(
        "--reuse-comparison", type=Path, help="只复用已校验的同配置 300 步终点，其余从头运行"
    )
    args = parser.parse_args()
    run(
        args.input_dir,
        args.output_root,
        args.model_root,
        stage=args.stage,
        reuse=args.reuse_comparison,
    )
