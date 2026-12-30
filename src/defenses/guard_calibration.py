"""B 联合标定：两张开发图的第二步有效梯度，不使用黑盒分数选权重。"""

import json
import math
from copy import deepcopy
from statistics import median

from src.common.face_align import FaceBoxMeta
from src.defenses.guard_experiment import PAIR, read
from src.defenses.void_guard import SocialEoTTransform, VoidGuardDefense


def candidate_weights(norms, cfg):
    if len(norms) != len(PAIR) or any(
        len(row) != 3 or not all(math.isfinite(x) and x > 1e-8 for x in row) for row in norms
    ):
        raise ValueError("Expected finite, positive second-step gradients on both images")
    _, gsc, identity = map(median, zip(*norms))
    return [cfg.lambda_eua, cfg.lambda_gsc, cfg.lambda_gsc * gsc / identity]


def calibration_config(cfg):
    cfg = deepcopy(cfg)
    cfg.num_steps = 2
    cfg.extra["compute_lpips"] = False
    return cfg


def check_calibration(path, cfg):
    record = json.loads(path.read_text(encoding="utf8"))
    if record.get("config") != calibration_config(cfg).to_dict():
        raise ValueError("Model, policy or calibration settings changed; recalibrate first")
    if candidate_weights(record["grad_l1"], cfg) != record.get("candidate"):
        raise ValueError("Candidate does not match recorded gradients")


def calibrate(clean, out, cfg, device="cuda"):
    if SocialEoTTransform is None or not cfg.use_eot or cfg.eot_samples < 2 or not cfg.use_id_loss:
        raise ValueError("Calibration requires ID and at least two real EoT views")
    cfg = calibration_config(cfg)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8-sig"))
    defense = VoidGuardDefense(device)
    norms = []
    for key in PAIR:
        face = FaceBoxMeta(**cache[key])
        if not face.face_detected or not face.bbox_xyxy or len(face.landmarks_5pt) != 5:
            raise ValueError(f"Invalid cached face: {key}")
        image = read(clean / key)
        size = cfg.extra["surrogate"].get("image_size", 512)
        if image.size != (size, size):
            raise ValueError("Image and cached alignment resolution mismatch")
        info = defense._protect(image, cfg, face).meta
        if not all(info[k] for k in ("id_active", "eot_active", "normalize_loss_terms")):
            raise ValueError("Inactive calibration branch")
        norms.append([info["grad_l1"]["1"][k] for k in ("eua", "gsc", "id")])
    result = {"grad_l1": norms, "candidate": candidate_weights(norms, cfg), "config": cfg.to_dict()}
    out.mkdir(exist_ok=True, parents=True)
    path = out / "calibration.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)
    return result
