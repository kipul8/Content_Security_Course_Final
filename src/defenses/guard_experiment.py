"""模块 B 数据准备和双 ID 小试。所有人像和详细结果仅写入本地实验目录。"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import tempfile
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import (
    make_perturbation_vis,
    pil_to_tensor,
    set_seed,
    tensor_to_pil,
)
from src.defenses.base import ProtectorConfig
from src.defenses.face_align_impl import MTCNNFaceAligner
from src.defenses.id_loss import IDTransferDirection, MultiProxyIDLoss
from src.defenses.jnd_mask import build_face_aware_mask

KEYS = [f"id_{i:02}/img_{j:02}.png" for i in range(1, 7) for j in range(1, 7)]
PAIR = ("id_01/img_01.png", "id_02/img_01.png")
BASELINES = ("photoguard", "void")
CONFIG = "configs/void_guard_modes.yaml"


def _validate_baseline(data, name, method, mode, key):
    meta = data["meta"]
    cfg = meta["config"]
    eps = (8 if mode == "light" else 12) / 255
    if not (
        data["source_image"].replace("\\", "/").endswith("/" + key)
        and meta["method"] == method
        and cfg["mode"] == mode
        and cfg["num_steps"] == 300
        and math.isclose(cfg["eps"], eps, abs_tol=1e-8)
        and 0 <= data["metrics"]["linf_actual"] <= eps + 1e-6
        and (method != "void" or cfg["extra"]["normalize_loss_terms"] is True)
    ):
        raise ValueError(f"Unexpected baseline configuration: {name}")


def import_package(archive, destination):
    """只导入固定白名单，不解压任意路径；不覆盖本地实验或 Git 跟踪的指标。"""
    root = Path(destination)
    clean = "data/clean_faces/"
    cache = clean + "landmarks.json"
    expected = [cache, clean + "manifest.json"] + [clean + k for k in KEYS]
    for method in BASELINES:
        for mode in ("light", "balanced"):
            for k in KEYS:
                stem = f"outputs/protected/{method}/{mode}/{k[:-4]}"
                expected.extend(stem + suffix for suffix in (".png", "_diff10x.png", "_meta.json"))
    with zipfile.ZipFile(archive) as z:
        counts = Counter(z.namelist())
        for name in expected:
            if counts[name] != 1 or z.getinfo(name).file_size > 4 * 1024**2:
                raise ValueError(f"Missing, duplicate or oversized ZIP member: {name}")
        manifest = json.loads(z.read(clean + "manifest.json"))
        if (
            manifest["image_size"] != 512
            or sorted(r["relative_path"] for r in manifest["records"]) != KEYS
        ):
            raise ValueError("Expected six identities with six 512x512 images each")
        for name in expected:
            if name.endswith("_meta.json"):
                _, _, method, mode, identity, filename = name.split("/")
                key = identity + "/" + filename.removesuffix("_meta.json") + ".png"
                _validate_baseline(json.loads(z.read(name)), name, method, mode, key)
        landmarks = json.loads(z.read(cache))
        for key in KEYS:
            face = FaceBoxMeta(**landmarks[key])
            if not face.face_detected or len(face.landmarks_5pt) != 5 or not face.bbox_xyxy:
                raise ValueError(f"Invalid landmarks: {key}")
        pending = []
        for name in expected:
            path = root / name
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Unsafe destination: {path}")
            data = z.read(name)
            if name.endswith(".png"):
                with Image.open(io.BytesIO(data)) as im:
                    if im.format != "PNG" or im.size != (512, 512) or im.mode != "RGB":
                        raise ValueError(f"Expected RGB PNG 512x512: {name}")
                    im.verify()
            if path.exists():
                if path.read_bytes() != data:
                    raise FileExistsError(f"Different file exists: {path}; choose another directory")
                continue
            pending.append((name, path))
        for name, path in pending:
            path.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / "file"
                staged.write_bytes(z.read(name))
                staged.replace(path)
    return root / "data/clean_faces"


def read(path):
    with Image.open(path) as im:
        if im.size != (512, 512):
            raise ValueError(f"Expected 512x512: {path}")
        return im.convert("RGB")


def _write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preflight(clean, dev, device="cpu"):
    """无需模型权重，检查两张真实数据上的三种尺寸的对齐梯度和局部掩膜。"""
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8"))
    aligner = MTCNNFaceAligner(device)
    rows = []
    for k in PAIR:
        x = pil_to_tensor(read(clean / k), device=device).requires_grad_()
        meta = FaceBoxMeta(**cache[k])
        mask = build_face_aware_mask(x, meta)
        crops = [aligner.align_tensor(x, meta, size) for size in (112, 160, 224)]
        (grad,) = torch.autograd.grad(sum(crop.square().mean() for crop in crops), x)
        soft = float(((mask > 0) & (mask < 1)).float().mean())
        if not (grad.isfinite().all() and grad.abs().sum() > 0 and soft > 0 and mask.max() <= 1):
            raise ValueError(f"Invalid gradient/mask: {k}")
        target = dev / "preflight" / k
        target.parent.mkdir(exist_ok=True, parents=True)
        tensor_to_pil(mask.expand_as(x)).save(target)
        rows.append(
            {
                "sample": k,
                "confidence": meta.confidence,
                "mask_mean": float(mask.mean()),
                "soft_fraction": soft,
                "alignment_grad_l1": float(grad.abs().sum()),
            }
        )
    _write_csv(rows, dev / "preflight.csv")
    return rows


def id_probe(clean, dev, device="cuda", steps=300, *, use_eot=False, transfer=None, keys=PAIR):
    """只优化身份项，绝不把代理分数当作黑盒 ISM。"""
    cfg = ProtectorConfig.from_yaml(CONFIG)
    set_seed(cfg.seed)
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8"))
    if use_eot:
        from src.defenses.eot_transforms import SocialEoTTransform

    label = "id_probe_eot" if use_eot else "id_probe"
    if transfer is not None:
        label += "_transfer"
    loss = MultiProxyIDLoss(device, cfg.extra["id_proxies"])
    rows = []
    for key in keys:
        direction = IDTransferDirection(**transfer) if transfer is not None else None
        face = FaceBoxMeta(**cache[key])
        image = read(clean / key)
        x = pil_to_tensor(image, device=device)
        mask = build_face_aware_mask(x, face, cfg.jnd_top_ratio, cfg.face_gamma)
        refs = loss.encode_clean(x, face)
        if len(refs) != 3:
            raise ValueError(f"Expected three proxies: {key}")
        # 余弦在干净图处为极值。仅身份单测使用微小随机起点，联合优化仍从 0 开始。
        set_seed(cfg.seed)
        channel = SocialEoTTransform(cfg.extra["eot"], seed=cfg.seed) if use_eot else None
        delta = torch.empty_like(x).uniform_(-1 / 255, 1 / 255)
        for step in range(steps):
            delta.requires_grad_(True)
            current = (x + mask * delta).clamp(0, 1)
            views = channel.sample_batch(current, cfg.eot_samples) if channel else [current]
            similarity = torch.stack([loss(view, refs, face) for view in views]).mean()
            if direction is None:
                (grad,) = torch.autograd.grad(similarity, delta)
            else:
                (raw,) = torch.autograd.grad(similarity, current)
                (grad,) = torch.autograd.grad(current, delta, direction(raw))
            if not grad.isfinite().all() or not grad.abs().sum() > 0:
                raise FloatingPointError(f"{key}: bad ID gradient at {step}")
            delta = (delta.detach() - cfg.step_size * grad.sign()).clamp(-cfg.eps, cfg.eps)
        protected = tensor_to_pil(x + mask * delta)
        result = pil_to_tensor(protected, device=device)
        with torch.no_grad():
            before = float(loss(x, refs, face))
            after = float(loss(result, refs, face))
        a, b = [np.asarray(im, dtype=np.float32) / 255 for im in (image, protected)]
        diff = np.abs(a - b)
        if not math.isfinite(after) or diff.max() > cfg.eps + 1e-6 or after >= before:
            raise ValueError(f"{key}: no proxy improvement or budget exceeded")
        target = dev / label / key
        target.parent.mkdir(exist_ok=True, parents=True)
        protected.save(target)
        make_perturbation_vis(image, protected).save(target.with_name(target.stem + "_diff10x.png"))
        rows.append(
            {
                "sample": key,
                "steps": steps,
                "proxy_before": before,
                "proxy_after": after,
                "psnr": -10 * math.log10(float(np.mean(diff**2))),
                "ssim": float(structural_similarity(a, b, channel_axis=-1, data_range=1)),
                "linf": float(diff.max()),
            }
        )
        print(rows[-1], flush=True)
    _write_csv(rows, dev / f"{label}.csv")
    return rows


@torch.no_grad()
def alignment_stability(clean, groups, report, device="cpu", keys=PAIR):
    """只用代理验证对齐偏差：双方使用同一信道与同一偏移，不改变保护图。"""
    from src.evaluation.social_purify import build_social_channel

    cfg = ProtectorConfig.from_yaml(CONFIG)
    model = MultiProxyIDLoss(device, cfg.extra["id_proxies"])
    cache = json.loads((clean / "landmarks.json").read_text(encoding="utf-8"))
    rows = []
    for key in keys:
        face = FaceBoxMeta(**cache[key])
        for channel in ("clean", "social_combo"):
            transform = build_social_channel(channel)
            original = pil_to_tensor(transform.apply(read(clean / key)), device=device)
            copies = {
                label: pil_to_tensor(transform.apply(read(folder / key)), device=device)
                for label, folder in groups.items()
            }
            for dx, dy in ((0, 0), (-3, 0), (3, 0), (0, -3), (0, 3)):
                points = [(x + dx, y + dy) for x, y in face.landmarks_5pt]
                shifted = replace(face, landmarks_5pt=points)
                refs = model.encode_clean(original, shifted)
                for label, image in copies.items():
                    score = float(model(image, refs, shifted))
                    if not math.isfinite(score):
                        raise FloatingPointError(f"Invalid proxy score: {key} / {label}")
                    rows.append(
                        {
                            "sample": key,
                            "group": label,
                            "channel": channel,
                            "dx": dx,
                            "dy": dy,
                            "proxy": score,
                        }
                    )
    _write_csv(rows, report)
    return rows


def _buffalo(det_size):
    from insightface.app import FaceAnalysis

    # C 的 face_app 在进程内有缓存；不能改它的检测尺寸或把本诊断冒充正式攻击评测。
    root = Path("weights/insightface").resolve()
    pack = root / "models/buffalo_l"
    if pack.exists() and not all((pack / f).is_file() for f in ("det_10g.onnx", "w600k_r50.onnx")):
        raise FileNotFoundError(f"Incomplete buffalo_l: {pack}")
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(root) if pack.exists() else "~/.insightface",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def audit_detection(clean, report):
    """只在原图上检查检测覆盖率；不改变阈值，不根据处理图结果挑选分辨率。"""
    app = _buffalo(640)
    rows = []
    for key in KEYS:
        bgr = np.asarray(read(clean / key))[:, :, ::-1].copy()
        row = {"sample": key}
        for size in (640, 512, 320):
            boxes, _ = app.det_model.detect(bgr, input_size=(size, size))
            row[f"score_{size}"] = float(boxes[:, 4].max()) if len(boxes) else None
        rows.append(row)
    _write_csv(rows, report)
    return {size: sum(r[f"score_{size}"] is not None for r in rows) for size in (640, 512, 320)}


def blackbox(clean, groups, report, *, det_size=512, keys=PAIR):
    """B 的发布图诊断。只依据原图选择全组统一尺寸，不对某一种方法单独重试。"""
    from src.evaluation.defense_metrics import compute_ism
    from src.evaluation.social_purify import build_social_channel

    app = _buffalo(det_size)
    rows = []
    for channel in ["clean", "jpeg75", "social_combo"]:
        transform = build_social_channel(channel)
        for key in keys:
            original = read(clean / key)
            for name, folder in groups.items():
                score = compute_ism(original, transform.apply(read(folder / key)), app=app)
                rows.append(
                    {
                        "sample": key,
                        "group": name,
                        "channel": channel,
                        "det_size": det_size,
                        "face_detected": score is not None,
                        "ism": score,
                    }
                )
    _write_csv(rows, report)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("ContentSecurity_VOIDGuard_ModuleA_Data.zip"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--audit-detection", action="store_true", help="核对 36 张原图的 buffalo_l 检出数"
    )
    parser.add_argument("--probe", action="store_true", help="额外运行 300 步真实三代理身份验证")
    parser.add_argument(
        "--blackbox",
        action="store_true",
        help="需要 C 评测模块，独立测量 A 基线及本次 --probe 的发布图 ISM",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    clean = import_package(args.zip, args.root)
    dev = args.root / "outputs/b_dev"
    if args.probe:
        dev = dev / "probe_300"
    print(preflight(clean, dev, args.device))
    if args.probe:
        from src.defenses.guard_weights import prepare

        prepare(all_proxies=True, offline=True)
        id_probe(clean, dev, args.device)
    if args.audit_detection:
        print(audit_detection(clean, dev / "buffalo_detection.csv"))
    if args.blackbox:
        groups = {"clean": clean}
        for method in BASELINES:
            groups[method] = args.root / "outputs/protected" / method / "balanced"
        if args.probe:
            groups["id_only_300"] = dev / "id_probe"
        report = dev / ("probe_ism.csv" if args.probe else "baseline_ism.csv")
        print(blackbox(clean, groups, report))
