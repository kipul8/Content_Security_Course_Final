"""黑盒人脸评估及按攻击、信道、方法、档位分组的统计。"""

from __future__ import annotations

import re
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from src.attacks.c_runtime import FACE_DET_SIZE, embedding, face_app
from src.evaluation.c_io import images, read_json, read_rgb, write_json, write_table


def _sim(ref, generated):
    return float(np.clip(np.dot(ref, generated), -1, 1))


def compute_ism(clean_image: Image.Image, generated_image: Image.Image, app=None) -> float | None:
    app = face_app() if app is None else app
    ref = embedding(clean_image, app)
    if ref is None:
        raise ValueError("No face in clean reference")
    vec = embedding(generated_image, app)
    return None if vec is None else _sim(ref, vec)


def compute_fdfr(generated_images: list[Image.Image], app=None) -> float:
    if not generated_images:
        raise ValueError("FDFR requires generated images")
    app = face_app() if app is None else app
    return fmean(embedding(image, app) is None for image in generated_images)


@lru_cache(maxsize=1)
def _fid_model(device):
    from cleanfid.fid import build_feature_extractor

    return build_feature_extractor("clean", device)


def compute_fid(clean_dir: str | Path, generated_dir: str | Path) -> float:
    from cleanfid import fid

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return float(
        fid.compute_fid(
            str(clean_dir),
            str(generated_dir),
            mode="clean",
            device=device,
            custom_feat_extractor=_fid_model(device),
            num_workers=0,
            batch_size=8,
            verbose=False,
        )
    )


def compute_brisque(generated_images: list[Image.Image]) -> float:
    from piq import brisque

    if not generated_images:
        raise ValueError("BRISQUE requires generated images")
    valid = []
    with torch.inference_mode():
        for image in generated_images:
            arr = np.asarray(image.convert("RGB"))
            if np.all(arr == arr[0, 0]):
                continue
            x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float() / 255
            try:
                score = float(brisque(x, data_range=1.0, reduction="mean").item())
            except AssertionError as exc:
                # piq 对无方差或缺少正负样本的 MSCN 特征会抛断言。
                if not str(exc).startswith(
                    (
                        "Expected image with non zero variance",
                        "Expected input tensor (pairwise products",
                        "Expected non-zero left and right variances",
                    )
                ):
                    raise
                continue
            if np.isfinite(score):
                valid.append(score)
    # 公开接口仍返回 float。分组汇总时将全无效的值写作 JSON null 和 CSV 空格。
    return fmean(valid) if valid else float("nan")


OUTPUT_PATTERN = re.compile(r"(?:(img_\d{2})_p\d+|sample_p\d+_s\d+)\.png")


def attack_groups(root):
    """只识别 5.1 中的生成图，不会把 LoRA 权重、可视化图读入。"""
    groups = defaultdict(list)
    # 跳过权重树，包括其中的临时状态和调试图。
    for folder in sorted(Path(root).glob("*/*/*/*/id_??")):
        key = folder.relative_to(root).parts[:4]
        if key[0] == "lora_weights" or not folder.is_dir():
            continue
        pending = next(folder.glob("*_pending.json"), None)
        if pending is not None:
            raise RuntimeError(f"Resume interrupted generation before scoring: {pending}")
        records = {p.stem.removesuffix("_run"): read_json(p) for p in folder.glob("*_run.json")}
        if any(r.get("skipped") for r in records.values()):
            groups.setdefault(key, [])  # 整组跳过也保留 num_images=0
        for p in sorted(folder.glob("*.png")):
            match = OUTPUT_PATTERN.fullmatch(p.name)
            if not match:
                continue
            record = records.get(match.group(1) or "sample")
            if record is not None:
                idx = int(re.search(r"_p(\d+)", p.name).group(1))
                if str(idx) in record.get("skipped", {}) or idx >= len(record["attack"]["prompts"]):
                    continue
            groups[key].append(p)
    if not groups:
        raise FileNotFoundError(f"No generated images in {root}")
    return groups


def _subset_fid(refs, files):
    # clean-fid 按目录读取；临时目录中只放参与本组的图，避免热力图或其他身份混入。
    if min(len(refs), len(files)) < 2:
        return None
    with TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "ref", Path(tmp) / "gen"
        for folder, paths in ((a, sorted(refs)), (b, files)):
            folder.mkdir()
            for i, src in enumerate(paths):
                dest = folder / f"{i}.png"
                try:
                    dest.hardlink_to(src)
                except OSError:
                    shutil.copyfile(src, dest)
        return compute_fid(a, b)


def _score_group(files, clean, app):
    references = {}
    isms, quality = [], []
    failed = 0
    for path in files:
        identity = path.parent.name
        stem = OUTPUT_PATTERN.fullmatch(path.name).group(1)
        # LoRA 没有单一来源，取同一 ID 全部清晰参考的平均余弦相似度。
        refs = [clean / identity / (stem + ".png")] if stem else images(clean / identity, depth=0)
        if not refs:
            raise FileNotFoundError(clean / identity)
        for p in refs:
            if p not in references:
                references[p] = embedding(read_rgb(p), app)
                if references[p] is None:
                    raise ValueError(f"No face in reference {p}")
        image = read_rgb(path)
        vector = embedding(image, app)
        if vector is None:
            failed += 1
        else:
            isms.append(fmean(_sim(references[p], vector) for p in refs))
        score = compute_brisque([image])
        if np.isfinite(score):
            quality.append(score)
    return {
        "num_images": len(files),
        "fdfr": failed / len(files),
        "ism_mean": fmean(isms) if isms else None,
        "fid": _subset_fid(references, files),
        "brisque": fmean(quality) if quality else None,
        "brisque_invalid": len(files) - len(quality),
    }


def evaluate_attack_dir(
    clean_dir: str | Path,
    attacks_root: str | Path,
    out_csv: str | Path = "outputs/metrics/attack_main.csv",
) -> Path:
    clean, root = Path(clean_dir), Path(attacks_root)
    groups = attack_groups(root)
    refs = images(clean, 1)
    if not refs:
        raise FileNotFoundError(clean)
    rows = []
    for key, files in groups.items():
        cache = root.joinpath(*key, "_scores.json")
        stamp = [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in refs + files]
        record = read_json(cache) if cache.is_file() else {}
        if record.get("inputs") != stamp or record.get("face_det_size") != FACE_DET_SIZE:
            if files:
                scores = _score_group(files, clean, face_app())
            else:
                scores = {
                    "num_images": 0,
                    "fdfr": None,
                    "ism_mean": None,
                    "fid": None,
                    "brisque": None,
                }
            record = {"inputs": stamp, "scores": scores, "face_det_size": FACE_DET_SIZE}
            write_json(record, cache)
        attack, channel, method, mode = key
        rows.append(
            dict(attack_type=attack, channel=channel, method=method, mode=mode, **record["scores"])
        )
    return write_table(out_csv, "attack_main", rows)
