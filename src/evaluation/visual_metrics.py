"""保护前后图像保真度，使用 RGB、data_range=1、AlexNet LPIPS。"""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from src.evaluation.base import VisualMetrics
from src.evaluation.c_io import images, read_json, read_rgb, write_table


@lru_cache(maxsize=1)
def _lpips():
    import lpips

    return lpips.LPIPS(net="alex").eval().to("cuda" if torch.cuda.is_available() else "cpu")


def compute_visual_metrics(
    clean_image: Image.Image, protected_image: Image.Image, lpips_net=None
) -> VisualMetrics:
    if clean_image.size != protected_image.size:
        raise ValueError("Clean and protected image sizes differ")
    a, b = [
        np.asarray(im.convert("RGB"), dtype=np.float32) / 255
        for im in (clean_image, protected_image)
    ]
    mse = float(np.mean((a - b) ** 2, dtype=np.float64))
    psnr = -10 * math.log10(mse) if mse else math.inf
    ssim = float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))
    net = _lpips() if lpips_net is None else lpips_net
    param = next(net.parameters(), None) if hasattr(net, "parameters") else None
    with torch.inference_mode():
        tensors = [
            torch.from_numpy(arr)
            .permute(2, 0, 1)[None]
            .to(device=param.device if param is not None else "cpu")
            * 2
            - 1
            for arr in (a, b)
        ]
        distance = float(net(*tensors).mean().item())
    return VisualMetrics(psnr, ssim, distance)


def evaluate_visual_dir(
    clean_dir: str | Path,
    protected_root: str | Path,
    out_csv: str | Path = "outputs/metrics/visual_metrics.csv",
) -> Path:
    """按键续算。elapsed_sec 取加盾元数据，缺失时留空，避免误填评测时间。"""
    root, output = Path(protected_root), Path(out_csv)
    files = images(root, depth=3)
    if not files:
        raise FileNotFoundError(f"No protected images in {root}")
    existing = {}
    previous_time = output.stat().st_mtime_ns if output.exists() else 0
    if output.exists():
        with output.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing[tuple(row[k] for k in ("method", "mode", "identity_id", "img_name"))] = row
    rows = []
    for path in files:
        key = path.relative_to(root).parts
        method, mode, identity, img_name = key
        clean = Path(clean_dir) / identity / img_name
        meta = path.with_name(path.stem + "_meta.json")
        if (
            key in existing
            and max(p.stat().st_mtime_ns for p in (path, clean, meta) if p.exists())
            <= previous_time
            and clean.is_file()
        ):
            rows.append(existing[key])
            continue
        metrics = compute_visual_metrics(read_rgb(clean), read_rgb(path))
        info = read_json(meta) if meta.is_file() else {}
        elapsed = info.get("metrics", info).get("elapsed_sec")
        rows.append(
            dict(
                method=method,
                mode=mode,
                identity_id=identity,
                img_name=img_name,
                **metrics.to_dict(),
                elapsed_sec=None if elapsed is None else float(elapsed),
            )
        )
        # 仅落盘已验证的前缀，避免中断后旧行获得本次运行的时间戳。
        write_table(output, "visual_metrics", rows)
    return write_table(output, "visual_metrics", rows)
