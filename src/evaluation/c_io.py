"""C 的批处理共用 I/O，临时文件与目标同盘，完成后原子替换。"""

from __future__ import annotations

import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

HEADERS = {
    "visual_metrics": "method,mode,identity_id,img_name,psnr,ssim,lpips,elapsed_sec",
    "attack_main": "attack_type,channel,method,mode,num_images,fdfr,ism_mean,fid,brisque",
    "social_robustness": "attack_type,channel,jpeg_q,method,mode,fdfr,ism_mean,fid,brisque",
    "ablation_tradeoff": "attack_type,channel,method,mode,eps,use_id_loss,use_eot,psnr,ssim,lpips,fdfr,ism_mean,fid,brisque",
}


def images(root: Path, depth: int):
    # 排除 _diff10x.png、已有攻击结果以及非数据目录
    if depth == 0:
        return sorted(root.glob("img_[0-9][0-9].png"))
    pattern = "*/" * (depth - 1) + "id_[0-9][0-9]/img_[0-9][0-9].png"
    return sorted(root.glob(pattern))


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


@contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_png(image, path):
    with atomic_file(path) as tmp:
        image.save(tmp, "PNG")


def write_json(data, path):
    with atomic_file(path) as tmp:
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_table(path, table, rows):
    fields = HEADERS[table].split(",")
    with atomic_file(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{row[k]:.4f}" if isinstance(row[k], float) else row[k] for k in fields}
            )
    return Path(path)
