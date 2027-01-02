"""B 的三代理权重准备。运行 python -m src.defenses.guard_weights --all。

仅下载到本地，不再分发权重。IR-SE50 架构来自 TreB1eN/InsightFace_Pytorch；
镜像的 LFS 摘要可在 https://huggingface.co/sachi1/PreciseControl/raw/main/model_ir_se50.pth 核对。
"""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Asset:
    relative: str
    variable: str
    size: int
    sha256: str
    urls: tuple[str, ...]


ASSETS = {
    "ir_se50_arcface": Asset(
        "ir_se50/model_ir_se50.pth",
        "VOID_IRSE50_WEIGHTS",
        175367323,
        "a035c768259b98ab1ce0e646312f48b9e1e218197a0f80ac6765e88f8b6ddf28",
        (
            "https://github.com/OpenTalker/StyleHEAT/releases/download/styleheat/model_ir_se50.pth",
            "https://huggingface.co/sachi1/PreciseControl/resolve/main/model_ir_se50.pth",
        ),
    ),
    "facenet_vggface2": Asset(
        "facenet/20180402-114759-vggface2.pt",
        "VOID_FACENET_WEIGHTS",
        111898327,
        "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b",
        (
            "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
            "https://huggingface.co/Josie1204/facenet/resolve/dc605247794fd72d53b09cc81fb0a1032cefcc32/20180402-114759-vggface2.pt",
        ),
    ),
    "clip_vit_b32": Asset(
        "clip-vit-base-patch32/pytorch_model.bin",
        "VOID_CLIP_WEIGHTS",
        605247071,
        "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
        (
            "https://huggingface.co/openai/clip-vit-base-patch32/resolve/25b80ac580d314664a6726856f47e1fc8287e42d/pytorch_model.bin",
        ),
    ),
}


def weight_path(name, root="weights"):
    asset = ASSETS[name]
    if os.getenv(asset.variable):
        return Path(os.environ[asset.variable]).expanduser()
    dst = Path(root) / asset.relative
    old = Path(root) / "model_ir_se50.pth"
    return old if name == "ir_se50_arcface" and not dst.exists() and old.is_file() else dst


def verify(path, asset):
    if path.stat().st_size != asset.size:
        raise ValueError(f"{path}: expected {asset.size} bytes, found {path.stat().st_size}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != asset.sha256:
        raise ValueError(f"{path}: SHA-256 mismatch; expected {asset.sha256}")


def _download(url, path, size):
    """网络中断时从已写入的字节续传；不支持 Range 的源则重新开始。"""
    import requests

    offset = path.stat().st_size if path.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, stream=True, timeout=(15, 60), headers=headers) as response:
        response.raise_for_status()
        if not response.url.startswith("https://"):
            raise ValueError("Refusing non-HTTPS download")
        if response.status_code == 206:
            if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                raise ValueError("Unexpected Content-Range")
        else:
            offset = 0
        with path.open("ab" if offset else "wb") as f:
            for chunk in response.iter_content(256 * 1024):
                offset += len(chunk)
                if offset > size:
                    raise ValueError("Unexpected file size")
                f.write(chunk)


def ensure(name, root="weights", *, offline=False):
    """已有文件不覆盖；未校验的 .part 仅用于续传，绝不加载。"""
    asset = ASSETS[name]
    dst = weight_path(name, root)
    if dst.exists() or offline:
        verify(dst, asset)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    errors = []
    for url in asset.urls * 3:
        host = url.split("/")[2]
        print(f"{name}: {host} ({asset.size / 1e6:.1f} MB)", flush=True)
        try:
            if not tmp.exists() or tmp.stat().st_size < asset.size:
                _download(url, tmp, asset.size)
            verify(tmp, asset)
        except (OSError, ValueError) as exc:
            if tmp.exists() and tmp.stat().st_size >= asset.size:
                tmp.unlink()
            errors.append(f"{host}: {type(exc).__name__} {exc if isinstance(exc, ValueError) else ''}")
            continue
        tmp.replace(dst)
        return dst
    raise RuntimeError(f"{name}: {errors}; put verified file in {dst} and retry")


def prepare(root="weights", *, all_proxies=False, offline=False):
    import torch

    from src.defenses.id_loss import _load_proxy

    for name in ASSETS if all_proxies else ["ir_se50_arcface"]:
        path = ensure(name, root, offline=offline)
        model = _load_proxy(name, {"weights_path": str(path)}).eval().requires_grad_(False)
        with torch.no_grad():
            size = {"ir_se50_arcface": 112, "facenet_vggface2": 160, "clip_vit_b32": 224}[name]
            vec = model(torch.zeros(1, 3, size, size))
            if name == "clip_vit_b32":
                vec = vec.image_embeds
            if vec.shape != (1, 512) or not vec.isfinite().all() or vec.norm() == 0:
                raise ValueError(f"{name}: invalid embedding")
        del model
        os.environ[ASSETS[name].variable] = str(path.resolve())
        print(f"{name}: SHA-256, strict state_dict and embedding OK: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="weights")
    parser.add_argument("--all", action="store_true", help="包括 FaceNet 和 CLIP")
    parser.add_argument("--offline", action="store_true", help="仅校验本地已有文件")
    args = parser.parse_args()
    prepare(args.root, all_proxies=args.all, offline=args.offline)
