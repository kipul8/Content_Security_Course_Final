"""固定信道评测。运行 python -m src.evaluation.social_purify --help。"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from src.common.io_utils import load_yaml
from src.evaluation.base import BaseSocialChannel
from src.evaluation.c_io import images, read_rgb, save_png

PROTOCOL = Path(__file__).resolve().parents[2] / "configs/eval_protocol.yaml"


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be in [1,100]")
    with BytesIO() as buffer:
        image.convert("RGB").save(buffer, format="JPEG", quality=quality, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def _transform(image, cfg):
    kind = cfg["type"]
    if kind == "identity":
        return image.copy()
    if kind == "jpeg":
        return jpeg_roundtrip(image, cfg["quality"])
    if kind == "resize":
        size = tuple(max(1, round(d * cfg["scale"])) for d in image.size)
        return image.resize(size, Image.Resampling.BILINEAR).resize(
            image.size, Image.Resampling.BILINEAR
        )
    if kind == "gaussian_blur":
        sigma, size = cfg["sigma"], cfg["kernel_size"]
        if size not in (3, 5) or sigma <= 0:
            raise ValueError("Expected positive sigma and 3x3 or 5x5 kernel")
        r = size // 2
        k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma**2))
        weights = np.outer(k, k)
        padded = Image.fromarray(
            np.pad(np.asarray(image), ((r, r), (r, r), (0, 0)), mode="reflect")
        )
        blurred = padded.filter(ImageFilter.Kernel((size, size), weights.ravel().tolist()))
        return blurred.crop((r, r, r + image.width, r + image.height))
    if kind == "combo":
        for step in cfg["steps"]:
            image = _transform(image, step)
        return image
    raise ValueError(f"Unknown channel type {kind}")


class SocialChannel(BaseSocialChannel):
    def __init__(self, channel_name: str, channel_cfg: dict) -> None:
        self.channel_name = channel_name
        self.cfg = channel_cfg

    def apply(self, image: Image.Image, **kwargs) -> Image.Image:
        return _transform(image.convert("RGB"), {**self.cfg, **kwargs})


def build_social_channel(channel_name: str, protocol_cfg: dict | None = None) -> BaseSocialChannel:
    protocol = load_yaml(PROTOCOL) if protocol_cfg is None else protocol_cfg
    return SocialChannel(channel_name, protocol["social_channels"][channel_name])


def purify_dir(input_root, output_root, protocol, channels, skip_existing=True):
    files = list(images(Path(input_root), depth=3))
    if not files:
        raise FileNotFoundError(f"No protected images in {input_root}")
    for name in channels:
        transform = build_social_channel(name, protocol)
        for src in files:
            dst = Path(output_root) / name / src.relative_to(input_root)
            if not (skip_existing and dst.is_file()):
                save_png(transform.apply(read_rgb(src)), dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", default="outputs/protected")
    parser.add_argument("--output-root", default="outputs/purified")
    parser.add_argument("--protocol", default=PROTOCOL)
    parser.add_argument("--channels", nargs="+")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    protocol = load_yaml(args.protocol)
    purify_dir(
        args.input_root,
        args.output_root,
        protocol,
        args.channels or protocol["social_channels"],
        args.skip_existing,
    )
