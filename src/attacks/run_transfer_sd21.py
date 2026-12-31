"""SD 2.1 跨底模黑盒迁移编辑攻击。

对应任务：工作文档.md T3.1b（模块 D）。
VOID / VOID-Guard 的代理模型是 SD v1.5；本脚本把保护图直接送入
`stabilityai/stable-diffusion-2-1-base` 做图生图编辑，验证防御是否能迁移到未见底模。

`run()` 约定：取 input_images[0] 作为源图，按 cfg.prompts 逐条生成，
返回长度等于 len(cfg.prompts) 的图像列表。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

from PIL import Image

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.attacks.base import AttackConfig, BaseAttackRunner
from src.attacks.d_runtime import (
    SD21_ID,
    apply_social_channel,
    attack_output_dir,
    build_attack_config,
    clear_cuda_cache,
    default_mode_for_method,
    disable_safety_checker,
    list_identity_images,
    load_pretrained_pipeline,
    load_protocol,
    load_rgb,
    model_dtype,
    protected_image_dir,
    resolve_device,
    save_png,
    write_json,
)
from src.common.io_utils import set_seed


class SD21TransferRunner(BaseAttackRunner):
    """在 SD 2.1 上对单张发布图执行黑盒 SDEdit / 局部重绘。"""

    attack_name: str = "transfer_blackbox"

    def __init__(
        self,
        device: str = "cuda",
        model_id: str = SD21_ID,
        generator: Callable[..., list[Image.Image]] | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model_id = model_id
        self._generator = generator
        self._pipe: Any | None = None
        self._pipe_key: tuple[Any, ...] | None = None
        self._masked: bool | None = None

    def run(self, input_images: list[Image.Image], cfg: AttackConfig) -> list[Image.Image]:
        if not input_images:
            raise ValueError("SD2.1 transfer requires a source image")
        if not cfg.prompts:
            raise ValueError("SD2.1 transfer requires prompts")
        image = input_images[0].convert("RGB")
        if image.size != (512, 512):
            image = image.resize((512, 512), Image.Resampling.BICUBIC)
        if self._generator is not None:
            outputs = list(self._generator(image, cfg))
        else:
            outputs = self._generate(image, cfg)
        if len(outputs) != len(cfg.prompts):
            raise RuntimeError(
                f"Transfer runner must return {len(cfg.prompts)} images, got {len(outputs)}"
            )
        return [im.convert("RGB") for im in outputs]

    def _generate(self, image: Image.Image, cfg: AttackConfig) -> list[Image.Image]:
        import torch

        set_seed(int(cfg.seed))
        mask = cfg.extra.get("mask_image")
        pipe = self._pipeline(cfg, masked=mask is not None)
        results: list[Image.Image] = []
        kwargs: dict[str, Any] = {
            "image": image,
            "strength": float(cfg.strength),
            "num_inference_steps": int(cfg.num_inference_steps),
            "guidance_scale": float(cfg.guidance_scale),
        }
        if mask is not None:
            mask_image = mask.convert("L") if isinstance(mask, Image.Image) else mask
            if getattr(mask_image, "size", image.size) != image.size:
                raise ValueError("Mask must match the input size")
            kwargs["mask_image"] = mask_image
            kwargs["width"] = image.width
            kwargs["height"] = image.height
        with torch.inference_mode():
            for idx, prompt in enumerate(cfg.prompts):
                generator = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + idx)
                output = pipe(prompt=prompt, generator=generator, **kwargs).images[0]
                results.append(output.convert("RGB"))
        clear_cuda_cache()
        return results

    def _pipeline(self, cfg: AttackConfig, masked: bool) -> Any:
        from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline

        dtype = model_dtype(self.device, cfg)
        model_id = str(cfg.extra.get("model_id", self.model_id))
        key = (model_id, str(dtype), self.device, masked)
        if self._pipe is not None and self._pipe_key == key:
            return self._pipe
        cls = StableDiffusionInpaintPipeline if masked else StableDiffusionImg2ImgPipeline
        load_kwargs = disable_safety_checker({"torch_dtype": dtype})
        pipe = load_pretrained_pipeline(cls, model_id, load_kwargs)
        pipe = pipe.to(self.device)
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        self._pipe_key = key
        self._masked = masked
        return pipe


def _source_path(
    identity_id: str,
    img_name: str,
    method: str,
    mode: str,
    clean_dir: Path,
    output_root: Path,
) -> Path:
    if method == "clean":
        return Path(clean_dir) / identity_id / img_name
    return protected_image_dir(output_root, method, mode, identity_id) / img_name


def run_transfer_batch(
    clean_dir: str | Path = "data/clean_faces",
    output_root: str | Path = "outputs",
    method: str = "clean",
    mode: str | None = None,
    channel: str = "clean",
    identity_id: str | None = None,
    protocol_path: str | Path | None = None,
    skip_existing: bool = True,
    device: str | None = None,
    runner: SD21TransferRunner | None = None,
    max_images_per_id: int | None = None,
) -> list[Path]:
    """按图像批量执行 SD2.1 迁移编辑，支持断点续跑。"""
    protocol = load_protocol(protocol_path)
    mode = default_mode_for_method(method, mode)
    cfg = build_attack_config("transfer_blackbox", protocol)
    runner = runner or SD21TransferRunner(
        device=resolve_device(device),
        model_id=str(cfg.extra.get("model_id", SD21_ID)),
    )
    items = list_identity_images(clean_dir, identity_id)
    if max_images_per_id is not None:
        grouped: dict[str, int] = {}
        filtered: list[tuple[str, Path]] = []
        for iid, path in items:
            grouped[iid] = grouped.get(iid, 0) + 1
            if grouped[iid] <= int(max_images_per_id):
                filtered.append((iid, path))
        items = filtered

    written: list[Path] = []
    output_root = Path(output_root)
    clean_dir = Path(clean_dir)
    for iid, clean_path in items:
        src = _source_path(iid, clean_path.name, method, mode, clean_dir, output_root)
        if not src.is_file():
            raise FileNotFoundError(src)
        out_dir = attack_output_dir(output_root, "transfer_blackbox", channel, method, mode, iid)
        expected = [out_dir / f"{clean_path.stem}_p{idx}.png" for idx in range(len(cfg.prompts))]
        if skip_existing and all(path.is_file() for path in expected):
            written.extend(expected)
            continue
        image = load_rgb(src)
        if channel != "clean":
            image = apply_social_channel(image, channel, protocol)
        generated = runner.run([image], cfg)
        for idx, out in enumerate(generated):
            written.append(save_png(out, out_dir / f"{clean_path.stem}_p{idx}.png"))
        write_json(
            {
                "attack_type": "transfer_blackbox",
                "channel": channel,
                "method": method,
                "mode": mode,
                "identity_id": iid,
                "img_name": clean_path.name,
                "prompts": cfg.prompts,
                "model_id": cfg.extra.get("model_id", SD21_ID),
            },
            out_dir / f"{clean_path.stem}_run.json",
        )
    return written


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module D: SD2.1 black-box transfer attack.")
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--method", default="clean")
    parser.add_argument("--mode", default=None)
    parser.add_argument("--channel", default="clean")
    parser.add_argument("--identity-id", default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-images-per-id", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run_transfer_batch(
        clean_dir=args.clean_dir,
        output_root=args.output_root,
        method=args.method,
        mode=args.mode,
        channel=args.channel,
        identity_id=args.identity_id,
        protocol_path=args.protocol,
        skip_existing=(not args.overwrite) and args.skip_existing,
        device=args.device,
        max_images_per_id=args.max_images_per_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
