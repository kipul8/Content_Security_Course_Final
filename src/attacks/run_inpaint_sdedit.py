"""SD1.5 图生图，cfg.extra['mask_image'] 非空时进行局部重绘。"""

from __future__ import annotations

from PIL import Image

from src.attacks.base import AttackConfig, BaseAttackRunner
from src.attacks.c_runtime import SD15, generate, model_dtype


class InpaintSDEditRunner(BaseAttackRunner):
    attack_name = "inpaint_sdedit"

    def __init__(self, device: str = "cuda", model_id: str = SD15) -> None:
        self.device, self.model_id = device, model_id
        self._pipe = None
        self._key = None

    def _pipeline(self, cfg, masked):
        from diffusers import (
            StableDiffusionImg2ImgPipeline,
            StableDiffusionInpaintPipeline,
        )

        dtype = model_dtype(self.device, cfg)
        model = cfg.extra.get("inpaint_model_id", self.model_id) if masked else self.model_id
        key = (model, dtype, masked)
        if self._key != key:
            self._pipe = None
            self._key = None
            cls = StableDiffusionInpaintPipeline if masked else StableDiffusionImg2ImgPipeline
            # SD1.5 普通 4 通道 UNet 也支持 Diffusers 的掩膜混合模式。
            self._pipe = cls.from_pretrained(model, torch_dtype=dtype).to(self.device)
            self._key = key
        return self._pipe

    def run(self, input_images: list[Image.Image], cfg: AttackConfig) -> list[Image.Image]:
        if not input_images:
            raise ValueError("Expected a source image")
        image = input_images[0].convert("RGB")
        mask = cfg.extra.get("mask_image")
        kwargs = {}
        if mask is not None:
            if mask.size != image.size:
                raise ValueError("Mask must match the input size")
            kwargs.update(mask_image=mask.convert("L"), width=image.width, height=image.height)
        return generate(
            self._pipeline(cfg, mask is not None), cfg, image=image, strength=cfg.strength, **kwargs
        )
