"""使用 Diffusers 原生 IP-Adapter-FaceID 对授权测试集做黑盒评测。"""

from __future__ import annotations

import torch
from PIL import Image

from src.attacks.base import AttackConfig, BaseAttackRunner
from src.attacks.c_runtime import (
    SD15,
    SourceFaceMissing,
    embedding,
    face_app,
    generate,
    model_dtype,
)


class FaceIDSwapRunner(BaseAttackRunner):
    attack_name = "faceid_swap"

    def __init__(self, device: str = "cuda", base_model_id: str = SD15) -> None:
        self.device, self.base_model_id = device, base_model_id
        self._pipe = self._key = None

    def _pipeline(self, cfg):
        from diffusers import StableDiffusionPipeline

        dtype = model_dtype(self.device, cfg)
        adapter = cfg.extra.get("adapter_id", "h94/IP-Adapter-FaceID")
        weight = cfg.extra.get("weight_name", "ip-adapter-faceid_sd15.bin")
        scheduler = cfg.extra.get("scheduler")
        if scheduler not in (None, "DDIM"):
            raise ValueError(f"Unsupported FaceID scheduler: {scheduler}")
        options = cfg.extra.get("scheduler_kwargs", {})
        lora = cfg.extra.get("lora_scale")
        key = (adapter, weight, dtype, scheduler, dict(options), lora)
        if self._key != key:
            self._pipe = self._key = None
            pipe = StableDiffusionPipeline.from_pretrained(self.base_model_id, torch_dtype=dtype)
            pipe.load_ip_adapter(
                adapter, subfolder="", weight_name=weight, image_encoder_folder=None
            )
            if scheduler == "DDIM":
                from diffusers import DDIMScheduler

                pipe.scheduler = DDIMScheduler(**options)
            if lora is not None:
                pipe.set_adapters(["faceid_0"], adapter_weights=[float(lora)])
            self._pipe = pipe.to(self.device)
            self._key = key
        self._pipe.set_ip_adapter_scale(cfg.extra.get("adapter_scale", 1.0))
        return self._pipe

    def run(self, input_images: list[Image.Image], cfg: AttackConfig) -> list[Image.Image]:
        if not input_images:
            raise ValueError("Expected a source image")
        app = face_app(self.device, cfg.extra.get("insightface_pack", "buffalo_l"))
        vector = embedding(input_images[0], app)
        if vector is None:
            # 输入提取失败与生成图无人脸须区分，不能用假图填充 FDFR。
            raise SourceFaceMissing("FaceID: no face detected in source image")
        emb = torch.as_tensor(
            vector, device=self.device, dtype=model_dtype(self.device, cfg)
        ).reshape(1, 1, 512)
        if cfg.guidance_scale > 1:
            emb = torch.cat([torch.zeros_like(emb), emb])
        return generate(self._pipeline(cfg), cfg, ip_adapter_image_embeds=[emb])
