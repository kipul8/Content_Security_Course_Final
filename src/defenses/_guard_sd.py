"""模块 B 的可微 SD 1.5 后端。保持 VAE 和 U-Net 输入可求导，字幕和文本只算一次。"""

from __future__ import annotations

from pathlib import Path

import torch


def configure_runtime(cfg, *, low_vram=False, model_root=None):
    """只修改本次运行的副本；本地模型目录不存在时不回退到在线模型。"""
    options = cfg.extra.setdefault("surrogate", {})
    if model_root is not None:
        root = Path(model_root).resolve()
        sd, blip = root / "sd15", root / "blip"
        for folder in (
            sd / "vae",
            sd / "unet",
            sd / "text_encoder",
            sd / "tokenizer",
            sd / "scheduler",
            blip,
        ):
            if not folder.is_dir():
                raise FileNotFoundError(folder)
        options.update(sd_model_id=str(sd), blip_model_id=str(blip))
    if low_vram:
        options["low_vram"] = True


class GuardSurrogate:
    def __init__(self, device, config):
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device = device
        self.config = config
        self.dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
            config.get("dtype", "float32")
        ]
        sd = config.get("sd_model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5")

        low_vram = config.get("low_vram", False)
        # 文本和字幕不参与图像反传，避免把这两个模型常驻显存。
        self.condition_device = "cpu" if low_vram else device

        def load(cls, subfolder, target=device):
            net = cls.from_pretrained(sd, subfolder=subfolder, torch_dtype=self.dtype)
            return net.requires_grad_(False).eval().to(target)

        self.vae = load(AutoencoderKL, "vae", self.condition_device)
        if low_vram:
            # 损失仅调用 VAE.encode，解码器和 post_quant_conv 不需要占显存。
            self.vae.encoder.to(device)
            if self.vae.quant_conv is not None:
                self.vae.quant_conv.to(device)
        self.unet = load(UNet2DConditionModel, "unet")
        if low_vram:
            # 仅重算中间激活；不减分辨率、不改变精度和条件/无条件批次。
            self.vae.enable_gradient_checkpointing()
            self.unet.enable_gradient_checkpointing()
        self.tokenizer = CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer")
        self.text = load(CLIPTextModel, "text_encoder", self.condition_device)
        self.scheduler = DDPMScheduler.from_pretrained(sd, subfolder="scheduler")
        self.timesteps = self.scheduler.config.num_train_timesteps
        self.blip = None

    @torch.no_grad()
    def prepare(self, image):
        from transformers import BlipForConditionalGeneration, BlipProcessor

        if self.blip is None:
            name = self.config.get("blip_model_id", "Salesforce/blip-image-captioning-base")
            self.processor = BlipProcessor.from_pretrained(name)
            self.blip = BlipForConditionalGeneration.from_pretrained(name, torch_dtype=self.dtype)
            self.blip.requires_grad_(False).eval().to(self.condition_device)
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(
            self.condition_device, self.dtype
        )
        tokens = self.blip.generate(pixel_values=pixels, max_new_tokens=40)
        caption = self.processor.decode(tokens[0], skip_special_tokens=True).strip()
        ids = self.tokenizer(
            [caption, ""],
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids
        return caption, self.text(ids.to(self.condition_device))[0].to(self.device)

    def losses(self, x, t, text):
        posterior = self.vae.encode((x * 2 - 1).to(self.dtype)).latent_dist
        eua = posterior.std.float().sum()
        z = posterior.sample() * self.vae.config.scaling_factor
        noisy = self.scheduler.add_noise(z, torch.randn_like(z), t)
        prediction = self.unet(noisy.repeat(2, 1, 1, 1), t, encoder_hidden_states=text).sample
        cond, uncond = prediction.float().chunk(2)
        return eua, (cond - uncond).std(unbiased=False)
