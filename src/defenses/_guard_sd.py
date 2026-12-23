"""模块 B 的可微 SD 1.5 后端。保持 VAE 和 U-Net 输入可求导，字幕和文本只算一次。"""

from __future__ import annotations

import torch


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

        def load(cls, subfolder):
            net = cls.from_pretrained(sd, subfolder=subfolder, torch_dtype=self.dtype)
            return net.requires_grad_(False).eval().to(device)

        self.vae = load(AutoencoderKL, "vae")
        self.unet = load(UNet2DConditionModel, "unet")
        self.tokenizer = CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer")
        self.text = load(CLIPTextModel, "text_encoder")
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
            self.blip.requires_grad_(False).eval().to(self.device)
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(
            self.device, self.dtype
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
        return caption, self.text(ids.to(self.device))[0]

    def losses(self, x, t, text):
        posterior = self.vae.encode((x * 2 - 1).to(self.dtype)).latent_dist
        eua = posterior.std.float().sum()
        z = posterior.sample() * self.vae.config.scaling_factor
        noisy = self.scheduler.add_noise(z, torch.randn_like(z), t)
        prediction = self.unet(noisy.repeat(2, 1, 1, 1), t, encoder_hidden_states=text).sample
        cond, uncond = prediction.float().chunk(2)
        return eua, (cond - uncond).std(unbiased=False)
