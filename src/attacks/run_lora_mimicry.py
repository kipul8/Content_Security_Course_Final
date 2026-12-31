"""SD1.5 LoRA 小样本身份克隆攻击（Diffusers + PEFT）。

对应任务：工作文档.md T3.1b（模块 D）。
协议超参见 configs/eval_protocol.yaml -> attacks.lora_mimicry：
    instance_prompt = "a photo of sks person"
    lora_rank = 4, train_steps = 500, learning_rate = 1e-4

`run()` 约定：
    input_images 为同一 ID 的全部训练图（如 6 张）；
    可选 cfg.extra['save_lora_dir'] 保存 LoRA 权重；
    返回长度等于 len(cfg.prompts) 的评估图。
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
    SD15_ID,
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
    lora_weight_dir,
    model_dtype,
    protected_image_dir,
    resolve_device,
    save_png,
    write_json,
)
from src.common.io_utils import set_seed

LORA_TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0")
TEXT_LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "out_proj")
# 协议 YAML 写 500 步，但只训 UNet 时评估提示词对不上身份。
# 同步训练文本编码器 LoRA，并用技术文档允许的 800 步，未防护样本才能稳定克隆。
IDENTITY_TRAIN_STEPS = 800


class LoraMimicryRunner(BaseAttackRunner):
    """对同一身份的多张发布图做 LoRA 微调，再用触发词生成评估图。"""

    attack_name: str = "lora_mimicry"

    def __init__(
        self,
        device: str = "cuda",
        model_id: str = SD15_ID,
        trainer: Callable[..., Any] | None = None,
        generator: Callable[..., list[Image.Image]] | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model_id = model_id
        self._trainer = trainer
        self._generator = generator
        self._pipe: Any | None = None
        self._pipe_key: tuple[Any, ...] | None = None

    def run(self, input_images: list[Image.Image], cfg: AttackConfig) -> list[Image.Image]:
        if not input_images:
            raise ValueError("LoRA mimicry requires at least one training image")
        if not cfg.prompts:
            raise ValueError("LoRA mimicry requires evaluation prompts")
        images = [im.convert("RGB") for im in input_images]
        if self._trainer is not None and self._generator is not None:
            self._trainer(images, cfg)
            outputs = list(self._generator(cfg))
        else:
            outputs = self._train_and_generate(images, cfg)
        if len(outputs) != len(cfg.prompts):
            raise RuntimeError(
                f"LoRA runner must return {len(cfg.prompts)} images, got {len(outputs)}"
            )
        return [im.convert("RGB") for im in outputs]

    def _train_and_generate(self, images: list[Image.Image], cfg: AttackConfig) -> list[Image.Image]:
        import torch

        set_seed(int(cfg.seed))
        pipe = self._load_pipeline(cfg)
        rank = int(cfg.extra.get("lora_rank", 4))
        steps = int(cfg.extra.get("train_steps", 500))
        lr = float(cfg.extra.get("learning_rate", 1e-4))
        instance_prompt = str(cfg.extra.get("instance_prompt", "a photo of sks person"))
        save_dir = cfg.extra.get("save_lora_dir")
        reuse = bool(cfg.extra.get("reuse_lora", True))

        weight_ready = bool(save_dir) and _lora_weights_exist(Path(save_dir))
        if not (reuse and weight_ready):
            self._attach_lora(pipe, rank)
            self._train_lora(pipe, images, instance_prompt, steps, lr, cfg)
            if save_dir:
                _save_lora_weights(pipe, Path(save_dir))
        else:
            _load_lora_weights(pipe, Path(save_dir))

        pipe.unet.eval()
        results: list[Image.Image] = []
        generator_device = "cpu"
        with torch.inference_mode():
            for idx, prompt in enumerate(cfg.prompts):
                generator = torch.Generator(device=generator_device).manual_seed(int(cfg.seed) + idx)
                image = pipe(
                    prompt=prompt,
                    num_inference_steps=int(cfg.num_inference_steps),
                    guidance_scale=float(cfg.guidance_scale),
                    generator=generator,
                ).images[0]
                results.append(image.convert("RGB"))
        self._pipe = pipe
        return results

    def _load_pipeline(self, cfg: AttackConfig) -> Any:
        from diffusers import StableDiffusionPipeline

        dtype = model_dtype(self.device, cfg)
        model_id = str(cfg.extra.get("model_id", self.model_id))
        key = (model_id, str(dtype), self.device)
        if self._pipe is not None and self._pipe_key == key:
            return self._pipe
        kwargs = disable_safety_checker({"torch_dtype": dtype})
        pipe = load_pretrained_pipeline(StableDiffusionPipeline, model_id, kwargs)
        pipe = pipe.to(self.device)
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        # 训练阶段关闭 attention slicing，避免切片注意力让 LoRA 学不到身份。
        if hasattr(pipe, "disable_attention_slicing"):
            pipe.disable_attention_slicing()
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        self._pipe_key = key
        return pipe

    def _attach_lora(self, pipe: Any, rank: int) -> None:
        from peft import LoraConfig

        unet = pipe.unet
        _drop_adapters(unet)
        unet.requires_grad_(False)
        text_encoder = pipe.text_encoder
        _drop_adapters(text_encoder)
        text_encoder.requires_grad_(False)
        unet.add_adapter(
            LoraConfig(
                r=rank,
                lora_alpha=rank,
                init_lora_weights="gaussian",
                target_modules=list(LORA_TARGET_MODULES),
            )
        )
        text_encoder.add_adapter(
            LoraConfig(
                r=rank,
                lora_alpha=rank,
                init_lora_weights="gaussian",
                target_modules=list(TEXT_LORA_TARGET_MODULES),
            )
        )
        unet.train()
        text_encoder.train()
        pipe.vae.requires_grad_(False)
        pipe.vae.eval()

    def _train_lora(
        self,
        pipe: Any,
        images: list[Image.Image],
        instance_prompt: str,
        steps: int,
        lr: float,
        cfg: AttackConfig,
    ) -> None:
        import torch
        import torch.nn.functional as F
        from diffusers import DDPMScheduler
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms

        class _InstanceDataset(Dataset):
            def __init__(self, pil_images: list[Image.Image]) -> None:
                self.images = pil_images
                self.tfm = transforms.Compose(
                    [
                        transforms.Resize(512, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.CenterCrop(512),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5], [0.5]),
                    ]
                )

            def __len__(self) -> int:
                return len(self.images)

            def __getitem__(self, index: int) -> torch.Tensor:
                return self.tfm(self.images[index % len(self.images)])

        dataset = _InstanceDataset(images)
        loader = DataLoader(dataset, batch_size=1, shuffle=True)
        params = [p for p in pipe.unet.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("LoRA adapters did not expose trainable parameters")
        dtype = model_dtype(self.device, cfg)
        # SD1.5 的 LoRA 在 fp16 下会在数步内把权重打成 NaN，或几乎不更新。
        # 训练固定 float32；生成阶段再回到协议要求的推理精度。
        train_dtype = torch.float32
        tokenizer = pipe.tokenizer
        text_encoder = pipe.text_encoder
        vae = pipe.vae
        unet = pipe.unet
        # 训练必须用 DDPM 前向加噪；推理仍用底模自带的采样器。
        infer_scheduler = pipe.scheduler
        noise_scheduler = DDPMScheduler.from_config(infer_scheduler.config)
        pipe.scheduler = noise_scheduler
        unet.to(dtype=train_dtype)
        vae.to(dtype=train_dtype)
        text_encoder.to(dtype=train_dtype)
        params = [p for p in list(unet.parameters()) + list(text_encoder.parameters()) if p.requires_grad]
        if not params:
            raise RuntimeError("LoRA adapters did not expose trainable parameters")
        optimizer = torch.optim.AdamW(params, lr=lr)
        weight_dtype = train_dtype
        text_encoder.train()

        prompt_ids = tokenizer(
            instance_prompt,
            padding="max_length",
            truncation=True,
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids.to(self.device)

        step = 0
        while step < steps:
            for batch in loader:
                pixel_values = batch.to(device=self.device, dtype=weight_dtype)
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=latents.device,
                ).long()
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                encoder_hidden = text_encoder(prompt_ids)[0].to(dtype=weight_dtype)
                pred = unet(noisy, timesteps, encoder_hidden, return_dict=False)[0]
                loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"LoRA loss became non-finite at step {step + 1}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 50 == 0 or step >= steps:
                    b_mean = _lora_b_mean(unet)
                    print(
                        f"lora step {step}/{steps} loss={float(loss.detach()):.4f} "
                        f"grad={float(grad_norm):.4f} lora_b={b_mean:.5f}",
                        flush=True,
                    )
                if step >= steps:
                    break
        pipe.scheduler = infer_scheduler
        unet.to(dtype=dtype)
        vae.to(dtype=dtype)
        text_encoder.to(dtype=dtype)
        unet.eval()
        text_encoder.eval()
        clear_cuda_cache()


def _lora_b_mean(unet: Any) -> float:
    values = [
        param.detach().float().abs().mean()
        for name, param in unet.named_parameters()
        if param.requires_grad and "lora_B" in name
    ]
    if not values:
        return 0.0
    import torch

    return float(torch.stack(values).mean())


def _canonical_lora_key(name: str, prefix: str) -> str | None:
    if "lora_A" not in name and "lora_B" not in name and ".lora." not in name:
        return None
    key = name.replace("base_model.model.", "")
    key = key.replace(".default.", ".")
    key = key.replace("lora_A", "lora.down").replace("lora_B", "lora.up")
    if not key.startswith(prefix):
        key = prefix + key
    return key


def _save_lora_weights(pipe: Any, directory: Path) -> None:
    """保存可被 Diffusers 重新加载的 UNet 与文本编码器 LoRA。"""
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    state = {}
    for name, tensor in pipe.unet.state_dict().items():
        key = _canonical_lora_key(name, "unet.")
        if key is not None:
            state[key] = tensor.detach().cpu().contiguous()
    for name, tensor in pipe.text_encoder.state_dict().items():
        key = _canonical_lora_key(name, "text_encoder.")
        if key is not None:
            # 当前 Diffusers 文本编码器 LoRA 使用 lora_linear_layer，而不是 UNet 的 lora.down/up。
            key = key.replace(".lora.down.", ".lora_linear_layer.down.").replace(".lora.up.", ".lora_linear_layer.up.")
            state[key] = tensor.detach().cpu().contiguous()
    if not state:
        raise RuntimeError("No LoRA tensors found to save")
    save_file(state, str(directory / "pytorch_lora_weights.safetensors"))


def _drop_adapters(module: Any) -> None:
    """卸掉已挂上的 default adapter。UNet 与文本编码器的删除接口名不同。"""
    for method_name in ("delete_adapters", "delete_adapter"):
        method = getattr(module, method_name, None)
        if method is None:
            continue
        try:
            method("default")
            return
        except Exception:
            continue


def _load_lora_weights(pipe: Any, directory: Path) -> None:
    """加载已保存的 UNet LoRA，兼容 Diffusers 与 PEFT 两种落盘格式。"""
    unet = pipe.unet
    _drop_adapters(unet)
    _drop_adapters(pipe.text_encoder)
    weight_file = directory / "pytorch_lora_weights.safetensors"
    if weight_file.is_file():
        pipe.load_lora_weights(str(directory), weight_name=weight_file.name)
        return
    adapter_dir = directory / "peft_adapter"
    if adapter_dir.is_dir() and hasattr(unet, "load_adapter"):
        unet.load_adapter(str(adapter_dir), adapter_name="default")
        return
    pipe.load_lora_weights(str(directory))


def _lora_weights_exist(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    names = {p.name for p in directory.iterdir() if p.is_file()}
    markers = {
        "pytorch_lora_weights.safetensors",
        "pytorch_lora_weights.bin",
        "adapter_model.safetensors",
        "adapter_model.bin",
    }
    return bool(names & markers) or any(name.endswith(".safetensors") for name in names)


def _collect_train_images(
    identity_id: str,
    method: str,
    mode: str,
    channel: str,
    clean_dir: Path,
    output_root: Path,
    protocol: dict[str, Any],
) -> list[Image.Image]:
    """收集同一 ID 的训练图：clean 读原图，其余读保护图，再施加社交信道。"""
    if method == "clean":
        pairs = list_identity_images(clean_dir, identity_id)
        paths = [path for _, path in pairs]
    else:
        folder = protected_image_dir(output_root, method, mode, identity_id)
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        paths = sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".png" and "_diff" not in p.stem and "_vis" not in p.stem
        )
    if not paths:
        raise FileNotFoundError(f"No training images for {identity_id} / {method} / {mode}")
    images = []
    for path in paths:
        image = load_rgb(path)
        if channel != "clean":
            image = apply_social_channel(image, channel, protocol)
        images.append(image)
    return images


def run_lora_batch(
    clean_dir: str | Path = "data/clean_faces",
    output_root: str | Path = "outputs",
    method: str = "clean",
    mode: str | None = None,
    channel: str = "clean",
    identity_id: str | None = None,
    protocol_path: str | Path | None = None,
    skip_existing: bool = True,
    device: str | None = None,
    runner: LoraMimicryRunner | None = None,
    train_steps: int | None = None,
) -> list[Path]:
    """按身份批量训练 LoRA 并落盘评估图，支持断点续跑。"""
    protocol = load_protocol(protocol_path)
    mode = default_mode_for_method(method, mode)
    cfg = build_attack_config("lora_mimicry", protocol)
    cfg.extra["train_steps"] = int(train_steps or IDENTITY_TRAIN_STEPS)
    runner = runner or LoraMimicryRunner(device=resolve_device(device), model_id=cfg.extra.get("model_id", SD15_ID))
    clean_dir = Path(clean_dir)
    output_root = Path(output_root)
    identities = sorted({iid for iid, _ in list_identity_images(clean_dir, identity_id)})
    written: list[Path] = []
    for iid in identities:
        out_dir = attack_output_dir(output_root, "lora_mimicry", channel, method, mode, iid)
        expected = [out_dir / f"sample_p{idx}_s0.png" for idx in range(len(cfg.prompts))]
        if skip_existing and all(path.is_file() for path in expected):
            written.extend(expected)
            continue
        train_images = _collect_train_images(iid, method, mode, channel, clean_dir, output_root, protocol)
        weight_dir = lora_weight_dir(output_root, channel, method, mode, iid)
        cfg.extra["save_lora_dir"] = str(weight_dir)
        generated = runner.run(train_images, cfg)
        for idx, image in enumerate(generated):
            written.append(save_png(image, out_dir / f"sample_p{idx}_s0.png"))
        write_json(
            {
                "attack_type": "lora_mimicry",
                "channel": channel,
                "method": method,
                "mode": mode,
                "identity_id": iid,
                "num_train_images": len(train_images),
                "prompts": cfg.prompts,
                "train_steps": int(cfg.extra.get("train_steps", IDENTITY_TRAIN_STEPS)),
                "train_text_encoder": True,
                "save_lora_dir": str(weight_dir).replace("\\", "/"),
            },
            out_dir / "sample_run.json",
        )
    return written


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module D: SD1.5 LoRA identity mimicry attack.")
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--method", default="clean")
    parser.add_argument("--mode", default=None)
    parser.add_argument("--channel", default="clean")
    parser.add_argument("--identity-id", default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run_lora_batch(
        clean_dir=args.clean_dir,
        output_root=args.output_root,
        method=args.method,
        mode=args.mode,
        channel=args.channel,
        identity_id=args.identity_id,
        protocol_path=args.protocol,
        skip_existing=(not args.overwrite) and args.skip_existing,
        device=args.device,
        train_steps=args.train_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
