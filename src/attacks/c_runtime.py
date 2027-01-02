"""评测配置适配、单图推理参数及黑盒身份提取。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.attacks.base import AttackConfig

FACE_DET_SIZE = 512
SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def build_attack_config(attack_type: str, protocol: dict) -> AttackConfig:
    settings = dict(protocol["attacks"][attack_type])
    prompts = settings.pop("prompts", None) or settings.pop("eval_prompts", None)
    if not prompts and attack_type == "transfer_blackbox":
        prompts = protocol["attacks"]["inpaint_sdedit"]["prompts"]
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"No prompts for {attack_type}")
    attrs = {
        k: settings.pop(k)
        for k in ("num_inference_steps", "guidance_scale", "strength")
        if k in settings
    }
    return AttackConfig(attack_type, list(prompts), seed=protocol["seed"], extra=settings, **attrs)


def model_dtype(device, cfg):
    import torch

    if str(device).startswith("cpu"):
        return torch.float32
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[
        cfg.extra.get("dtype", "float16")
    ]


class SafetyFiltered(RuntimeError):
    """该提示词的结果被过滤，不应保存替代图片或自动重试。"""


class SourceFaceMissing(ValueError):
    """FaceID 输入未检测到人脸，换提示词无法恢复。"""


def generate(pipe, cfg, **kwargs):
    import torch

    if not cfg.prompts:
        raise ValueError("prompts cannot be empty")
    results = []
    with torch.inference_mode():
        for idx, prompt in enumerate(cfg.prompts):
            output = pipe(
                prompt=prompt,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                generator=torch.Generator(device="cpu").manual_seed(cfg.seed + idx),
                **kwargs,
            )
            if getattr(output, "nsfw_content_detected", None) and output.nsfw_content_detected[0]:
                raise SafetyFiltered(f"Pipeline blocked output for prompt {idx}")
            results.append(output.images[0].convert("RGB"))
    return results


@lru_cache(maxsize=2)
def face_app(device="cpu", pack="buffalo_l"):
    from insightface.app import FaceAnalysis

    device = str(device)
    gpu = device.startswith("cuda")
    index = int(device.split(":")[1]) if ":" in device else 0
    providers = ["CPUExecutionProvider"]
    if gpu:
        providers.insert(0, ("CUDAExecutionProvider", {"device_id": index}))
    app = FaceAnalysis(name=pack, allowed_modules=["detection", "recognition"], providers=providers)
    app.prepare(
        ctx_id=index if gpu else -1,
        det_size=(FACE_DET_SIZE, FACE_DET_SIZE),
        det_thresh=0.5,
    )
    return app


def embedding(image, app):
    """输入 PIL RGB。分析器读取 BGR，多人图取最大人脸。"""
    faces = app.get(np.asarray(image.convert("RGB"))[:, :, ::-1].copy())
    if not faces:
        return None

    def area(face):
        x1, y1, x2, y2 = face.bbox
        return (x2 - x1) * (y2 - y1)

    vector = np.asarray(max(faces, key=area).normed_embedding, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid identity embedding")
    return vector / norm
