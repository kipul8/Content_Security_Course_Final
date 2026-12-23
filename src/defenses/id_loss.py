"""冻结的 PyTorch 身份代理。只缓存清晰图的向量，不截断受保护图的梯度。"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.common.face_align import DifferentiableFaceAligner, FaceBoxMeta
from src.defenses.face_align_impl import MTCNNFaceAligner

_DEFAULTS = {
    "ir_se50_arcface": (0.45, 112),
    "facenet_vggface2": (0.35, 160),
    "clip_vit_b32": (0.20, 224),
}


class _Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Conv2d(width, width // 16, 1, bias=False)
        self.fc2 = nn.Conv2d(width // 16, width, 1, bias=False)

    def forward(self, x):
        hidden = F.relu(self.fc1(x.mean((2, 3), keepdim=True)))
        return x * self.fc2(hidden).sigmoid()


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.shortcut_layer = (
            nn.MaxPool2d(1, stride)
            if cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(cin),
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.PReLU(cout),
            nn.Conv2d(cout, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout),
            _Gate(cout),
        )

    def forward(self, x):
        return self.shortcut_layer(x) + self.res_layer(x)


def _ir_se50():
    """层名兼容 TreB1eN/InsightFace_Pytorch 的 IR-SE50 backbone state_dict。"""
    blocks = []
    cin = 64
    for width, depth in zip((64, 128, 256, 512), (3, 4, 14, 3)):
        blocks.append(_Residual(cin, width, 2))
        blocks.extend(_Residual(width, width, 1) for _ in range(depth - 1))
        cin = width
    return nn.Sequential(
        OrderedDict(
            input_layer=nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64)
            ),
            body=nn.Sequential(*blocks),
            output_layer=nn.Sequential(
                nn.BatchNorm2d(512),
                nn.Dropout(0.5),
                nn.Flatten(),
                nn.Linear(512 * 7 * 7, 512),
                nn.BatchNorm1d(512),
            ),
        )
    )


def _load_proxy(name, spec):
    if name == "ir_se50_arcface":
        path = Path(
            spec.get("weights_path") or os.getenv("VOID_IRSE50_WEIGHTS", "weights/model_ir_se50.pth")
        )
        if not path.is_file():
            raise FileNotFoundError(
                f"IR-SE50 权重缺失: {path}。请设置 VOID_IRSE50_WEIGHTS，不能用随机权重代替。"
            )
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        model = _ir_se50()
        state = state.get("state_dict", state)
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
        return model
    if name == "facenet_vggface2":
        from facenet_pytorch import InceptionResnetV1

        return InceptionResnetV1(pretrained="vggface2")
    from transformers import CLIPVisionModelWithProjection

    return CLIPVisionModelWithProjection.from_pretrained(
        spec.get("model_id", "openai/clip-vit-base-patch32")
    )


class MultiProxyIDLoss(nn.Module):
    def __init__(
        self,
        device: str = "cuda",
        proxies_cfg: dict | None = None,
        aligner: DifferentiableFaceAligner | None = None,
    ) -> None:
        super().__init__()
        self.device = device
        self.aligner = aligner or MTCNNFaceAligner(device)
        cfg = proxies_cfg or {}
        specs = cfg.get("proxies", {name: {} for name in _DEFAULTS})
        self.specs = {}
        self.models = nn.ModuleDict()
        if not cfg.get("enabled", True):
            return
        for name, spec in specs.items():
            if name not in _DEFAULTS:
                raise ValueError(f"Unknown proxy: {name}")
            weight, size = _DEFAULTS[name]
            weight, size = float(spec.get("weight", weight)), int(spec.get("input_size", size))
            if not math.isfinite(weight) or weight < 0 or size < 1:
                raise ValueError(f"Invalid weight or size for {name}")
            if weight and spec.get("enabled", True):
                self.specs[name] = (weight, size, spec)
        self.total = sum(v[0] for v in self.specs.values())
        if not self.total:
            raise ValueError("At least one active identity proxy is required")

    def _encode(self, x, meta):
        for name, (_, size, spec) in self.specs.items():
            if name not in self.models:
                self.models[name] = _load_proxy(name, spec).to(self.device).requires_grad_(False).eval()
            crop = self.aligner.align_tensor(x, meta, size)
            model = self.models[name]
            if name == "clip_vit_b32":
                mean = crop.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
                std = crop.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
                vector = model((crop - mean) / std).image_embeds
            elif name == "facenet_vggface2":
                vector = model((crop * 255 - 127.5) / 128)
            else:
                vector = model(crop * 2 - 1)
            yield name, F.normalize(vector.float(), dim=1)

    @torch.no_grad()
    def encode_clean(self, x_clean: torch.Tensor, meta: FaceBoxMeta) -> dict[str, torch.Tensor]:
        return dict(self._encode(x_clean, meta)) if meta.face_detected else {}

    def forward(
        self, x_tilde: torch.Tensor, clean_embs: dict[str, torch.Tensor], meta: FaceBoxMeta
    ) -> torch.Tensor:
        if not meta.face_detected or not self.specs:
            return x_tilde.sum() * 0
        loss = x_tilde.new_zeros(())
        for name, vec in self._encode(x_tilde, meta):
            loss = loss + (vec * clean_embs[name]).sum(1).mean() * (self.specs[name][0] / self.total)
        return loss.clamp(-1, 1)
