"""攻击验证管线统一接口契约（受 CODEOWNERS 保护）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image


@dataclass
class AttackConfig:
    """单次攻击执行配置。"""

    attack_type: str
    prompts: list[str]
    seed: int = 42
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    strength: float = 0.70
    extra: dict[str, Any] = field(default_factory=dict)


class BaseAttackRunner(ABC):
    """攻击验证器抽象基类（涵盖 Inpainting / LoRA / IP-Adapter-FaceID）。"""

    attack_name: str = "base_attack"

    @abstractmethod
    def run(
        self,
        input_images: list["Image.Image"],
        cfg: AttackConfig,
    ) -> list["Image.Image"]:
        """对输入图像（单图或多图）执行恶意生成攻击并返回生成结果列表。"""
