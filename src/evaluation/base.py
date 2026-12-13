"""定量评估指标与社交信道退化模拟公共契约（受 CODEOWNERS 保护）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image


@dataclass
class VisualMetrics:
    """视觉无损性指标（PSNR ↑ / SSIM ↑ / LPIPS ↓）。"""

    psnr: float
    ssim: float
    lpips: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class DefenseMetrics:
    """防御破坏力指标（FDFR ↑ / ISM ↓ / FID ↑ / BRISQUE ↑）。"""

    fdfr: float
    ism: float
    fid: float
    brisque: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class BaseSocialChannel(ABC):
    """社交平台信道退化（JPEG / Resize / Blur / Social Combo）抽象基类。"""

    channel_name: str = "identity"

    @abstractmethod
    def apply(self, image: "Image.Image", **kwargs: Any) -> "Image.Image":
        """对发布图像施加模拟社交平台退化并返回退化后图像。"""
