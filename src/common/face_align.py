"""可微人脸检测缓存与几何对齐公共接口契约（受 CODEOWNERS 保护）。

设计要点（见 技术文档.md §3.3）：
- 离线阶段：对原始清晰图运行一次人脸检测与 5 点关键点提取，缓存 FaceBoxMeta；
- 在线优化阶段：基于 F.affine_grid + F.grid_sample 可微采样对齐人脸，保证梯度无损回传。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from PIL import Image


@dataclass
class FaceBoxMeta:
    """单张图像的人脸框与关键点缓存结构。"""

    face_detected: bool
    bbox_xyxy: tuple[float, float, float, float] | None = None
    landmarks_5pt: list[tuple[float, float]] = field(default_factory=list)
    confidence: float = 0.0


class DifferentiableFaceAligner(ABC):
    """可微人脸对齐抽象接口（由 Stage 02 任务 T2.2 完成具体实现）。"""

    @abstractmethod
    def detect(self, image: "Image.Image") -> FaceBoxMeta:
        """对原图执行一次人脸检测与 5 点定位，返回可缓存元信息。"""

    @abstractmethod
    def align_tensor(
        self,
        image_tensor: "torch.Tensor",
        meta: FaceBoxMeta,
        target_size: int = 112,
    ) -> "torch.Tensor":
        """基于预检测关键点执行可微仿射对齐，输出 [B, 3, target_size, target_size]。"""
