"""离线 MTCNN 检测；在线只使用固定几何参数，像素采样全程可微。"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from PIL import Image
from torch.nn import functional as F

from src.common.face_align import DifferentiableFaceAligner, FaceBoxMeta

# ArcFace 112×112 模板，按左眼、右眼、鼻尖、左嘴角、右嘴角排序。
_TEMPLATE = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


@lru_cache(maxsize=128)
def _theta(points, box, h, w):
    # 拟合模板 -> 原图的无反射相似变换。grid_sample 需要逆采样而非正向投影。
    if len(points) == 5:
        src = torch.tensor(points, dtype=torch.float64)
        ref = torch.tensor(_TEMPLATE, dtype=torch.float64)
        p, q = ref - ref.mean(0), src - src.mean(0)
        den = p.square().sum()
        a = (p * q).sum() / den
        b = (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum() / den
        if torch.isfinite(a + b) and a * a + b * b > 1e-10:
            rot = torch.stack((a, -b, b, a)).view(2, 2)
            # align_corners=False: u ∈ [-1,1] -> 56*u + 55.5，再转换到输入归一化坐标。
            center = src.mean(0) + rot @ (55.5 - ref.mean(0))
            size = src.new_tensor([w, h])
            matrix = torch.cat((112 * rot / size[:, None], ((2 * center + 1) / size - 1)[:, None]), 1)
            return matrix.tolist()
    if box is not None:
        x1, y1, x2, y2 = box
        if all(map(math.isfinite, box)) and x2 > x1 and y2 > y1:
            return [[(x2 - x1) / w, 0, (x1 + x2) / w - 1], [0, (y2 - y1) / h, (y1 + y2) / h - 1]]
    raise ValueError("Detected face needs five valid landmarks or a valid bounding box")


class MTCNNFaceAligner(DifferentiableFaceAligner):
    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._detector = None

    @torch.no_grad()
    def detect_all(self, image: Image.Image) -> list[FaceBoxMeta]:
        if self._detector is None:
            from facenet_pytorch import MTCNN

            self._detector = MTCNN(keep_all=True, device=self.device).eval()
        boxes, probs, points = self._detector.detect(image.convert("RGB"), landmarks=True)
        if boxes is None:
            return []
        faces = [
            FaceBoxMeta(True, tuple(map(float, box)), [tuple(map(float, pt)) for pt in pts], float(prob))
            for box, prob, pts in zip(boxes, probs, points)
        ]
        return sorted(faces, key=lambda m: m.confidence, reverse=True)

    def detect(self, image: Image.Image) -> FaceBoxMeta:
        faces = self.detect_all(image)
        return faces[0] if faces else FaceBoxMeta(False)

    def align_tensor(
        self, image_tensor: torch.Tensor, meta: FaceBoxMeta, target_size: int = 112
    ) -> torch.Tensor:
        if not meta.face_detected:
            raise ValueError("Cannot align an undetected face")
        batch, channels, h, w = image_tensor.shape
        matrix = _theta(
            tuple(map(tuple, meta.landmarks_5pt)),
            tuple(meta.bbox_xyxy) if meta.bbox_xyxy else None,
            h,
            w,
        )
        theta = image_tensor.new_tensor(matrix).expand(batch, -1, -1)
        grid = F.affine_grid(theta, (batch, channels, target_size, target_size), align_corners=False)
        return F.grid_sample(
            image_tensor, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
