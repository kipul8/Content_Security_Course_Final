"""构建并校验公开人像评测子集（6 ID × 6 张 = 36 张，512×512 无损 PNG + 关键点缓存）。

对应任务：工作文档.md T1.3（模块 A）。
数据规范（见 技术文档.md §4.2 & §5.1）：
    - 输出目录：data/clean_faces/id_01/img_01.png ~ id_06/img_06.png（无损 RGB PNG，512×512）；
    - 关键点缓存：data/clean_faces/landmarks_cache.json（字段与 src/common/face_align.py FaceBoxMeta 完全对齐）；
    - 数据清单：data/clean_faces/manifest.json（记录来源、检测器、裁剪模式与 100% 人脸检出率核验结果）。

支持三种工作模式（--source-type）：
    1. folder     : 按人物分子目录存放的原始数据（如 VGGFace2 或已分 ID 的 CelebA-HQ）；
    2. celeba_hq  : 扁平图像目录 + 身份映射文件（如 CelebA-HQ-identity.txt 或 CSV）；
    3. validate   : 仅校验已准备好的 data/clean_faces 目录并重新生成/刷新关键点缓存。

示例用法：
    # 从按 ID 分文件夹的数据集挑选 6 ID × 6 张
    python scripts/prepare_dataset.py --source-type folder --source-dir /path/to/vggface2_raw --output-dir data/clean_faces

    # 从 CelebA-HQ 扁平目录 + 身份映射表挑选 6 ID × 6 张
    python scripts/prepare_dataset.py --source-type celeba_hq --source-dir /path/to/CelebA-HQ-img --identity-map /path/to/CelebA-HQ-identity.txt --crop-mode center_square

    # 校验现有 data/clean_faces 并刷新 landmarks_cache.json
    python scripts/prepare_dataset.py --source-type validate --output-dir data/clean_faces
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageOps

# 允许直接作为脚本运行：`python scripts/prepare_dataset.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import ensure_dir, set_seed

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class FaceDetectorBackend:
    """可插拔人脸检测与 5 点关键点提取器（自动按 mtcnn -> insightface -> opencv 降级）。"""

    def __init__(
        self,
        backend: str = "auto",
        device: str | None = None,
        custom_fn: Callable[[Image.Image], tuple[FaceBoxMeta, int]] | None = None,
    ) -> None:
        self.requested_backend = backend
        self.active_backend = "custom" if custom_fn is not None else backend
        self._custom_fn = custom_fn
        self._detector: Any = None
        self._device = device
        if custom_fn is None:
            self._init_backend(backend)

    def _init_backend(self, backend: str) -> None:
        order = ["mtcnn", "insightface", "opencv"] if backend == "auto" else [backend]
        errors: list[str] = []
        for candidate in order:
            if candidate == "mtcnn":
                try:
                    import torch
                    from facenet_pytorch import MTCNN  # type: ignore[import-untyped]

                    dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
                    self._detector = MTCNN(keep_all=True, device=dev)
                    self.active_backend = "mtcnn"
                    return
                except Exception as exc:
                    errors.append(f"mtcnn: {exc}")
            elif candidate == "insightface":
                try:
                    from insightface.app import FaceAnalysis  # type: ignore[import-untyped]

                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    app = FaceAnalysis(name="buffalo_l", providers=providers)
                    app.prepare(ctx_id=0, det_size=(640, 640))
                    self._detector = app
                    self.active_backend = "insightface"
                    return
                except Exception as exc:
                    errors.append(f"insightface: {exc}")
            elif candidate == "opencv":
                try:
                    import cv2

                    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
                    cascade = cv2.CascadeClassifier(cascade_path)
                    if cascade.empty():
                        raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
                    self._detector = cascade
                    self.active_backend = "opencv"
                    return
                except Exception as exc:
                    errors.append(f"opencv: {exc}")
            else:
                raise ValueError(f"Unknown detector backend '{candidate}'. Choose auto/mtcnn/insightface/opencv.")

        raise RuntimeError(f"No usable face detector backend found. Tried {order}; errors: {errors}")

    @staticmethod
    def _approx_5pt_from_bbox(x1: float, y1: float, x2: float, y2: float) -> list[tuple[float, float]]:
        """当仅有人脸框（OpenCV 兜底）时，按标准正面比例估计 5 点关键点。"""
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        return [
            (x1 + 0.32 * w, y1 + 0.38 * h),  # left eye
            (x1 + 0.68 * w, y1 + 0.38 * h),  # right eye
            (x1 + 0.50 * w, y1 + 0.56 * h),  # nose tip
            (x1 + 0.36 * w, y1 + 0.76 * h),  # left mouth corner
            (x1 + 0.64 * w, y1 + 0.76 * h),  # right mouth corner
        ]

    def detect(self, image: Image.Image) -> tuple[FaceBoxMeta, int]:
        """检测单张图像中的主脸（面积最大且置信度最高）及总人脸数。

        Returns:
            (FaceBoxMeta, num_faces_detected)
        """
        rgb = image.convert("RGB")
        if self._custom_fn is not None:
            return self._custom_fn(rgb)

        if self.active_backend == "mtcnn":
            boxes, probs, landmarks = self._detector.detect(rgb, landmarks=True)
            if boxes is None or len(boxes) == 0:
                return FaceBoxMeta(face_detected=False), 0
            best_idx = 0
            best_area = -1.0
            for idx, box in enumerate(boxes):
                area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
                if area > best_area:
                    best_area = area
                    best_idx = idx
            b = boxes[best_idx]
            prob = float(probs[best_idx]) if probs is not None and probs[best_idx] is not None else 0.0
            kps = (
                [(float(pt[0]), float(pt[1])) for pt in landmarks[best_idx]]
                if landmarks is not None and landmarks[best_idx] is not None
                else self._approx_5pt_from_bbox(float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            )
            return (
                FaceBoxMeta(
                    face_detected=True,
                    bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    landmarks_5pt=kps,
                    confidence=prob,
                ),
                len(boxes),
            )

        if self.active_backend == "insightface":
            bgr = np.asarray(rgb, dtype=np.uint8)[:, :, ::-1]
            faces = self._detector.get(bgr)
            if not faces:
                return FaceBoxMeta(face_detected=False), 0
            faces_sorted = sorted(
                faces,
                key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0])) * max(0.0, float(f.bbox[3] - f.bbox[1])),
                reverse=True,
            )
            top = faces_sorted[0]
            b = top.bbox
            kps = (
                [(float(pt[0]), float(pt[1])) for pt in top.kps]
                if getattr(top, "kps", None) is not None
                else self._approx_5pt_from_bbox(float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            )
            return (
                FaceBoxMeta(
                    face_detected=True,
                    bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    landmarks_5pt=kps,
                    confidence=float(getattr(top, "det_score", 1.0)),
                ),
                len(faces),
            )

        if self.active_backend == "opencv":
            import cv2

            gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            rects = self._detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            if rects is None or len(rects) == 0:
                return FaceBoxMeta(face_detected=False), 0
            rects_list = sorted(rects, key=lambda r: int(r[2]) * int(r[3]), reverse=True)
            x, y, w, h = rects_list[0]
            x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)
            return (
                FaceBoxMeta(
                    face_detected=True,
                    bbox_xyxy=(x1, y1, x2, y2),
                    landmarks_5pt=self._approx_5pt_from_bbox(x1, y1, x2, y2),
                    confidence=0.95,
                ),
                len(rects_list),
            )

        raise RuntimeError(f"Unsupported active_backend: {self.active_backend}")


def compute_sharpness(image: Image.Image) -> float:
    """计算灰度图拉普拉斯方差，作为清晰度排序参考（越大越清晰）。"""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def compute_frontal_score(meta: FaceBoxMeta) -> float:
    """基于 5 点关键点粗略估计正面程度 ∈ (0, 1]，正脸越接近 1。"""
    if not meta.face_detected or len(meta.landmarks_5pt) < 5:
        return 0.5
    le, re, nose = meta.landmarks_5pt[0], meta.landmarks_5pt[1], meta.landmarks_5pt[2]
    eye_dist = math.hypot(re[0] - le[0], re[1] - le[1])
    if eye_dist < 1e-3:
        return 0.5
    eye_mid_x = 0.5 * (le[0] + re[0])
    yaw_asym = abs(nose[0] - eye_mid_x) / eye_dist
    roll_tilt = abs(re[1] - le[1]) / eye_dist
    return float(max(0.05, 1.0 - 0.8 * yaw_asym - 0.5 * roll_tilt))


def score_candidate_face(
    image: Image.Image,
    meta: FaceBoxMeta,
    num_faces: int,
    min_confidence: float = 0.85,
    min_face_size: int = 48,
) -> float | None:
    """对候选人像打分；若不符合准入条件返回 None。"""
    if not meta.face_detected or meta.bbox_xyxy is None:
        return None
    if meta.confidence < min_confidence:
        return None

    x1, y1, x2, y2 = meta.bbox_xyxy
    fw = max(0.0, x2 - x1)
    fh = max(0.0, y2 - y1)
    if min(fw, fh) < min_face_size:
        return None

    # 越接近单人高清正脸得分越高
    single_face_bonus = 1.0 if num_faces == 1 else max(0.2, 1.0 / num_faces)
    sharpness = compute_sharpness(image)
    sharp_norm = math.log1p(max(0.0, sharpness)) / 10.0
    size_norm = min(1.0, math.sqrt(fw * fh) / 256.0)
    frontal = compute_frontal_score(meta)
    return float(single_face_bonus * (0.35 * meta.confidence + 0.25 * frontal + 0.20 * size_norm + 0.20 * sharp_norm))


def crop_and_resize_portrait(
    image: Image.Image,
    meta: FaceBoxMeta,
    image_size: int = 512,
    crop_mode: str = "face_centered",
    face_margin: float = 1.15,
) -> Image.Image:
    """将输入人像统一裁剪并缩放至 512×512 RGB。

    Args:
        image: 原始图像。
        meta: 检测得到的人脸框信息。
        image_size: 目标边长（默认 512）。
        crop_mode:
            - "face_centered": 以人脸为中心按 face_margin 外扩正方形，保留发丝、额头与下颌轮廓；
              若越出原图边界，采用镜像/边缘延拓填充（避免生硬黑边）。
            - "center_square": 中心正方形裁剪后缩放（适用于 CelebA-HQ 已对齐人像）。
        face_margin: 外扩倍数（相对 max(w, h) 的单侧扩充系数；总边长 = max(w, h) * (1 + face_margin)）。
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size

    if crop_mode == "center_square" or not meta.face_detected or meta.bbox_xyxy is None:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = rgb.crop((left, top, left + side, top + side))
        return cropped.resize((image_size, image_size), Image.Resampling.LANCZOS)

    if crop_mode != "face_centered":
        raise ValueError(f"Unknown crop_mode '{crop_mode}'. Expected 'face_centered' or 'center_square'.")

    x1, y1, x2, y2 = meta.bbox_xyxy
    cx = 0.5 * (x1 + x2)
    # 人像构图略微向上偏移中心，确保完整留住发丝（VOID HGPM 高权重区）与下巴
    cy = 0.5 * (y1 + y2) - 0.06 * (y2 - y1)
    base_side = max(x2 - x1, y2 - y1)
    side = max(32, int(round(base_side * (1.0 + face_margin))))

    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    right = left + side
    bottom = top + side

    pad_left = max(0, -left)
    pad_top = max(0, -top)
    pad_right = max(0, right - w)
    pad_bottom = max(0, bottom - h)

    arr = np.asarray(rgb, dtype=np.uint8)
    if any(p > 0 for p in (pad_left, pad_top, pad_right, pad_bottom)):
        arr = np.pad(
            arr,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="edge",
        )
        left += pad_left
        right += pad_left
        top += pad_top
        bottom += pad_top

    crop_arr = arr[top:bottom, left:right]
    cropped = Image.fromarray(crop_arr, mode="RGB")
    return cropped.resize((image_size, image_size), Image.Resampling.LANCZOS)


def discover_identities_from_folder(source_dir: Path) -> dict[str, list[Path]]:
    """扫描按人物分文件夹存放的数据集（如 VGGFace2: source_dir/<person_id>/*.*）。"""
    groups: dict[str, list[Path]] = {}
    for sub in sorted(source_dir.iterdir()):
        if not sub.is_dir():
            continue
        imgs = sorted(
            p for p in sub.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if imgs:
            groups[sub.name] = imgs
    return groups


def discover_identities_from_celeba_hq(
    source_dir: Path,
    identity_map_path: Path,
) -> dict[str, list[Path]]:
    """解析 CelebA-HQ 扁平目录 + 身份映射表（支持空格分隔 txt 或 CSV）。"""
    groups: dict[str, list[Path]] = {}
    suffix = identity_map_path.suffix.lower()
    if suffix == ".csv":
        with open(identity_map_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    continue
                fname, ident = row[0].strip(), row[1].strip()
                if fname.lower() in ("filename", "image", "image_id"):
                    continue
                img_path = source_dir / fname
                if img_path.is_file():
                    groups.setdefault(ident, []).append(img_path)
    else:
        with open(identity_map_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                fname, ident = parts[0], parts[1]
                img_path = source_dir / fname
                if img_path.is_file():
                    groups.setdefault(ident, []).append(img_path)

    for ident in groups:
        groups[ident].sort()
    return groups


def save_landmarks_cache(cache_path: Path, landmarks: dict[str, FaceBoxMeta]) -> None:
    """将 FaceBoxMeta 字典序列化为标准 JSON。"""
    payload = {key: asdict(meta) for key, meta in sorted(landmarks.items())}
    ensure_dir(cache_path.parent)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_landmarks_cache(cache_path: str | Path) -> dict[str, FaceBoxMeta]:
    """从 landmarks_cache.json 读取并还原为 FaceBoxMeta 对象字典（供模块 B/C 复用）。"""
    with open(cache_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    result: dict[str, FaceBoxMeta] = {}
    for key, val in raw.items():
        bbox = tuple(float(v) for v in val["bbox_xyxy"]) if val.get("bbox_xyxy") is not None else None
        kps = [(float(pt[0]), float(pt[1])) for pt in val.get("landmarks_5pt", [])]
        result[key] = FaceBoxMeta(
            face_detected=bool(val.get("face_detected", False)),
            bbox_xyxy=bbox,  # type: ignore[arg-type]
            landmarks_5pt=kps,
            confidence=float(val.get("confidence", 0.0)),
        )
    return result


def validate_clean_faces_dir(
    output_dir: Path,
    detector: FaceDetectorBackend,
    expected_size: int = 512,
    write_cache: bool = True,
) -> dict[str, Any]:
    """校验已构建的 data/clean_faces 目录规范、分辨率及 100% 人脸检出率。"""
    if not output_dir.exists():
        raise FileNotFoundError(f"Clean faces directory not found: {output_dir}")

    id_dirs = sorted(p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("id_"))
    landmarks: dict[str, FaceBoxMeta] = {}
    issues: list[str] = []
    total_images = 0
    detected_images = 0
    per_id_counts: dict[str, int] = {}

    for id_dir in id_dirs:
        pngs = sorted(p for p in id_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        per_id_counts[id_dir.name] = len(pngs)
        for img_path in pngs:
            total_images += 1
            rel_key = f"{id_dir.name}/{img_path.name}"
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                if im.size != (expected_size, expected_size):
                    issues.append(f"{rel_key}: unexpected size {im.size}, expected {(expected_size, expected_size)}")
                meta, num_faces = detector.detect(rgb)
            landmarks[rel_key] = meta
            if meta.face_detected:
                detected_images += 1
            else:
                issues.append(f"{rel_key}: face detection FAILED (num_faces={num_faces})")

    detection_rate = (detected_images / total_images) if total_images > 0 else 0.0
    summary = {
        "mode": "validate",
        "output_dir": str(output_dir),
        "detector_backend": detector.active_backend,
        "num_identities": len(id_dirs),
        "per_id_counts": per_id_counts,
        "total_images": total_images,
        "detected_images": detected_images,
        "face_detection_rate": detection_rate,
        "issues": issues,
        "passed": total_images > 0 and len(issues) == 0 and detection_rate == 1.0,
    }

    if write_cache and total_images > 0:
        save_landmarks_cache(output_dir / "landmarks.json", landmarks)
        with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def build_clean_faces_dataset(
    identity_groups: dict[str, list[Path]],
    output_dir: Path,
    detector: FaceDetectorBackend,
    num_ids: int = 6,
    images_per_id: int = 6,
    image_size: int = 512,
    crop_mode: str = "face_centered",
    face_margin: float = 1.15,
    min_confidence: float = 0.85,
    min_face_size: int = 48,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """从候选身份分组中筛选高质量人像，统一裁剪为 512×512 PNG 并缓存精确关键点。"""
    set_seed(seed)
    rng = random.Random(seed)
    ensure_dir(output_dir)

    # 先按可用图像数量过滤，保证至少拥有 images_per_id 张原始候选图
    eligible_ids = [
        ident for ident, paths in sorted(identity_groups.items())
        if len(paths) >= images_per_id
    ]
    if len(eligible_ids) < num_ids:
        raise ValueError(
            f"Only {len(eligible_ids)} identities have >= {images_per_id} candidate images, "
            f"cannot select requested num_ids={num_ids}."
        )

    # 确定性洗牌后逐一评估质量，收集满足 100% 检出率的最佳候选身份
    rng.shuffle(eligible_ids)

    selected_identities: list[dict[str, Any]] = []
    for raw_ident in eligible_ids:
        scored_candidates: list[tuple[float, Path, FaceBoxMeta]] = []
        for img_path in identity_groups[raw_ident]:
            try:
                with Image.open(img_path) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    meta, num_faces = detector.detect(rgb)
                    score = score_candidate_face(
                        rgb,
                        meta,
                        num_faces=num_faces,
                        min_confidence=min_confidence,
                        min_face_size=min_face_size,
                    )
            except Exception:
                continue
            if score is not None:
                scored_candidates.append((score, img_path, meta))

        if len(scored_candidates) < images_per_id:
            continue

        scored_candidates.sort(key=lambda item: item[0], reverse=True)

        # 对得分靠前的候选执行裁剪并在最终 512×512 图像上二次核验人脸检出率
        verified_crops: list[dict[str, Any]] = []
        for score, img_path, raw_meta in scored_candidates:
            if len(verified_crops) >= images_per_id:
                break
            with Image.open(img_path) as im:
                cropped = crop_and_resize_portrait(
                    im,
                    raw_meta,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    face_margin=face_margin,
                )
            final_meta, _ = detector.detect(cropped)
            if not final_meta.face_detected:
                continue
            verified_crops.append(
                {
                    "source_path": str(img_path),
                    "quality_score": score,
                    "cropped_image": cropped,
                    "final_meta": final_meta,
                }
            )

        if len(verified_crops) >= images_per_id:
            avg_score = float(np.mean([item["quality_score"] for item in verified_crops]))
            selected_identities.append(
                {
                    "raw_identity": raw_ident,
                    "avg_quality_score": avg_score,
                    "items": verified_crops[:images_per_id],
                }
            )
            if len(selected_identities) >= num_ids:
                break

    if len(selected_identities) < num_ids:
        raise RuntimeError(
            f"Only {len(selected_identities)} identities passed face quality & re-detection checks "
            f"(requested num_ids={num_ids}, images_per_id={images_per_id}). "
            "Try lowering --min-confidence or providing more source identities."
        )

    landmarks_cache: dict[str, FaceBoxMeta] = {}
    manifest_records: list[dict[str, Any]] = []

    for id_idx, entry in enumerate(selected_identities, start=1):
        id_name = f"id_{id_idx:02d}"
        id_dir = ensure_dir(output_dir / id_name)

        for img_idx, item in enumerate(entry["items"], start=1):
            img_name = f"img_{img_idx:02d}.png"
            out_path = id_dir / img_name
            if out_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Target image already exists: {out_path}. Pass --overwrite to replace."
                )
            item["cropped_image"].save(out_path, format="PNG")
            rel_key = f"{id_name}/{img_name}"
            landmarks_cache[rel_key] = item["final_meta"]
            manifest_records.append(
                {
                    "relative_path": rel_key,
                    "identity_id": id_name,
                    "raw_identity": entry["raw_identity"],
                    "source_path": item["source_path"],
                    "quality_score": round(float(item["quality_score"]), 4),
                    "confidence": round(float(item["final_meta"].confidence), 4),
                }
            )

    save_landmarks_cache(output_dir / "landmarks.json", landmarks_cache)
    total_images = len(manifest_records)
    detected_images = sum(1 for m in landmarks_cache.values() if m.face_detected)
    manifest = {
        "mode": "build",
        "output_dir": str(output_dir),
        "detector_backend": detector.active_backend,
        "crop_mode": crop_mode,
        "image_size": image_size,
        "num_identities": num_ids,
        "images_per_identity": images_per_id,
        "total_images": total_images,
        "detected_images": detected_images,
        "face_detection_rate": (detected_images / total_images) if total_images > 0 else 0.0,
        "seed": seed,
        "records": manifest_records,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or validate VOID-Guard clean_faces evaluation subset (512x512 PNG + landmarks cache)."
    )
    parser.add_argument(
        "--source-type",
        choices=["folder", "celeba_hq", "validate"],
        default="folder",
        help="Input layout: 'folder' (default), 'celeba_hq' (flat dir + identity map), or 'validate'.",
    )
    parser.add_argument(
        "--source-dir",
        "--raw-dir",
        dest="source_dir",
        type=Path,
        default=None,
        help="Path to raw source dataset directory (required for folder / celeba_hq).",
    )
    parser.add_argument(
        "--identity-map",
        type=Path,
        default=None,
        help="Path to CelebA-HQ identity mapping txt/csv (required when --source-type celeba_hq).",
    )
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        default=Path("data/clean_faces"),
        help="Target clean_faces directory (default: data/clean_faces).",
    )
    parser.add_argument("--num-ids", type=int, default=6, help="Number of identities to select (default: 6; fallback: 4).")
    parser.add_argument(
        "--images-per-id",
        "--imgs-per-id",
        dest="images_per_id",
        type=int,
        default=6,
        help="Images per identity (default: 6).",
    )
    parser.add_argument(
        "--image-size",
        "--size",
        dest="image_size",
        type=int,
        default=512,
        help="Output square PNG resolution (default: 512).",
    )
    parser.add_argument(
        "--crop-mode",
        choices=["face_centered", "center_square"],
        default="face_centered",
        help="Portrait crop strategy (default: face_centered; use center_square for pre-aligned CelebA-HQ).",
    )
    parser.add_argument("--face-margin", type=float, default=1.15, help="Margin multiplier around face box.")
    parser.add_argument("--min-confidence", type=float, default=0.85, help="Minimum face detection confidence.")
    parser.add_argument("--min-face-size", type=int, default=48, help="Minimum raw face width/height in pixels.")
    parser.add_argument(
        "--detector",
        choices=["auto", "mtcnn", "insightface", "opencv"],
        default="auto",
        help="Face detector backend (default: auto).",
    )
    parser.add_argument("--device", type=str, default=None, help="Device for detector (e.g. 'cuda' or 'cpu').")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output images.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    detector = FaceDetectorBackend(backend=args.detector, device=args.device)

    if args.source_type == "validate":
        summary = validate_clean_faces_dir(
            output_dir=args.output_dir,
            detector=detector,
            expected_size=args.image_size,
            write_cache=True,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["passed"] else 1

    if args.source_dir is None or not args.source_dir.exists():
        raise FileNotFoundError(f"--source-dir is required and must exist: {args.source_dir}")

    if args.source_type == "folder":
        groups = discover_identities_from_folder(args.source_dir)
    elif args.source_type == "celeba_hq":
        if args.identity_map is None or not args.identity_map.exists():
            raise FileNotFoundError(f"--identity-map is required for celeba_hq: {args.identity_map}")
        groups = discover_identities_from_celeba_hq(args.source_dir, args.identity_map)
    else:
        raise ValueError(f"Unsupported source_type: {args.source_type}")

    manifest = build_clean_faces_dataset(
        identity_groups=groups,
        output_dir=args.output_dir,
        detector=detector,
        num_ids=args.num_ids,
        images_per_id=args.images_per_id,
        image_size=args.image_size,
        crop_mode=args.crop_mode,
        face_margin=args.face_margin,
        min_confidence=args.min_confidence,
        min_face_size=args.min_face_size,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(
        f"[prepare_dataset] Built {manifest['total_images']} images "
        f"({manifest['num_identities']} IDs × {manifest['images_per_identity']}) "
        f"in {manifest['output_dir']} | face_detection_rate={manifest['face_detection_rate']:.2%} "
        f"| backend={manifest['detector_backend']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
