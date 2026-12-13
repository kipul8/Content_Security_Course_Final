"""主动免疫防御模块核心接口契约（受 CODEOWNERS 保护）。

所有防御方法（PhotoGuard、原版 VOID、消融变体与 VOID-Guard）必须实现 BaseDefense，
并统一使用 ProtectorConfig 与 ProtectionResult 进行数据交互。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.common.io_utils import load_yaml

if TYPE_CHECKING:
    from PIL import Image


ModeName = Literal["light", "balanced", "strong"]


@dataclass
class ProtectorConfig:
    """主动免疫加盾统一配置契约（见 技术文档.md §4.2）。"""

    mode: ModeName = "balanced"
    eps: float = 12.0 / 255.0
    step_size: float = 1.5 / 255.0
    num_steps: int = 300
    use_id_loss: bool = True
    use_eot: bool = True
    use_face_aware_mask: bool = True
    jnd_top_ratio: float = 0.50
    face_gamma: float = 0.50
    lambda_eua: float = 10.0
    lambda_gsc: float = 1.0
    lambda_id: float = 1.0
    eot_samples: int = 2
    tpos_partitions: int = 4
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        mode: ModeName = "balanced",
        for_demo: bool = False,
    ) -> "ProtectorConfig":
        """从 configs/void_guard_modes.yaml 或 configs/void_base.yaml 加载配置。"""
        raw = load_yaml(yaml_path)

        # 兼容 void_guard_modes.yaml（含三档 modes）
        if "modes" in raw:
            if mode not in raw["modes"]:
                raise ValueError(f"Unknown mode '{mode}'. Available: {list(raw['modes'].keys())}")
            m_cfg = raw["modes"][mode]
            weights = raw.get("loss_weights", {})
            masking = raw.get("masking", {})
            eot_cfg = m_cfg.get("eot", {})
            return cls(
                mode=mode,
                eps=float(m_cfg["eps"]),
                step_size=float(m_cfg["step_size"]),
                num_steps=int(m_cfg["num_steps_demo" if for_demo else "num_steps_eval"]),
                use_id_loss=bool(raw.get("id_proxies", {}).get("enabled", True)),
                use_eot=bool(eot_cfg.get("enabled", True)),
                use_face_aware_mask=bool(masking.get("use_face_aware_mask", True)),
                jnd_top_ratio=float(masking.get("jnd_top_ratio", 0.50)),
                face_gamma=float(masking.get("face_gamma", 0.50)),
                lambda_eua=float(weights.get("lambda_eua", 10.0)),
                lambda_gsc=float(weights.get("lambda_gsc", 1.0)),
                lambda_id=float(weights.get("lambda_id", 1.0)),
                eot_samples=int(eot_cfg.get("num_samples", 2)),
                tpos_partitions=int(m_cfg.get("tpos_partitions", 4)),
                seed=int(raw.get("seed", 42)),
                extra={
                    "surrogate": raw.get("surrogate", {}),
                    "id_proxies": raw.get("id_proxies", {}),
                    "eot": eot_cfg,
                },
            )

        # 兼容 void_base.yaml（无三档嵌套）
        opt = raw.get("optimization", {})
        masking = raw.get("masking", {})
        modules = raw.get("modules", {})
        return cls(
            mode="light",
            eps=float(opt.get("eps", 8.0 / 255.0)),
            step_size=float(opt.get("step_size", 1.0 / 255.0)),
            num_steps=int(opt.get("num_steps", 500)),
            use_id_loss=bool(modules.get("use_id_loss", False)),
            use_eot=bool(modules.get("use_eot", False)),
            use_face_aware_mask=bool(masking.get("use_face_aware_mask", False)),
            jnd_top_ratio=float(masking.get("jnd_top_ratio", 0.50)),
            lambda_eua=float(opt.get("lambda_eua", 10.0)),
            lambda_gsc=float(opt.get("lambda_gsc", 1.0)),
            lambda_id=0.0,
            eot_samples=1,
            tpos_partitions=int(opt.get("tpos_partitions", 4)),
            seed=int(raw.get("seed", 42)),
            extra={"surrogate": raw.get("surrogate", {})},
        )


@dataclass
class ProtectionResult:
    """单张图像加盾的标准化返回结构。"""

    protected_image: "Image.Image"
    perturbation_vis: "Image.Image"
    metrics: dict[str, float]
    meta: dict[str, Any] = field(default_factory=dict)


class BaseDefense(ABC):
    """主动免疫防御抽象基类。"""

    name: str = "base_defense"

    @abstractmethod
    def protect(self, image: "Image.Image", cfg: ProtectorConfig) -> ProtectionResult:
        """对输入单张人像图像生成免疫发布副本并返回视觉指标与元信息。"""
