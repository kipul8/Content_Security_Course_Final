"""模块 D 演示后端：Mock 占位与 A/B/C 真实接口的可选接入。

`use_mock=True` 时不加载任何大模型权重，保证无 GPU 也能跑通 3 个 Tab。
`use_mock=False` 时按模块是否已合入 `main` 动态导入；缺失模块会返回可读错误，
不会让整个 Gradio 进程崩溃。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from src.attacks.d_runtime import apply_social_channel, clear_cuda_cache, load_protocol, resolve_device
from src.common.io_utils import make_perturbation_vis
from src.defenses.base import ProtectorConfig, ProtectionResult

REPO_ROOT = Path(__file__).resolve().parents[2]
VOID_GUARD_YAML = REPO_ROOT / "configs" / "void_guard_modes.yaml"
VOID_BASE_YAML = REPO_ROOT / "configs" / "void_base.yaml"
CLEAN_DIR = REPO_ROOT / "data" / "clean_faces"
RUN_LOCK = threading.Lock()

MODE_EPS = {
    "light": 8.0 / 255.0,
    "balanced": 12.0 / 255.0,
    "strong": 16.0 / 255.0,
}


def _font(size: int = 18) -> ImageFont.ImageFont:
    for name in ("msyh.ttc", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_placeholder_portrait(seed: int = 0, size: int = 512) -> Image.Image:
    """生成可区分的示意图人像，仅用于 Mock 演示，不代表真实数据集。"""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    bg = np.array([210, 220, 230], dtype=np.int16) + rng.integers(-12, 12, size=3)
    canvas[:] = np.clip(bg, 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size // 2, int(size * 0.46)
    face = ((xx - cx) ** 2) / (size * 0.18) ** 2 + ((yy - cy) ** 2) / (size * 0.24) ** 2 <= 1.0
    skin = np.array([214, 176, 148], dtype=np.int16) + int(seed) * 6
    canvas[face] = np.clip(skin, 0, 255).astype(np.uint8)
    image = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(image)
    eye_y = int(size * 0.42)
    draw.ellipse((cx - 70, eye_y - 12, cx - 40, eye_y + 12), fill=(40, 40, 40))
    draw.ellipse((cx + 40, eye_y - 12, cx + 70, eye_y + 12), fill=(40, 40, 40))
    draw.arc((cx - 40, cy + 20, cx + 40, cy + 70), start=20, end=160, fill=(120, 60, 60), width=4)
    draw.text((16, 16), f"MOCK-{seed + 1:02d}", fill=(30, 30, 30), font=_font(22))
    return image


def list_quick_portraits() -> list[tuple[str, Image.Image]]:
    """优先读取本地测试集前 3 张，否则回退到示意图。"""
    samples: list[tuple[str, Image.Image]] = []
    if CLEAN_DIR.is_dir():
        for id_dir in sorted(p for p in CLEAN_DIR.iterdir() if p.is_dir() and p.name.startswith("id_")):
            images = sorted(id_dir.glob("img_*.png"))
            if images:
                with Image.open(images[0]) as image:
                    samples.append((f"{id_dir.name}/{images[0].name}", image.convert("RGB")))
            if len(samples) >= 3:
                break
    while len(samples) < 3:
        idx = len(samples)
        samples.append((f"mock_{idx + 1:02d}", make_placeholder_portrait(idx)))
    return samples[:3]


def _to_rgb(image: Image.Image | np.ndarray | None) -> Image.Image:
    if image is None:
        raise ValueError("请先上传或选择一张人像。")
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    return image.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)


def _psnr_ssim(clean: Image.Image, protected: Image.Image) -> tuple[float, float]:
    a = np.asarray(clean.convert("RGB"), dtype=np.float32)
    b = np.asarray(protected.convert("RGB"), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((255.0**2) / mse))
    try:
        from skimage.metrics import structural_similarity

        ssim = float(structural_similarity(a, b, channel_axis=2, data_range=255.0))
    except Exception:
        ssim = float(1.0 - mse / (255.0**2))
    return psnr, ssim


def resolve_method(base_method: str, use_id_loss: bool, use_eot: bool) -> str:
    """把 UI 上的方法与创新开关映射到全局 method 枚举。"""
    if base_method in {"photoguard", "void"}:
        return base_method
    if use_id_loss and use_eot:
        return "void_guard"
    if use_id_loss:
        return "void_id"
    if use_eot:
        return "void_eot"
    return "void"


def mock_protect(
    image: Image.Image,
    mode: str = "balanced",
    method: str = "void_guard",
) -> ProtectionResult:
    """用受 ε 约束的确定性微扰模拟加盾，保证肉眼几乎无差、热力图可见。"""
    started = time.perf_counter()
    clean = _to_rgb(image)
    eps = MODE_EPS.get(mode, MODE_EPS["balanced"])
    arr = np.asarray(clean, dtype=np.float32) / 255.0
    rng = np.random.default_rng(abs(hash((method, mode))) % (2**32))
    noise = rng.uniform(-1.0, 1.0, size=arr.shape).astype(np.float32)
    gray = arr.mean(axis=2, keepdims=True)
    texture = np.abs(arr - gray).mean(axis=2, keepdims=True)
    mask = 0.35 + 0.65 * (texture / (texture.max() + 1e-6))
    protected = np.clip(arr + eps * noise * mask, 0.0, 1.0)
    protected_img = Image.fromarray(np.round(protected * 255.0).astype(np.uint8), mode="RGB")
    vis = make_perturbation_vis(clean, protected_img, amplify=10.0)
    psnr, ssim = _psnr_ssim(clean, protected_img)
    elapsed = time.perf_counter() - started
    return ProtectionResult(
        protected_image=protected_img,
        perturbation_vis=vis,
        metrics={"psnr": psnr, "ssim": ssim, "lpips": float("nan"), "elapsed_sec": elapsed},
        meta={
            "caption": "mock protection",
            "face_detected": True,
            "method": method,
            "mode": mode,
            "config": {"eps": eps, "mock": True},
        },
    )


def _try_real_protect(image: Image.Image, method: str, mode: str) -> ProtectionResult:
    device = resolve_device()
    if method == "photoguard":
        from src.defenses.photoguard_baseline import PhotoGuardDefense

        defense = PhotoGuardDefense(device=device)
        cfg = ProtectorConfig.from_yaml(VOID_GUARD_YAML, mode="light", for_demo=True)
        return defense.protect(image, cfg)
    if method == "void":
        from src.defenses.void_wrapper import VoidDefense

        defense = VoidDefense(device=device)
        cfg = ProtectorConfig.from_yaml(VOID_BASE_YAML, for_demo=True)
        return defense.protect(image, cfg)
    try:
        from src.defenses.void_guard import VoidGuardDefense
    except ModuleNotFoundError as exc:
        raise RuntimeError("模块 B 的 void_guard.py 尚未合入当前代码，无法真实运行 VOID-Guard。") from exc
    defense = VoidGuardDefense(device=device)
    cfg = ProtectorConfig.from_yaml(VOID_GUARD_YAML, mode=mode if mode in MODE_EPS else "balanced", for_demo=True)
    if method == "void_id":
        cfg.use_id_loss = True
        cfg.use_eot = False
    elif method == "void_eot":
        cfg.use_id_loss = False
        cfg.use_eot = True
    elif method == "void":
        cfg.use_id_loss = False
        cfg.use_eot = False
    return defense.protect(image, cfg)


@dataclass
class AttackDemoResult:
    unprotected: Image.Image
    protected: Image.Image
    unprotected_ism: float | None = None
    protected_ism: float | None = None
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _overlay_banner(image: Image.Image, text: str, color: tuple[int, int, int]) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 470, 512, 512), fill=color)
    draw.text((12, 480), text, fill=(255, 255, 255), font=_font(18))
    return out


def mock_attack(
    clean: Image.Image,
    protected: Image.Image,
    prompt: str,
    scene: str,
    simulate_social: bool,
) -> AttackDemoResult:
    """Mock 攻防：未保护图被明显改写，保护图崩坏；可选先做社交压缩。"""
    src_clean = _to_rgb(clean)
    src_prot = _to_rgb(protected)
    if simulate_social:
        src_clean = apply_social_channel(src_clean, "social_combo")
        src_prot = apply_social_channel(src_prot, "social_combo")
    if scene == "faceid_swap":
        attacked_clean = ImageEnhance.Color(src_clean).enhance(1.35)
        attacked_clean = _overlay_banner(attacked_clean, "UNPROTECTED SWAP", (160, 40, 40))
        attacked_prot = src_prot.filter(ImageFilter.GaussianBlur(radius=6))
        attacked_prot = _overlay_banner(attacked_prot, "IDENTITY BLOCKED", (30, 110, 70))
        return AttackDemoResult(attacked_clean, attacked_prot, 0.74, 0.18, f"Mock FaceID · {prompt}")
    attacked_clean = ImageEnhance.Contrast(src_clean).enhance(1.2)
    attacked_clean = _overlay_banner(attacked_clean, "UNPROTECTED EDIT", (160, 40, 40))
    noise = np.asarray(src_prot, dtype=np.int16)
    rng = np.random.default_rng(7)
    noise = np.clip(noise + rng.integers(-70, 70, size=noise.shape), 0, 255).astype(np.uint8)
    attacked_prot = Image.fromarray(noise, mode="RGB")
    attacked_prot = _overlay_banner(attacked_prot, "PROTECTED COLLAPSE", (30, 110, 70))
    return AttackDemoResult(attacked_clean, attacked_prot, None, None, f"Mock Inpaint · {prompt}")


def _compute_ism(reference: Image.Image, generated: Image.Image) -> float | None:
    try:
        from src.evaluation.defense_metrics import compute_ism

        return compute_ism(reference, generated)
    except Exception:
        return None


def real_attack(
    clean: Image.Image,
    protected: Image.Image,
    prompt: str,
    scene: str,
    simulate_social: bool,
) -> AttackDemoResult:
    protocol = load_protocol()
    src_clean = _to_rgb(clean)
    src_prot = _to_rgb(protected)
    if simulate_social:
        src_clean = apply_social_channel(src_clean, "social_combo", protocol)
        src_prot = apply_social_channel(src_prot, "social_combo", protocol)

    from src.attacks.base import AttackConfig

    if scene == "faceid_swap":
        try:
            from src.attacks.run_faceid_swap import FaceIDSwapRunner
        except ModuleNotFoundError as exc:
            raise RuntimeError("模块 C 的 FaceID 攻击脚本尚未合入，请先使用 Mock 演示或等待 C 合并。") from exc
        runner = FaceIDSwapRunner(device=resolve_device())
        settings = protocol["attacks"]["faceid_swap"]
        cfg = AttackConfig(
            attack_type="faceid_swap",
            prompts=[prompt],
            seed=int(protocol.get("seed", 42)),
            num_inference_steps=int(settings.get("num_inference_steps", 30)),
            guidance_scale=float(settings.get("guidance_scale", 7.5)),
            extra={k: v for k, v in settings.items() if k != "prompts"},
        )
    else:
        try:
            from src.attacks.run_inpaint_sdedit import InpaintSDEditRunner
        except ModuleNotFoundError as exc:
            raise RuntimeError("模块 C 的 Inpaint 攻击脚本尚未合入，请先使用 Mock 演示或等待 C 合并。") from exc
        runner = InpaintSDEditRunner(device=resolve_device())
        settings = protocol["attacks"]["inpaint_sdedit"]
        cfg = AttackConfig(
            attack_type="inpaint_sdedit",
            prompts=[prompt],
            seed=int(protocol.get("seed", 42)),
            num_inference_steps=int(settings.get("num_inference_steps", 50)),
            guidance_scale=float(settings.get("guidance_scale", 7.5)),
            strength=float(settings.get("strength", 0.70)),
            extra={k: v for k, v in settings.items() if k not in {"prompts"}},
        )

    unprotected = runner.run([src_clean], cfg)[0]
    protected_out = runner.run([src_prot], cfg)[0]
    clear_cuda_cache()
    return AttackDemoResult(
        unprotected=unprotected,
        protected=protected_out,
        unprotected_ism=_compute_ism(src_clean, unprotected) if scene == "faceid_swap" else None,
        protected_ism=_compute_ism(src_clean, protected_out) if scene == "faceid_swap" else None,
        note=prompt,
    )


def protect_image(
    image: Image.Image | np.ndarray | None,
    mode: str,
    base_method: str,
    use_id_loss: bool,
    use_eot: bool,
    use_mock: bool,
) -> tuple[Image.Image, Image.Image, Image.Image, str]:
    clean = _to_rgb(image)
    method = resolve_method(base_method, use_id_loss, use_eot)
    if use_mock:
        result = mock_protect(clean, mode=mode, method=method)
    else:
        result = _try_real_protect(clean, method=method, mode=mode)
        clear_cuda_cache()
    metrics = result.metrics
    card = (
        f"method = {method}    mode = {mode}\n"
        f"PSNR = {metrics.get('psnr', float('nan')):.2f} dB\n"
        f"SSIM = {metrics.get('ssim', float('nan')):.4f}\n"
        f"LPIPS = {metrics.get('lpips', float('nan')):.4f}\n"
        f"耗时 = {metrics.get('elapsed_sec', float('nan')):.2f} s"
    )
    return clean, result.protected_image, result.perturbation_vis, card


def run_attack_demo(
    clean: Image.Image | np.ndarray | None,
    protected: Image.Image | np.ndarray | None,
    prompt: str,
    scene: str,
    simulate_social: bool,
    use_mock: bool,
) -> tuple[Image.Image, Image.Image, str]:
    if protected is None:
        raise ValueError("请先在 Tab 1 完成加盾，或上传保护图。")
    clean_img = _to_rgb(clean)
    prot_img = _to_rgb(protected)
    result = mock_attack(clean_img, prot_img, prompt, scene, simulate_social) if use_mock else real_attack(
        clean_img, prot_img, prompt, scene, simulate_social
    )
    lines = [result.note or prompt]
    if result.unprotected_ism is not None:
        lines.append(f"未保护 ISM = {result.unprotected_ism:.3f}  （越高越像本人，高危）")
    if result.protected_ism is not None:
        verdict = "身份阻断成功" if result.protected_ism < 0.30 else "仍可能泄露身份"
        lines.append(f"保护后 ISM = {result.protected_ism:.3f}  → {verdict}")
    if simulate_social:
        lines.append("已先模拟微信转发压缩：Resize 0.75 + JPEG Q=75")
    return result.unprotected, result.protected, "\n".join(lines)


def load_gallery_manifest(demo_cache_dir: str | Path) -> dict[str, Any]:
    manifest = Path(demo_cache_dir) / "manifest.json"
    if not manifest.is_file():
        return {"items": []}
    return json.loads(manifest.read_text(encoding="utf-8"))


def gallery_choices(demo_cache_dir: str | Path) -> dict[str, list[str]]:
    payload = load_gallery_manifest(demo_cache_dir)
    items = payload.get("items", [])
    ids = sorted({str(item.get("id", "")) for item in items if item.get("id")})
    channels = sorted({str(item.get("channel", "clean")) for item in items})
    attacks = sorted({str(item.get("attack_type", "lora_mimicry")) for item in items})
    return {
        "ids": ids or ["id_01"],
        "channels": channels or ["clean", "jpeg75", "social_combo"],
        "attacks": attacks or ["lora_mimicry"],
    }


def _open_cache_image(root: Path, rel: str | None, fallback_text: str) -> Image.Image:
    if rel:
        path = root / rel
        if path.is_file():
            with Image.open(path) as image:
                return image.convert("RGB")
    return make_placeholder_portrait(abs(hash(fallback_text)) % 9)


def render_gallery(
    demo_cache_dir: str | Path,
    identity_id: str,
    channel: str,
    attack_type: str,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image, Image.Image, str]:
    root = Path(demo_cache_dir)
    payload = load_gallery_manifest(root)
    match = None
    for item in payload.get("items", []):
        if (
            str(item.get("id")) == identity_id
            and str(item.get("channel", "clean")) == channel
            and str(item.get("attack_type", "lora_mimicry")) == attack_type
        ):
            match = item
            break
    if match is None and payload.get("items"):
        match = payload["items"][0]
    if match is None:
        blank = make_placeholder_portrait(3)
        note = (
            "尚未找到 data/demo_cache/manifest.json。\n"
            "Tab 3 需要模块 C/D 预渲染的真实实验图；当前显示 Mock 占位，不能当作实验结果。"
        )
        return blank, blank, blank, blank, blank, note
    metrics = match.get("metrics", {})
    note = (
        f"{match.get('label', identity_id)} | {channel} | {attack_type}\n"
        f"prompt: {match.get('prompt', '')}\n"
        f"ISM  unprotected={metrics.get('unprotected_ism', 'n/a')}  "
        f"void={metrics.get('void_ism', 'n/a')}  "
        f"void_guard={metrics.get('void_guard_ism', 'n/a')}"
    )
    return (
        _open_cache_image(root, match.get("clean_img"), "clean"),
        _open_cache_image(root, match.get("protected_img"), "protected"),
        _open_cache_image(root, match.get("attack_unprotected"), "atk-clean"),
        _open_cache_image(root, match.get("attack_void"), "atk-void"),
        _open_cache_image(root, match.get("attack_void_guard"), "atk-guard"),
        note,
    )
