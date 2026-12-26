"""模块 A 离线单元测试（纯 CPU 轻量 Mock，不触发真实 GPU 大模型实验）。

覆盖范围：
    - configs/void_base.yaml 与 configs/void_guard_modes.yaml 加载契约
    - src/defenses/_baseline_utils.py（TD-JND 感知图、HGPM Top-50% 掩膜、视觉指标）
    - src/defenses/photoguard_baseline.py（BaseDefense 接口、PGD 损失下降、L_inf 约束）
    - src/defenses/void_wrapper.py（EUA+GSC 梯度反传、HGPM 掩膜约束、TPOS、sequential CFG）
    - scripts/prepare_dataset.py（folder / celeba_hq 构建、质量筛选、512×512 裁剪、FaceBoxMeta 缓存与校验）
    - scripts/run_baseline_defenses.py（批量执行、断点续跑跳过、CSV 指标落盘）
    - notebooks/01_env_and_void_repro.ipynb（JSON 合法性与 Clear All Outputs 合规检查）
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from scripts.prepare_dataset import (
    FaceDetectorBackend,
    build_clean_faces_dataset,
    discover_identities_from_celeba_hq,
    discover_identities_from_folder,
    load_landmarks_cache,
    validate_clean_faces_dir,
)
from scripts.run_baseline_defenses import run_batch_baseline
from src.common.face_align import FaceBoxMeta
from src.defenses._baseline_utils import (
    build_hgpm_mask,
    compute_td_jnd_map,
    compute_visual_metrics,
)
from src.defenses.base import BaseDefense, ProtectionResult, ProtectorConfig
from src.defenses.photoguard_baseline import PhotoGuardBaseline, PhotoGuardDefense
from src.defenses.void_wrapper import VOIDWrapper, VoidDefense, inspect_official_void_repo


# ---------------------------------------------------------------------------
# 轻量可微 Mock SD 组件（仅用于离线 CPU 单测，验证数学流程与梯度连通性）
# ---------------------------------------------------------------------------


@dataclass
class _MockLatentDist:
    mean: torch.Tensor
    logvar: torch.Tensor

    @property
    def std(self) -> torch.Tensor:
        return torch.exp(0.5 * self.logvar.clamp(-10.0, 4.0))


class _MockVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.18215)
        self.enc_mean = nn.Conv2d(3, 4, kernel_size=4, stride=4)
        self.enc_logvar = nn.Conv2d(3, 4, kernel_size=4, stride=4)
        self.slicing_enabled = False

    def enable_slicing(self) -> None:
        self.slicing_enabled = True

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        mean = self.enc_mean(x)
        logvar = self.enc_logvar(x)
        return SimpleNamespace(latent_dist=_MockLatentDist(mean=mean, logvar=logvar))


class _MockUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(8, 4)
        self.grad_ckpt_enabled = False

    def enable_gradient_checkpointing(self) -> None:
        self.grad_ckpt_enabled = True

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> SimpleNamespace:
        t_scale = (timestep.float() / 1000.0).view(-1, 1, 1, 1)
        cond_bias = self.cond_proj(encoder_hidden_states.mean(dim=1)).view(-1, 4, 1, 1)
        # 显式令条件输出依赖 sample 与 cond_bias 的交互，确保 L_GSC 对输入图像有非零梯度
        out = self.conv(sample) * (1.0 + 0.5 * cond_bias) + 0.1 * t_scale * cond_bias
        return SimpleNamespace(sample=out)


class _MockTokenizer:
    model_max_length = 8

    def __call__(self, prompts, padding="max_length", max_length=8, truncation=True, return_tensors="pt"):
        ids = []
        for p in prompts:
            vals = [((ord(ch) % 15) + 1) for ch in p[:max_length]]
            vals += [0] * (max_length - len(vals))
            ids.append(vals)
        return SimpleNamespace(input_ids=torch.tensor(ids, dtype=torch.long))


class _MockTextEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(20, 8)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.emb(input_ids),)


class _MockDDPMScheduler:
    def __init__(self, num_train_timesteps: int = 1000) -> None:
        self.config = SimpleNamespace(num_train_timesteps=num_train_timesteps)
        betas = torch.linspace(1e-4, 0.02, num_train_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        alpha_bar = self.alphas_cumprod.to(original_samples.device)[timesteps].view(-1, 1, 1, 1)
        return torch.sqrt(alpha_bar) * original_samples + torch.sqrt(1.0 - alpha_bar) * noise


def _make_textured_portrait_pil(size: int = 64, seed: int = 0) -> Image.Image:
    """生成左半平滑（类皮肤）、右半高频纹理（类发丝）的合成 RGB 测试图。"""
    rng = np.random.default_rng(seed)
    arr = np.full((size, size, 3), 160, dtype=np.float32)
    # 右半注入高频纹理条纹与随机噪声
    xx, yy = np.meshgrid(np.arange(size), np.arange(size))
    texture = 45.0 * np.sin(xx * 1.3) * np.cos(yy * 1.1) + rng.normal(0.0, 15.0, size=(size, size))
    arr[:, size // 2 :, 0] += texture[:, size // 2 :]
    arr[:, size // 2 :, 1] += 0.8 * texture[:, size // 2 :]
    arr[:, size // 2 :, 2] += 0.6 * texture[:, size // 2 :]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 1. YAML 配置契约测试
# ---------------------------------------------------------------------------


def test_yaml_configs_load() -> None:
    base_cfg = ProtectorConfig.from_yaml("configs/void_base.yaml")
    assert math.isclose(base_cfg.eps, 8.0 / 255.0, rel_tol=1e-4)
    assert base_cfg.num_steps == 500
    assert base_cfg.use_id_loss is False
    assert base_cfg.use_eot is False

    for mode in ("light", "balanced", "strong"):
        cfg = ProtectorConfig.from_yaml("configs/void_guard_modes.yaml", mode=mode)
        assert cfg.mode == mode
        assert cfg.eps > 0


# ---------------------------------------------------------------------------
# 2. TD-JND 与 HGPM 感知掩膜测试
# ---------------------------------------------------------------------------


def test_td_jnd_and_hgpm_mask_behavior() -> None:
    img = _make_textured_portrait_pil(size=64, seed=42)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    jnd = compute_td_jnd_map(tensor)
    assert jnd.shape == (1, 1, 64, 64)
    assert torch.isfinite(jnd).all()
    assert float(jnd.min().item()) >= 0.0

    # 高频纹理半区（右半）的 TD-JND 显著高于平滑皮肤半区（左半）
    smooth_mean = float(jnd[:, :, :, 4:28].mean().item())
    texture_mean = float(jnd[:, :, :, 36:60].mean().item())
    assert texture_mean > smooth_mean * 1.5

    mask = build_hgpm_mask(tensor, top_ratio=0.50)
    assert mask.shape == (1, 1, 64, 64)
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})
    assert math.isclose(float(mask.mean().item()), 0.50, abs_tol=1e-3)

    # 即使全图常数，topk 依然保证精确比例而非全 1
    const_tensor = torch.full((1, 3, 32, 32), 0.5)
    const_mask = build_hgpm_mask(const_tensor, top_ratio=0.50)
    assert math.isclose(float(const_mask.mean().item()), 0.50, abs_tol=1e-3)


def test_visual_metrics_sanity() -> None:
    img = _make_textured_portrait_pil(size=64, seed=1)
    same = compute_visual_metrics(img, img, compute_lpips=False)
    assert math.isinf(same["psnr"])
    assert math.isclose(same["ssim"], 1.0, abs_tol=1e-5)

    arr = np.asarray(img, dtype=np.int16)
    noisy = Image.fromarray(np.clip(arr + 4, 0, 255).astype(np.uint8), mode="RGB")
    diff_m = compute_visual_metrics(img, noisy, compute_lpips=False)
    assert 30.0 < diff_m["psnr"] < 45.0
    assert 0.90 < diff_m["ssim"] < 1.0


# ---------------------------------------------------------------------------
# 3. PhotoGuardBaseline 单元测试
# ---------------------------------------------------------------------------


def test_photoguard_baseline_reduces_encoder_loss_and_respects_budget() -> None:
    torch.manual_seed(0)
    mock_vae = _MockVAE()
    defense = PhotoGuardBaseline(
        device="cpu",
        image_size=64,
        compute_lpips=False,
        vae=mock_vae,
    )
    assert isinstance(defense, BaseDefense)
    assert defense.name == "photoguard"
    assert mock_vae.slicing_enabled is True

    cfg = ProtectorConfig(
        mode="light",
        eps=12.0 / 255.0,
        step_size=2.0 / 255.0,
        num_steps=8,
        seed=42,
        extra={"surrogate": {"image_size": 64}},
    )
    clean_img = _make_textured_portrait_pil(size=64, seed=7)
    result = defense.protect(clean_img, cfg)

    assert isinstance(result, ProtectionResult)
    assert result.protected_image.size == (64, 64)
    assert result.perturbation_vis.size == (64, 64)
    assert result.metrics["best_loss"] < result.metrics["initial_loss"]
    assert result.metrics["linf_actual"] <= cfg.eps + 1e-6

    # 检查量化为 uint8 PNG 后的像素级 L_inf 不超出 eps + 1 像素级量化误差
    max_diff = float(
        np.abs(
            np.asarray(result.protected_image, dtype=np.float32)
            - np.asarray(clean_img, dtype=np.float32)
        ).max()
        / 255.0
    )
    assert max_diff <= cfg.eps + (1.0 / 255.0) + 1e-6
    assert result.metrics["psnr"] > 28.0
    assert result.meta["method"] == "photoguard"
    assert result.meta["mode"] == "light"
    assert isinstance(result.meta["face_detected"], bool)
    assert PhotoGuardDefense is PhotoGuardBaseline


# ---------------------------------------------------------------------------
# 4. VOIDWrapper 单元测试（EUA + GSC + HGPM + TPOS）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sequential_cfg", [False, True])
def test_void_wrapper_full_pipeline_and_mask_isolation(sequential_cfg: bool) -> None:
    torch.manual_seed(123)
    mock_vae = _MockVAE()
    mock_unet = _MockUNet()
    mock_te = _MockTextEncoder()
    mock_tok = _MockTokenizer()
    mock_sched = _MockDDPMScheduler(num_train_timesteps=1000)

    wrapper = VOIDWrapper(
        device="cpu",
        image_size=64,
        sequential_cfg=sequential_cfg,
        compute_lpips=False,
        vae=mock_vae,
        unet=mock_unet,
        text_encoder=mock_te,
        tokenizer=mock_tok,
        scheduler=mock_sched,
        captioner=lambda im: "a closeup portrait of a smiling person",
    )
    assert isinstance(wrapper, BaseDefense)
    assert wrapper.name == "void"
    assert mock_vae.slicing_enabled is True
    assert mock_unet.grad_ckpt_enabled is True

    cfg = ProtectorConfig(
        mode="light",
        eps=8.0 / 255.0,
        step_size=2.0 / 255.0,
        num_steps=6,
        jnd_top_ratio=0.50,
        lambda_eua=10.0,
        lambda_gsc=1.0,
        tpos_partitions=4,
        seed=42,
        extra={
            "surrogate": {"image_size": 64},
            "log_grad_norms": True,
        },
    )
    clean_img = _make_textured_portrait_pil(size=64, seed=9)
    result = wrapper.protect(clean_img, cfg)

    assert isinstance(result, ProtectionResult)
    assert result.protected_image.size == (64, 64)
    assert result.perturbation_vis.size == (64, 64)
    assert result.meta["caption"] == "a closeup portrait of a smiling person"
    assert result.meta["mode"] == "light"
    assert isinstance(result.meta["face_detected"], bool)
    assert VoidDefense is VOIDWrapper
    assert result.meta["tpos_updates"] >= 1
    assert result.meta["nonfinite_grad_steps"] == 0

    # 验证 EUA 与 GSC 两个分支的梯度均成功反传（非零且有限）
    diag = result.meta["grad_norm_diag"]
    assert diag["step0_grad_l1_eua"] > 0.0
    assert diag["step0_grad_l1_gsc"] > 0.0
    assert math.isfinite(diag["step0_grad_l1_eua"])
    assert math.isfinite(diag["step0_grad_l1_gsc"])

    # 验证扰动严格局限在 HGPM 掩膜内部（掩膜外像素与原图 100% 一致）
    clean_arr = np.asarray(clean_img, dtype=np.float32)
    prot_arr = np.asarray(result.protected_image, dtype=np.float32)
    mask = build_hgpm_mask(
        torch.from_numpy(clean_arr / 255.0).permute(2, 0, 1).unsqueeze(0),
        top_ratio=0.50,
    )[0, 0].numpy()
    outside_diff = np.abs(prot_arr - clean_arr)[mask == 0.0]
    assert float(outside_diff.max()) == 0.0

    # 验证 L_inf 预算与视觉保真度
    assert result.metrics["linf_actual"] <= cfg.eps + 1e-6
    assert result.metrics["psnr"] > 30.0


def test_inspect_official_void_repo(tmp_path: Path) -> None:
    missing = inspect_official_void_repo(tmp_path / "does_not_exist")
    assert missing["exists"] is False

    repo = tmp_path / "VOID_official"
    repo.mkdir()
    (repo / "run_void.py").write_text("print('void')\n", encoding="utf-8")
    (repo / "requirements.txt").write_text("diffusers==0.25.0\ntransformers==4.36.0\n", encoding="utf-8")

    found = inspect_official_void_repo(repo)
    assert found["exists"] is True
    assert "run_void.py" in found["python_files"]
    assert "requirements.txt:diffusers" in found["pinned_packages"]


# ---------------------------------------------------------------------------
# 5. scripts/prepare_dataset.py 单元测试
# ---------------------------------------------------------------------------


def _synthetic_face_detector(img: Image.Image) -> tuple[FaceBoxMeta, int]:
    """根据图像绿色通道均值区分有效人像（> 30）与无效黑图（<= 30）。"""
    arr = np.asarray(img, dtype=np.float32)
    if float(arr[:, :, 1].mean()) <= 30.0:
        return FaceBoxMeta(face_detected=False), 0
    w, h = img.size
    x1, y1, x2, y2 = 0.25 * w, 0.20 * h, 0.75 * w, 0.75 * h
    kps = [
        (0.40 * w, 0.42 * h),
        (0.60 * w, 0.42 * h),
        (0.50 * w, 0.54 * h),
        (0.42 * w, 0.65 * h),
        (0.58 * w, 0.65 * h),
    ]
    return FaceBoxMeta(face_detected=True, bbox_xyxy=(x1, y1, x2, y2), landmarks_5pt=kps, confidence=0.99), 1


def test_prepare_dataset_folder_and_validate(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_vggface2"
    for pid in ("person_a", "person_b", "person_c"):
        pdir = raw_dir / pid
        pdir.mkdir(parents=True)
        for idx in range(4):
            img = _make_textured_portrait_pil(size=256, seed=idx + hash(pid) % 100)
            img.save(pdir / f"sample_{idx}.jpg", format="JPEG")
        # 混入 1 张无效纯黑图，测试自动剔除能力
        Image.new("RGB", (256, 256), color=(5, 5, 5)).save(pdir / "invalid_dark.jpg", format="JPEG")

    groups = discover_identities_from_folder(raw_dir)
    assert len(groups) == 3

    detector = FaceDetectorBackend(custom_fn=_synthetic_face_detector)
    out_dir = tmp_path / "clean_faces"
    manifest = build_clean_faces_dataset(
        identity_groups=groups,
        output_dir=out_dir,
        detector=detector,
        num_ids=2,
        images_per_id=3,
        image_size=512,
        crop_mode="face_centered",
        seed=42,
    )

    assert manifest["total_images"] == 6
    assert manifest["face_detection_rate"] == 1.0
    assert (out_dir / "id_01/img_01.png").exists()
    assert (out_dir / "id_02/img_03.png").exists()

    with Image.open(out_dir / "id_01/img_01.png") as saved_im:
        assert saved_im.size == (512, 512)
        assert saved_im.mode == "RGB"

    cache = load_landmarks_cache(out_dir / "landmarks.json")
    assert len(cache) == 6
    assert cache["id_01/img_01.png"].face_detected is True
    assert len(cache["id_01/img_01.png"].landmarks_5pt) == 5

    # validate 模式核验通过
    val_ok = validate_clean_faces_dir(out_dir, detector=detector, expected_size=512, write_cache=True)
    assert val_ok["passed"] is True
    assert val_ok["face_detection_rate"] == 1.0

    # 替换一张黑图后 validate 应准确报错
    Image.new("RGB", (512, 512), color=(0, 0, 0)).save(out_dir / "id_01/img_01.png", format="PNG")
    val_fail = validate_clean_faces_dir(out_dir, detector=detector, expected_size=512, write_cache=False)
    assert val_fail["passed"] is False
    assert val_fail["face_detection_rate"] < 1.0


def test_discover_celeba_hq_identity_map(tmp_path: Path) -> None:
    img_dir = tmp_path / "celeba_imgs"
    img_dir.mkdir()
    map_txt = tmp_path / "CelebA-HQ-identity.txt"
    lines = []
    for idx in range(6):
        fname = f"{idx:05d}.jpg"
        _make_textured_portrait_pil(size=128, seed=idx).save(img_dir / fname)
        ident = "101" if idx < 3 else "202"
        lines.append(f"{fname} {ident}")
    map_txt.write_text("\n".join(lines), encoding="utf-8")

    groups = discover_identities_from_celeba_hq(img_dir, map_txt)
    assert set(groups.keys()) == {"101", "202"}
    assert len(groups["101"]) == 3
    assert len(groups["202"]) == 3


# ---------------------------------------------------------------------------
# 6. scripts/run_baseline_defenses.py 批处理与断点续跑测试
# ---------------------------------------------------------------------------


def test_run_batch_baseline_and_checkpoint_resume(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean_faces"
    (clean_dir / "id_01").mkdir(parents=True)
    _make_textured_portrait_pil(size=64, seed=11).save(clean_dir / "id_01/img_01.png")
    _make_textured_portrait_pil(size=64, seed=12).save(clean_dir / "id_01/img_02.png")

    call_counter = {"photoguard": 0, "void": 0}

    class _CountingDefense(BaseDefense):
        def __init__(self, method_name: str, inner: BaseDefense) -> None:
            self.name = method_name
            self._inner = inner

        def protect(self, image: Image.Image, cfg: ProtectorConfig) -> ProtectionResult:
            call_counter[self.name] += 1
            return self._inner.protect(image, cfg)

    def mock_factory(method: str) -> BaseDefense:
        if method == "photoguard":
            return _CountingDefense(
                "photoguard",
                PhotoGuardBaseline(device="cpu", image_size=64, compute_lpips=False, vae=_MockVAE()),
            )
        return _CountingDefense(
            "void",
            VOIDWrapper(
                device="cpu",
                image_size=64,
                compute_lpips=False,
                vae=_MockVAE(),
                unet=_MockUNet(),
                text_encoder=_MockTextEncoder(),
                tokenizer=_MockTokenizer(),
                scheduler=_MockDDPMScheduler(),
                captioner=lambda im: "a test portrait",
            ),
        )

    cfg = ProtectorConfig(
        mode="light",
        eps=8.0 / 255.0,
        step_size=2.0 / 255.0,
        num_steps=2,
        seed=42,
        extra={"surrogate": {"image_size": 64}},
    )
    out_root = tmp_path / "outputs"
    metrics_csv = out_root / "metrics/baseline_visual_metrics.csv"

    rows_first = run_batch_baseline(
        methods=["photoguard", "void"],
        cfg=cfg,
        input_dir=clean_dir,
        output_root=out_root,
        metrics_csv=metrics_csv,
        skip_existing=True,
        save_vis=True,
        defense_factory=mock_factory,
    )
    assert len(rows_first) == 4
    assert call_counter == {"photoguard": 2, "void": 2}
    assert (out_root / "protected/void/light/id_01/img_01.png").exists()
    assert (out_root / "protected/void/light/id_01/img_01_diff10x.png").exists()
    assert (out_root / "protected/photoguard/light/id_01/img_02_meta.json").exists()
    assert metrics_csv.exists()

    with open(metrics_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["method", "mode", "identity_id", "img_name", "psnr", "ssim", "lpips", "elapsed_sec"]
        csv_rows = list(reader)
    assert len(csv_rows) == 4

    # 第二次运行开启 skip_existing=True：不应再次调用 protect()
    rows_second = run_batch_baseline(
        methods=["photoguard", "void"],
        cfg=cfg,
        input_dir=clean_dir,
        output_root=out_root,
        metrics_csv=metrics_csv,
        skip_existing=True,
        save_vis=True,
        defense_factory=mock_factory,
    )
    assert len(rows_second) == 4
    assert call_counter == {"photoguard": 2, "void": 2}


# ---------------------------------------------------------------------------
# 7. Notebook 提交边界合规检查（Clear All Outputs）
# ---------------------------------------------------------------------------


def test_notebook_01_is_valid_and_outputs_cleared() -> None:
    nb_path = Path("notebooks/01_env_and_void_repro.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    for cell in code_cells:
        assert cell.get("outputs") == [], f"Cell {cell.get('id')} must have empty outputs!"
        assert cell.get("execution_count") is None, f"Cell {cell.get('id')} must have null execution_count!"
