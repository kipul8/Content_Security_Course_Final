"""模块 D 离线单元测试（CPU / Mock，不触发真实 LoRA 训练或 SD2.1 推理）。

覆盖范围：
    - LoraMimicryRunner / SD21TransferRunner 接口契约与返回长度
    - 社交信道本地回退、批处理断点续跑落盘路径
    - plot_figures 读取 §5.4 CSV 并导出 300 DPI 图
    - Gradio Mock 后端与 3-Tab 构建
    - notebooks/04_launch_gradio_demo.ipynb 清空输出合规
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.attacks.base import AttackConfig, BaseAttackRunner
from src.attacks.d_runtime import (
    apply_social_channel,
    attack_output_dir,
    build_attack_config,
    default_mode_for_method,
    jpeg_roundtrip,
    load_protocol,
)
from src.attacks.run_lora_mimicry import LoraMimicryRunner, run_lora_batch
from src.attacks.run_transfer_sd21 import SD21TransferRunner, run_transfer_batch
from src.demo.d_backend import (
    gallery_choices,
    list_quick_portraits,
    mock_protect,
    protect_image,
    render_gallery,
    resolve_method,
    run_attack_demo,
)
from src.evaluation.plot_figures import (
    ABLATION_COLUMNS,
    ATTACK_COLUMNS,
    SOCIAL_COLUMNS,
    VISUAL_COLUMNS,
    plot_ablation_bars,
    plot_main_comparison,
    plot_pareto_tradeoff,
    plot_social_robustness,
    plot_visual_grid,
)


def _solid(color: tuple[int, int, int], size: int = 64) -> Image.Image:
    return Image.new("RGB", (size, size), color)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_attack_runners_inherit_contract() -> None:
    assert issubclass(LoraMimicryRunner, BaseAttackRunner)
    assert issubclass(SD21TransferRunner, BaseAttackRunner)
    assert LoraMimicryRunner.attack_name == "lora_mimicry"
    assert SD21TransferRunner.attack_name == "transfer_blackbox"


def test_protocol_configs_match_eval_yaml() -> None:
    protocol = load_protocol()
    lora_cfg = build_attack_config("lora_mimicry", protocol)
    transfer_cfg = build_attack_config("transfer_blackbox", protocol)
    assert lora_cfg.attack_type == "lora_mimicry"
    assert len(lora_cfg.prompts) == 3
    assert lora_cfg.extra["lora_rank"] == 4
    assert lora_cfg.extra["train_steps"] == 500
    assert transfer_cfg.attack_type == "transfer_blackbox"
    assert transfer_cfg.prompts  # 缺省复用 inpaint 提示词
    assert default_mode_for_method("void") == "light"
    assert default_mode_for_method("void_guard") == "balanced"


def test_lora_runner_returns_one_image_per_prompt() -> None:
    seen = {}

    def trainer(images, cfg):
        seen["n_train"] = len(images)
        seen["prompt"] = cfg.extra.get("instance_prompt", "a photo of sks person")

    def generator(cfg):
        return [_solid((10 + i, 20, 30), 64) for i, _ in enumerate(cfg.prompts)]

    runner = LoraMimicryRunner(device="cpu", trainer=trainer, generator=generator)
    cfg = AttackConfig("lora_mimicry", prompts=["p0", "p1", "p2"], extra={"instance_prompt": "a photo of sks person"})
    outputs = runner.run([_solid((1, 2, 3)), _solid((4, 5, 6))], cfg)
    assert seen["n_train"] == 2
    assert len(outputs) == 3
    assert all(im.size == (64, 64) for im in outputs)


def test_lora_runner_rejects_empty_inputs() -> None:
    runner = LoraMimicryRunner(device="cpu", trainer=lambda *a, **k: None, generator=lambda cfg: [])
    with pytest.raises(ValueError):
        runner.run([], AttackConfig("lora_mimicry", prompts=["p"]))


def test_transfer_runner_uses_first_image_and_prompt_count() -> None:
    seen = {}

    def generator(image, cfg):
        seen["size"] = image.size
        seen["n"] = len(cfg.prompts)
        return [_solid((i, 8, 9), 64) for i, _ in enumerate(cfg.prompts)]

    runner = SD21TransferRunner(device="cpu", generator=generator)
    cfg = AttackConfig("transfer_blackbox", prompts=["a", "b"], strength=0.7)
    outputs = runner.run([_solid((9, 9, 9), 80), _solid((1, 1, 1), 80)], cfg)
    assert seen["size"] == (512, 512)
    assert seen["n"] == 2
    assert len(outputs) == 2


def test_social_channel_fallback_jpeg_and_combo() -> None:
    image = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8), mode="RGB")
    jpeg = apply_social_channel(image, "jpeg75")
    combo = apply_social_channel(image, "social_combo")
    clean = apply_social_channel(image, "clean")
    assert jpeg.size == image.size
    assert combo.size == image.size
    assert np.array_equal(np.asarray(clean), np.asarray(image.convert("RGB")))
    roundtrip = jpeg_roundtrip(image, 75)
    assert roundtrip.size == image.size
    assert not np.array_equal(np.asarray(roundtrip), np.asarray(image))


def test_lora_and_transfer_batch_skip_existing(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    identity = clean_dir / "id_01"
    identity.mkdir(parents=True)
    for idx in range(1, 3):
        _solid((idx * 20, 30, 40), 64).save(identity / f"img_0{idx}.png")

    def lora_trainer(images, cfg):
        assert len(images) == 2

    def lora_generator(cfg):
        return [_solid((3, 3, 3), 64) for _ in cfg.prompts]

    def transfer_generator(image, cfg):
        return [_solid((4, 4, 4), 64) for _ in cfg.prompts]

    lora_runner = LoraMimicryRunner(device="cpu", trainer=lora_trainer, generator=lora_generator)
    transfer_runner = SD21TransferRunner(device="cpu", generator=transfer_generator)
    out_root = tmp_path / "outputs"

    first = run_lora_batch(
        clean_dir=clean_dir,
        output_root=out_root,
        method="clean",
        runner=lora_runner,
        skip_existing=True,
    )
    second = run_lora_batch(
        clean_dir=clean_dir,
        output_root=out_root,
        method="clean",
        runner=lora_runner,
        skip_existing=True,
    )
    assert first == second
    expected_dir = attack_output_dir(out_root, "lora_mimicry", "clean", "clean", "default", "id_01")
    assert (expected_dir / "sample_p0_s0.png").is_file()
    assert (expected_dir / "sample_run.json").is_file()

    t1 = run_transfer_batch(
        clean_dir=clean_dir,
        output_root=out_root,
        method="clean",
        runner=transfer_runner,
        skip_existing=True,
    )
    t2 = run_transfer_batch(
        clean_dir=clean_dir,
        output_root=out_root,
        method="clean",
        runner=transfer_runner,
        skip_existing=True,
    )
    assert t1 == t2
    transfer_dir = attack_output_dir(out_root, "transfer_blackbox", "clean", "clean", "default", "id_01")
    assert (transfer_dir / "img_01_p0.png").is_file()


def test_plot_figures_from_contract_csv(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics"
    figures = tmp_path / "figures"
    _write_csv(
        metrics / "attack_main.csv",
        ATTACK_COLUMNS,
        [
            {
                "attack_type": "faceid_swap",
                "channel": "clean",
                "method": method,
                "mode": "balanced" if method == "void_guard" else "light",
                "num_images": 6,
                "fdfr": 0.1 if method == "clean" else 0.6,
                "ism_mean": 0.7 if method == "clean" else 0.22,
                "fid": 80 if method == "clean" else 180,
                "brisque": 30,
            }
            for method in ("clean", "void", "void_guard")
        ],
    )
    _write_csv(
        metrics / "social_robustness.csv",
        SOCIAL_COLUMNS,
        [
            {
                "attack_type": "inpaint_sdedit",
                "channel": channel,
                "jpeg_q": 75 if channel == "jpeg75" else 0,
                "method": method,
                "mode": "balanced",
                "fdfr": 0.4,
                "ism_mean": 0.3,
                "fid": 150,
                "brisque": 40,
            }
            for method in ("void", "void_guard")
            for channel in ("clean", "jpeg75", "social_combo")
        ],
    )
    _write_csv(
        metrics / "ablation_tradeoff.csv",
        ABLATION_COLUMNS,
        [
            {
                "attack_type": "faceid_swap",
                "channel": "clean",
                "method": method,
                "mode": mode,
                "eps": eps,
                "use_id_loss": use_id,
                "use_eot": use_eot,
                "psnr": psnr,
                "ssim": 0.92,
                "lpips": 0.08,
                "fdfr": fdfr,
                "ism_mean": ism,
                "fid": 160,
                "brisque": 42,
            }
            for method, mode, eps, use_id, use_eot, psnr, fdfr, ism in (
                ("void", "balanced", 0.0471, 0, 0, 33.1, 0.35, 0.41),
                ("void_id", "balanced", 0.0471, 1, 0, 32.6, 0.48, 0.27),
                ("void_eot", "balanced", 0.0471, 0, 1, 32.8, 0.40, 0.33),
                ("void_guard", "light", 0.0314, 1, 1, 34.5, 0.50, 0.24),
                ("void_guard", "balanced", 0.0471, 1, 1, 32.9, 0.62, 0.19),
                ("void_guard", "strong", 0.0627, 1, 1, 31.2, 0.70, 0.16),
            )
        ],
    )
    _write_csv(
        metrics / "visual_metrics.csv",
        VISUAL_COLUMNS,
        [
            {
                "method": "void_guard",
                "mode": mode,
                "identity_id": "id_01",
                "img_name": "img_01.png",
                "psnr": psnr,
                "ssim": 0.93,
                "lpips": 0.07,
                "elapsed_sec": 12.0,
            }
            for mode, psnr in (("light", 34.5), ("balanced", 32.9), ("strong", 31.2))
        ],
    )

    main_paths = plot_main_comparison(metrics / "attack_main.csv", figures)
    social_paths = plot_social_robustness(metrics / "social_robustness.csv", figures)
    ablation_paths = plot_ablation_bars(metrics / "ablation_tradeoff.csv", figures)
    pareto_paths = plot_pareto_tradeoff(metrics / "visual_metrics.csv", metrics / "ablation_tradeoff.csv", figures)
    grid_path = plot_visual_grid(
        clean_dir=tmp_path / "missing_clean",
        protected_root=tmp_path / "missing_protected",
        attacks_root=tmp_path / "missing_attacks",
        out_dir=figures,
    )
    for path in [*main_paths, *social_paths, *ablation_paths, *pareto_paths, grid_path]:
        assert Path(path).is_file()
        assert Path(path).stat().st_size > 0
    png = figures / "main_comparison_faceid_swap.png"
    with Image.open(png) as image:
        dpi = image.info.get("dpi", (0, 0))
        assert dpi[0] == pytest.approx(300, abs=1) or image.size[0] > 1000


def test_plot_missing_csv_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="禁止手填假数据"):
        plot_main_comparison(tmp_path / "nope.csv", tmp_path)


def test_mock_protect_and_attack_pipeline() -> None:
    clean = _solid((180, 150, 140), 512)
    result = mock_protect(clean, mode="balanced", method="void_guard")
    assert result.protected_image.size == (512, 512)
    assert result.perturbation_vis.size == (512, 512)
    assert result.metrics["psnr"] > 30.0
    assert resolve_method("void_guard", True, True) == "void_guard"
    assert resolve_method("void_guard", True, False) == "void_id"
    assert resolve_method("void_guard", False, True) == "void_eot"
    attacked_clean, attacked_prot, note = run_attack_demo(
        clean,
        result.protected_image,
        "a photo of the person wearing clown makeup",
        "inpaint_sdedit",
        True,
        use_mock=True,
    )
    assert attacked_clean.size == (512, 512)
    assert "微信" in note
    portraits = list_quick_portraits()
    assert len(portraits) == 3


def test_protect_image_wrapper_mock() -> None:
    clean, protected, heatmap, card = protect_image(
        _solid((120, 130, 140), 400),
        mode="light",
        base_method="void_guard",
        use_id_loss=True,
        use_eot=True,
        use_mock=True,
    )
    assert clean.size == (512, 512)
    assert protected.size == (512, 512)
    assert heatmap.size == (512, 512)
    assert "PSNR" in card


def test_gallery_placeholder_when_cache_missing(tmp_path: Path) -> None:
    images = render_gallery(tmp_path / "empty_cache", "id_01", "clean", "lora_mimicry")
    assert len(images) == 6
    assert "manifest.json" in images[-1]
    choices = gallery_choices(tmp_path / "empty_cache")
    assert choices["ids"] == ["id_01"]


def test_gallery_reads_manifest(tmp_path: Path) -> None:
    cache = tmp_path / "demo_cache"
    (cache / "id_01").mkdir(parents=True)
    for name in ("clean.png", "void_guard_balanced.png", "lora_clean.png", "lora_void.png", "lora_void_guard.png"):
        _solid((50, 60, 70), 64).save(cache / "id_01" / name)
    manifest = {
        "items": [
            {
                "id": "id_01",
                "label": "样本 ID-01",
                "channel": "clean",
                "attack_type": "lora_mimicry",
                "prompt": "a DSLR portrait of sks person in a police station",
                "clean_img": "id_01/clean.png",
                "protected_img": "id_01/void_guard_balanced.png",
                "attack_unprotected": "id_01/lora_clean.png",
                "attack_void": "id_01/lora_void.png",
                "attack_void_guard": "id_01/lora_void_guard.png",
                "metrics": {"unprotected_ism": 0.72, "void_ism": 0.28, "void_guard_ism": 0.19},
            }
        ]
    }
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    views = render_gallery(cache, "id_01", "clean", "lora_mimicry")
    assert views[0].size == (64, 64)
    assert "0.19" in views[-1]


def test_build_demo_app_three_tabs() -> None:
    pytest.importorskip("gradio")
    from src.demo.app_gradio import build_demo_app

    app = build_demo_app(use_mock=True, demo_cache_dir="data/demo_cache")
    assert app is not None
    assert hasattr(app, "launch")
    labels = []
    for block in getattr(app, "blocks", {}).values():
        for attr in ("label", "value"):
            text = getattr(block, attr, None)
            if isinstance(text, str):
                labels.append(text)
    joined = "\n".join(labels)
    assert "人像一键主动免疫" in joined
    assert "实时攻防演练靶场" in joined
    assert "LoRA 画廊" in joined


def test_demo_notebook_cleared_outputs() -> None:
    notebook = Path("notebooks/04_launch_gradio_demo.ipynb")
    assert notebook.is_file()
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    assert payload["nbformat"] >= 4
    for cell in payload["cells"]:
        if cell.get("cell_type") == "code":
            assert cell.get("outputs") in (None, [])
            assert cell.get("execution_count") in (None, 0)
