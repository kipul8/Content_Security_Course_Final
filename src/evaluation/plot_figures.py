"""模块 D 论文级实验图表绘制。

读取工作文档 §5.4 固定 CSV，输出 300 DPI PNG/PDF 到 outputs/figures/。
本脚本只做 CPU 绘图，不虚构实验数值；缺表时抛出明确错误，便于等模块 C 汇总后再出图。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.io_utils import ensure_dir

DPI = 300
METHOD_ORDER = ["clean", "photoguard", "void", "void_id", "void_eot", "void_guard"]
METHOD_LABELS = {
    "clean": "No Defense",
    "photoguard": "PhotoGuard",
    "void": "VOID",
    "void_id": "VOID+L_ID",
    "void_eot": "VOID+EoT",
    "void_guard": "VOID-Guard",
}
CHANNEL_ORDER = ["clean", "jpeg75", "resize075", "blur10", "social_combo"]
CHANNEL_LABELS = {
    "clean": "Clean",
    "jpeg75": "JPEG-75",
    "resize075": "Resize 0.75",
    "blur10": "Blur σ=1.0",
    "social_combo": "Social Combo",
}
ATTACK_LABELS = {
    "inpaint_sdedit": "Inpaint / SDEdit",
    "lora_mimicry": "LoRA Mimicry",
    "faceid_swap": "FaceID Swap",
    "transfer_blackbox": "SD2.1 Transfer",
}
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]

VISUAL_COLUMNS = ["method", "mode", "identity_id", "img_name", "psnr", "ssim", "lpips", "elapsed_sec"]
ATTACK_COLUMNS = [
    "attack_type",
    "channel",
    "method",
    "mode",
    "num_images",
    "fdfr",
    "ism_mean",
    "fid",
    "brisque",
]
SOCIAL_COLUMNS = [
    "attack_type",
    "channel",
    "jpeg_q",
    "method",
    "mode",
    "fdfr",
    "ism_mean",
    "fid",
    "brisque",
]
ABLATION_COLUMNS = [
    "attack_type",
    "channel",
    "method",
    "mode",
    "eps",
    "use_id_loss",
    "use_eot",
    "psnr",
    "ssim",
    "lpips",
    "fdfr",
    "ism_mean",
    "fid",
    "brisque",
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _read_csv(path: str | Path, expected: list[str]) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing metrics table: {csv_path}. 请等待对应模块导出真实 CSV 后再绘图，禁止手填假数据。"
        )
    frame = pd.read_csv(csv_path)
    missing = [col for col in expected if col not in frame.columns]
    if missing:
        raise ValueError(f"{csv_path} 缺少列 {missing}；实际列={list(frame.columns)}")
    return frame


def _ordered_methods(values: Iterable[str]) -> list[str]:
    present = [m for m in METHOD_ORDER if m in set(values)]
    extras = [m for m in values if m not in METHOD_ORDER]
    return present + sorted(set(extras))


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    ensure_dir(out_dir)
    paths = []
    for suffix in (".png", ".pdf"):
        path = out_dir / f"{stem}{suffix}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def plot_main_comparison(
    csv_path: str | Path = "outputs/metrics/attack_main.csv",
    out_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """主对比：各防御方法在 clean 信道下的 ISM↓ / FDFR↑ / FID↑。"""
    _setup_style()
    frame = _read_csv(csv_path, ATTACK_COLUMNS)
    out = Path(out_dir)
    written: list[Path] = []
    clean = frame[frame["channel"].astype(str) == "clean"].copy()
    if clean.empty:
        clean = frame.copy()
    for attack in sorted(clean["attack_type"].astype(str).unique()):
        subset = clean[clean["attack_type"].astype(str) == attack]
        methods = _ordered_methods(subset["method"].astype(str))
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
        metrics = [
            ("ism_mean", "ISM ↓", False),
            ("fdfr", "FDFR (%) ↑", True),
            ("fid", "FID ↑", False),
        ]
        x = np.arange(len(methods))
        for ax, (col, title, as_percent) in zip(axes, metrics):
            values = []
            for method in methods:
                rows = subset[subset["method"].astype(str) == method]
                val = float(_numeric(rows[col]).mean()) if not rows.empty else np.nan
                if as_percent and np.isfinite(val):
                    val *= 100.0
                values.append(val)
            colors = [PALETTE[i % len(PALETTE)] for i in range(len(methods))]
            ax.bar(x, values, color=colors, width=0.72)
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=20, ha="right")
            ax.set_title(title)
            ax.set_ylabel(title)
        fig.suptitle(f"Main Comparison · {ATTACK_LABELS.get(attack, attack)}", fontsize=13)
        fig.tight_layout()
        written.extend(_save_figure(fig, out, f"main_comparison_{attack}"))
    return written


def plot_social_robustness(
    csv_path: str | Path = "outputs/metrics/social_robustness.csv",
    out_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """社交信道鲁棒性：ISM / FID 随 channel 或 jpeg_q 变化的折线。"""
    _setup_style()
    frame = _read_csv(csv_path, SOCIAL_COLUMNS)
    out = Path(out_dir)
    written: list[Path] = []
    frame = frame.copy()
    frame["jpeg_q"] = pd.to_numeric(frame["jpeg_q"], errors="coerce")

    jpeg_rows = frame[frame["jpeg_q"].fillna(0) > 0]
    use_jpeg_curve = jpeg_rows["jpeg_q"].nunique(dropna=True) >= 2

    for attack in sorted(frame["attack_type"].astype(str).unique()):
        subset = frame[frame["attack_type"].astype(str) == attack]
        methods = _ordered_methods(subset["method"].astype(str))
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        for ax, col, title in (
            (axes[0], "ism_mean", "ISM ↓"),
            (axes[1], "fid", "FID ↑"),
        ):
            for idx, method in enumerate(methods):
                rows = subset[subset["method"].astype(str) == method]
                if use_jpeg_curve:
                    grouped = (
                        rows[rows["jpeg_q"].fillna(0) > 0]
                        .groupby("jpeg_q", as_index=False)[col]
                        .mean()
                        .sort_values("jpeg_q")
                    )
                    xs = grouped["jpeg_q"].tolist()
                    ys = _numeric(grouped[col]).tolist()
                    ax.set_xlabel("JPEG Quality")
                else:
                    xs, ys = [], []
                    for channel in CHANNEL_ORDER:
                        part = rows[rows["channel"].astype(str) == channel]
                        if part.empty:
                            continue
                        xs.append(CHANNEL_LABELS.get(channel, channel))
                        ys.append(float(_numeric(part[col]).mean()))
                    ax.set_xlabel("Social Channel")
                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    linewidth=2,
                    color=PALETTE[idx % len(PALETTE)],
                    label=METHOD_LABELS.get(method, method),
                )
            ax.set_title(title)
            ax.set_ylabel(title)
            ax.legend(frameon=False, fontsize=8)
        fig.suptitle(f"Social Robustness · {ATTACK_LABELS.get(attack, attack)}", fontsize=13)
        fig.tight_layout()
        written.extend(_save_figure(fig, out, f"social_robustness_{attack}"))
    return written


def plot_ablation_bars(
    csv_path: str | Path = "outputs/metrics/ablation_tradeoff.csv",
    out_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """消融柱状图：比较 VOID / +ID / +EoT / Full 的 ISM 与 FDFR。"""
    _setup_style()
    frame = _read_csv(csv_path, ABLATION_COLUMNS)
    out = Path(out_dir)
    written: list[Path] = []
    preferred = ["void", "void_id", "void_eot", "void_guard"]
    for attack in sorted(frame["attack_type"].astype(str).unique()):
        subset = frame[frame["attack_type"].astype(str) == attack]
        methods = [m for m in preferred if m in set(subset["method"].astype(str))]
        if not methods:
            methods = _ordered_methods(subset["method"].astype(str))
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
        x = np.arange(len(methods))
        for ax, col, title, percent in (
            (axes[0], "ism_mean", "ISM ↓", False),
            (axes[1], "fdfr", "FDFR (%) ↑", True),
        ):
            values = []
            for method in methods:
                rows = subset[subset["method"].astype(str) == method]
                val = float(_numeric(rows[col]).mean()) if not rows.empty else np.nan
                if percent and np.isfinite(val):
                    val *= 100.0
                values.append(val)
            ax.bar(x, values, color=[PALETTE[i % len(PALETTE)] for i in range(len(methods))], width=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=15, ha="right")
            ax.set_title(title)
            ax.set_ylabel(title)
        fig.suptitle(f"Ablation · {ATTACK_LABELS.get(attack, attack)}", fontsize=13)
        fig.tight_layout()
        written.extend(_save_figure(fig, out, f"ablation_{attack}"))
    return written


def plot_pareto_tradeoff(
    visual_csv: str | Path = "outputs/metrics/visual_metrics.csv",
    tradeoff_csv: str | Path = "outputs/metrics/ablation_tradeoff.csv",
    out_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """三档帕累托：PSNR vs ISM，点旁标注 mode / eps。"""
    _setup_style()
    tradeoff = _read_csv(tradeoff_csv, ABLATION_COLUMNS)
    visual_path = Path(visual_csv)
    visual = _read_csv(visual_path, VISUAL_COLUMNS) if visual_path.is_file() else None
    out = Path(out_dir)

    points = tradeoff[tradeoff["method"].astype(str) == "void_guard"].copy()
    if points.empty:
        points = tradeoff.copy()
    if visual is not None and (points["psnr"].isna().all() if "psnr" in points else True):
        merged = []
        for _, row in points.iterrows():
            vis = visual[
                (visual["method"].astype(str) == str(row["method"]))
                & (visual["mode"].astype(str) == str(row["mode"]))
            ]
            psnr = float(_numeric(vis["psnr"]).mean()) if not vis.empty else float(row.get("psnr", np.nan))
            merged.append(psnr)
        points["psnr"] = merged

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    modes = list(dict.fromkeys(points["mode"].astype(str).tolist()))
    for idx, mode in enumerate(modes):
        rows = points[points["mode"].astype(str) == mode]
        xs = _numeric(rows["psnr"])
        ys = _numeric(rows["ism_mean"])
        ax.scatter(
            xs,
            ys,
            s=70,
            color=PALETTE[idx % len(PALETTE)],
            label=mode,
            zorder=3,
        )
        for _, row in rows.iterrows():
            x_val = float(row["psnr"])
            y_val = float(row["ism_mean"])
            if not (np.isfinite(x_val) and np.isfinite(y_val)):
                continue
            ax.annotate(
                f"{row['mode']}\nε={float(row['eps']):.4f}",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8,
            )
    ax.set_xlabel("PSNR (dB) ↑")
    ax.set_ylabel("ISM ↓")
    ax.set_title("Pareto Trade-off · VOID-Guard Modes")
    ax.legend(frameon=False, title="mode")
    fig.tight_layout()
    return _save_figure(fig, out, "pareto_tradeoff")


def _placeholder(text: str, size: tuple[int, int] = (512, 512)) -> Image.Image:
    image = Image.new("RGB", size, (236, 236, 236))
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, size[0] - 9, size[1] - 9), outline=(160, 160, 160), width=3)
    try:
        font = ImageFont.truetype("msyh.ttc", max(18, size[0] // 16))
    except OSError:
        font = ImageFont.load_default()
    draw.multiline_text((28, size[1] // 2 - 24), text, fill=(70, 70, 70), font=font, spacing=6)
    return image


def _load_or_placeholder(path: Path, label: str) -> Image.Image:
    if path.is_file():
        with Image.open(path) as image:
            return image.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
    return _placeholder(f"missing\n{label}")


def _first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def plot_visual_grid(
    clean_dir: str | Path = "data/clean_faces",
    protected_root: str | Path = "outputs/protected",
    attacks_root: str | Path = "outputs/attacks",
    identity_id: str = "id_01",
    img_name: str = "img_01.png",
    out_dir: str | Path = "outputs/figures",
) -> Path:
    """拼接原图 / 保护图 / 攻击结果对比网格；缺图时用占位格，不伪造内容。"""
    _setup_style()
    clean_path = Path(clean_dir) / identity_id / img_name
    stem = Path(img_name).stem
    methods = [
        ("clean", "default", clean_path),
        ("photoguard", "light", Path(protected_root) / "photoguard" / "light" / identity_id / img_name),
        ("void", "light", Path(protected_root) / "void" / "light" / identity_id / img_name),
        (
            "void_guard",
            "balanced",
            Path(protected_root) / "void_guard" / "balanced" / identity_id / img_name,
        ),
    ]
    attack_types = ["inpaint_sdedit", "faceid_swap", "lora_mimicry", "transfer_blackbox"]
    cell = 256
    label_w = 150
    cols = 1 + len(attack_types)
    rows = len(methods)
    canvas = Image.new("RGB", (label_w + cols * cell + 20, rows * cell + 78), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("msyh.ttc", 18)
        small = ImageFont.truetype("msyh.ttc", 14)
    except OSError:
        font = ImageFont.load_default()
        small = font
    headers = ["Protected"] + [ATTACK_LABELS[a] for a in attack_types]
    draw.text((10, 8), f"Visual Grid · {identity_id} / {img_name}", fill=(20, 20, 20), font=font)
    for col, header in enumerate(headers):
        draw.text((label_w + 8 + col * cell, 40), header, fill=(40, 40, 40), font=small)

    attacks_root = Path(attacks_root)
    for row, (method, mode, prot_path) in enumerate(methods):
        y = 68 + row * cell
        draw.text((10, y + cell // 2 - 10), METHOD_LABELS.get(method, method), fill=(30, 30, 30), font=small)
        source = _load_or_placeholder(prot_path if method != "clean" else clean_path, method)
        canvas.paste(source.resize((cell - 8, cell - 8)), (label_w + 4, y))
        for col, attack in enumerate(attack_types, start=1):
            folder = attacks_root / attack / "clean" / method / mode / identity_id
            found = _first_existing(
                [
                    folder / f"{stem}_p0.png",
                    folder / "sample_p0_s0.png",
                    folder / f"{stem}_p0.jpg",
                ]
            )
            tile = _load_or_placeholder(found, f"{attack}/{method}") if found else _placeholder(f"missing\n{attack}")
            canvas.paste(tile.resize((cell - 8, cell - 8)), (label_w + 4 + col * cell, y))

    out = Path(out_dir)
    ensure_dir(out)
    png_path = out / f"visual_grid_{identity_id}_{stem}.png"
    pdf_path = out / f"visual_grid_{identity_id}_{stem}.pdf"
    canvas.save(png_path, dpi=(DPI, DPI))
    canvas.convert("RGB").save(pdf_path, "PDF", resolution=DPI)
    return png_path


def plot_all(
    metrics_dir: str | Path = "outputs/metrics",
    out_dir: str | Path = "outputs/figures",
    visual_fallback: str | Path | None = "outputs/metrics/visual_metrics_a.csv",
) -> dict[str, list[Path] | Path]:
    """按现有 CSV 尽可能出图；缺哪张表就跳过哪一类，不编造数据。"""
    metrics_dir = Path(metrics_dir)
    written: dict[str, list[Path] | Path] = {}
    attack_csv = metrics_dir / "attack_main.csv"
    social_csv = metrics_dir / "social_robustness.csv"
    ablation_csv = metrics_dir / "ablation_tradeoff.csv"
    visual_csv = metrics_dir / "visual_metrics.csv"
    if not visual_csv.is_file() and visual_fallback and Path(visual_fallback).is_file():
        visual_csv = Path(visual_fallback)
    if attack_csv.is_file():
        written["main"] = plot_main_comparison(attack_csv, out_dir)
    if social_csv.is_file():
        written["social"] = plot_social_robustness(social_csv, out_dir)
    if ablation_csv.is_file():
        written["ablation"] = plot_ablation_bars(ablation_csv, out_dir)
        written["pareto"] = plot_pareto_tradeoff(visual_csv, ablation_csv, out_dir)
    written["grid"] = plot_visual_grid(out_dir=out_dir)
    return written


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module D: plot evaluation figures at 300 DPI.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--identity-id", default="id_01")
    parser.add_argument("--img-name", default="img_01.png")
    parser.add_argument("--skip-grid", action="store_true")
    args = parser.parse_args(argv)
    result = plot_all(metrics_dir=args.metrics_dir, out_dir=args.out_dir)
    if not args.skip_grid:
        plot_visual_grid(identity_id=args.identity_id, img_name=args.img_name, out_dir=args.out_dir)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
