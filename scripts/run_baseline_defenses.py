"""模块 A 基线批量加盾执行脚本（支持 VOID 原版与 PhotoGuard，内置断点续跑与指标汇总）。

对应任务：工作文档.md T1.4（单 ID 验证）与 T3.2（基线全量跑批）。
输出路径规范（见 技术文档.md §4.2 & src/common/io_utils.py）：
    - 受保护图：outputs/protected/{method}/{mode}/id_xx/img_yy.png
    - 10× 差分热力图：outputs/protected/{method}/{mode}/id_xx/img_yy_vis10x.png
    - 单图元信息：outputs/protected/{method}/{mode}/id_xx/img_yy_meta.json
    - 轻量化汇总表：outputs/metrics/baseline_visual_metrics.csv

示例用法（在 Colab L4/A100 上由决策者启动，本地请勿直接跑大模型实验）：
    # T1.4：仅在 1 个 ID 上跑通 VOID 与 PhotoGuard 验证
    python scripts/run_baseline_defenses.py --method all --max-ids 1 --config configs/void_base.yaml

    # T3.2：按统一均衡档预算全量跑批（支持断连后重跑自动跳过已完成图像）
    python scripts/run_baseline_defenses.py --method void --config configs/void_base.yaml
    python scripts/run_baseline_defenses.py --method photoguard --config configs/void_guard_modes.yaml --mode balanced
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.io_utils import build_protected_path, ensure_dir
from src.defenses.base import BaseDefense, ProtectorConfig
from src.defenses.photoguard_baseline import PhotoGuardDefense
from src.defenses.void_wrapper import VoidDefense

# 严格对齐 工作文档.md §5.4 visual_metrics.csv 固定表头列名
CSV_COLUMNS = [
    "method",
    "mode",
    "identity_id",
    "img_name",
    "psnr",
    "ssim",
    "lpips",
    "elapsed_sec",
]


def discover_clean_images(
    input_dir: Path,
    max_ids: int | None = None,
    max_images_per_id: int | None = None,
) -> list[tuple[str, Path]]:
    """按 id_01..id_XX / img_01.png.. 顺序扫描干净人像测试集。"""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input clean_faces directory does not exist: {input_dir}")

    id_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir() and p.name.startswith("id_"))
    if max_ids is not None:
        id_dirs = id_dirs[: max(0, int(max_ids))]

    items: list[tuple[str, Path]] = []
    for id_dir in id_dirs:
        imgs = sorted(
            p for p in id_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if max_images_per_id is not None:
            imgs = imgs[: max(0, int(max_images_per_id))]
        for img_path in imgs:
            items.append((id_dir.name, img_path))
    return items


def _sanitize_for_json(obj: Any) -> Any:
    """将 float('inf') / NaN 转为 JSON 合法表示，避免严格解析器报错。"""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _fmt4(val: Any) -> str:
    """按 §5.4 契约将浮点数格式化为 4 位小数；非法值返回空串。"""
    if val is None or val == "":
        return ""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return ""
    if math.isnan(f) or math.isinf(f):
        return ""
    return f"{f:.4f}"


def _write_metrics_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """将汇总指标按 §5.4 固定列顺序写入 CSV（按 (method, mode, identity_id, img_name) 去重更新）。"""
    ensure_dir(csv_path.parent)
    merged: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for existing in reader:
                img_key = existing.get("img_name") or existing.get("image_name", "")
                key = (
                    existing.get("method", ""),
                    existing.get("mode", ""),
                    existing.get("identity_id", ""),
                    img_key,
                )
                merged[key] = {
                    "method": existing.get("method", ""),
                    "mode": existing.get("mode", ""),
                    "identity_id": existing.get("identity_id", ""),
                    "img_name": img_key,
                    "psnr": _fmt4(existing.get("psnr")),
                    "ssim": _fmt4(existing.get("ssim")),
                    "lpips": _fmt4(existing.get("lpips")),
                    "elapsed_sec": _fmt4(existing.get("elapsed_sec")),
                }

    for row in rows:
        img_key = str(row.get("img_name") or row.get("image_name", ""))
        key = (
            str(row["method"]),
            str(row["mode"]),
            str(row["identity_id"]),
            img_key,
        )
        merged[key] = {
            "method": str(row["method"]),
            "mode": str(row["mode"]),
            "identity_id": str(row["identity_id"]),
            "img_name": img_key,
            "psnr": _fmt4(row.get("psnr")),
            "ssim": _fmt4(row.get("ssim")),
            "lpips": _fmt4(row.get("lpips")),
            "elapsed_sec": _fmt4(row.get("elapsed_sec")),
        }

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for key in sorted(merged.keys()):
            writer.writerow({col: merged[key].get(col, "") for col in CSV_COLUMNS})


def build_default_defense(
    method: str,
    device: str | None = None,
    cache_dir: str | Path | None = None,
    compute_lpips: bool = True,
    sequential_cfg: bool = False,
    enable_grad_checkpointing: bool = True,
) -> BaseDefense:
    """实例化模块 A 负责的默认防御对象。"""
    if method == "photoguard":
        return PhotoGuardDefense(
            device=device,
            cache_dir=cache_dir,
            compute_lpips=compute_lpips,
        )
    if method == "void":
        return VoidDefense(
            device=device,
            cache_dir=cache_dir,
            compute_lpips=compute_lpips,
            sequential_cfg=sequential_cfg,
            enable_grad_checkpointing=enable_grad_checkpointing,
        )
    raise ValueError(f"Unsupported baseline method '{method}'. Expected 'photoguard' or 'void'.")


def run_batch_baseline(
    methods: Sequence[str],
    cfg: ProtectorConfig,
    input_dir: Path,
    output_root: Path,
    metrics_csv: Path | None = None,
    max_ids: int | None = None,
    max_images_per_id: int | None = None,
    skip_existing: bool = True,
    save_vis: bool = True,
    defense_factory: Callable[[str], BaseDefense] | None = None,
) -> list[dict[str, Any]]:
    """批量运行指定基线防御方法，逐张落盘并支持断点续跑。"""
    samples = discover_clean_images(
        input_dir=input_dir,
        max_ids=max_ids,
        max_images_per_id=max_images_per_id,
    )
    if not samples:
        raise RuntimeError(f"No clean portrait images found under {input_dir}")

    all_rows: list[dict[str, Any]] = []

    for method in methods:
        defense = (
            defense_factory(method)
            if defense_factory is not None
            else build_default_defense(method)
        )
        for identity_id, img_path in samples:
            out_png = build_protected_path(
                output_root=output_root,
                method=method,
                mode=cfg.mode,
                identity_id=identity_id,
                image_name=img_path.name,
            )
            vis_png = out_png.with_name(f"{out_png.stem}_diff10x.png")
            meta_json = out_png.with_name(f"{out_png.stem}_meta.json")

            if skip_existing and out_png.exists():
                if meta_json.exists():
                    try:
                        saved = json.loads(meta_json.read_text(encoding="utf-8"))
                        m = saved.get("metrics", {})
                        all_rows.append(
                            {
                                "method": method,
                                "mode": cfg.mode,
                                "identity_id": identity_id,
                                "img_name": img_path.name,
                                "psnr": m.get("psnr", ""),
                                "ssim": m.get("ssim", ""),
                                "lpips": m.get("lpips", ""),
                                "elapsed_sec": m.get("elapsed_sec", ""),
                            }
                        )
                    except Exception:
                        pass
                print(f"[skip] {method}/{cfg.mode}/{identity_id}/{img_path.name} already exists")
                continue

            ensure_dir(out_png.parent)
            with Image.open(img_path) as im:
                result = defense.protect(im.convert("RGB"), cfg)

            result.protected_image.save(out_png, format="PNG")
            if save_vis:
                result.perturbation_vis.save(vis_png, format="PNG")

            meta_payload = {
                "source_image": f"data/clean_faces/{identity_id}/{img_path.name}",
                "protected_image": f"outputs/protected/{method}/{cfg.mode}/{identity_id}/{out_png.name}",
                "metrics": _sanitize_for_json(result.metrics),
                "meta": _sanitize_for_json(result.meta),
            }
            meta_json.write_text(
                json.dumps(meta_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            row = {
                "method": method,
                "mode": cfg.mode,
                "identity_id": identity_id,
                "img_name": img_path.name,
                "psnr": _sanitize_for_json(result.metrics.get("psnr")),
                "ssim": _sanitize_for_json(result.metrics.get("ssim")),
                "lpips": _sanitize_for_json(result.metrics.get("lpips")),
                "elapsed_sec": _sanitize_for_json(result.metrics.get("elapsed_sec")),
            }
            all_rows.append(row)

            # 每完成 1 张即落盘汇总 CSV，防止 Colab 断连丢失统计记录
            if metrics_csv is not None:
                _write_metrics_csv(metrics_csv, [row])

            print(
                f"[done] {method}/{cfg.mode}/{identity_id}/{img_path.name} | "
                f"PSNR={result.metrics.get('psnr', float('nan')):.2f} dB | "
                f"SSIM={result.metrics.get('ssim', float('nan')):.4f} | "
                f"LPIPS={result.metrics.get('lpips', float('nan')):.4f} | "
                f"time={result.metrics.get('elapsed_sec', 0.0):.1f}s"
            )

    if metrics_csv is not None and all_rows:
        _write_metrics_csv(metrics_csv, all_rows)

    return all_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Module A baseline defenses (VOID / PhotoGuard) with checkpoint-resume support."
    )
    parser.add_argument(
        "--method",
        choices=["void", "photoguard", "all"],
        default="all",
        help="Defense baseline to run (default: all).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/void_base.yaml"),
        help="YAML config path (configs/void_base.yaml or configs/void_guard_modes.yaml).",
    )
    parser.add_argument(
        "--mode",
        choices=["light", "balanced", "strong"],
        default="balanced",
        help="Mode when loading configs/void_guard_modes.yaml (ignored for void_base.yaml).",
    )
    parser.add_argument("--for-demo", action="store_true", help="Use demo step count from void_guard_modes.yaml.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/clean_faces"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=Path("outputs/metrics/visual_metrics_a.csv"),
    )
    parser.add_argument("--max-ids", type=int, default=None, help="Limit number of IDs (e.g. 1 for T1.4 smoke test).")
    parser.add_argument("--max-images-per-id", type=int, default=None, help="Limit images per ID.")
    parser.add_argument("--num-steps", type=int, default=None, help="Override PGD step count.")
    parser.add_argument("--eps", type=float, default=None, help="Override L_inf budget eps (in [0, 1]).")
    parser.add_argument("--step-size", type=float, default=None, help="Override PGD step size (in [0, 1]).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. 'cuda', 'cpu').")
    parser.add_argument("--cache-dir", type=Path, default=None, help="HuggingFace model cache directory on Drive.")
    parser.add_argument("--sequential-cfg", action="store_true", help="Run cond/uncond U-Net sequentially to save VRAM.")
    parser.add_argument(
        "--no-grad-checkpointing",
        action="store_true",
        help="Disable U-Net gradient checkpointing for faster speed on >=24GB GPUs (L4/A100).",
    )
    parser.add_argument("--no-lpips", action="store_true", help="Disable LPIPS computation during batch run.")
    parser.add_argument("--no-vis", action="store_true", help="Do not save 10x perturbation heatmap PNGs.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if target protected image already exists.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = ProtectorConfig.from_yaml(args.config, mode=args.mode, for_demo=args.for_demo)
    if args.num_steps is not None:
        cfg.num_steps = int(args.num_steps)
    if args.eps is not None:
        cfg.eps = float(args.eps)
    if args.step_size is not None:
        cfg.step_size = float(args.step_size)
    if args.seed is not None:
        cfg.seed = int(args.seed)

    methods = ["photoguard", "void"] if args.method == "all" else [args.method]

    def factory(method_name: str) -> BaseDefense:
        return build_default_defense(
            method=method_name,
            device=args.device,
            cache_dir=args.cache_dir,
            compute_lpips=not args.no_lpips,
            sequential_cfg=args.sequential_cfg,
            enable_grad_checkpointing=not args.no_grad_checkpointing,
        )

    rows = run_batch_baseline(
        methods=methods,
        cfg=cfg,
        input_dir=args.input_dir,
        output_root=args.output_root,
        metrics_csv=args.metrics_csv,
        max_ids=args.max_ids,
        max_images_per_id=args.max_images_per_id,
        skip_existing=not args.overwrite,
        save_vis=not args.no_vis,
        defense_factory=factory,
    )
    print(f"[run_baseline_defenses] Completed {len(rows)} records -> {args.metrics_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
