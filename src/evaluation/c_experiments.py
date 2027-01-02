"""C 模块批处理入口。运行示例见 notebooks/03_attacks_and_eval.ipynb。"""

from __future__ import annotations

import argparse
import csv
import shutil
import warnings
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

from src.attacks.c_runtime import (
    FACE_DET_SIZE,
    SafetyFiltered,
    SourceFaceMissing,
    build_attack_config,
)
from src.common.io_utils import load_yaml, set_seed
from src.defenses.base import ProtectorConfig
from src.evaluation.c_io import (
    images,
    read_json,
    read_rgb,
    save_png,
    write_json,
    write_table,
)
from src.evaluation.social_purify import PROTOCOL, build_social_channel

MODES = {
    "clean": ["default"],
    "photoguard": ["light"],
    "void": ["light"],
    "void_id": ["balanced"],
    "void_eot": ["balanced"],
    "void_guard": ["light", "balanced", "strong"],
}
CHANNELS = ("clean", "jpeg75", "resize075", "blur10", "social_combo")
QUALITIES = (95, 85, 75, 65)


def _sources(clean, protocol, single=False):
    cfg = protocol["dataset"]
    per_id = cfg["single_image_eval_per_id"] if single else cfg["images_per_identity"]
    for i in range(1, cfg["num_identities"] + 1):
        folder = Path(clean) / f"id_{i:02}"
        files = images(folder, 0)
        if len(files) < per_id:
            raise FileNotFoundError(f"{folder}: expected {per_id} PNGs, found {len(files)}")
        yield folder.name, files[:per_id]


def void_eot_config() -> ProtectorConfig:
    """沿用 B ed62e42 正式 balanced 配置，关闭身份项和人脸优先投影。"""
    cfg = ProtectorConfig.from_yaml(PROTOCOL.with_name("void_guard_modes.yaml"), mode="balanced")
    if cfg.num_steps != 300 or cfg.eot_samples != 2 or not cfg.use_eot:
        raise ValueError("Formal balanced VOID-EoT requires 300 steps and two active EoT views")
    cfg.extra.update(
        quality_floor=[33.0, 0.92],
        combined_id=False,
        face_priority=False,
        # B 的联合组由 combined_id 隐式启用单次投影，消融组需独立设置。
        residual_mask=True,
        record_grad_norms=False,
    )
    cfg.extra["surrogate"]["low_vram"] = True
    cfg.extra["id_proxies"]["enabled"] = False
    return replace(
        cfg,
        use_id_loss=False,
        lambda_id=0.0,
        use_face_aware_mask=False,
        use_eot=True,
    )


def make_void_eot(clean, root, protocol, device="cuda"):
    """运行 B 的统一优化器，禁用身份损失和人脸增强掩膜，仅增加 EoT。"""
    # 优化器支持缺少 EoT 时回退。正式跑批先显式检查本地模块可正常导入。
    from src.defenses.eot_transforms import SocialEoTTransform
    from src.defenses.void_guard import VoidGuardDefense

    cfg = void_eot_config()
    SocialEoTTransform(cfg.extra["eot"], seed=cfg.seed)
    guard = VoidGuardDefense(device=device)
    # 与 B 同序，先完成每个身份的第 1、2 张，供单图攻击使用。
    jobs = [(identity, path) for identity, paths in _sources(clean, protocol) for path in paths]
    for identity, path in sorted(jobs, key=lambda job: (job[1].name, job[0])):
        dst = Path(root) / "protected" / "void_eot" / cfg.mode / identity / path.name
        meta = dst.with_name(dst.stem + "_meta.json")
        saved = read_json(meta) if meta.is_file() else {}
        if (
            dst.exists()
            and dst.with_name(dst.stem + "_diff10x.png").is_file()
            and saved.get("config") == cfg.to_dict()
            and saved.get("eot_active") is True
            and saved.get("id_active") is False
            and dst.stat().st_mtime_ns >= path.stat().st_mtime_ns
        ):
            continue
        result = guard.protect(read_rgb(path), cfg)
        if result.meta.get("eot_active") is not True or result.meta.get("id_active") is not False:
            raise RuntimeError(f"{path}: expected active EoT and disabled identity loss")
        psnr, ssim = cfg.extra["quality_floor"]
        if not (result.metrics["psnr"] >= psnr and result.metrics["ssim"] >= ssim):
            raise ValueError(f"{path}: VOID-EoT quality floor not met")
        save_png(result.protected_image, dst)
        save_png(result.perturbation_vis, dst.with_name(dst.stem + "_diff10x.png"))
        write_json(
            {
                **result.meta,
                "config": cfg.to_dict(),
                "metrics": result.metrics,
                "method": "void_eot",
                "mode": cfg.mode,
            },
            meta,
        )


def _runner(attack, cfg, device):
    if attack == "inpaint_sdedit":
        from src.attacks.run_inpaint_sdedit import InpaintSDEditRunner

        return InpaintSDEditRunner(device, cfg.extra["model_id"])
    if attack == "faceid_swap":
        from src.attacks.run_faceid_swap import FaceIDSwapRunner

        return FaceIDSwapRunner(device, cfg.extra["base_model_id"])
    if attack == "lora_mimicry":
        from src.attacks.run_lora_mimicry import LoraMimicryRunner

        return LoraMimicryRunner(device, cfg.extra["model_id"])
    if attack == "transfer_blackbox":
        from src.attacks.run_transfer_sd21 import SD21TransferRunner

        return SD21TransferRunner(device, cfg.extra["model_id"])
    raise ValueError(attack)


def _variants(root, protocol, channel, sweep):
    yield root, build_social_channel(channel, protocol)
    if sweep and channel == "jpeg75":
        for q in QUALITIES:
            if q != 75:
                # 固定枚举保留，按实验根目录隔离各 Q，CSV 通过 jpeg_q 区分。
                transform = build_social_channel(channel, protocol)
                transform.cfg = {**transform.cfg, "quality": q}
                yield root / "quality" / f"q{q}", transform


def _run_batch(runner, cfg, paths, folder, transform, variant, base, method, mode, identity, lora):
    source_files = [
        p if method == "clean" else base / "protected" / method / mode / identity / p.name
        for p in paths
    ]
    prefix = "sample" if lora else paths[0].stem
    suffix = "_s0.png" if lora else ".png"
    targets = [folder / f"{prefix}_p{j}{suffix}" for j in range(len(cfg.prompts))]
    marker = folder / f"{prefix}_run.json"
    stamp = {
        "attack": asdict(cfg),
        "channel": transform.cfg,
        "files": [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in source_files],
    }
    if cfg.attack_type == "faceid_swap":
        stamp["face_det_size"] = FACE_DET_SIZE
    pending = folder / f"{prefix}_pending.json"
    saved = read_json(marker) if marker.is_file() else {}
    valid = all(saved.get(k) == v for k, v in stamp.items())
    if pending.exists():
        progress = read_json(pending)
        if progress.get("stamp") != stamp:
            progress = {}
    elif valid:
        # 支持旧版无 skipped 字段的记录。缺失的有效图片需要重新生成。
        progress = {"done": list(range(len(targets))), "skipped": saved.get("skipped", {})}
    else:
        progress = {}
    skipped = progress.get("skipped", {})
    done = {i for i in progress.get("done", []) if str(i) not in skipped and targets[i].is_file()}
    if not pending.exists() and valid and len(done) + len(skipped) == len(targets):
        return
    inputs = []
    for p in source_files:
        img = transform.apply(read_rgb(p))
        save_png(
            img, variant / "purified" / transform.channel_name / method / mode / identity / p.name
        )
        inputs.append(img)

    # LoRA 需一次训练复用全部 prompt。单图任务按 prompt 写检查点，种子与批调用一致。
    def checkpoint():
        write_json({"stamp": stamp, "done": sorted(done), "skipped": skipped}, pending)

    checkpoint()
    groups = [list(range(len(targets)))] if lora else [[i] for i in range(len(targets))]
    for indices in groups:
        if all(i in done or str(i) in skipped for i in indices):
            continue
        request = replace(
            cfg, prompts=[cfg.prompts[i] for i in indices], seed=cfg.seed + indices[0]
        )
        set_seed(request.seed)
        try:
            results = runner.run(inputs, request)
        except SafetyFiltered:
            if lora:
                raise  # 多提示词训练任务没有单图错误定位信息
            skipped[str(indices[0])] = "safety_filtered"
            checkpoint()
            continue
        except SourceFaceMissing:
            if cfg.attack_type != "faceid_swap":
                raise
            for i in range(len(targets)):
                if i not in done:
                    skipped.setdefault(str(i), "source_face_missing")
            checkpoint()
            break
        if len(results) != len(indices):
            raise RuntimeError(f"Expected {len(indices)} outputs, got {len(results)}")
        for im, i in zip(results, indices):
            save_png(im, targets[i])
            done.add(i)
        checkpoint()
    write_json({**stamp, "skipped": skipped}, marker)
    pending.unlink()


def run_attacks(
    clean, root, protocol, attacks, methods, channels, device="cuda", sweep=False, modes=None
):
    """单图任务逐张传入；LoRA 每次传入同一人物的全部图片。"""
    root = Path(root)
    for attack in attacks:
        cfg = build_attack_config(attack, protocol)
        lora = attack == "lora_mimicry"
        sources = list(_sources(clean, protocol, single=not lora))
        runner = _runner(attack, cfg, device)
        for ch in channels:
            for variant, transform in _variants(root, protocol, ch, sweep):
                for method in methods:
                    selected = modes.get(method) if isinstance(modes, dict) else modes
                    available = MODES[method]
                    # A 原协议默认 light，显式指定 balanced 时才加入同预算对照。
                    if method in ("photoguard", "void") and selected and "balanced" in selected:
                        available = [*available, "balanced"]
                    for mode in available:
                        if selected and mode not in selected:
                            continue
                        for identity, files in sources:
                            sub = Path(ch) / method / mode / identity
                            folder = variant / "attacks" / attack / sub
                            opts = cfg
                            if lora:
                                weights = variant / "attacks" / "lora_weights" / sub
                                weights.mkdir(parents=True, exist_ok=True)
                                opts = replace(
                                    cfg, extra={**cfg.extra, "save_lora_dir": str(weights)}
                                )
                            for paths in [files] if lora else [[p] for p in files]:
                                _run_batch(
                                    runner,
                                    opts,
                                    paths,
                                    folder,
                                    transform,
                                    variant,
                                    root,
                                    method,
                                    mode,
                                    identity,
                                    lora,
                                )
        del runner


def _rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(clean, root):
    """四张表。主表保留各条件的分组；额外 Q 只追加至鲁棒性表。"""
    from src.evaluation.defense_metrics import evaluate_attack_dir
    from src.evaluation.visual_metrics import evaluate_visual_dir

    root = Path(root)
    dest = root / "metrics"
    visual = _rows(evaluate_visual_dir(clean, root / "protected", dest / "visual_metrics.csv"))
    main = _rows(evaluate_attack_dir(clean, root / "attacks", dest / "attack_main.csv"))
    social = [dict(r, jpeg_q=75 if r["channel"] in ("jpeg75", "social_combo") else 0) for r in main]
    for q in QUALITIES:
        aux = root / "quality" / f"q{q}"
        if (aux / "attacks").is_dir():
            quality_rows = _rows(
                evaluate_attack_dir(clean, aux / "attacks", aux / "attack_main.csv")
            )
            social.extend(dict(r, jpeg_q=q) for r in quality_rows)
    write_table(dest / "social_robustness.csv", "social_robustness", social)
    by_mode = defaultdict(list)
    for row in visual:
        by_mode[row["method"], row["mode"]].append(row)
    trade = []
    for r in main:
        method, mode = r["method"], r["mode"]
        if method in ("clean", "photoguard"):
            continue
        scores = by_mode[method, mode]
        if not scores:
            raise ValueError(f"Missing visual metrics for {method}/{mode}")
        means = {k: fmean(float(s[k]) for s in scores) for k in ("psnr", "ssim", "lpips")}
        cfg = ProtectorConfig.from_yaml(
            PROTOCOL.with_name(
                "void_base.yaml" if (method, mode) == ("void", "light") else "void_guard_modes.yaml"
            ),
            mode=mode,
        )
        flags = {
            "eps": cfg.eps,
            "use_id_loss": int(method in ("void_id", "void_guard")),
            "use_eot": int(method in ("void_eot", "void_guard")),
        }
        for s in scores:
            meta = (
                root
                / "protected"
                / method
                / mode
                / s["identity_id"]
                / (Path(s["img_name"]).stem + "_meta.json")
            )
            if meta.exists():
                data = read_json(meta)
                actual = data.get("meta", data).get("config", {})
                for key, val in flags.items():
                    if key in actual and abs(float(actual[key]) - val) > 1e-6:
                        raise ValueError(f"{meta}: conflicting {key}")
        trade.append(dict(r, **flags, **means))
    if len({r["eps"] for r in trade}) > 1:
        warnings.warn(
            "Different perturbation budgets. Do not infer isolated effects across these rows."
        )
    write_table(dest / "ablation_tradeoff.csv", "ablation_tradeoff", trade)
    return dest


def build_gallery(clean, root, cache="data/demo_cache", protocol=None):
    """为 D 选取每个 ID 和信道的第一条完整 LoRA 对比，使用相对路径。"""
    from src.evaluation.defense_metrics import compute_ism

    protocol = protocol or load_yaml(PROTOCOL)
    prompt = build_attack_config("lora_mimicry", protocol).prompts[0]
    cache, root = Path(cache), Path(root)
    items = []
    for ref in images(Path(clean), 1):
        if ref.stem != "img_01":
            continue
        identity = ref.parent.name
        for channel in ("clean", "jpeg75", "social_combo"):
            base = root / "attacks/lora_mimicry" / channel
            files = {
                "clean_img": ref,
                "protected_img": root / "protected/void_guard/balanced" / identity / ref.name,
            }
            for label, group in (
                ("unprotected", "clean/default"),
                ("void", "void/balanced" if (base / "void/balanced").is_dir() else "void/light"),
                ("void_guard", "void_guard/balanced"),
            ):
                files["attack_" + label] = base / group / identity / "sample_p0_s0.png"
            if not all(p.is_file() for p in files.values()):
                continue
            item = {
                "id": identity,
                "label": "样本 ID-" + identity[-2:],
                "channel": channel,
                "prompt": prompt,
                "metrics": {},
            }
            for key, p in files.items():
                target = cache / identity / channel / (key + ".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
                item[key] = target.relative_to(cache).as_posix()
                if key.startswith("attack_"):
                    item["metrics"][key[7:] + "_ism"] = compute_ism(read_rgb(ref), read_rgb(p))
            items.append(item)
    if not items:
        raise FileNotFoundError("No complete LoRA comparisons for the demo")
    write_json({"items": items}, cache / "manifest.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["void-eot", "attack", "metrics", "gallery"])
    p.add_argument("--protocol", default=PROTOCOL)
    p.add_argument("--clean-dir")
    p.add_argument("--root", default="outputs")
    p.add_argument("--cache", default="data/demo_cache")
    p.add_argument("--device", default="cuda")
    p.add_argument("--attacks", nargs="+", default=["inpaint_sdedit", "faceid_swap"])
    p.add_argument("--methods", nargs="+", choices=MODES)
    p.add_argument("--modes", nargs="+", choices=["light", "balanced", "strong", "default"])
    p.add_argument("--channels", nargs="+", choices=CHANNELS, default=list(CHANNELS))
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    protocol = load_yaml(args.protocol)
    clean = args.clean_dir or protocol["dataset"]["clean_faces_dir"]
    set_seed(protocol["seed"])
    if args.stage == "void-eot":
        make_void_eot(clean, args.root, protocol, args.device)
    elif args.stage == "attack":
        run_attacks(
            clean,
            args.root,
            protocol,
            args.attacks,
            args.methods or protocol["defenses_to_compare"],
            args.channels,
            args.device,
            args.sweep,
            args.modes,
        )
    elif args.stage == "metrics":
        summarize(clean, args.root)
    else:
        build_gallery(clean, args.root, args.cache, protocol)


if __name__ == "__main__":
    main()
