"""Score Module D attack outputs and write the locked CSV schemas."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/workspace/void-guard")
CLEAN = ROOT / "data" / "clean_faces"
ATTACKS = ROOT / "outputs" / "attacks"
METRICS = ROOT / "outputs" / "metrics"
METHODS = [("clean", "default"), ("photoguard", "light"), ("void", "light")]
CHANNELS = ["clean", "jpeg75", "resize075", "blur10", "social_combo"]
JPEG_Q = {"clean": 0, "jpeg75": 75, "resize075": "", "blur10": "", "social_combo": 75}


def list_pngs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.png") if p.is_file())


def main() -> None:
    import torch
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", root="/workspace/insightface", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))

    def embedding(path: Path):
        image = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
        faces = app.get(image)
        if not faces:
            return None
        faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return faces[0].normed_embedding

    refs = {}
    for identity_dir in sorted(CLEAN.glob("id_*")):
        refs[identity_dir.name] = embedding(identity_dir / "img_01.png")

    brisque = None
    try:
        import piq

        brisque = piq.brisque
    except Exception as exc:
        print("brisque unavailable", exc, flush=True)

    def brisque_score(path: Path) -> float:
        if brisque is None:
            return 0.0
        arr_np = np.asarray(Image.open(path).convert("RGB")).copy()
        if float(arr_np.std()) < 1.0:
            return 100.0
        arr = torch.from_numpy(arr_np).permute(2, 0, 1).float() / 255.0
        try:
            return float(brisque(arr.unsqueeze(0), data_range=1.0))
        except Exception:
            return 100.0

    def score_dir(folder: Path, identity_id: str):
        images = list_pngs(folder)
        if not images:
            return None
        sims = []
        fail = 0
        bri_vals = []
        ref = refs.get(identity_id)
        for path in images:
            emb = embedding(path)
            if emb is None or ref is None:
                fail += 1
            else:
                sims.append(float(np.dot(ref, emb)))
            if brisque is not None:
                bri_vals.append(brisque_score(path))
        return {
            "num_images": len(images),
            "fdfr": fail / len(images),
            "ism_mean": float(np.mean(sims)) if sims else 0.0,
            "brisque": float(np.mean(bri_vals)) if bri_vals else 0.0,
            "paths": images,
        }

    fid_fn = None
    try:
        import scipy.linalg
        from cleanfid import fid as fid_fn

        _sqrtm = scipy.linalg.sqrtm

        def _sqrtm_compat(a, disp=True, blocksize=64):
            result = _sqrtm(a)
            if disp:
                return result, 0.0
            return result

        scipy.linalg.sqrtm = _sqrtm_compat
    except Exception as exc:
        print("fid unavailable", exc, flush=True)

    def fid_score(paths: list[Path]) -> float:
        if fid_fn is None or len(paths) < 2:
            return 0.0
        tmp = ROOT / "outputs" / "attacks" / "_fid_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        for old in tmp.glob("*"):
            old.unlink()
        for i, path in enumerate(paths):
            Image.open(path).convert("RGB").save(tmp / f"{i:04d}.png")
        try:
            return float(fid_fn.compute_fid(str(CLEAN), str(tmp), mode="clean", num_workers=0, verbose=False))
        except Exception as exc:
            print("fid failed", exc, flush=True)
            return 0.0

    main_rows = []
    social_rows = []
    for attack in ("lora_mimicry", "transfer_blackbox"):
        for channel in CHANNELS:
            for method, mode in METHODS:
                scored = []
                all_paths = []
                for identity_dir in sorted(CLEAN.glob("id_*")):
                    folder = ATTACKS / attack / channel / method / mode / identity_dir.name
                    item = score_dir(folder, identity_dir.name)
                    if item:
                        scored.append(item)
                        all_paths.extend(item["paths"])
                if not scored:
                    print("missing", attack, channel, method, flush=True)
                    continue
                num = sum(item["num_images"] for item in scored)
                fdfr = sum(item["fdfr"] * item["num_images"] for item in scored) / num
                ism = float(np.mean([item["ism_mean"] for item in scored]))
                bri = float(np.mean([item["brisque"] for item in scored]))
                fid_val = fid_score(all_paths)
                row = {
                    "attack_type": attack,
                    "channel": channel,
                    "method": method,
                    "mode": mode,
                    "num_images": num,
                    "fdfr": f"{fdfr:.4f}",
                    "ism_mean": f"{ism:.4f}",
                    "fid": f"{fid_val:.4f}",
                    "brisque": f"{bri:.4f}",
                }
                if channel == "clean":
                    main_rows.append(row)
                social_rows.append(
                    {
                        "attack_type": attack,
                        "channel": channel,
                        "jpeg_q": JPEG_Q[channel],
                        "method": method,
                        "mode": mode,
                        "fdfr": row["fdfr"],
                        "ism_mean": row["ism_mean"],
                        "fid": row["fid"],
                        "brisque": row["brisque"],
                    }
                )
                print("scored", attack, channel, method, row, flush=True)

    METRICS.mkdir(parents=True, exist_ok=True)
    with (METRICS / "attack_main.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["attack_type", "channel", "method", "mode", "num_images", "fdfr", "ism_mean", "fid", "brisque"],
        )
        writer.writeheader()
        writer.writerows(main_rows)
    with (METRICS / "social_robustness.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["attack_type", "channel", "jpeg_q", "method", "mode", "fdfr", "ism_mean", "fid", "brisque"],
        )
        writer.writeheader()
        writer.writerows(social_rows)
    print("SCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
