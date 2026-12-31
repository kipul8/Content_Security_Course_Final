"""Recompute FID for Module D CSV rows after the SciPy compatibility fix."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import scipy.linalg
from PIL import Image

ROOT = Path("/workspace/void-guard")
CLEAN = ROOT / "data" / "clean_faces"
ATTACKS = ROOT / "outputs" / "attacks"
METRICS = ROOT / "outputs" / "metrics"


def main() -> None:
    import cleanfid.fid as cleanfid_mod

    raw_sqrtm = scipy.linalg.sqrtm

    def compat(matrix, disp=True, blocksize=64):
        return raw_sqrtm(matrix), 0.0

    cleanfid_mod.linalg.sqrtm = compat
    scipy.linalg.sqrtm = compat

    cache: dict[tuple[str, str, str, str], float] = {}

    def fid_for(attack: str, channel: str, method: str, mode: str) -> float:
        key = (attack, channel, method, mode)
        if key in cache:
            return cache[key]
        folder = ATTACKS / attack / channel / method / mode
        paths = sorted(folder.rglob("*.png"))
        tmp = ATTACKS / "_fid_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        for old in tmp.glob("*"):
            old.unlink()
        for i, path in enumerate(paths):
            Image.open(path).convert("RGB").save(tmp / f"{i:04d}.png")
        value = float(
            cleanfid_mod.compute_fid(str(CLEAN), str(tmp), mode="clean", num_workers=0, verbose=False)
        )
        cache[key] = value
        print(attack, channel, method, f"{value:.4f}", "n", len(paths), flush=True)
        return value

    for name in ("attack_main.csv", "social_robustness.csv"):
        path = METRICS / name
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
            fields = list(rows[0].keys()) if rows else []
        for row in rows:
            row["fid"] = f"{fid_for(row['attack_type'], row['channel'], row['method'], row['mode']):.4f}"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print("FID_DONE", flush=True)


if __name__ == "__main__":
    main()
