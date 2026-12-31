"""Build a real demo gallery cache from completed Module D outputs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/workspace/void-guard")
CACHE = ROOT / "data" / "demo_cache"
CLEAN = ROOT / "data" / "clean_faces"
ATTACKS = ROOT / "outputs" / "attacks"
PROTECTED = ROOT / "outputs" / "protected"

CHANNELS = ["clean", "jpeg75", "social_combo"]
PROMPTS = {
    "lora_mimicry": "a close up photo of sks person smiling outdoors",
    "transfer_blackbox": "a photo of the person wearing clown makeup",
}


def copy_image(src: Path, rel: str) -> str | None:
    if not src.is_file():
        return None
    dest = CACHE / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return rel.replace("\\", "/")


def main() -> None:
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", root="/workspace/insightface", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))

    def ism(ref: Path, gen: Path | None) -> float | None:
        if gen is None or not gen.is_file() or not ref.is_file():
            return None
        def emb(path: Path):
            image = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
            faces = app.get(image)
            if not faces:
                return None
            faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
            return faces[0].normed_embedding
        a, b = emb(ref), emb(gen)
        if a is None or b is None:
            return None
        return round(float(np.dot(a, b)), 4)

    if CACHE.exists():
        shutil.rmtree(CACHE)
    CACHE.mkdir(parents=True)
    items = []
    for identity_dir in sorted(CLEAN.glob("id_*")):
        iid = identity_dir.name
        ref = identity_dir / "img_01.png"
        for channel in CHANNELS:
            for attack, prompt in PROMPTS.items():
                if attack == "lora_mimicry":
                    clean_atk = ATTACKS / attack / channel / "clean" / "default" / iid / "sample_p2_s0.png"
                    void_atk = ATTACKS / attack / channel / "void" / "light" / iid / "sample_p2_s0.png"
                else:
                    clean_atk = ATTACKS / attack / channel / "clean" / "default" / iid / "img_01_p0.png"
                    void_atk = ATTACKS / attack / channel / "void" / "light" / iid / "img_01_p0.png"
                prefix = f"{iid}/{channel}/{attack}"
                item = {
                    "id": iid,
                    "label": f"样本 {iid}",
                    "channel": channel,
                    "attack_type": attack,
                    "prompt": prompt,
                    "clean_img": copy_image(ref, f"{prefix}/clean.png"),
                    "protected_img": copy_image(PROTECTED / "void" / "light" / iid / "img_01.png", f"{prefix}/void_light.png"),
                    "attack_unprotected": copy_image(clean_atk, f"{prefix}/attack_clean.png"),
                    "attack_void": copy_image(void_atk, f"{prefix}/attack_void.png"),
                    "metrics": {
                        "unprotected_ism": ism(ref, clean_atk),
                        "void_ism": ism(ref, void_atk),
                        "void_guard_ism": None,
                    },
                }
                items.append(item)
                print(iid, channel, attack, item["metrics"], flush=True)
    (CACHE / "manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CACHE_DONE", len(items), flush=True)


if __name__ == "__main__":
    main()
