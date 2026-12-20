"""本地无权重测试。仅推理后端和需要下载参数的指标使用替身。"""

import csv
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.attacks import run_faceid_swap as swap
from src.attacks.c_runtime import build_attack_config
from src.attacks.run_inpaint_sdedit import InpaintSDEditRunner
from src.common.io_utils import load_yaml
from src.defenses.base import ProtectorConfig
from src.defenses.eot_transforms import SocialEoTTransform
from src.evaluation import c_experiments as exp
from src.evaluation import defense_metrics as dm
from src.evaluation import visual_metrics as vm
from src.evaluation.c_io import HEADERS, save_png
from src.evaluation.social_purify import PROTOCOL, build_social_channel, purify_dir


@pytest.fixture
def scratch():
    # 使用独立临时目录，兼容 Windows 上已有的 pytest 共享目录不可访问的情况。
    with TemporaryDirectory() as directory:
        yield Path(directory)


def sample(seed=10):
    arr = np.random.default_rng(seed).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def tensor(batch):
    return (
        torch.from_numpy(np.stack([np.asarray(im) for im in batch])).permute(0, 3, 1, 2).float()
        / 255
    )


def jpeg(image):
    with BytesIO() as fp:
        image.save(fp, "JPEG", quality=75, subsampling=2)
        assert fp.getvalue().startswith(b"\xff\xd8")
        fp.seek(0)
        return Image.open(fp).convert("RGB")


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_ste_multi(device):
    batch = [sample(1), sample(2)]
    x = tensor(batch).to(device).requires_grad_()
    transform = SocialEoTTransform(
        {"clean_prob": 0, "blur_prob": 0, "resize_prob": 0, "jpeg_prob": 1, "jpeg_qualities": [75]}
    )
    y = transform.apply(x)
    assert y.shape == x.shape and y.device == x.device and y.dtype == torch.float32
    torch.testing.assert_close(y.cpu(), tensor([jpeg(im) for im in batch]), atol=1e-7, rtol=0)
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("mode", ["light", "balanced", "strong"])
def test_config_and_seed(mode):
    cfg = ProtectorConfig.from_yaml(PROTOCOL.with_name("void_guard_modes.yaml"), mode=mode)
    x = torch.rand(2, 3, 31, 43, requires_grad=True)

    def run():
        return SocialEoTTransform(cfg.extra["eot"], seed=17).sample_batch(x, cfg.eot_samples)

    a, b = run(), run()
    assert len(a) == len(b) == 2
    for first, second in zip(a, b):
        assert first.shape == x.shape and first.min() >= 0 and first.max() <= 1
        torch.testing.assert_close(first, second)
    sum(y.mean() for y in a).backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0


def test_eot_edges():
    x = torch.rand(2, 3, 65, 33, requires_grad=True)
    assert SocialEoTTransform({"clean_prob": 1}).apply(x) is x
    assert SocialEoTTransform({"enabled": False}).apply(x) is x
    t = SocialEoTTransform({"clean_prob": 0, "resize_prob": 1, "blur_prob": 1, "jpeg_prob": 1})
    t.apply(x).mean().backward()
    assert x.grad.isfinite().all() and (x.grad.sum((1, 2, 3)) > 0).all()
    with pytest.raises(ValueError):
        t.sample_batch(x, 0)
    with pytest.raises(TypeError):
        t.apply(x.half())


def test_fixed_channels(scratch):
    im = sample()
    combo = jpeg(
        im.resize((60, 48), Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BILINEAR)
    )
    proto = load_yaml(PROTOCOL)
    results = {
        name: build_social_channel(name, proto).apply(im) for name in proto["social_channels"]
    }
    assert results["social_combo"] == combo and results["jpeg75"] == jpeg(im)
    assert results["clean"] == im and results["blur10"] != im
    assert all(out.size == im.size and out.mode == "RGB" for out in results.values())
    src = scratch / "protected"
    save_png(im, src / "void/light/id_01/img_01.png")
    save_png(im, src / "void/light/id_01/img_01_diff10x.png")
    purify_dir(src, scratch / "purified", proto, results)
    assert len(list((scratch / "purified").rglob("*.png"))) == 5


def test_config_loader():
    proto = load_yaml(PROTOCOL)
    configs = {k: build_attack_config(k, proto) for k in proto["attacks"]}
    assert all(c.prompts and c.seed == 42 for c in configs.values())
    assert configs["faceid_swap"].num_inference_steps == 30
    assert configs["lora_mimicry"].extra["train_steps"] == 500
    assert configs["transfer_blackbox"].prompts == configs["inpaint_sdedit"].prompts


class Faces:
    def get(self, arr):
        if not arr.any():
            return []
        return [
            SimpleNamespace(bbox=[0, 0, 3, 3], normed_embedding=np.eye(1, 512, dtype=np.float32)[0])
        ]


def test_runners(monkeypatch):
    logs = []

    def pipe(**kwargs):
        logs.append(kwargs)
        return SimpleNamespace(images=[sample()])

    monkeypatch.setattr(swap, "face_app", lambda *_: Faces())
    for runner in [InpaintSDEditRunner("cpu"), swap.FaceIDSwapRunner("cpu")]:
        cfg = build_attack_config(runner.attack_name, load_yaml(PROTOCOL))
        monkeypatch.setattr(runner, "_pipeline", lambda *_: pipe)
        logs.clear()
        assert len(runner.run([sample(), sample(23)], cfg)) == len(cfg.prompts)
        assert [x["prompt"] for x in logs] == cfg.prompts
        assert [x["generator"].initial_seed() for x in logs] == [42, 43, 44]
        if runner.attack_name == "inpaint_sdedit":
            assert logs[0]["image"] == sample()
            cfg.extra["mask_image"] = sample()
            runner.run([sample()], cfg)
            assert logs[-1]["mask_image"].mode == "L"
        else:
            emb = logs[0]["ip_adapter_image_embeds"][0]
            assert emb.shape == (2, 1, 512) and emb[0].count_nonzero() == 0
            with pytest.raises(ValueError, match="no face"):
                runner.run([Image.new("RGB", (64, 64))], cfg)


def test_metrics():
    a, b = sample(), Image.new("RGB", sample().size)
    assert dm.compute_fdfr([a, b], Faces()) == 0.5
    assert dm.compute_ism(a, b, Faces()) is None
    assert dm.compute_ism(a, a, Faces()) == 1
    with pytest.raises(ValueError):
        dm.compute_ism(b, a, Faces())
    scores = vm.compute_visual_metrics(a, a, lambda x, y: (x - y).abs())
    assert scores.ssim == 1 and np.isinf(scores.psnr) and scores.lpips == 0
    scores = vm.compute_visual_metrics(a, b, lambda x, y: (x - y).abs())
    assert np.isfinite(scores.psnr) and scores.ssim < 1 and scores.lpips > 0


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def test_offline_pipeline(scratch, monkeypatch):
    root, clean = scratch / "out", scratch / "clean"
    for idx in [1, 2]:
        name = f"id_01/img_0{idx}.png"
        save_png(sample(idx), clean / name)
        for group in ["void/light", "void_guard/balanced", "void_eot/balanced"]:
            save_png(sample(idx + 3), root / "protected" / group / name)
    proto = load_yaml(PROTOCOL)
    proto["dataset"].update(num_identities=1, images_per_identity=2)
    calls = []

    class Runner:
        def run(self, inputs, cfg):
            calls.append(len(inputs))
            return [
                Image.new("RGB", inputs[0].size) if cfg.seed + i == 42 else sample()
                for i, _ in enumerate(cfg.prompts)
            ]

    monkeypatch.setattr(exp, "_runner", lambda *_: Runner())
    monkeypatch.setattr(dm, "face_app", Faces)
    monkeypatch.setattr(dm, "compute_brisque", lambda ims: 36.0)
    monkeypatch.setattr(dm, "compute_fid", lambda a, b: float(len(list(Path(b).glob("*.png")))))
    monkeypatch.setattr(vm, "_lpips", lambda: lambda x, y: (x - y).abs())

    def run():
        exp.run_attacks(
            clean, root, proto, ["inpaint_sdedit"], ["void_eot"], exp.CHANNELS, sweep=True
        )
        exp.run_attacks(
            clean,
            root,
            proto,
            ["lora_mimicry"],
            ["clean", "void", "void_guard"],
            ["clean"],
            modes={"void_guard": ["balanced"]},
        )

    run()
    assert calls == [1] * 48 + [2] * 3
    run()
    assert len(calls) == 51
    with pytest.warns(UserWarning, match="budgets"):
        dest = exp.summarize(clean, root)
    for table, header in HEADERS.items():
        assert ",".join(read(dest / f"{table}.csv")[0]) == header
    main = read(dest / "attack_main.csv")
    assert len(main) == 8 and all(
        row["fdfr"] == "0.3333" and row["ism_mean"] == "1.0000" for row in main
    )
    assert {r["jpeg_q"] for r in read(dest / "social_robustness.csv")} == {
        "0",
        "65",
        "75",
        "85",
        "95",
    }
    assert len(read(dest / "visual_metrics.csv")) == 6
    cache = scratch / "demo"
    exp.build_gallery(clean, root, cache, proto)
    item = json.loads((cache / "manifest.json").read_text(encoding="utf8"))["items"][0]
    assert (cache / item["attack_void"]).is_file() and item["metrics"]["void_ism"] is None
    # 已有组从检查点恢复，不重复运行模型。
    monkeypatch.setattr(dm, "_score_group", lambda *_: pytest.fail("cache miss"))
    dm.evaluate_attack_dir(clean, root / "attacks", dest / "attack_main.csv")


def test_prompt_resume(scratch, monkeypatch):
    root, clean = scratch / "out", scratch / "clean"
    save_png(sample(), clean / "id_01/img_01.png")
    proto = load_yaml(PROTOCOL)
    proto["dataset"].update(num_identities=1, single_image_eval_per_id=1)
    calls = []

    class Runner:
        def run(self, inputs, cfg):
            calls.append(cfg.seed)
            if len(calls) == 2:
                raise RuntimeError("interrupted")
            return inputs

    monkeypatch.setattr(exp, "_runner", lambda *_: Runner())

    def run():
        exp.run_attacks(clean, root, proto, ["inpaint_sdedit"], ["clean"], ["jpeg75"])

    with pytest.raises(RuntimeError, match="interrupted"):
        run()
    with pytest.raises(RuntimeError, match="Resume"):
        dm.attack_groups(root / "attacks")
    run()
    assert calls == [42, 43, 43, 44]
    assert len(next(iter(dm.attack_groups(root / "attacks").values()))) == 3
    proto["attacks"]["inpaint_sdedit"]["prompts"] = ["changed"]
    run()
    assert len(next(iter(dm.attack_groups(root / "attacks").values()))) == 1


def test_void_eot_contract(scratch, monkeypatch):
    import sys

    from src.defenses.base import ProtectionResult

    root, clean = scratch / "out", scratch / "clean"
    save_png(sample(), clean / "id_01/img_01.png")
    proto = load_yaml(PROTOCOL)
    proto["dataset"].update(num_identities=1, images_per_identity=1)
    calls = []

    class Guard:
        def __init__(self, device):
            assert device == "cpu"

        def protect(self, image, cfg):
            calls.append(cfg)
            assert cfg.use_eot and not cfg.use_id_loss and not cfg.use_face_aware_mask
            return ProtectionResult(
                image, image, {"elapsed_sec": 1.23}, {"caption": "test", "face_detected": True}
            )

    monkeypatch.setitem(
        sys.modules, "src.defenses.void_guard", SimpleNamespace(VoidGuardDefense=Guard)
    )
    for _ in range(2):
        exp.make_void_eot(clean, root, proto, "cpu")
    assert len(calls) == 1
    group = root / "protected/void_eot/balanced/id_01"
    assert (group / "img_01_diff10x.png").is_file()
    assert json.loads((group / "img_01_meta.json").read_text())["method"] == "void_eot"


def test_csv_schema_is_frozen():
    doc = (PROTOCOL.parents[1] / "工作文档.md").read_text(encoding="utf8")
    for name, header in HEADERS.items():
        assert f"outputs/metrics/{name}.csv" in doc and header in doc
