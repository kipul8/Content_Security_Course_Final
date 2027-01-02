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
                image,
                image,
                {"elapsed_sec": 1.23, "psnr": 33.0, "ssim": 0.92},
                {"eot_active": True, "id_active": False},
            )

    monkeypatch.setitem(
        sys.modules, "src.defenses.void_guard", SimpleNamespace(VoidGuardDefense=Guard)
    )
    for _ in range(2):
        exp.make_void_eot(clean, root, proto, "cpu")
    assert len(calls) == 1
    cfg = calls[0]
    assert cfg.mode == "balanced" and cfg.num_steps == 300
    assert cfg.eps == pytest.approx(12 / 255)
    assert cfg.step_size == pytest.approx(1.5 / 255)
    assert (cfg.lambda_eua, cfg.lambda_gsc, cfg.lambda_id) == (10, 1, 0)
    assert (cfg.eot_samples, cfg.tpos_partitions, cfg.seed) == (2, 4, 42)
    assert cfg.extra["quality_floor"] == [33.0, 0.92]
    assert cfg.extra["residual_mask"] and cfg.extra["surrogate"]["low_vram"]
    assert not cfg.extra["combined_id"] and not cfg.extra["face_priority"]
    assert not cfg.extra["id_proxies"]["enabled"]
    group = root / "protected/void_eot/balanced/id_01"
    assert (group / "img_01_diff10x.png").is_file()
    meta = group / "img_01_meta.json"
    previous = json.loads(meta.read_text(encoding="utf8"))
    assert previous["method"] == "void_eot"
    previous["config"]["num_steps"] = 50
    meta.write_text(json.dumps(previous), encoding="utf8")
    exp.make_void_eot(clean, root, proto, "cpu")
    assert len(calls) == 2
    assert json.loads(meta.read_text(encoding="utf8"))["config"]["num_steps"] == 300

    inactive = json.loads(meta.read_text(encoding="utf8"))
    inactive["eot_active"] = False
    meta.write_text(json.dumps(inactive), encoding="utf8")
    exp.make_void_eot(clean, root, proto, "cpu")
    assert len(calls) == 3

    original = Guard.protect

    def invalid(self, image, cfg):
        result = original(self, image, cfg)
        result.metrics["ssim"] = 0.91
        return result

    monkeypatch.setattr(Guard, "protect", invalid)
    with pytest.raises(ValueError, match="quality floor"):
        exp.make_void_eot(clean, scratch / "bad", proto, "cpu")
    assert not list((scratch / "bad").rglob("*.png"))


def test_csv_schema_is_frozen():
    doc = (PROTOCOL.parents[1] / "工作文档.md").read_text(encoding="utf8")
    for name, header in HEADERS.items():
        assert f"outputs/metrics/{name}.csv" in doc and header in doc


@pytest.mark.parametrize("attack", ["inpaint_sdedit", "faceid_swap"])
def test_filtered_or_missing_continues_and_resumes(scratch, monkeypatch, attack):
    root, clean = scratch / "out", scratch / "clean"
    proto = load_yaml(PROTOCOL)
    proto["dataset"].update(num_identities=1, images_per_identity=2)
    for i in (1, 2):
        save_png(sample(i), clean / f"id_01/img_0{i}.png")
    folder = root / "attacks" / attack / "clean/clean/default/id_01"
    # 旧结果不能被更换配置后的新统计误读。
    save_png(sample(), folder / "img_01_p0.png")
    runner = swap.FaceIDSwapRunner("cpu") if attack == "faceid_swap" else InpaintSDEditRunner("cpu")
    calls = []

    class Detector(Faces):
        def get(self, arr):
            if np.array_equal(arr[:, :, ::-1], np.asarray(sample(1))):
                return []
            return super().get(arr)

    def pipe(**kw):
        calls.append(kw["prompt"])
        return SimpleNamespace(images=[sample()], nsfw_content_detected=[len(calls) == 1])

    monkeypatch.setattr(swap, "face_app", lambda *_: Detector())
    monkeypatch.setattr(runner, "_pipeline", lambda *_: pipe)
    monkeypatch.setattr(exp, "_runner", lambda *_: runner)
    for _ in range(2):
        exp.run_attacks(clean, root, proto, [attack], ["clean"], ["clean"])
    assert not list(folder.glob("*pending*"))
    record = json.loads((folder / "img_01_run.json").read_text(encoding="utf8"))
    missing = attack == "faceid_swap"
    assert len(calls) == (3 if missing else 6)
    assert record["skipped"]["0"] == ("source_face_missing" if missing else "safety_filtered")
    paths = next(iter(dm.attack_groups(root / "attacks").values()))
    assert len(paths) == len(calls) - 1 and all(p.name != "img_01_p0.png" for p in paths)
    assert (folder / "img_02_p2.png").is_file()


def test_all_skipped_no_fake_scores(scratch, monkeypatch):
    clean = scratch / "clean"
    save_png(sample(), clean / "id_01/img_01.png")
    proto = load_yaml(PROTOCOL)
    proto["dataset"].update(num_identities=1, single_image_eval_per_id=1)
    runner = swap.FaceIDSwapRunner("cpu")
    monkeypatch.setattr(swap, "embedding", lambda *_: None)
    monkeypatch.setattr(swap, "face_app", lambda *_: Faces())
    monkeypatch.setattr(exp, "_runner", lambda *_: runner)
    exp.run_attacks(clean, scratch, proto, ["faceid_swap"], ["clean"], ["clean"])
    weights = scratch / "attacks/lora_weights/clean/clean/default/id_01"
    save_png(sample(), weights / "img_01_p0.png")
    (weights / "img_01_pending.json").write_text("{}")
    monkeypatch.setattr(dm, "face_app", lambda: pytest.fail("No images to score"))
    rows = read(dm.evaluate_attack_dir(clean, scratch / "attacks", scratch / "metrics.csv"))
    assert len(rows) == 1 and rows[0]["num_images"] == "0"
    assert all(rows[0][k] == "" for k in ("fdfr", "ism_mean", "fid", "brisque"))


def test_brisque_bad_values(scratch, monkeypatch):
    import sys

    fake = SimpleNamespace(brisque=lambda *a, **kw: torch.tensor(float("nan")))
    monkeypatch.setitem(sys.modules, "piq", fake)
    assert np.isnan(dm.compute_brisque([sample()]))
    fake.brisque = lambda *a, **kw: torch.tensor(12.0)
    assert dm.compute_brisque([sample(), Image.new("RGB", (64, 64))]) == 12
    clean = scratch / "clean"
    save_png(sample(), clean / "id_01/img_01.png")
    folder = scratch / "attacks/inpaint_sdedit/clean/clean/default/id_01"
    save_png(Image.new("RGB", (64, 64)), folder / "img_01_p0.png")
    monkeypatch.setattr(dm, "face_app", Faces)

    def score():
        return read(dm.evaluate_attack_dir(clean, scratch / "attacks", scratch / "main.csv"))[0]

    row = score()
    assert row["brisque"] == "" and row["fdfr"] == "1.0000"
    save_png(sample(), folder / "img_01_p1.png")
    row = score()
    assert row["brisque"] == "12.0000" and row["fdfr"] == "0.5000"
    data = json.loads((folder.parent / "_scores.json").read_text(encoding="utf8"))
    assert data["scores"]["brisque_invalid"] == 1


def test_face_app_torch_device(monkeypatch):
    import sys

    from src.attacks.c_runtime import face_app

    seen = []

    class App:
        def __init__(self, **kw):
            self.providers = kw["providers"]

        def prepare(self, **kw):
            assert kw["det_size"] == (512, 512) and kw["det_thresh"] == 0.5
            seen.append(kw["ctx_id"])

    monkeypatch.setitem(sys.modules, "insightface.app", SimpleNamespace(FaceAnalysis=App))
    face_app.cache_clear()
    try:
        assert face_app(torch.device("cuda:1")).providers[0][1]["device_id"] == 1
        assert face_app(torch.device("cpu")).providers == ["CPUExecutionProvider"]
        assert seen == [1, -1]
    finally:
        face_app.cache_clear()


def test_filtered_prompt_survives_later_interruption(scratch, monkeypatch):
    from src.attacks.c_runtime import SafetyFiltered

    clean = scratch / "clean"
    save_png(sample(), clean / "id_01/img_01.png")
    proto = load_yaml(PROTOCOL)
    proto["dataset"].update(num_identities=1, single_image_eval_per_id=1)
    calls = []

    class Runner:
        def run(self, images, cfg):
            calls.append(cfg.seed)
            if cfg.seed == 42:
                raise SafetyFiltered("filtered")
            if len(calls) == 2:
                raise RuntimeError("device error")
            return images

    monkeypatch.setattr(exp, "_runner", lambda *_: Runner())

    def run():
        exp.run_attacks(clean, scratch, proto, ["inpaint_sdedit"], ["clean"], ["clean"])

    with pytest.raises(RuntimeError, match="device error"):
        run()
    run()
    assert calls == [42, 43, 43, 44]
    assert len(next(iter(dm.attack_groups(scratch / "attacks").values()))) == 2


def test_balanced_baselines_and_detection_cache(scratch, monkeypatch):
    clean = scratch / "clean"
    name = "id_01/img_01.png"
    save_png(sample(), clean / name)
    for method in ("photoguard", "void"):
        save_png(sample(3), scratch / "protected" / method / "balanced" / name)
    proto = load_yaml(PROTOCOL)
    proto["dataset"].update(num_identities=1, single_image_eval_per_id=1)
    calls = []

    class Runner:
        def run(self, inputs, cfg):
            calls.append(cfg.seed)
            return inputs

    monkeypatch.setattr(exp, "_runner", lambda *_: Runner())
    monkeypatch.setattr(dm, "face_app", Faces)
    monkeypatch.setattr(dm, "compute_brisque", lambda ims: 1.0)
    monkeypatch.setattr(vm, "_lpips", lambda: lambda x, y: (x - y).abs())

    def run():
        exp.run_attacks(
            clean,
            scratch,
            proto,
            ["faceid_swap"],
            ["clean", "photoguard", "void"],
            ["clean"],
            modes=["default", "balanced"],
        )

    run()
    run()
    assert len(calls) == 9
    dest = exp.summarize(clean, scratch)
    rows = read(dest / "ablation_tradeoff.csv")
    assert len(rows) == 1 and rows[0]["eps"] == "0.0471"
    marker = scratch / "attacks/faceid_swap/clean/void/balanced/id_01/img_01_run.json"
    record = json.loads(marker.read_text(encoding="utf8"))
    assert record.pop("face_det_size") == 512
    marker.write_text(json.dumps(record), encoding="utf8")
    run()
    assert len(calls) == 12
    cache = marker.parent.parent / "_scores.json"
    assert json.loads(cache.read_text(encoding="utf8"))["face_det_size"] == 512
    exp.summarize(clean, scratch)
    record = json.loads(cache.read_text(encoding="utf8"))
    record["face_det_size"] = 640
    record["scores"]["ism_mean"] = -1.0
    cache.write_text(json.dumps(record), encoding="utf8")
    exp.summarize(clean, scratch)
    refreshed = json.loads(cache.read_text(encoding="utf8"))
    assert refreshed["face_det_size"] == 512
    assert refreshed["scores"]["ism_mean"] == pytest.approx(1.0)
