"""B 300 步正式实验：固定协议、消融、配对统计、可验证的断点续跑。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image

from src.common.face_align import FaceBoxMeta
from src.defenses import guard_batch as batch
from src.defenses import guard_step_compare as compare
from src.defenses.base import ProtectorConfig
from src.defenses.void_guard import _optimize


class TestBatch(unittest.TestCase):
    def test_fixed_protocol_and_matched_ablation(self):
        self.assertEqual(len(batch.JOBS) * len(batch.KEYS), 144)
        for (method, mode), eps in zip(batch.JOBS, (12, 12, 8, 16)):
            cfg = batch.formal_config(method, mode, None)
            self.assertEqual(cfg.num_steps, 300)
            self.assertEqual(cfg.lambda_id, 300)
            self.assertEqual(cfg.use_eot, method == "void_guard")
            self.assertAlmostEqual(cfg.eps, eps / 255)
            self.assertTrue(cfg.extra["combined_id"] and cfg.extra["face_priority"])
        self.assertEqual(ProtectorConfig.from_yaml(batch.CONFIG, "strong").num_steps, 500)
        full = batch.formal_config("void_guard", "balanced", None)
        ablation = batch.formal_config("void_id", "balanced", None)
        ablation.use_eot = True
        self.assertEqual(full.to_dict(), ablation.to_dict())
        with patch("src.defenses.guard_joint_sweep.check_calibration"):
            self.assertEqual(full.to_dict(), compare.config(Path("root"), None).to_dict())
        with self.assertRaises(ValueError):
            batch.formal_config("void_eot", "balanced", None)

    def test_id_ablation_uses_two_clean_views_without_social_transform(self):
        x = torch.full((1, 3, 24, 24), 128 / 255)
        cfg = batch.formal_config("void_id", "balanced", None)
        cfg.num_steps = 1
        face = FaceBoxMeta(True, (2, 2, 20, 20), [(i, i) for i in range(5)])
        model = SimpleNamespace(total=1, specs={"a": (1.0,)}, encode_clean=Mock(return_value={}))
        model.weighted_terms = lambda y, r, f: {"a": y.mean()}
        sd = SimpleNamespace(
            timesteps=1, losses=Mock(side_effect=lambda y, t, c: (y.mean(), y.square().mean()))
        )
        args = (x, torch.ones_like(x[:, :1]), cfg, sd, None, model, [(face, {})])
        result, _ = _optimize(*args, None)
        self.assertTrue((result < x).all())
        model.encode_clean.assert_called_once()
        self.assertEqual(sd.losses.call_count, 2)
        self.assertTrue(all(torch.equal(call.args[0], x) for call in sd.losses.call_args_list))
        with self.assertRaises(ValueError):
            _optimize(*args, object())
        cfg.use_eot = True
        with self.assertRaises(ValueError):
            _optimize(*args, None)

    def test_paired_diagnostic_does_not_treat_no_face_as_success(self):
        keys = ("a", "b")
        records, visual = [], []
        for steps, value in [(50, 0.6), (300, 0.25)]:
            name = batch.q.label(300, steps)
            for key in keys:
                visual.append(
                    {
                        "sample": key,
                        "group": name,
                        "psnr": 34,
                        "ssim": 0.93,
                        "snapshot": steps,
                        "elapsed_sec": steps * 3,
                        "linf_actual": 12 / 255,
                    }
                )
                for ch in ("clean", "jpeg75", "social_combo"):
                    records.append(
                        {"sample": key, "group": name, "channel": ch, "det_size": 512, "ism": value}
                    )
        records[-1]["ism"] = None
        short, long = compare._summarize(records, visual, keys)
        self.assertIsNone(long["mean_ism"])
        self.assertEqual(short["n_paired"], 1)
        self.assertEqual(long["n_lower_vs_50"], 1)
        self.assertEqual(long["n_lt_030"], 5)
        self.assertAlmostEqual(long["paired_delta_vs_50"], -0.35)
        for partial in (records[:-1], records[:-1] + records[:1]):
            with self.assertRaises(ValueError):
                compare._summarize(partial, visual, keys)

    def test_final_snapshot_reuse_and_corrupt_resume(self):
        cfg = batch.formal_config("void_guard", "balanced", None)
        key = batch.VALIDATION[0]
        original = Image.new("RGB", (512, 512), (128, 128, 128))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            points = []
            for n, color in ((50, 129), (300, 130)):
                path = root / batch.q.label(300, n) / key
                path.parent.mkdir(parents=True)
                Image.new("RGB", original.size, (color,) * 3).save(path)
                points.append(
                    {
                        "step": n,
                        "snapshot": n - 1,
                        "projections": 1,
                        "png": batch.q._digest(path),
                        "elapsed_sec": n,
                    }
                )
            record = (root / "w300" / key).with_suffix(".json")
            record.parent.mkdir(parents=True)
            record.write_text(
                json.dumps({"input": "sig", "points": points, "config": cfg.to_dict()})
            )
            # 正式续跑只校验 300 步终点，不能依赖或回退到中间图片。
            (root / batch.q.label(300, 50) / key).unlink()
            image, info = batch._reuse(root, key, cfg, "sig")
            self.assertEqual(image.getpixel((0, 0)), (130, 130, 130))
            self.assertEqual(info["snapshot_step"], 299)
            paths = batch._paths(root, "void_guard", "balanced", key)
            with patch.object(
                batch,
                "_visual",
                return_value={"psnr": 38, "ssim": 0.95, "lpips": 0.04, "linf_actual": 2 / 255},
            ):
                batch._save(paths, original, image, info, "void_guard", cfg, "sig")
            self.assertEqual(
                batch._read_complete(paths, "void_guard", cfg, "sig")["elapsed_sec"], 300
            )
            with self.assertRaises(ValueError):
                batch._read_complete(paths, "void_guard", cfg, "other")
            paths[1].write_bytes(b"changed")
            with self.assertRaises(ValueError):
                batch._read_complete(paths, "void_guard", cfg, "sig")
            record.write_text(
                json.dumps({"input": "sig", "points": points[:1], "config": cfg.to_dict()})
            )
            with self.assertRaises(ValueError):
                batch._reuse(root, key, cfg, "sig")
            cfg.num_steps = 50
            with self.assertRaises(ValueError):
                batch._reuse(root, key, cfg, "sig")
