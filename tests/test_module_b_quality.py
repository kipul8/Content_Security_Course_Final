"""Module B: check quantized floors, trajectory snapshots, selection and missing faces."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.common.io_utils import tensor_to_pil
from src.defenses import guard_quality as q
from src.defenses import void_guard
from src.defenses.base import ProtectorConfig
from src.defenses.void_guard import _optimize, _quality_project, _visual


class QualityTest(unittest.TestCase):
    def test_cli_rejects_invalid_quality_without_loading_models(self):
        with patch.object(void_guard, "VoidGuardDefense") as guard:
            for args in (
                ["--quality-floor", "33", ".92"],
                ["--combined-id", "--quality-floor", "nan", ".92"],
                ["--combined-id", "--quality-floor", "33", "1.0"],
            ):
                with self.assertRaises(SystemExit):
                    void_guard.main(args)
            guard.assert_not_called()

    def test_quantized_floor_on_both_constraints(self):
        x = torch.full((1, 3, 32, 32), 128 / 255)
        clean = tensor_to_pil(x)
        mask = torch.ones_like(x[:, :1])
        mask[:, :, :, :4] = 0
        for noisy in (False, True):
            delta = torch.full_like(x, 12 / 255)
            if noisy:
                delta[:, :, :, ::2].neg_()
            before = _visual(clean, tensor_to_pil(x + mask * delta), False)
            self.assertLess(before["ssim" if noisy else "psnr"], q.FLOOR[1 if noisy else 0])
            projected, adjusted = _quality_project(clean, x, mask, delta, q.FLOOR)
            self.assertTrue(adjusted)
            self.assertTrue((projected.abs() <= delta.abs()).all())
            self.assertTrue((projected * mask).abs().sum() > 0)
            after = _visual(clean, tensor_to_pil(x + mask * projected), False)
            self.assertGreaterEqual(after["psnr"], 33.0)
            self.assertGreaterEqual(after["ssim"], 0.92)
            self.assertFalse(_quality_project(clean, x, mask, projected, q.FLOOR)[1])
        with self.assertRaises(ValueError):
            _quality_project(clean, x, mask, delta, (33.0, 1.1))

    def test_tpos_checkpoints_match_separate_runs(self):
        x = torch.full((1, 3, 24, 24), 128 / 255)
        mask = torch.ones_like(x[:, :1])
        cfg = ProtectorConfig(
            num_steps=6,
            tpos_partitions=1,
            step_size=3 / 255,
            eps=12 / 255,
            lambda_gsc=0,
            extra={"quality_floor": list(q.FLOOR), "record_grad_norms": False},
        )
        sd = SimpleNamespace(timesteps=1, losses=lambda y, t, text: (y.mean(), y.square().mean()))
        args = (x, mask, cfg, sd, None, None, [], None)
        points = []
        _, info = _optimize(*args, on_step=lambda *p: points.append(p))
        self.assertGreater(info["quality_projections"], 0)
        self.assertEqual(len(points), 6)
        for step, snapshot, tensor, projections in points:
            cfg.num_steps = step
            alone, meta = _optimize(*args)
            self.assertEqual(meta["snapshot_step"], snapshot)
            self.assertEqual(meta["quality_projections"], projections)
            self.assertTrue(torch.equal(alone, tensor))
            q.check_image(tensor_to_pil(x), tensor_to_pil(tensor), cfg)
        cfg.extra.pop("quality_floor")
        original, meta = _optimize(*args)
        self.assertEqual(meta["quality_projections"], 0)
        self.assertLess(_visual(tensor_to_pil(x), tensor_to_pil(original), False)["psnr"], 33)

    def test_resume_is_bound_to_every_snapshot(self):
        cfg = ProtectorConfig(lambda_id=150)
        key = q.PAIR[0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            points = []
            for step in q.STEPS:
                path = root / q.label(150, step) / key
                path.parent.mkdir(parents=True)
                path.write_bytes(b"example")
                points.append(
                    {"step": step, "snapshot": step - 1, "projections": 2, "png": q._digest(path)}
                )
            record = root / "w150" / Path(key).with_suffix(".json")
            record.parent.mkdir(parents=True)
            record.write_text(json.dumps({"input": "sig", "points": points, "config": cfg.to_dict()}))
            self.assertEqual(q._load(root, key, cfg, "sig"), points)
            with self.assertRaises(ValueError):
                q._load(root, key, cfg, "other")
            (root / q.label(150, 30) / key).write_bytes(b"modified")
            with self.assertRaises(ValueError):
                q._load(root, key, cfg, "sig")

    def test_freeze_guards_blackbox(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(q, "blackbox") as bb:
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                q.score(None, root)
            (root / "quality").mkdir()
            (root / "quality/frozen.json").write_text(
                json.dumps(
                    {
                        "candidate": "changed",
                        "rows": [{"group": "original", "eligible": True, "objective": 1}],
                        "visual": [],
                    }
                )
            )
            with (
                patch.object(q, "_collect", return_value=({"original": None}, [])),
                self.assertRaises(ValueError),
            ):
                q.score(None, root)
            bb.assert_not_called()

    def test_missing_face_not_success(self):
        name = "w150_s030"
        selection = {
            "candidate": name,
            "rows": [
                {
                    "group": name,
                    "proxy_mean": 0.4,
                    "proxy_worst": 0.5,
                    "objective": 0.45,
                    "eligible": True,
                }
            ],
        }
        visual = [
            {
                "sample": key,
                "group": name,
                "snapshot": 23,
                "step": 30,
                "psnr": 33.4,
                "ssim": 0.923,
                "linf_actual": 10 / 255,
                "lambda_id": 150,
                "projections": 3,
            }
            for key in q.PAIR
        ]
        scores = [
            {"sample": key, "group": name, "channel": ch, "det_size": 512, "ism": 0.24}
            for key in q.PAIR
            for ch in ("clean", "jpeg75", "social_combo")
        ]
        scores[1]["ism"] = None
        (row,) = q._summary(scores, visual, selection)
        self.assertIsNone(row["mean_ism"])
        self.assertEqual((row["n_lt_030"], row["n_images_all_lt_030"]), (5, 1))
        self.assertNotIn("sample", row)
        with self.assertRaises(ValueError):
            q._summary(scores[:-1], visual, selection)
