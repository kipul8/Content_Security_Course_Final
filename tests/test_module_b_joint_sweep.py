"""Module B joint SD experiments: matched arms, selection and diagnostic-only gradients."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from src.defenses import guard_joint_sweep as joint
from src.defenses.base import ProtectorConfig
from src.defenses.void_guard import _optimize


class TestJointSweep(unittest.TestCase):
    def test_skip_diagnostics_preserves_snapshot_and_update(self):
        x = torch.full((1, 3, 4, 4), 0.5)
        sd = SimpleNamespace(timesteps=1, losses=lambda y, t, text: (y.mean(), y.square().mean()))
        cfg = ProtectorConfig(num_steps=3, tpos_partitions=1, lambda_gsc=0.0)
        args = (x, torch.ones_like(x[:, :1]), cfg, sd, None, None, [], None)
        full, before = _optimize(*args)
        cfg.extra["record_grad_norms"] = False
        fast, after = _optimize(*args)
        self.assertEqual(set(before.pop("grad_l1")), {"0", "1"})
        self.assertEqual(after.pop("grad_l1"), {})
        self.assertEqual(after["snapshot_step"], 3)
        self.assertEqual(before, after)
        self.assertTrue(torch.equal(full, fast))

    def test_config_changes_only_after_calibration(self):
        seen = []
        with patch.object(
            joint, "check_calibration", side_effect=lambda path, cfg: seen.append((path, cfg.lambda_id))
        ):
            fixed = joint.config(Path("root"), "fixed", 55, 10, None)
            both = joint.config(Path("root"), "both", 55, 10, None)
            with self.assertRaises(ValueError):
                joint.config(Path("root"), "both", 20, 10, None)
        self.assertEqual(
            seen,
            [
                (Path("root/low_vram/calibration.json"), 1),
                (Path("root/both/low_vram/calibration.json"), 1),
            ],
        )
        self.assertEqual(both.extra.pop("face_policy"), "both")
        self.assertEqual(fixed.to_dict(), both.to_dict())
        self.assertEqual(fixed.lambda_id, 55)
        self.assertEqual(fixed.num_steps, 10)
        self.assertTrue(fixed.extra["combined_id"])

    def test_frozen_pair_excludes_poor_quality_and_rejects_changes(self):
        arms = (("both", 1), ("both", 55))
        visual = []
        scores = []
        for group in ("both_1", "both_55"):
            for key in joint.PAIR:
                ref = group == "both_1"
                visual.append({"sample": key, "group": group, "psnr": 35 if ref else 33.9, "ssim": 0.95})
                for ch in ("clean", "social_combo"):
                    for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3)):
                        scores.append(
                            {
                                "sample": key,
                                "group": group,
                                "channel": ch,
                                "dx": dx,
                                "dy": dy,
                                "proxy": 0.9 if ref else 0.2,
                            }
                        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(joint, "_read_pair", return_value=visual),
            patch.object(joint, "alignment_stability", return_value=scores),
            patch.object(joint, "blackbox") as blackbox,
        ):
            args = (None, Path(tmp), "p0", arms, None)
            self.assertEqual(joint._selection(*args, freeze=True)[0], "both_1")
            with self.assertRaises(FileExistsError):
                joint._selection(*args, freeze=True)
            visual[0]["psnr"] = 36
            with self.assertRaises(ValueError):
                joint._selection(*args)
            blackbox.assert_not_called()

    def test_render_resume_rejects_changed_image(self):
        face = {"face_detected": True, "bbox_xyxy": [1, 1, 40, 40], "landmarks_5pt": [[1, 2]] * 5}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(joint, "check_calibration"),
            patch.object(joint, "SocialEoTTransform"),
            patch.object(joint, "VoidGuardDefense") as cls,
        ):
            root = Path(tmp)
            (root / "landmarks.json").write_text(json.dumps(dict.fromkeys(joint.PAIR, face)))
            for key in joint.PAIR:
                (root / key).parent.mkdir()
                Image.new("RGB", (512, 512)).save(root / key)
            protect = cls.return_value._protect
            protect.return_value = SimpleNamespace(
                meta={
                    "snapshot_step": 8,
                    "id_active": True,
                    "eot_active": True,
                    "normalize_loss_terms": True,
                },
                metrics={"linf_actual": 1 / 255},
                protected_image=Image.new("RGB", (512, 512), (1, 1, 1)),
            )
            for _ in range(2):
                joint.render(root, root, joint.P0[:1], model_root=None)
            self.assertEqual(protect.call_count, 2)
            (root / "joint_10/both_1" / joint.PAIR[0]).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                joint.render(root, root, joint.P0[:1], model_root=None)

    def test_missing_detection_is_not_a_low_ism_success(self):
        group = "both_100"
        visual = [
            {
                "group": group,
                "sample": key,
                "ssim": 0.95,
                "psnr": 34.0,
                "snapshot_step": 22,
                "linf_actual": 12 / 255,
            }
            for key in joint.PAIR
        ]
        records = [
            {"group": group, "sample": key, "channel": channel, "det_size": 512, "ism": 0.25}
            for key in joint.PAIR
            for channel in ("clean", "jpeg75", "social_combo")
        ]
        records[0]["ism"] = None
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(joint, "_read_pair", return_value=visual),
            patch.object(joint, "blackbox", return_value=records),
        ):
            args = (None, Path(tmp), [("both", 100)], None)
            (row,) = joint.evaluate(*args, steps=300)
            self.assertIsNone(row["mean_ism"])
            self.assertEqual((row["n_clean"], row["n_lt_030"]), (1, 5))
            self.assertEqual((row["steps"], row["snapshot_min"], row["linf_max_255"]), (300, 22, 12))
            records[0]["ism"] = float("nan")
            with self.assertRaises(ValueError):
                joint.evaluate(*args, steps=300)
