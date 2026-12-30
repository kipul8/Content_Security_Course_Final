"""B: paired validation on separate photos and opt-in face-priority projection."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.common.face_align import FaceBoxMeta
from src.common.io_utils import tensor_to_pil
from src.defenses import guard_quality_validation as v
from src.defenses import void_guard as guard
from src.defenses.base import ProtectorConfig


class TestValidation(unittest.TestCase):
    def test_protocol_uses_distinct_photos_and_no_blackbox_selection(self):
        self.assertEqual(len(v.VALIDATION), 6)
        self.assertTrue(set(v.VALIDATION).isdisjoint(v.PAIR))
        self.assertTrue(all(key.endswith("/img_05.png") for key in v.VALIDATION))
        with (
            patch.object(v.q, "config", side_effect=lambda *args: ProtectorConfig()),
            patch.object(v, "blackbox") as bb,
        ):
            ref = v._config(None, 300, False, None)
            test = v._config(None, 300, True, None)
            self.assertTrue(test.extra.pop("face_priority"))
            self.assertEqual(test.to_dict(), ref.to_dict())
            self.assertEqual(ref.num_steps, 50)
            bb.assert_not_called()
        with self.assertRaises(ValueError):
            v.q._trajectory(None, None, None, None, ref, None, steps=(20, 30))

    def test_followup_isolated_from_controls_and_development(self):
        root = Path("trial")
        self.assertEqual(v._folder(root, True, True), root / "priority_validation")
        self.assertEqual(v._folder(root, True, False), root / "priority_dev")
        self.assertEqual(v._folder(root, False, False), root / "quality_validation")
        with self.assertRaises(ValueError):
            v._folder(root, False, True)
        with (
            patch.object(v, "SocialEoTTransform"),
            patch.object(v, "VoidGuardDefense"),
            patch.object(Path, "read_text", return_value=json.dumps({key: {} for key in v.VALIDATION})),
            patch.object(v, "_config"),
            patch.object(v.q, "_trajectory") as run,
        ):
            v.render(root, root, priority=True, followup=True)
            self.assertEqual([call.args[3] for call in run.call_args_list], list(v.VALIDATION))
            self.assertTrue(
                all(call.args[2] == root / "priority_validation" for call in run.call_args_list)
            )

    def test_face_map_is_feathered_order_independent_and_clipped(self):
        x = torch.zeros(1, 3, 64, 64)
        faces = [FaceBoxMeta(True, box) for box in ((-4, 4, 24, 30), (12, 12, 52, 52))]
        p = guard._face_priority_map(x, faces)
        torch.testing.assert_close(p, guard._face_priority_map(x, faces[::-1]))
        self.assertEqual(p.shape, (1, 1, 64, 64))
        self.assertTrue((p >= 0).all() and (p <= 1).all())
        self.assertEqual(p[0, 0, 32, 32], 1)
        self.assertTrue(0 < p[0, 0, 51, 32] < 1)
        self.assertEqual(p[0, 0, 60, 60], 0)
        with self.assertRaises(ValueError):
            guard._face_priority_map(x, [FaceBoxMeta(True, (82, 82, 100, 100))])

    def test_projection_preserves_face_more_than_background(self):
        x = torch.full((1, 3, 64, 64), 128 / 255)
        clean = tensor_to_pil(x)
        mask = torch.ones_like(x[:, :1])
        delta = torch.full_like(x, 12 / 255)
        priority = guard._face_priority_map(x, [FaceBoxMeta(True, (20, 20, 44, 44))])
        result, adjusted = guard._quality_project(clean, x, mask, delta, v.q.FLOOR, priority=priority)
        self.assertTrue(adjusted)
        self.assertTrue((result <= delta).all() and (result >= 0).all())
        self.assertGreater(result[0, 0, 32, 32], result[0, 0, 1, 1])
        m = guard._visual(clean, tensor_to_pil(x + result), False)
        self.assertGreaterEqual(m["psnr"], 33)
        self.assertGreaterEqual(m["ssim"], 0.92)
        small = delta / 8
        kept, adjusted = guard._quality_project(clean, x, mask, small, v.q.FLOOR, priority=priority)
        self.assertFalse(adjusted)
        self.assertTrue(torch.equal(small, kept))
        with self.assertRaises(SystemExit):
            guard.main(["--face-priority"])

    def test_box_metrics_use_signed_difference(self):
        clean = np.full((4, 4, 3), 200, dtype=np.uint8)
        image = clean - 2
        image[1:3, 1:3] -= 3
        metrics = v._regional_mae(clean, image, [1, 1, 3, 3])
        self.assertEqual(metrics, {"face_mae_255": 5.0, "outside_mae_255": 2.0})
        self.assertIsNone(v._regional_mae(clean, image, [-1, -1, 5, 5])["outside_mae_255"])

    def test_missing_values_not_counted_as_improvements(self):
        records = []
        visual = []
        for group in ("global_300", "face_300"):
            for key in v.PAIR:
                visual.append(
                    {
                        "group": group,
                        "sample": key,
                        "snapshot": 50,
                        "psnr": 34.0,
                        "ssim": 0.93,
                        "linf_actual": 11 / 255,
                        "face_mae_255": 4.0,
                        "outside_mae_255": 2.0,
                    }
                )
                for channel in ("clean", "jpeg75", "social_combo"):
                    records.append(
                        {
                            "group": group,
                            "sample": key,
                            "channel": channel,
                            "det_size": 512,
                            "ism": 0.4 if group == "global_300" else 0.2,
                        }
                    )
        records[-1]["ism"] = None
        row = next(r for r in v._summarize(records, visual, v.PAIR, True) if r["group"] == "face_300")
        self.assertIsNone(row["mean_ism"])
        self.assertEqual(
            (row["n_complete"], row["n_pairs_vs_global300"], row["n_lower_vs_global300"]), (1, 1, 1)
        )
        self.assertEqual((row["n_lt_030"], row["n_all_lt_030"]), (5, 1))
        self.assertAlmostEqual(row["delta_vs_global300"], -0.2)
        with self.assertRaises(ValueError):
            v._summarize(records[:-1], visual, v.PAIR, True)
