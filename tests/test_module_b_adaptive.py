"""Module B: adaptive mask invariants, development-only selection and paired reporting."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.common.face_align import FaceBoxMeta
from src.defenses import guard_adaptive as a
from src.defenses import void_guard
from src.defenses.jnd_mask import _add_face, build_face_aware_mask


class TestAdaptiveMask(unittest.TestCase):
    def test_gain_only_on_undercovered_faces(self):
        jnd = torch.zeros(2, 1, 20, 20)
        jnd[:, :, 5, 5] = 1
        jnd[:, :, 9, 9] = 0.1
        initial = torch.zeros_like(jnd)
        initial[1, :, :, 10:] = 1
        fixed = initial.clone()
        adaptive = initial.clone()
        for mask, policy in [(fixed, "fixed"), (adaptive, "adaptive")]:
            _add_face(mask, jnd, (0, 0, 20, 20), 0.7, True, policy)
        self.assertGreater(adaptive[0, 0, 9, 9], fixed[0, 0, 9, 9])
        self.assertTrue(torch.equal(adaptive[1], fixed[1]))
        self.assertTrue(torch.equal(adaptive[initial == 1], initial[initial == 1]))

    def test_floor_feather_and_flat_face(self):
        jnd = torch.zeros(2, 1, 20, 20)
        jnd[0, 0, 5, 5] = 1
        mask = torch.zeros_like(jnd)
        _add_face(mask, jnd, (0, 0, 20, 20), 0.7, True, "both")
        self.assertAlmostEqual(mask[0, 0, 10, 10].item(), 0.28)
        self.assertAlmostEqual(mask[0, 0, 10, 0].item(), 0.07)
        self.assertAlmostEqual(mask[0].max().item(), 0.7)
        self.assertEqual(mask[1].count_nonzero(), 0)

    def test_overlap_and_hard_mask(self):
        x = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(12))
        faces = [FaceBoxMeta(True, box) for box in [(-1, 1, 18, 24), (8, 9, 34, 30)]]
        hard = build_face_aware_mask(x)

        def mask(faces, **kwargs):
            return build_face_aware_mask(x, faces, gamma=0.7, residual=True, **kwargs)

        fixed = mask(faces)
        self.assertTrue(torch.equal(fixed, mask(faces, policy="fixed")))
        for policy in a.FACE_POLICIES:
            result = mask(faces, policy=policy)
            self.assertTrue(torch.equal(result, mask(faces[::-1], policy=policy)))
            self.assertTrue(torch.equal(result == 1, hard.bool()))
            self.assertTrue((result >= fixed - 1e-6).all())
            self.assertTrue((result[hard == 0] <= 0.7).all())

    def test_reject_incompatible_flags(self):
        for kwargs in (
            {"policy": "other"},
            {"policy": "both"},
            {"policy": "floor", "residual": True, "gamma": 1},
        ):
            with self.assertRaises(ValueError):
                build_face_aware_mask(torch.zeros(1, 3, 8, 8), **kwargs)
        with self.assertRaisesRegex(SystemExit, "2"):
            void_guard.main(["--face-policy", "both"])


class TestAdaptiveExperiment(unittest.TestCase):
    def setUp(self):
        self.visual = []
        self.scores = []
        for index, group in enumerate(a.FACE_POLICIES):
            for key in a.DEV:
                self.visual.append(
                    {
                        "group": group,
                        "sample": key,
                        "psnr": 35.0,
                        "ssim": 0.95,
                        "mask_mean": 0.45,
                        "face_mae_255": 4.0,
                        "face_changed": 0.9,
                        "face_ge3": 0.8,
                    }
                )
                for channel in ("clean", "social_combo"):
                    for dx, dy in ((3, 0), (-3, 0), (0, -3), (0, 3)):
                        self.scores.append(
                            {
                                "group": group,
                                "sample": key,
                                "channel": channel,
                                "dx": dx,
                                "dy": dy,
                                "proxy": 0.5 - index / 10,
                            }
                        )

    def test_quality_overrules_proxy_and_views_are_complete(self):
        self.assertEqual(a.choose(self.visual, self.scores)[1], "both")
        for k, v in [("psnr", 33.9), ("ssim", 0.934)]:
            visual = [*self.visual[:-1], {**self.visual[-1], k: v}]
            self.assertEqual(a.choose(visual, self.scores)[1], "floor")
        for tail in [[], [self.scores[-2]], [{**self.scores[-1], "proxy": float("nan")}]]:
            with self.assertRaises(ValueError):
                a.choose(self.visual, self.scores[:-1] + tail)

    def test_freeze_before_test_and_reject_protocol_change(self):
        self.assertTrue(set(a.DEV).isdisjoint(a.TEST))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (
                patch.object(a, "measure", return_value=self.visual) as measure,
                patch.object(a, "alignment_stability", return_value=self.scores) as align,
                patch.object(a, "blackbox") as bb,
            ):
                a.freeze(out, out)
                measure.assert_called_once_with(out, out, a.DEV, a.FACE_POLICIES, "cpu")
                self.assertEqual(align.call_args.kwargs["keys"], a.DEV)
                bb.assert_not_called()
                self.assertEqual(a.frozen_policies(out), ("fixed", "both"))
                with self.assertRaises(FileExistsError):
                    a.freeze(out, out)
            path = out / "frozen.json"
            record = json.loads(path.read_text())
            record["steps"] = 1
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                a.frozen_policies(out)

    def test_missing_detection_excludes_whole_pair_but_not_other_views(self):
        records = [
            {"group": g, "sample": k, "channel": c, "ism": value, "det_size": 512}
            for g, value in [("fixed", 0.4), ("both", 0.2)]
            for k in a.DEV
            for c in ("clean", "jpeg75", "social_combo")
        ]
        records[0]["ism"] = None
        result = a.summarize("dev", records, a.DEV, self.visual)
        row = next(r for r in result if r["group"] == "both")
        self.assertEqual((row["n_paired"], row["n_lower_ism_vs_fixed"], row["n_ism_lt_030"]), (3, 3, 12))
        self.assertAlmostEqual(row["median_delta_ism"], -0.2)

    def test_followup_is_paired_by_identity_and_disjoint(self):
        self.assertTrue(set(a.FOLLOWUP).isdisjoint(a.TEST + a.DEV))
        visual = []
        records = []
        for key in a.FOLLOWUP:
            for group in ("fixed", "both"):
                visual.append({**self.visual[0], "group": group, "sample": key})
                score = 0.5 if group == "fixed" else 0.1 if key.startswith("id_01/") else 0.52
                for channel in ("clean", "jpeg75", "social_combo"):
                    records.append(
                        {
                            "group": group,
                            "sample": key,
                            "channel": channel,
                            "det_size": 512,
                            "ism": score,
                        }
                    )

        def report():
            return next(r for r in a.followup_summary(visual, records, "cpu") if r["group"] == "both")

        row = report()
        self.assertEqual(row["n_lower_ids_vs_fixed"], 1)
        self.assertEqual(row["n_lower_ism_vs_fixed"], 2)
        self.assertAlmostEqual(row["worst_leave_one_id_out_delta"], 0.02)
        self.assertAlmostEqual(row["mean_delta_without_best_image"], -0.2 / 11)
        records[0]["ism"] = None
        self.assertIsNone(report()["worst_leave_one_id_out_delta"])
        with self.assertRaises(ValueError):
            a.followup_summary(visual[:-1], records, "cpu")
