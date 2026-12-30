"""B 的单因素实验：分组、画质门槛、冻结协议和漏检处理。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.defenses import guard_sweep as s
from src.defenses.guard_tuning import HOLDOUT


class TestSweep(unittest.TestCase):
    def test_grid_and_identities(self):
        self.assertEqual(len({s.label(*p) for p in s.DEV_GRID}), 7)
        self.assertTrue(all(g == 0.5 or n == 50 for g, n in s.DEV_GRID))
        self.assertEqual(len({k.split("/")[0] for k in s.PAIR + HOLDOUT + s.FRESH}), 6)

    def test_select_keeps_reference_when_best_challenger_fails_quality(self):
        visual = []
        scores = []
        for g, n in s.DEV_GRID:
            group = s.label(g, n)
            for key in s.PAIR:
                visual.append(
                    {"group": group, "sample": key, "psnr": 32 if g == 0.7 else 34, "ssim": 0.95}
                )
                for channel in ("clean", "social_combo"):
                    for dx, dy in ((0, 0), (-3, 0), (3, 0), (0, 3), (0, -3)):
                        scores.append(
                            {
                                "sample": key,
                                "group": group,
                                "channel": channel,
                                "dx": dx,
                                "dy": dy,
                                "proxy": -1 if g == 0.7 else float((g, n) != s.REFERENCE),
                            }
                        )
        rows, winner = s.select_dev(visual, scores)
        self.assertEqual(winner, s.REFERENCE)
        self.assertEqual(sum(r["eligible"] for r in rows), 6)
        with self.assertRaises(ValueError):
            s.select_dev(visual, scores[:-1])

    def test_freeze_keeps_holdout_separate_and_enforces_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(s, "visual_rows", return_value=[{"ok": 1}]),
                patch.object(s, "alignment_stability", return_value=[]),
                patch.object(s, "select_dev", return_value=([{"ok": 1}], (0.7, 50))),
                patch.object(s, "blackbox") as bb,
            ):
                s.freeze(root, root)
                bb.assert_not_called()
            self.assertEqual(s.held_grid(root), (s.REFERENCE, (0.7, 50)))
            with self.assertRaises(FileExistsError):
                s.sweep(root, root)
            path = root / "frozen.json"
            record = json.loads(path.read_text())
            record["holdout"] = s.PAIR
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                s.held_grid(root)

    def test_missing_face_not_counted_as_zero(self):
        records = [
            {"group": "test", "sample": k, "channel": c, "det_size": 512, "ism": 0.8}
            for k in s.FRESH
            for c in ("clean", "jpeg75", "social_combo")
        ]
        records[0]["ism"] = None
        row = s.summarize_ism("holdout", records, s.FRESH, [])[0]
        self.assertEqual(row["n_clean"], 1)
        self.assertEqual(row["ism_clean"], 0.8)
        self.assertIsNone(row["mean_ism"])
        with self.assertRaises(ValueError):
            s.summarize_ism("holdout", records[:-1], s.FRESH, [])

    def test_followup_and_resume_do_not_reselect(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            grid = (s.REFERENCE, (0.7, 50))
            for point in grid:
                path = out / s.label(*point) / s.FRESH[0]
                path.parent.mkdir(parents=True)
                path.touch()
            with (
                patch.object(s, "held_grid", return_value=grid),
                patch.object(s, "freeze") as freeze,
                patch.object(s, "generate") as generate,
                patch.object(s, "evaluate") as evaluate,
            ):
                self.assertEqual(s.followup_grid(out), tuple((0.7, n) for n in s.CHECKPOINTS))
                s.finish_sweep(out, out)
                generate.assert_called_once_with(out, out, [s.FRESH[1]], grid, "cpu")
                evaluate.assert_called_once_with(out, out, None)
                freeze.assert_not_called()
            with patch.object(s, "held_grid", return_value=(s.REFERENCE,)):
                self.assertEqual(s.followup_grid(out), ())

    def test_gamma_requires_combined_and_real_eot(self):
        from src.defenses import void_guard

        with patch.object(void_guard, "SocialEoTTransform", None):
            for switches in ([], ["--combined-id"], ["--combined-id", "--method-name", "void_eot"]):
                with self.assertRaises(SystemExit) as caught:
                    void_guard.main(["--face-gamma", "0.7", *switches])
                self.assertEqual(caught.exception.code, 2)
