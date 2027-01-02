"""B 实验准备、归一化和缓存兼容性回归测试（不联网）。"""

import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.defenses import guard_experiment as experiment
from src.defenses import guard_weights as weights
from src.defenses import void_guard as guard


class TestGuardSetup(unittest.TestCase):
    def test_normalization_does_not_differentiate_denominator(self):
        x = torch.tensor(2.0, requires_grad=True)
        a, b, c = guard._gradient_terms(500 * x, 0.01 * x, x - 2, True)
        self.assertAlmostEqual(float(a.detach()), 1.0)
        self.assertAlmostEqual(float(b.detach()), 1.0)
        self.assertAlmostEqual(float(torch.autograd.grad(10 * a - b - c, x)[0]), 3.5)
        self.assertEqual(float(c.detach()), 0.0)
        self.assertEqual(
            float(guard._gradient_terms(500 * x, 0.01 * x, x - 2, False)[0].detach()), 1000.0
        )

    def test_legacy_cache_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / name for name in ["x.png", "x_diff10x.png", "x_meta.json"]]

            cfg = guard.ProtectorConfig(use_eot=False)
            for path in paths:
                path.write_bytes(b"x")
            record = {"face_detected": False}
            sig = guard._input_signature(paths[0], record)
            old = {"config": cfg.to_dict(), "eot_active": False, "input_sha256": sig}
            paths[-1].write_text(json.dumps(old))
            self.assertFalse(guard._complete(paths, cfg, sig))
            paths[-1].write_text(json.dumps(dict(old, normalize_loss_terms=True)))
            paths[0].touch()
            self.assertTrue(guard._complete(paths, cfg, guard._input_signature(paths[0], record)))
            self.assertFalse(guard._complete(paths, cfg, guard._input_signature(paths[0], None)))
            paths[0].write_bytes(b"changed")
            self.assertFalse(guard._complete(paths, cfg, guard._input_signature(paths[0], record)))

    def test_weight_hash_and_fallback(self):
        asset = weights.Asset(
            "proxy/face.pth",
            "VOID_TEST_ONLY",
            4,
            hashlib.sha256(b"good").hexdigest(),
            ("https://a/file", "https://b/file"),
        )

        def download(url, path, size):
            path.write_bytes(b"fake" if "://a/" in url else b"good")

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(weights.ASSETS, test=asset),
            patch.object(weights, "_download", side_effect=download) as fetch,
        ):
            path = weights.ensure("test", d)
            self.assertEqual(path.read_bytes(), b"good")
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(weights.ensure("test", d, offline=True), path)
            path.write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                weights.ensure("test", d)
            self.assertEqual(fetch.call_count, 2)

    def test_zip_bad_member_no_partial_write(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../outside", b"bad")
                z.writestr("data/clean_faces/id_01/img_01.png", b"bad")
            with self.assertRaises(ValueError):
                experiment.import_package(archive, Path(d) / "import")
            self.assertFalse((Path(d) / "outside").exists())
            self.assertFalse((Path(d) / "import").exists())

    def test_resume_and_reject_wrong_range(self):
        with tempfile.TemporaryDirectory() as d, patch("requests.get") as get:
            path = Path(d) / "file.part"
            path.write_bytes(b"ab")
            response = get.return_value.__enter__.return_value
            response.url = "https://example.org/file"
            response.status_code = 206
            response.headers = {"Content-Range": "bytes 1-3/4"}
            response.iter_content.return_value = [b"cd"]
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                weights._download(response.url, path, 4)
            self.assertEqual(path.read_bytes(), b"ab")
            response.headers = {"Content-Range": "bytes 2-3/4"}
            weights._download(response.url, path, 4)
            self.assertEqual(get.call_args.kwargs["headers"], {"Range": "bytes=2-"})
            self.assertEqual(path.read_bytes(), b"abcd")
            response.status_code = 200
            response.iter_content.return_value = [b"full"]
            weights._download(response.url, path, 4)
            self.assertEqual(path.read_bytes(), b"full")

    def test_reject_pilot_baseline(self):
        cfg = {
            "mode": "balanced",
            "eps": 12 / 255,
            "num_steps": 300,
            "extra": {"normalize_loss_terms": True},
        }
        key = experiment.PAIR[0]
        record = {
            "meta": {"method": "void", "config": cfg},
            "source_image": "data/" + key,
            "metrics": {"linf_actual": 12 / 255},
        }
        args = (record, "example", "void", "balanced", key)
        experiment._validate_baseline(*args)
        cfg["num_steps"] = 50
        with self.assertRaises(ValueError):
            experiment._validate_baseline(*args)
        cfg["num_steps"] = 300
        cfg["extra"]["normalize_loss_terms"] = False
        with self.assertRaises(ValueError):
            experiment._validate_baseline(*args)

    def test_reference_miss_is_not_zero_similarity(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(experiment, "KEYS", ["id_01/img_01.png"]),
            patch.object(experiment, "read", return_value=np.zeros((8, 8, 3), dtype=np.uint8)),
            patch.object(experiment, "_buffalo") as model,
        ):
            empty = np.empty((0, 5))
            found = np.array([[0.0, 0.0, 5.0, 5.0, 0.8]])
            model.return_value.det_model.detect.side_effect = [
                (empty, None),
                (found, None),
                (found, None),
            ]
            path = Path(d) / "coverage.csv"
            counts = experiment.audit_detection(Path(d), path)
            self.assertEqual(counts, {640: 0, 512: 1, 320: 1})
            with path.open(encoding="utf-8", newline="") as data:
                row = next(csv.DictReader(data))
            self.assertEqual(row["score_640"], "")
            self.assertEqual(row["score_512"], "0.8")
