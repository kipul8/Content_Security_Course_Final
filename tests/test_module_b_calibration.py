"""B 的标定单测：不访问模型、网络或真实照片。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.defenses import guard_calibration as joint
from src.defenses._guard_sd import configure_runtime
from src.defenses.base import ProtectorConfig
from src.defenses.guard_experiment import CONFIG, PAIR


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.cfg = ProtectorConfig.from_yaml(CONFIG)

    def test_weights_use_ratio_of_medians_and_reject_bad_rows(self):
        self.assertEqual(joint.candidate_weights([[1, 2, 1], [2, 6, 7]], self.cfg), [10.0, 1.0, 1.0])
        for row in ([1, 0, 1], [1, float("nan"), 1], [1, 2], [1, 2, 1e-15]):
            with self.assertRaises(ValueError):
                joint.candidate_weights([[1, 2, 3], row], self.cfg)
        with self.assertRaises(ValueError):
            joint.candidate_weights([[1, 2, 3]], self.cfg)

    def test_unsupported_protocol_rejected_before_model_load(self):
        with (
            patch.object(joint, "SocialEoTTransform", None),
            patch.object(joint, "VoidGuardDefense") as defense,
        ):
            with self.assertRaises(ValueError):
                joint.calibrate(None, None, self.cfg)
            defense.assert_not_called()

    def test_runtime_is_explicit_and_local_only(self):
        before = self.cfg.to_dict()
        configure_runtime(self.cfg)
        self.assertEqual(before, self.cfg.to_dict())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                configure_runtime(self.cfg, model_root=root)
            for sub in (
                "sd15/vae",
                "sd15/unet",
                "sd15/text_encoder",
                "sd15/tokenizer",
                "sd15/scheduler",
                "blip",
            ):
                (root / sub).mkdir(parents=True)
            configure_runtime(self.cfg, model_root=root, low_vram=True)
            options = self.cfg.extra["surrogate"]
            self.assertTrue(options["low_vram"])
            self.assertEqual(options["sd_model_id"], str((root / "sd15").resolve()))
            self.assertEqual(options["dtype"], "float32")

    def test_pair_only_second_step_and_reject_stale_calibration(self):
        face = {"face_detected": True, "bbox_xyxy": [1, 1, 40, 40], "landmarks_5pt": [[1, 2]] * 5}
        info = {
            "id_active": True,
            "eot_active": True,
            "normalize_loss_terms": True,
            "grad_l1": {"1": {"eua": 1, "gsc": 2, "id": 4}},
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(joint, "SocialEoTTransform"),
            patch.object(joint, "VoidGuardDefense") as defense,
            patch.object(joint, "read", return_value=SimpleNamespace(size=(512, 512))),
        ):
            root = Path(tmp)
            path = root / "calibration.json"
            (root / "landmarks.json").write_text(json.dumps(dict.fromkeys(PAIR, face)))
            protect = defense.return_value._protect
            protect.return_value = SimpleNamespace(meta=info)
            result = joint.calibrate(root, root, self.cfg, "cpu")
            self.assertEqual(protect.call_count, 2)
            self.assertEqual(self.cfg.num_steps, 300)
            self.assertEqual(result["config"]["num_steps"], 2)
            self.assertEqual(result["candidate"], [10, 1, 0.5])
            joint.check_calibration(path, self.cfg)
            result["candidate"][2] = 1
            path.write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                joint.check_calibration(path, self.cfg)
            result["candidate"][2] = 0.5
            path.write_text(json.dumps(result))
            self.cfg.extra["face_policy"] = "both"
            with self.assertRaises(ValueError):
                joint.check_calibration(path, self.cfg)
