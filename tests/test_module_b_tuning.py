"""模块 B 调优回归测试，不依赖模型权重和 C 源码。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from src.common.face_align import FaceBoxMeta
from src.defenses import guard_tuning as tuning
from src.defenses.base import ProtectorConfig
from src.defenses.id_loss import AlignmentViews, IDTransferDirection, proxy_direction
from src.defenses.jnd_mask import _add_face
from src.defenses.void_guard import _optimize, _project_delta


class TestTuning(unittest.TestCase):
    def test_gradient_shares_and_cap(self):
        # 模拟三个互相正交的代理梯度，确保微弱分支至多放大 4 倍。
        model = SimpleNamespace(total=1.0, specs={"a": (0.45,), "b": (0.35,), "c": (0.20,)})
        model.weighted_terms = lambda x, r, f: dict(zip("abc", x * torch.tensor([0.001, 0.099, 0.9])))
        d = torch.zeros(3, requires_grad=True)
        g, n, _ = proxy_direction(
            model, [d * 1, d * 1], [(None, dict.fromkeys("abc"))], None, d, balance=True, trace=True
        )
        torch.testing.assert_close(g, torch.tensor([0.004, 0.35, 0.20]))
        self.assertAlmostEqual(sum(n.values()), 1.0, places=6)

    def test_combined_joint_uses_raw_score_and_balanced_gradient_once(self):
        x = torch.full((1, 3, 4, 4), 0.5)
        cfg = ProtectorConfig(
            num_steps=1, tpos_partitions=1, lambda_eua=0, lambda_gsc=0, extra={"combined_id": True}
        )
        face = FaceBoxMeta(True, landmarks_5pt=[(i, i) for i in range(5)])
        model = SimpleNamespace(total=1.0, specs={"a": (0.75,), "b": (0.25,)})
        model.weighted_terms = lambda y, r, f: {"a": y.mean() * 0.2, "b": -y.mean() * 0.8}
        model.encode_clean = Mock(return_value={})
        sd = SimpleNamespace(timesteps=1, losses=lambda y, t, text: (y.mean(), y.square().mean()))
        channel = SimpleNamespace(sample_batch=lambda y, n: [y, y * 0.8])
        args = (x, torch.full_like(x[:, :1], 0.5), cfg, sd, None, model, [(face, {})])
        result, info = _optimize(*args, channel)
        # 原始方向为负，平衡后为正，PGD 最小化 ID。打分仍为原始 -0.27 的相反数。
        torch.testing.assert_close(result, x - cfg.step_size * 0.5)
        self.assertAlmostEqual(info["grad_l1"]["0"]["id"], 0.225, places=5)
        self.assertAlmostEqual(info["tpos_j_best"][0], 0.27, places=5)
        model.encode_clean.assert_called_once()
        with self.assertRaises(ValueError):
            _optimize(*args, None)

    def test_jitter_paired_seeded_and_non_mutating(self):
        face = FaceBoxMeta(True, landmarks_5pt=[(i, i * 2) for i in range(5)])
        source = torch.zeros(1)
        model = Mock()
        shifted, refs = AlignmentViews(42).sample(model, source, face, {})
        model.encode_clean.assert_called_once_with(source, shifted)
        self.assertIs(refs, model.encode_clean.return_value)
        self.assertNotEqual(face, shifted)
        self.assertEqual(shifted, AlignmentViews(42).sample(model, source, face, {})[0])
        self.assertEqual(face.landmarks_5pt[0], (0, 0))
        self.assertEqual(shifted.landmarks_5pt[4][0] - shifted.landmarks_5pt[0][0], 4.0)

    def test_residual_dynamic_range_and_overlap(self):
        jnd = torch.arange(100, dtype=torch.float32).reshape(1, 1, 10, 10)
        jnd[..., 0, 0] = 1e5
        hard = torch.zeros_like(jnd)
        hard[..., 0, 0] = 1
        default = hard.clone()
        residual = hard.clone()
        _add_face(default, jnd, (0, 0, 10, 10), 0.5)
        _add_face(residual, jnd, (0, 0, 10, 10), 0.5, True)
        self.assertLess(default[0, 0, 5, 5], 0.001)
        self.assertGreater(residual[0, 0, 5, 5], 0.20)
        self.assertEqual(residual[0, 0, 0, 0], 1)
        once = residual.clone()
        _add_face(residual, jnd, (0, 0, 10, 10), 0.5, True)
        torch.testing.assert_close(residual, once)
        flat = hard.clone()
        _add_face(flat, torch.ones_like(jnd), (0, 0, 10, 10), 0.5, True)
        torch.testing.assert_close(flat, hard)

    def test_projection_applies_soft_mask_once(self):
        cfg = SimpleNamespace(extra={"residual_mask": True})
        x = torch.tensor([0.2, 0.5, 0.99, 0.01, 0.5])
        mask = torch.tensor([0.0, 0.25, 0.5, 0.5, 1.0])
        d = torch.tensor([0.04, 0.04, 0.04, -0.04, 0.04])
        p = _project_delta(x, d, mask, cfg)
        torch.testing.assert_close(x + mask * p, torch.tensor([0.2, 0.51, 1.0, 0.0, 0.54]))
        torch.testing.assert_close(_project_delta(x, p, mask, cfg), p)
        cfg.extra.clear()
        torch.testing.assert_close(_project_delta(x, d, mask, cfg), (x + mask * d).clamp(0, 1) - x)

    def test_selection_ignores_center_and_rejects_low_quality_and_repeat(self):
        visual = {
            name: [{"psnr": 34.5, "ssim": 0.95, "soft_changed": 0, "soft_pixels": 1}]
            for name in tuning.VARIANTS
        }
        visual["residual"][0]["psnr"] = 33.4
        visual["jitter"][0]["ssim"] = 0.91
        scores = [
            {"group": name, "dx": dx, "dy": 0, "channel": channel, "proxy": 0.3 if dx else 0.9}
            for name in tuning.VARIANTS
            for dx in (0, 3)
            for channel in ("clean", "social_combo")
        ]
        rows = tuning.summarize(visual, scores)
        self.assertTrue(all(row["objective"] == 0.3 for row in rows))
        self.assertEqual(
            {row["variant"] for row in rows if not row["eligible"]},
            {"residual", "jitter", "repeat_mask", "residual_repeat"},
        )

    def test_split_and_transfer(self):
        self.assertFalse(
            {k.split("/")[0] for k in tuning.PAIR} & {k.split("/")[0] for k in tuning.HOLDOUT}
        )
        g = torch.randn(2, 3, 12, 12)
        g[1].zero_()
        direction = IDTransferDirection()
        y = direction(g)
        torch.testing.assert_close(y.abs().sum((1, 2, 3)), g.abs().sum((1, 2, 3)))
        torch.testing.assert_close(direction(g * 0), g * 0)
