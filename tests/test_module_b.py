"""离线测试，不下载模型或人像。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.common.face_align import FaceBoxMeta
from src.defenses import void_guard as guard
from src.defenses.base import ProtectorConfig
from src.defenses.face_align_impl import _TEMPLATE, MTCNNFaceAligner
from src.defenses.id_loss import MultiProxyIDLoss
from src.defenses.jnd_mask import build_face_aware_mask, compute_td_jnd_map


class SmallSD:
    timesteps = 16

    def __init__(self, *args):
        pass

    def prepare(self, image):
        return "synthetic", None

    def losses(self, x, t, text):
        return x.square().mean(), (x[:, 0] - x[:, 1]).std()


class Proxy(nn.Module):
    def __init__(self, name, spec):
        super().__init__()
        self.clip = name == "clip_vit_b32"
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x):
        vec = nn.functional.adaptive_avg_pool2d(x, (4, 4)).flatten(1) * self.scale
        return SimpleNamespace(image_embeds=vec) if self.clip else vec


class Channel:
    def __init__(self, *args, **kwargs):
        pass

    def sample_batch(self, x, n):
        return [x * (1 - i * 0.1) for i in range(n)]


class ModuleB(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.x = torch.rand(2, 3, 32, 48)
        self.face = FaceBoxMeta(True, (6, 4, 26, 28))
        self.image = Image.fromarray(
            (self.x[0, :, :, :32].permute(1, 2, 0).numpy() * 255).astype("uint8")
        )

    def test_align_translation_and_backward(self):
        x = torch.rand(2, 3, 120, 130, requires_grad=True)
        face = FaceBoxMeta(True, landmarks_5pt=[(u + 7, v + 3) for u, v in _TEMPLATE])
        aligned = MTCNNFaceAligner("cpu").align_tensor(x, face)
        torch.testing.assert_close(aligned, x[:, :, 3:115, 7:119], atol=2e-5, rtol=0)
        aligned.mean().backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)

    def test_box_and_rotation(self):
        aligner = MTCNNFaceAligner("cpu")
        out = aligner.align_tensor(self.x, FaceBoxMeta(True, (5, 2, 25, 22)), 20)
        torch.testing.assert_close(out, self.x[:, :, 2:22, 5:25], atol=5e-6, rtol=0)
        x = torch.rand(1, 3, 112, 112)
        rotated = FaceBoxMeta(True, landmarks_5pt=[(111 - v, u) for u, v in _TEMPLATE])
        torch.testing.assert_close(
            aligner.align_tensor(x.rot90(-1, (-2, -1)), rotated), x, atol=2e-5, rtol=0
        )

    def test_jnd_and_fusion(self):
        j = compute_td_jnd_map(self.x)
        self.assertEqual(j.shape, (2, 1, 32, 48))
        self.assertTrue(j.isfinite().all() and j.min() >= 0)
        hard = build_face_aware_mask(self.x)
        self.assertEqual(hard.sum((1, 2, 3)).tolist(), [768, 768])
        soft = build_face_aware_mask(self.x, self.face)
        self.assertTrue((soft >= hard).all() and (soft > hard).any() and soft.max() <= 1)
        change = soft - hard
        change[:, :, 4:28, 6:26] = 0
        self.assertEqual(float(change.sum()), 0)
        self.assertTrue(
            torch.equal(hard, build_face_aware_mask(self.x, self.face, use_face_aware=False))
        )
        self.assertEqual(build_face_aware_mask(self.x * 0, self.face, top_ratio=0).max(), 0)
        self.assertEqual(build_face_aware_mask(self.x, top_ratio=1).min(), 1)
        with self.assertRaises(ValueError):
            build_face_aware_mask(self.x, top_ratio=-0.1)

    def test_no_face(self):
        loss = MultiProxyIDLoss("cpu")
        x = self.x.requires_grad_()
        ref = loss.encode_clean(x, FaceBoxMeta(False))
        self.assertEqual(ref, {})
        loss(x, ref, FaceBoxMeta(False)).backward()
        self.assertEqual(x.grad.abs().sum().item(), 0.0)
        self.assertFalse(loss.models)

    @patch("src.defenses.id_loss._load_proxy", Proxy)
    def test_identity(self):
        loss = MultiProxyIDLoss("cpu")
        ref = loss.encode_clean(self.x, self.face)
        self.assertEqual(len(ref), 3)
        for vec in ref.values():
            self.assertFalse(vec.requires_grad)
            torch.testing.assert_close(vec.norm(dim=1), torch.ones(2))
        self.assertAlmostEqual(loss(self.x, ref, self.face).item(), 1, places=5)
        self.assertFalse(any(p.requires_grad for p in loss.parameters()))
        y = self.x.flip(-1).requires_grad_()
        value = loss(y, ref, self.face)
        value.backward()
        self.assertTrue(y.grad.isfinite().all() and y.grad.abs().sum() > 0)
        self.assertLess(loss(y.detach() - 0.001 * y.grad.sign(), ref, self.face), value.detach())

    @patch.object(guard, "GuardSurrogate", SmallSD)
    @patch.object(guard, "SocialEoTTransform", Channel)
    @patch("src.defenses.id_loss._load_proxy", Proxy)
    def test_joint_three_modes(self):
        model = guard.VoidGuardDefense("cpu")
        for mode in ("light", "balanced", "strong"):
            cfg = ProtectorConfig.from_yaml("configs/void_guard_modes.yaml", mode)
            cfg.extra["surrogate"]["image_size"] = 32
            cfg.extra["compute_lpips"] = False
            cfg.num_steps = 3
            with patch.object(model.aligner, "detect_all", return_value=[self.face]) as detect:
                result = model.protect(self.image, cfg)
                detect.assert_called_once()
            self.assertEqual(result.meta["config"], cfg.to_dict())
            self.assertTrue(result.meta["id_active"] and result.meta["eot_active"])
            self.assertGreater(result.meta["tpos_updates"], 0)
            self.assertTrue(all(v > 0 for v in result.meta["grad_l1"]["1"].values()))
            self.assertGreater(result.metrics["linf_actual"], 0)
            self.assertLessEqual(result.metrics["linf_actual"], cfg.eps + 1e-6)
            self.assertTrue({"psnr", "ssim", "lpips", "elapsed_sec"} <= result.metrics.keys())
            diff = abs(np.asarray(result.protected_image, int) - np.asarray(self.image, int))
            np.testing.assert_array_equal(
                np.asarray(result.perturbation_vis), np.clip(diff * 10, 0, 255)
            )

    @patch.object(guard, "SocialEoTTransform", None)
    def test_eot_fallback(self):
        with self.assertWarnsRegex(RuntimeWarning, "EoT"):
            self.assertIsNone(guard._channel(ProtectorConfig()))
        self.assertIsNone(guard._channel(ProtectorConfig(use_eot=False)))

    @patch.object(guard, "GuardSurrogate", SmallSD)
    @patch.object(guard.MTCNNFaceAligner, "detect_all", side_effect=AssertionError("cache not used"))
    def test_cli_cache_ablation_and_resume(self, _detect):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "id_01").mkdir()
            key = "id_01/img_01.png"
            self.image.save(root / key)
            (root / "landmarks_cache.json").write_text(json.dumps({key: {"face_detected": False}}))
            args = [
                "--device",
                "cpu",
                "--steps",
                "2",
                "--method-name",
                "void_id",
                "--no-eot",
                "--skip-existing",
                "--input-dir",
                tmp,
                "--output-root",
                tmp,
            ]

            def small(*args, **kwargs):
                return ProtectorConfig(extra={"surrogate": {"image_size": 32}, "compute_lpips": False})

            out = root / "protected/void_id/balanced/id_01"
            with patch.object(ProtectorConfig, "from_yaml", small):
                guard.main(args)
                before = (out / "img_01.png").read_bytes()
                meta = json.loads((out / "img_01_meta.json").read_text(encoding="utf8"))
                self.assertFalse(meta["face_detected"] or meta["id_active"] or meta["eot_active"])
                self.assertEqual(meta["method"], "void_id")
                with patch.object(guard, "_optimize", side_effect=AssertionError("not skipped")):
                    guard.main(args)
                (out / "img_01_diff10x.png").unlink()
                guard.main(args)
                self.assertTrue((out / "img_01_diff10x.png").is_file())
                self.assertEqual((out / "img_01.png").read_bytes(), before)

    def test_real_eot_if_integrated(self):
        if guard.SocialEoTTransform is None:
            self.skipTest("module C not merged")
        cfg = ProtectorConfig(
            extra={"eot": {"clean_prob": 0, "resize_prob": 1, "blur_prob": 1, "jpeg_prob": 1}}
        )
        x = self.x.requires_grad_()
        samples = guard._channel(cfg).sample_batch(x, 2)
        self.assertEqual(len(samples), 2)
        self.assertFalse(torch.equal(samples[0], x))
        sum(s.mean() for s in samples).backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)

    def test_tpos_compares_only_within_partition(self):
        # t=0 首次命中，t=15 虽得分更低仍更新另一分区，t=1 不得覆盖 t=0 的记录。
        class RankedSD:
            timesteps = 16

            def losses(self, x, t, text):
                return x.mean() + {0: 10, 15: 1, 1: 2}[int(t.item())], x.new_zeros(())

        x = torch.full_like(self.x[:1], 0.5)
        mask = torch.ones_like(x[:, :1])
        mask[..., :8] = 0
        cfg = ProtectorConfig(num_steps=3, step_size=0.01, eps=0.1, tpos_partitions=2)
        with patch.object(torch, "randint", side_effect=[torch.tensor([i]) for i in [0, 15, 1]]):
            result, info = guard._optimize(x, mask, cfg, RankedSD(), None, None, [], None)
        self.assertEqual(info["tpos_updates"], 2)
        torch.testing.assert_close(result, x + mask * 0.02)

    def test_identity_sign_and_epsilon_projection(self):
        # 构造仅有 ID 梯度的目标，确认 PGD 对余弦项执行下降并限制 L∞。
        x = torch.full_like(self.x[:1], 0.5)
        cfg = ProtectorConfig(num_steps=4, step_size=0.1, eps=0.03, lambda_eua=0, lambda_gsc=0)

        def identity(sample, ref, face):
            return sample.mean()

        result, info = guard._optimize(
            x, torch.ones_like(x[:, :1]), cfg, SmallSD(), None, identity, [(self.face, {})], Channel()
        )
        torch.testing.assert_close(result, x - cfg.eps)
        self.assertAlmostEqual(info["grad_l1"]["0"]["id"], 0.95, places=5)

    def test_reject_nonfinite(self):
        class BrokenSD(SmallSD):
            def losses(self, x, t, text):
                return x.mean() * float("nan"), x.std()

        x = self.x[:1]
        with self.assertRaises(FloatingPointError):
            guard._optimize(
                x,
                torch.ones_like(x[:, :1]),
                ProtectorConfig(num_steps=1),
                BrokenSD(),
                None,
                None,
                [],
                None,
            )
