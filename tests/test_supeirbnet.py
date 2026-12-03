from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

try:
    import torch
except ImportError:  # environnement d'application : tests exécutés en CI et sur DeepEIRB
    raise unittest.SkipTest("PyTorch absent (requirements-train.txt)")

from supeirbnet.complexity import count_macs, count_parameters
from supeirbnet.data import Degradation, SyntheticClips, collect, split_of
from supeirbnet.losses import SRLoss, psnr_y
from supeirbnet.model import VARIANTS, build_model

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = {"tiny": 50_000, "fast": 200_000, "quality": 500_000}


class ModelTests(unittest.TestCase):
    def test_shapes_and_parameter_budgets(self):
        for variant in VARIANTS:
            for scale in (2, 3, 4):
                model = build_model(f"supeirbnet-{variant}", scale).eval()
                x = torch.rand(2, 3, 17, 23)
                y, state = model(x)
                self.assertEqual(tuple(y.shape), (2, 3, 17 * scale, 23 * scale))
                self.assertEqual(state.shape[-2:], x.shape[-2:])
                self.assertLess(count_parameters(model), BUDGETS[variant])
                self.assertGreaterEqual(float(y.min()), 0.0)
                self.assertLessEqual(float(y.max()), 1.0)

    def test_reparameterization_is_exact(self):
        torch.manual_seed(0)
        model = build_model("supeirbnet-fast", 3).eval()
        for parameter in model.parameters():
            parameter.data.normal_(0, 0.05)
        x, previous = torch.rand(1, 3, 20, 28), torch.rand(1, 3, 20, 28)
        with torch.no_grad():
            before, _ = model(x, previous)
            model.reparameterize()
            after, _ = model(x, previous)
        self.assertLess(float((before - after).abs().max()), 1e-5)
        self.assertLess(count_parameters(model), count_parameters(build_model("supeirbnet-fast", 3)))

    def test_initial_output_is_close_to_bilinear(self):
        model = build_model("supeirbnet-tiny", 2).eval()
        x = torch.rand(1, 3, 16, 16)
        y, _ = model(x)
        base = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear",
                                               align_corners=False).clamp(0, 1)
        self.assertLess(float((y - base).abs().max()), 0.05)

    def test_scene_cut_resets_memory(self):
        torch.manual_seed(0)
        model = build_model("supeirbnet-tiny", 2).eval()
        x = torch.rand(1, 3, 16, 16)
        with torch.no_grad():
            _, state = model(x)
            gate_input = torch.cat([torch.zeros(1, 32, 16, 16), state, torch.ones(1, 1, 16, 16)], 1)
            scene = torch.exp(-torch.nn.functional.softplus(model.scene_beta) * 1.0)
        self.assertLess(float(scene), 0.06)  # changement complet de l'image : mémoire quasi oubliée
        self.assertEqual(gate_input.shape[1], 32 + model.config.memory + 1)

    def test_ablations_build(self):
        for overrides in ({"experts": 1}, {"memory": 0}, {"use_descriptor": False},
                          {"use_scene_gate": False}, {"rep": False}, {"base": "none"}):
            model = build_model("supeirbnet-tiny", 2, **overrides).eval()
            y, _ = model(torch.rand(1, 3, 8, 8))
            self.assertEqual(tuple(y.shape), (1, 3, 16, 16))

    def test_macs_counter(self):
        conv = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1))
        self.assertEqual(count_macs(conv, 10, 10), 10 * 10 * 8 * 3 * 9)

    def test_onnx_matches_pytorch_with_recurrent_state(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime absent")
        from supeirbnet.export import export_onnx, verify
        torch.manual_seed(0)
        model = build_model("supeirbnet-tiny", 2)
        for parameter in model.parameters():
            parameter.data.normal_(0, 0.03)
        with tempfile.TemporaryDirectory() as folder:
            path = export_onnx(model, Path(folder) / "tiny.onnx")
            report = verify(model, path, height=24, width=40, frames=3)
        self.assertLess(report["max_abs_diff"], 1e-4)


class DataTests(unittest.TestCase):
    def test_split_is_deterministic_and_balanced(self):
        splits = [split_of(f"image_{i}") for i in range(2000)]
        self.assertEqual(splits, [split_of(f"image_{i}") for i in range(2000)])
        self.assertGreater(splits.count("train") / 2000, 0.85)
        self.assertGreater(splits.count("val"), 50)

    def test_sequences_never_leak_and_outputs_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            image = np.zeros((8, 8, 3), np.uint8)
            for session in range(40):
                for sub in ("original", "enhanced"):
                    path = Path(folder) / f"s{session}" / sub
                    path.mkdir(parents=True)
                    for frame in range(3):
                        cv2.imwrite(str(path / f"{frame}.png"), image)
            config = {"sequence_roots": [folder]}
            groups = {}
            for split in ("train", "val", "test"):
                files, _ = collect(config, split)
                self.assertFalse(any("enhanced" in str(p) for p in files))
                groups[split] = {p.relative_to(folder).parts[0] for p in files}
            self.assertFalse(groups["train"] & groups["val"] or groups["train"] & groups["test"]
                             or groups["val"] & groups["test"])

    def test_bicubic_degradation_matches_div2k(self):
        hr_path, lr_path = ROOT / "test_data/HR/0801.png", ROOT / "test_data/LR_X2/0801x2.png"
        if not hr_path.is_file():
            self.skipTest("test_data absent")
        hr, reference = cv2.imread(str(hr_path)), cv2.imread(str(lr_path)).astype(np.float32)
        lr = Degradation(2).apply(hr, {"blur": 0, "method": "bicubic", "phase": (0, 0),
                                       "jpeg": 0, "noise": 0, "seed": 0}).astype(np.float32)
        psnr = 10 * np.log10(255 ** 2 / np.mean((lr - reference) ** 2))
        self.assertGreater(psnr, 50)

    def test_game_render_samples_lr_pixel_centres(self):
        from supeirbnet.data import render_sample
        image = np.random.default_rng(0).integers(0, 255, (12, 12, 3), dtype=np.uint8)
        np.testing.assert_array_equal(render_sample(image, 3), image[1::3, 1::3])
        centre = image[1:3, 1:3].astype(float).mean(axis=(0, 1))
        np.testing.assert_allclose(render_sample(image, 4)[0, 0], np.round(centre + 1e-9), atol=1)
        self.assertEqual(render_sample(image, 2).shape, (6, 6, 3))

    def test_synthetic_clip_has_static_hud(self):
        with tempfile.TemporaryDirectory() as folder:
            image = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
            cv2.imwrite(str(Path(folder) / "a.png"), image)
            clips = SyntheticClips([Path(folder) / "a.png"], 2, 32, 4, Degradation(2),
                                   p_cut=0.0, p_hud=1.0, train=False)
            sample = clips[0]
        self.assertEqual(tuple(sample["lr"].shape), (4, 3, 32, 32))
        self.assertEqual(tuple(sample["hr"].shape), (4, 3, 64, 64))
        mask = sample["hud"][0, 0] > 0.5
        self.assertTrue(mask.any())
        for t in range(1, 4):  # le HUD est identique d'une image à l'autre
            self.assertTrue(torch.equal(sample["hr"][t][:, mask], sample["hr"][0][:, mask]))


class LossTests(unittest.TestCase):
    def test_loss_terms_and_gradients(self):
        criterion = SRLoss()
        pred = torch.rand(2, 3, 3, 32, 32, requires_grad=True)
        target = torch.rand(2, 3, 3, 32, 32)
        hud = torch.zeros(2, 3, 1, 32, 32)
        hud[..., 4:10, 4:20] = 1
        loss, terms = criterion(pred, target, hud)
        loss.backward()
        self.assertEqual(set(terms), {"charbonnier", "gradient", "ssim", "temporal", "hud"})
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_psnr_reference_values(self):
        x = torch.rand(1, 3, 16, 16)
        self.assertGreater(psnr_y(x, x), 100)


if __name__ == "__main__":
    unittest.main()
