import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from desktop import hardware, model_registry
from desktop.engines import EngineSpec, OnnxEngine, SupEirbEngine, _to_bgr

try:
    import torch
except ImportError:  # application empaquetée : PyTorch absent
    torch = None


class ConversionTests(unittest.TestCase):
    def test_negative_outputs_are_clamped_not_mirrored(self):
        output = np.full((1, 3, 2, 2), -0.07, np.float32)
        output[0, :, 1, 1] = 1.3
        image = _to_bgr(output, 2, 2)
        self.assertEqual(int(image[0, 0, 0]), 0)      # et non 18 (valeur absolue)
        self.assertEqual(int(image[1, 1, 0]), 255)

    def test_cpu_provider_always_works(self):
        self.assertTrue(hardware.provider_works("CPUExecutionProvider"))


@unittest.skipIf(torch is None, "PyTorch requis pour exporter les modèles de test")
class SupEirbEngineTests(unittest.TestCase):
    def setUp(self):
        from supeirbnet.export import export_onnx
        from supeirbnet.model import build_model
        torch.manual_seed(0)
        self.model = build_model("supeirbnet-tiny", 2)
        for parameter in self.model.parameters():
            parameter.data.normal_(0, 0.03)
        self.folder = tempfile.TemporaryDirectory()
        os.environ["SUP_EIRB_MODELS"] = self.folder.name
        path = export_onnx(self.model, Path(self.folder.name) / "tiny.onnx")
        self.entry = model_registry.ModelEntry(
            id="t", method="Sup-EirbNet Tiny", scale=2, file="tiny.onnx", sha256="",
            size=path.stat().st_size, kind="recurrent", memory=self.model.config.memory)

    def tearDown(self):
        os.environ.pop("SUP_EIRB_MODELS", None)
        self.folder.cleanup()

    def test_recurrent_state_matches_pytorch_over_frames(self):
        backend = "cuda" if hardware.gpu_available() else "cpu"
        engine = SupEirbEngine(EngineSpec("Sup-EirbNet Tiny", 2, backend), self.entry)
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (24, 40, 3), dtype=np.uint8)
        previous, state = None, None
        for _ in range(4):
            frame = np.clip(frame.astype(int) + rng.integers(-8, 9, frame.shape), 0, 255).astype(np.uint8)
            output, _ = engine.process(frame)
            x = torch.from_numpy(cv2.dnn.blobFromImage(frame, 1 / 255, swapRB=True))
            with torch.no_grad():
                y, state = self.model(x, previous if previous is not None else x, state)
            previous = x
            reference = _to_bgr(y.numpy(), 48, 80)
            self.assertLessEqual(int(np.abs(reference.astype(int) - output.astype(int)).max()), 1)

    def test_state_resets_when_size_changes(self):
        engine = SupEirbEngine(EngineSpec("Sup-EirbNet Tiny", 2, "cpu"), self.entry)
        engine.process(np.zeros((16, 16, 3), np.uint8))
        output, _ = engine.process(np.zeros((20, 24, 3), np.uint8))
        self.assertEqual(output.shape, (40, 48, 3))
        self.assertEqual(engine.shape, (20, 24))


@unittest.skipIf(torch is None, "PyTorch requis pour exporter les modèles de test")
class PaddingTests(unittest.TestCase):
    def test_padded_model_output_has_exact_size(self):
        class Net(torch.nn.Module):  # n'accepte que des multiples de 8, comme U-Net exporté
            def forward(self, x):
                assert x.shape[-1] % 8 == 0
                return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        with tempfile.TemporaryDirectory() as folder:
            os.environ["SUP_EIRB_MODELS"] = folder
            path = Path(folder) / "pad.onnx"
            torch.onnx.export(Net(), torch.rand(1, 3, 16, 24), str(path), input_names=["x"],
                              output_names=["y"], dynamic_axes={"x": {2: "h", 3: "w"}}, dynamo=False)
            entry = model_registry.ModelEntry(id="p", method="U-Net", scale=2, file="pad.onnx",
                                              sha256="", size=path.stat().st_size, pad=8)
            engine = OnnxEngine(EngineSpec("U-Net", 2, "cpu"), entry)
            image = np.random.default_rng(1).integers(0, 255, (13, 21, 3), dtype=np.uint8)
            output, _ = engine.process(image)
            os.environ.pop("SUP_EIRB_MODELS")
        self.assertEqual(output.shape, (26, 42, 3))
        np.testing.assert_array_equal(output[::2, ::2], image)


class RegistryTests(unittest.TestCase):
    def test_manifest_entries_are_complete(self):
        entries = model_registry.load_manifest()
        self.assertTrue(any(e.method == "ESPCN" for e in entries))
        for entry in entries:
            self.assertEqual(len(entry.sha256), 64)
            self.assertGreater(entry.size, 0)

    def test_download_rejects_corrupted_file(self):
        with tempfile.TemporaryDirectory() as folder:
            os.environ["SUP_EIRB_MODELS"] = folder
            source = Path(folder) / "source.bin"
            source.write_bytes(b"abc")
            entry = model_registry.ModelEntry(id="x", method="X", scale=2, file="x.onnx",
                                              sha256="0" * 64, size=3, url=source.as_uri())
            with self.assertRaises(RuntimeError):
                model_registry.download(entry)
            self.assertFalse((Path(folder) / "x.onnx").exists())
            good = model_registry.ModelEntry(id="x", method="X", scale=2, file="x.onnx",
                                             sha256=model_registry.sha256(source), size=3,
                                             url=source.as_uri())
            self.assertTrue(model_registry.download(good).is_file())
            os.environ.pop("SUP_EIRB_MODELS")


if __name__ == "__main__":
    unittest.main()
