import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is optional")
class UNetCheckpointCompatibilityTests(unittest.TestCase):
    def test_detects_and_loads_both_checkpoint_architectures(self):
        from Existing_Models.UNet.unet import (
            UNetSR,
            UNetSRv1,
            unet_class_from_state,
            unwrap_unet_state,
        )

        for model_class in (UNetSRv1, UNetSR):
            with self.subTest(model=model_class.__name__):
                original = model_class(scale=2, base=4, depth=1)
                state = original.state_dict()
                wrapped = {"params": state}
                detected = unet_class_from_state(wrapped)
                self.assertIs(detected, model_class)

                model = detected(scale=2, base=4, depth=1)
                model.load_state_dict(unwrap_unet_state(wrapped), strict=True)
                output = model(torch.rand(1, 3, 9, 11))
                self.assertEqual(tuple(output.shape), (1, 3, 18, 22))


if __name__ == "__main__":
    unittest.main()
