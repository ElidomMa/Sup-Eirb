import os
import unittest
from unittest.mock import patch

import numpy as np

from pipeline import Frame, LatestRequest, Request, process_pair
from remote_inference import RemotePair, decode_image, encode_image
from super_resolution import ModelError, available_model_names, create_processor, supported_scales


class RemoteTests(unittest.TestCase):
    def test_remote_mode_forbids_local_loading_without_weights(self):
        with patch.dict(os.environ, SUP_EIRB_SERVER="http://127.0.0.1:18000", SUP_EIRB_SCALE="2"):
            self.assertEqual(available_model_names(), ("U-Net", "SPAN"))
            self.assertEqual(supported_scales("SPAN"), (2,))
            with self.assertRaises(ModelError):
                create_processor("SPAN", 2)

    def test_pipeline_remote_pair_preserves_order_and_reference(self):
        image = np.full((32, 32, 3), 123, np.uint8)
        first = np.full((32, 32, 3), 10, np.uint8)
        second = np.full((32, 32, 3), 20, np.uint8)
        response = dict(images={"U-Net": encode_image(first), "SPAN": encode_image(second)},
                        milliseconds={"U-Net": 1, "SPAN": 2},
                        network_ms={"U-Net": 0.5, "SPAN": 1.5})
        with patch("remote_inference.call_server", side_effect=[
                {"scale": 2, "gpu": "RTX 6000 Ada"}, response]):
            pair = RemotePair(("SPAN", "U-Net"), 2)
            result = process_pair(pair, Request(Frame(image, 1, 0), (16, 16), 0, True))
        np.testing.assert_array_equal(result.reference, image)
        np.testing.assert_array_equal(result.images[0], second)
        self.assertEqual(result.network_ms, (1.5, 0.5))

    def test_png_preserves_original(self):
        image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(8, 12, 3)
        np.testing.assert_array_equal(decode_image(encode_image(image)), image)

    def test_slow_network_keeps_only_latest_pending_frame(self):
        pending = LatestRequest()
        for i in range(100):
            pending.offer(Request(Frame(np.zeros((2, 2, 3), np.uint8), i, 0), (2, 2), 0))
        self.assertEqual(pending.take().frame.sequence, 99)
        self.assertIsNone(pending.take())

    def test_network_error_has_no_local_fallback(self):
        with patch.dict(os.environ, SUP_EIRB_SERVER="http://127.0.0.1:1"):
            with self.assertRaisesRegex(ModelError, "tunnel SSH"):
                RemotePair(("U-Net", "SPAN"), 2)
