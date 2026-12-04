import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from capture_history import CaptureRecorder
from sequence import SequenceReader


class CaptureRecorderTests(unittest.TestCase):
    def test_originals_frequency_sessions_and_shutdown(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = CaptureRecorder(folder)
            try:
                recorder.start()
                session = recorder.session
                image = np.full((7, 11, 3), 42, np.uint8)
                recorder.offer(image, 10)
                image[:] = 0
                recorder.offer(image, 10.5)
                recorder.offer(image, 11)
                recorder.stop()
                recorder.offer(image, 12)
                recorder.start()
                self.assertNotEqual(recorder.session, session)
                recorder.offer(image, 20)
            finally:
                recorder.close()
                recorder.worker.join(5)
            self.assertFalse(recorder.worker.is_alive())
            reader = SequenceReader(session)
            self.assertEqual(len(reader.paths), 2)
            np.testing.assert_array_equal(reader.read(0), np.full((7, 11, 3), 42, np.uint8))
            self.assertEqual(len(recorder.sessions()), 2)

    def test_full_queue_drops_without_blocking_and_reports_write_errors(self):
        entered, release = threading.Event(), threading.Event()

        def write(*args):
            entered.set()
            release.wait(5)
            return False

        with tempfile.TemporaryDirectory() as folder, patch("capture_history.cv2.imwrite", side_effect=write):
            recorder = CaptureRecorder(folder, queue_size=1)
            try:
                recorder.start()
                image = np.zeros((2, 2, 3), np.uint8)
                recorder.offer(image, 0)
                self.assertTrue(entered.wait(2))
                recorder.offer(image, 1)
                recorder.offer(image, 2)
                self.assertEqual(recorder.dropped, 1)
                self.assertEqual(recorder.queue.qsize(), 1)
            finally:
                release.set()
                recorder.close()
                recorder.worker.join(5)
            self.assertIsNotNone(recorder.error)
            self.assertFalse(recorder.worker.is_alive())
