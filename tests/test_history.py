import unittest
import weakref

import numpy as np

from sequence import ResultHistory, SequenceResult


class HistoryTests(unittest.TestCase):
    def result(self, frame):
        low = np.full((8, 12, 3), frame % 256, dtype=np.uint8)
        first = np.repeat(np.repeat(low, 2, axis=0), 2, axis=1)
        second = first.copy()
        return SequenceResult(frame, f"frame_{frame}.png", first, second,
                              10.0, 20.0, low)

    def test_keeps_only_the_last_100_completed_results(self):
        history = ResultHistory()
        oldest = self.result(0)
        pixels = weakref.ref(oldest.result_1)
        history.add(oldest)
        del oldest
        for frame in range(1, 105):
            history.add(self.result(frame))
        self.assertEqual(len(history), 100)
        self.assertEqual([item.frame for item in history], list(range(5, 105)))
        self.assertIsNone(history.get(0))
        self.assertIsNone(pixels())

    def test_keeps_cpu_arrays_and_timings_without_copying(self):
        history = ResultHistory()
        item = self.result(15)
        history.add(item)
        stored = history.get(15)
        self.assertIs(stored.low_resolution, item.low_resolution)
        self.assertIs(stored.result_1, item.result_1)
        self.assertIs(stored.result_2, item.result_2)
        self.assertEqual((stored.time_1_ms, stored.time_2_ms), (10.0, 20.0))
        self.assertEqual(stored.low_resolution.dtype, np.uint8)

    def test_replacing_a_frame_does_not_duplicate_it_and_clear_releases_results(self):
        history = ResultHistory()
        history.add(self.result(3))
        replacement = self.result(3)
        history.add(replacement)
        self.assertEqual(len(history), 1)
        self.assertIs(history.get(3), replacement)
        pixels = weakref.ref(replacement.result_2)
        del replacement
        history.clear()
        self.assertEqual(list(history), [])
        self.assertIsNone(pixels())

    def test_a_viewed_result_can_survive_eviction_without_growing_the_history(self):
        history = ResultHistory(limit=2)
        viewed = self.result(1)
        history.add(viewed)
        history.add(self.result(2))
        history.add(self.result(3))
        self.assertEqual([item.frame for item in history], [2, 3])
        self.assertEqual(viewed.frame, 1)
        self.assertEqual(int(viewed.low_resolution[0, 0, 0]), 1)


if __name__ == "__main__":
    unittest.main()
