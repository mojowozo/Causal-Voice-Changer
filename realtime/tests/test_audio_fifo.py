import unittest

import numpy as np

from tools.audio_fifo import AudioFrameFifo, BlockQueue, OutputSeam, enqueue_latest


class AudioFrameFifoTest(unittest.TestCase):
    def test_reassembles_driver_sized_callbacks_into_rvc_chunk(self):
        fifo = AudioFrameFifo(channels=2, max_frames=2048)
        for start in range(0, 960, 128):
            stop = min(start + 128, 960)
            fifo.write(np.full((stop - start, 2), start, dtype=np.float32))

        block = fifo.read(960, exact=True)

        self.assertEqual(block.shape, (960, 2))
        self.assertEqual(fifo.available_frames, 0)

    def test_exact_read_waits_for_complete_rvc_chunk(self):
        fifo = AudioFrameFifo(channels=1)
        fifo.write(np.zeros(127, dtype=np.float32))

        self.assertIsNone(fifo.read(128, exact=True))
        self.assertEqual(fifo.available_frames, 127)

    def test_preserves_remainder_for_next_driver_callback(self):
        fifo = AudioFrameFifo(channels=1)
        fifo.write(np.arange(300, dtype=np.float32))

        first = fifo.read(128)
        second = fifo.read(128)

        np.testing.assert_array_equal(first[:, 0], np.arange(128))
        np.testing.assert_array_equal(second[:, 0], np.arange(128, 256))
        self.assertEqual(fifo.available_frames, 44)

    def test_drops_oldest_frames_when_bounded(self):
        fifo = AudioFrameFifo(channels=1, max_frames=5)
        fifo.write(np.arange(8, dtype=np.float32))

        remaining = fifo.read(5, exact=True)

        np.testing.assert_array_equal(remaining[:, 0], np.arange(3, 8))
        self.assertEqual(fifo.take_dropped(), 3)
        self.assertEqual(fifo.take_dropped(), 0)

    def test_block_queue_counts_the_blocks_it_drops(self):
        blocks = BlockQueue(maxsize=2)
        for name in ("a", "b", "c", "d"):
            enqueue_latest(blocks, name)
        self.assertEqual(blocks.get_with_dropped(), ("c", 2))
        self.assertEqual(blocks.get_with_dropped(), ("d", 0))
        self.assertEqual(blocks.get_with_dropped(), (None, 0))

    def test_a_discard_is_reported_with_the_read_after_it(self):
        fifo = AudioFrameFifo(channels=1, max_frames=4)
        fifo.write(np.arange(3, dtype=np.float32))
        block, dropped = fifo.read_with_dropped(2)
        self.assertEqual((block[:, 0].tolist(), dropped), ([0.0, 1.0], 0))
        fifo.write(np.arange(10, 15, dtype=np.float32))  # 6 queued: the oldest 2 go
        block, dropped = fifo.read_with_dropped(2)
        self.assertEqual((block[:, 0].tolist(), dropped), ([11.0, 12.0], 2))
        self.assertEqual(fifo.read_with_dropped(2)[1], 0)


class OutputSeamTest(unittest.TestCase):
    def test_steady_audio_passes_untouched(self):
        seam = OutputSeam()
        seam.apply(np.zeros(256, dtype=np.float32), 256)  # the first audio fades in; then it follows on
        tone = np.sin(np.arange(512) / 7.0).astype(np.float32)
        np.testing.assert_array_equal(seam.apply(tone[:256], 256), tone[:256])
        np.testing.assert_array_equal(seam.apply(tone[256:], 256), tone[256:])

    def test_running_dry_glides_to_silence(self):
        seam = OutputSeam()
        seam.apply(np.zeros(256, dtype=np.float32), 256)
        out = seam.apply(np.full(100, 0.5, dtype=np.float32), 256)
        np.testing.assert_array_equal(out[:100], 0.5)
        self.assertLess(float(np.max(np.abs(np.diff(out)))), 0.5 / 40)  # no step, at most 1/48 per sample
        np.testing.assert_array_equal(out[100 + 48 :], 0.0)
        # The next callback finds nothing either: silence, no new step.
        np.testing.assert_array_equal(seam.apply(None, 256), 0.0)

    def test_a_gap_of_one_sample_does_not_step(self):
        # 63 of 64 frames arrive: the glide keeps its slope and carries on in the next callback.
        seam = OutputSeam()
        seam.apply(np.zeros(64, dtype=np.float32), 64)
        played = [seam.apply(np.full(63, 0.8, dtype=np.float32), 64), seam.apply(None, 64)]
        played = np.concatenate(played)
        self.assertLess(float(np.max(np.abs(np.diff(played)))), 0.8 / 40)
        np.testing.assert_array_equal(played[63 + 48 :], 0.0)

    def test_each_gap_glides_at_its_own_slope(self):
        # A quiet underrun's gentle slope must not carry over to a later, loud one.
        seam = OutputSeam()
        seam.apply(np.zeros(64, dtype=np.float32), 64)
        seam.apply(np.full(32, 1e-4, dtype=np.float32), 64)
        for _ in range(3):
            seam.apply(np.full(64, 0.9, dtype=np.float32), 64)
        out = seam.apply(None, 64)
        np.testing.assert_array_equal(out[48:], 0.0)

    def test_audio_after_a_gap_fades_in(self):
        seam = OutputSeam()
        seam.apply(np.full(256, 0.8, dtype=np.float32), 256)
        seam.apply(None, 256)  # underrun: glides to 0
        out = seam.apply(np.full(256, 0.8, dtype=np.float32), 256)
        self.assertLess(out[0], 0.02)
        self.assertLess(float(np.max(np.abs(np.diff(out)))), 0.8 / 90)
        np.testing.assert_array_equal(out[96:], np.float32(0.8))

    def test_a_skip_blends_from_what_played_last(self):
        seam = OutputSeam()
        seam.apply(np.zeros(256, dtype=np.float32), 256)
        seam.apply(np.full(256, 0.6, dtype=np.float32), 256)
        out = seam.apply(np.full(256, -0.6, dtype=np.float32), 256, skipped=True)
        self.assertGreater(out[0], 0.5)
        self.assertLess(float(np.max(np.abs(np.diff(out)))), 1.2 / 90)
        np.testing.assert_array_equal(out[96:], np.float32(-0.6))


if __name__ == "__main__":
    unittest.main()
