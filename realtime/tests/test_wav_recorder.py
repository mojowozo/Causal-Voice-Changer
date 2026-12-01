"""Recordings are as long as what was recorded: nothing from the last one, no lost time."""

import os
import tempfile
import threading
import time
import unittest
import wave
from unittest import mock

import numpy as np

from tools import wav_recorder
from tools.wav_recorder import WavRecorder

RATE = 48000
BLOCK = 480
TONE = (0.25 * np.sin(np.arange(BLOCK) / 4)).astype(np.float32)
# Rounding the two tracks' start times apart can add a frame or two, never more.
SLACK_FRAMES = 48


def frames_of(path):
    with wave.open(path) as reader:
        return reader.getnframes()


def samples_of(path):
    with wave.open(path) as reader:
        return np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")


class WavRecorderTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.folder = self.directory.name
        self.recorder = WavRecorder()

    def tearDown(self):
        self.recorder.stop()
        self.directory.cleanup()

    def feed(self, blocks, kinds=("output", "input")):
        for _ in range(blocks):
            for kind in kinds:
                self.recorder.enqueue(kind, TONE)

    def stop_while_saving(self, method):
        """Stop, and hold the writer inside ``method`` (saving the files) until released."""
        saving, release = threading.Event(), threading.Event()
        original = getattr(self.recorder, method)

        def slow(*args):
            saving.set()
            release.wait(5)
            return original(*args)

        setattr(self.recorder, method, slow)
        stopper = threading.Thread(target=self.recorder.stop)
        stopper.start()
        self.assertTrue(saving.wait(5))
        return release, stopper

    def test_blocks_arriving_while_a_recording_is_saved_stay_out_of_the_next(self):
        self.recorder.start(self.folder, RATE, "separate")
        self.feed(10)
        release, stopper = self.stop_while_saving("_write_aligned_separate")
        # The output callback keeps running while the files are written (the input's next
        # block has not come yet).
        self.feed(5, kinds=("output",))
        release.set()
        stopper.join()
        del self.recorder._write_aligned_separate
        time.sleep(0.3)  # the pause before the next recording

        self.recorder.start(self.folder, RATE, "separate")
        self.feed(10)
        self.recorder.stop()

        for path in self.recorder.last_saved_paths:
            with self.subTest(path=os.path.basename(path)):
                # Before: the leftover output blocks started this recording, 0.3 s early, so the
                # input began with 0.3 s of silence and the output ended with it.
                self.assertAlmostEqual(frames_of(path), 10 * BLOCK, delta=SLACK_FRAMES)

    def test_a_recording_started_while_the_last_is_saved_keeps_its_own_mode(self):
        self.recorder.start(self.folder, RATE, "separate")
        self.feed(4)
        first = list(self.recorder.last_saved_paths)
        release, stopper = self.stop_while_saving("_write_aligned_separate")

        self.recorder.start(self.folder, RATE, "mix")
        self.feed(4)
        release.set()
        stopper.join()
        self.recorder.stop()

        for path in first + self.recorder.last_saved_paths:
            with self.subTest(path=os.path.basename(path)):
                self.assertTrue(os.path.exists(path))
                self.assertAlmostEqual(frames_of(path), 4 * BLOCK, delta=SLACK_FRAMES)

    def test_recordings_started_in_the_same_second_get_their_own_files(self):
        moment = wav_recorder.dt.datetime(2026, 11, 30, 4, 35, 43)
        with mock.patch.object(wav_recorder.dt, "datetime") as clock:
            clock.now.return_value = moment
            names = []
            for _ in range(3):
                self.recorder.start(self.folder, RATE, "mix")
                self.feed(2)
                self.recorder.stop()
                names += [os.path.basename(path) for path in self.recorder.last_saved_paths]
        self.assertEqual(names, ["2026-11-30_043543_mix.wav", "2026-11-30_043543-2_mix.wav", "2026-11-30_043543-3_mix.wav"])

    def test_blocks_dropped_from_a_full_queue_are_written_as_silence(self):
        entered, release = threading.Event(), threading.Event()
        original = WavRecorder._pcm16

        def stalled(samples):
            # The writer stalls on the first block, so the queue fills behind it.
            entered.set()
            release.wait(5)
            return original(samples)

        with mock.patch.object(wav_recorder, "QUEUE_BLOCKS", 2), \
                mock.patch.object(WavRecorder, "_pcm16", staticmethod(stalled)):
            self.recorder.start(self.folder, RATE, "separate")
            self.recorder.enqueue("output", TONE)
            self.assertTrue(entered.wait(5))
            self.feed(6, kinds=("output",))  # 2 are queued, 4 are dropped
            release.set()
            while self.recorder._session.queue.qsize():
                time.sleep(0.001)
            self.recorder.enqueue("output", TONE)  # carries the 4 dropped blocks
            self.recorder.stop()

        output = next(path for path in self.recorder.last_saved_paths if path.endswith("_output.wav"))
        samples = samples_of(output)
        self.assertEqual(samples.size, 8 * BLOCK)  # every block, played or dropped
        played = np.abs(samples.reshape(8, BLOCK)).max(axis=1) > 0
        self.assertEqual(played.tolist(), [True, True, True, False, False, False, False, True])

    def test_nothing_is_taken_after_stop(self):
        self.recorder.start(self.folder, RATE, "stereo")
        self.feed(3)
        self.recorder.stop()
        self.assertFalse(self.recorder.active)
        self.feed(3)  # callbacks still running
        (path,) = self.recorder.last_saved_paths
        self.assertAlmostEqual(frames_of(path), 3 * BLOCK, delta=SLACK_FRAMES)


if __name__ == "__main__":
    unittest.main()
