"""A voice measured from part of its recordings is measured from all of them, not the start of one long file."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from causalvc import build, pitch, stream
from causalvc.index import audio_pieces

RATE = 8000


class FakeRmvpe:  # "pitch" = 100 Hz + 1000 x the level it hears
    def __init__(self, device):
        pass

    def __call__(self, x16):
        return torch.full((1, x16.shape[-1] // 160), 100.0 + 1000.0 * float(x16.abs().mean()))


class AudioPiecesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        hum = np.sin(2 * np.pi * 300 * np.arange(300 * RATE) / RATE)
        hiss = 2 * np.sin(2 * np.pi * 3000 * np.arange(300 * RATE) / RATE)
        sf.write(self.folder / "a.wav", (0.1 * hum).astype(np.float32), RATE)  # two recordings, 5 min each
        sf.write(self.folder / "b.wav", (0.1 * (hum + hiss)).astype(np.float32), RATE)
        (self.folder / "._a.wav").write_bytes(b"not audio")

    def test_every_piece_comes_once_and_always_in_the_same_order(self):
        first = [(len(wav), float(np.abs(wav).max())) for wav, _ in audio_pieces(self.folder, 7.0)]
        self.assertEqual(sum(n for n, _ in first), 2 * 300 * RATE)
        self.assertEqual(first, [(len(wav), float(np.abs(wav).max())) for wav, _ in audio_pieces(self.folder, 7.0)])

    def test_a_capped_tone_hears_both_recordings(self):
        with patch.object(pitch, "Rmvpe", FakeRmvpe):
            dull = stream.tone_reference(self.folder / "a.wav", "cpu")[0]
            bright = stream.tone_reference(self.folder / "b.wav", "cpu")[0]
            both = stream.tone_reference(self.folder, "cpu", seconds=300.0)[0]
        self.assertGreater(bright, dull + 20)
        share = (both - dull) / (bright - dull)
        self.assertTrue(0.2 < share < 0.8, share)

    def test_a_capped_pitch_hears_both_recordings(self):
        heard = []

        class Listening(FakeRmvpe):
            def __call__(self, x16):
                f0 = super().__call__(x16)
                heard.append(round(float(f0[0, 0])))
                return f0

        with patch.object(pitch, "Rmvpe", Listening):
            self.assertIsNotNone(build.voice_pitch(str(self.folder), "cpu", seconds=120.0))
        self.assertEqual(len(heard), 12)
        self.assertEqual(len(set(heard)), 2)


if __name__ == "__main__":
    unittest.main()
