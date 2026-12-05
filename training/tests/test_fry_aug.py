import math
import random
import unittest

import torch

from causalvc.augment import CREAK_MAX_K, creak

SR = 48000
HOP = SR // 100


def vowel(hz: float, seconds: float, sr: int = SR) -> torch.Tensor:
    """A steady vowel-like tone at `hz` (20 harmonics). [N]."""
    t = torch.arange(int(seconds * sr)) / sr
    return sum(math.pow(0.75, k) * torch.sin(2 * math.pi * hz * (k + 1) * t) for k in range(20)) * 0.05


def speech(sr: int = SR):
    """Two voiced stretches (160 Hz, 1 s; 120 Hz, 0.8 s) around 0.2 s of quiet noise. ([1, N], F0 [1, T])."""
    torch.manual_seed(1)
    hop = sr // 100
    gap = torch.randn(sr // 5) * 0.002
    x = torch.cat([vowel(160, 1.0, sr), gap, vowel(120, 0.8, sr)])[None]
    f0 = torch.zeros(1, x.shape[1] // hop)
    f0[0, :100], f0[0, 120:200] = 160.0, 120.0
    return x, f0


def below_pitch_share(seg: torch.Tensor, hz: float, sr: int = SR) -> float:
    """Share of the energy under 0.8 x the pitch: none in modal voicing, the sub-harmonics in creak."""
    spec = torch.fft.rfft(seg * torch.hann_window(len(seg))).abs().pow(2)
    f = torch.fft.rfftfreq(len(seg), 1 / sr)
    return float(spec[(f > 15) & (f < 0.8 * hz)].sum() / spec.sum())


class CreakTest(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        torch.manual_seed(0)

    def test_share_zero_leaves_every_example_alone(self):
        x, f0 = speech()
        y, frames = creak(x.repeat(3, 1), f0.repeat(3, 1), 0.0)
        self.assertTrue(torch.equal(y, x.repeat(3, 1)))
        self.assertEqual(float(frames.sum()), 0.0)

    def test_creaks_only_voiced_frames_and_leaves_the_rest(self):
        x, f0 = speech()
        for seed in range(10):
            random.seed(seed), torch.manual_seed(seed)
            y, frames = creak(x, f0, 1.0)
            fr = frames[0]
            self.assertGreater(float(fr.sum()), 3)  # a picked example always gets some
            self.assertTrue(bool((f0[0][fr > 0] > 0).all()))  # never on unvoiced frames
            # every sample more than the 5 ms crossfade away from a creak frame is untouched
            near = torch.nn.functional.max_pool1d(fr[None, None], 3, 1, 1)[0, 0].repeat_interleave(HOP) > 0
            n = near.shape[0]
            self.assertLess(float((y[0, :n] - x[0, :n])[~near].abs().max()), 1e-6)
            self.assertTrue(torch.equal(y[0, n:], x[0, n:]))

    def test_creak_is_slow_pulses_under_the_pitch_at_about_its_level(self):
        x, f0 = speech()
        shares = []
        for seed in range(10):
            random.seed(seed), torch.manual_seed(seed)
            y, frames = creak(x, f0, 1.0)
            idx = frames[0].nonzero().flatten()
            j = int(idx[len(idx) // 2])  # a frame in the middle of a creaky stretch
            run = frames[0, max(0, j - 4) : j + 4]
            if run.sum() < 8:  # too short a stretch to measure 80 ms of
                continue
            hz = float(f0[0, j])
            seg = slice((j - 4) * HOP, (j + 4) * HOP)
            self.assertLess(below_pitch_share(x[0, seg], hz), 0.01)
            shares.append(below_pitch_share(y[0, seg], hz))
            level = float(y[0, seg].pow(2).mean().sqrt() / x[0, seg].pow(2).mean().sqrt())
            self.assertGreater(level, 0.4)
            self.assertLess(level, 2.5)
        self.assertGreaterEqual(len(shares), 5)
        self.assertGreater(sum(shares) / len(shares), 0.05)  # sub-harmonics: the slow pulse rate

    def test_works_at_16_khz_for_the_pitch_tracker(self):
        x, f0 = speech(16000)
        y, frames = creak(x, f0, 1.0, sr=16000)
        self.assertEqual(y.shape, x.shape)
        self.assertGreater(float(frames.sum()), 3)
        self.assertTrue(bool(torch.isfinite(y).all()))
        self.assertLessEqual(float(y.abs().max()), 1.0)

    def test_pulse_rate_settings_cover_fry(self):
        self.assertGreaterEqual(CREAK_MAX_K, 2)
        # a 280 Hz voice can reach 35 Hz pulses
        self.assertLessEqual(280 / CREAK_MAX_K, 35.0)


if __name__ == "__main__":
    unittest.main()
