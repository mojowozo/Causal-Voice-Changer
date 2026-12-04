import math
import unittest

import torch

from causalvc.augment import fricative_gain, fricative_mask
from causalvc.decoder.model import tone

SR = 48000


def vowel_then_s(seconds=(1.0, 0.5)):
    """A 200 Hz vowel (harmonics up to 2 kHz), then an "s": noise above 3 kHz. [1, N]."""
    torch.manual_seed(0)
    t = torch.arange(int(seconds[0] * SR)) / SR
    vowel = sum(math.pow(0.7, k) * torch.sin(2 * math.pi * 200 * (k + 1) * t) for k in range(10)) * 0.1
    noise = torch.randn(int(seconds[1] * SR))
    f = torch.fft.rfftfreq(len(noise), 1 / SR)
    s = torch.fft.irfft(torch.fft.rfft(noise) * (f > 3000), len(noise)) * 0.05
    return torch.cat([vowel, s])[None]


def band_db(x, lo, hi):
    f = torch.fft.rfftfreq(x.shape[-1], 1 / SR)
    return 10 * math.log10(float(torch.fft.rfft(x)[..., (f >= lo) & (f < hi)].abs().pow(2).sum()) + 1e-20)


class FricativeGainTest(unittest.TestCase):
    def test_finds_the_s_and_not_the_vowel(self):
        m = fricative_mask(vowel_then_s())[0]
        self.assertEqual(float(m[5:95].max()), 0.0)  # the vowel
        self.assertGreater(float(m[105:145].mean()), 0.95)  # the "s"

    def test_scales_the_s_highs_and_leaves_the_vowel(self):
        x = vowel_then_s()
        with torch.random.fork_rng():
            y, db = fricative_gain(x, 1.0, 10.0, 10.0)
        self.assertAlmostEqual(float(db[0]), 10.0, places=4)
        cut = 48000 - 960  # the vowel, short of the 5 ms ramp
        self.assertLess(float((y[0, :cut] - x[0, :cut]).abs().max()), 1e-3)
        s = slice(48000 + 960, None)
        self.assertAlmostEqual(band_db(y[0, s], 3000, 20000) - band_db(x[0, s], 3000, 20000), 10.0, delta=0.5)

    def test_the_tone_input_sees_the_change_only_on_the_s(self):
        x = vowel_then_s()
        y, _ = fricative_gain(x, 1.0, 10.0, 10.0)
        shift = (tone(y) - tone(x))[0, :, 0]
        self.assertLess(float(shift[5:95].abs().max()), 0.05)
        self.assertGreater(float(shift[105:145].mean()), 8.0)

    def test_share_zero_leaves_every_example_alone(self):
        x = vowel_then_s().repeat(3, 1)
        y, db = fricative_gain(x, 0.0)
        self.assertTrue(torch.equal(x, y))
        self.assertEqual(float(db.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
