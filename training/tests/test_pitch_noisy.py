import math
import random
import unittest

import torch

from causalvc.augment import low_background
from causalvc.pitch_causal import noisy

SR = 16000


def speech_like(b=8, seconds=2.0):
    """[b, N] 200 Hz vowels at -26 dBFS-ish, a different phase per row."""
    t = torch.arange(int(seconds * SR)) / SR
    return torch.stack([sum(0.7 ** k * torch.sin(2 * math.pi * 200 * (k + 1) * t + i) for k in range(8)) * 0.05
                        for i in range(b)])


class NoisyTest(unittest.TestCase):
    def test_off_leaves_the_crops_alone(self):
        x = speech_like()
        self.assertTrue(torch.equal(noisy(x, 0.0, 0.0), x))

    def test_always_on_changes_every_crop_and_keeps_shape(self):
        torch.manual_seed(0); random.seed(0)
        x = speech_like()
        y = noisy(x, 1.0, 1.0)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(((y - x).abs().amax(1) > 0).all())

    def test_hum_sits_10_to_30_db_under_the_crop(self):
        torch.manual_seed(1); random.seed(1)
        x = speech_like(b=32)
        added = noisy(x, 0.0, 1.0) - x
        ratio_db = 20 * torch.log10(added.pow(2).mean(1).sqrt() / x.pow(2).mean(1).sqrt())
        self.assertTrue(((ratio_db > -30.5) & (ratio_db < -9.5)).all(), ratio_db)

    def test_low_background_is_low_and_unit_rms(self):
        torch.manual_seed(2); random.seed(2)
        for _ in range(10):
            z = low_background(2 * SR, sr=SR)
            self.assertAlmostEqual(z.pow(2).mean().sqrt().item(), 1.0, places=3)
            p = torch.fft.rfft(z).abs().pow(2)
            f = torch.fft.rfftfreq(len(z), 1 / SR)
            # most of the energy is the background itself, not the faint room noise above 2 kHz
            self.assertGreater(p[f < 2000].sum() / p.sum(), 0.8)


if __name__ == "__main__":
    unittest.main()
