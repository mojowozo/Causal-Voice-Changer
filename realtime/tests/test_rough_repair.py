import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from causalvc import fast
from causalvc.decoder.model import FRAME, SR

M, D = 2, 3
F0 = 200.0


def tone(n0, n, level=0.1):
    """A 200 Hz vowel (harmonics to 2 kHz) over samples n0 .. n0 + n."""
    t = (torch.arange(n) + n0) / SR
    return level * sum(0.7 ** k * torch.sin(2 * math.pi * F0 * (k + 1) * t) for k in range(10))


class RoughRepairTest(unittest.TestCase):
    """Vowel, then a stretch that is rough to the periodicity measure; frame f's voicing is f, so a repaired frame
    shows an earlier one's number."""

    def run_stream(self, rough_part):
        """rough_part(n0, n) -> samples added on top of the vowel from 0.3 s on; returns (frames, repaired)."""
        torch.manual_seed(0)
        total = int(0.6 * SR)
        x = tone(0, total) + torch.where(torch.arange(total) >= int(0.3 * SR), rough_part(0, total), torch.zeros(total))
        x = x + 1e-4 * torch.randn(total)
        stream = SimpleNamespace(rp=None, _rough_repair=None)
        frames, repaired = [], []
        tail = torch.zeros(fast.TAIL)
        for b in range(total // (M * FRAME)):
            buf = torch.cat([tail, x[b * M * FRAME:(b + 1) * M * FRAME]])
            tail = buf[-fast.TAIL:]
            first = (b + 1) * M - D - M  # frames are final D frames after they come in
            idx = torch.arange(first, first + M, dtype=torch.float32)
            f0 = torch.full((M,), F0)
            _, v = fast.FastStreamingVC._rough_repair(stream, buf, f0, M, D, None, idx.clone(), torch.full((M,), -20.0))
            if first >= 0:
                frames += idx.tolist()
                repaired += (v != idx).tolist()
        return torch.tensor(frames), torch.tensor(repaired)

    def z(self, n0, n):
        """Frication like a z: noise from 4 kHz up, about as loud as the vowel under it."""
        w = torch.randn(n)
        f = torch.fft.rfftfreq(n, 1 / SR)
        return 0.12 * torch.fft.irfft(torch.fft.rfft(w) * (f > 4000), n)

    def fry(self, n0, n):
        """Creak-like roughness: low noise (under 1.5 kHz) that breaks the periodicity without any hiss."""
        w = torch.randn(n)
        f = torch.fft.rfftfreq(n, 1 / SR)
        return 0.25 * torch.fft.irfft(torch.fft.rfft(w) * (f < 1500), n)

    def share(self, frames, repaired, t0=0.32, t1=0.55):
        sel = (frames * FRAME / SR >= t0) & (frames * FRAME / SR < t1)
        return repaired[sel].float().mean().item()

    def test_a_voiced_fricative_is_left_alone_and_fry_is_still_repaired(self):
        z_frames, z_rep = self.run_stream(self.z)
        fry_frames, fry_rep = self.run_stream(self.fry)
        self.assertLess(self.share(z_frames, z_rep), 0.05)
        self.assertGreater(self.share(fry_frames, fry_rep), 0.3)
        with patch.object(fast, "ROUGH_TREBLE_DB", float("inf")):  # without the gate, the z was repaired as well
            z_frames, z_rep = self.run_stream(self.z)
            self.assertGreater(self.share(z_frames, z_rep), 0.3)

    def test_the_treble_ratio_tells_hiss_from_vowels(self):
        n = fast.TAIL + M * FRAME
        centres = torch.tensor([n - 4 * FRAME, n - 3 * FRAME], dtype=torch.float32)
        torch.manual_seed(0)
        vowel = fast.treble_ratio_frames(tone(0, n), centres)
        z = fast.treble_ratio_frames(tone(0, n) + self.z(0, n), centres)
        self.assertTrue((vowel < -25).all(), vowel)
        self.assertTrue((z > -10).all(), z)  # the gate sits at -12


if __name__ == "__main__":
    unittest.main()
