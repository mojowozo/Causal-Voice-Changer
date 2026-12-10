"""The octave guard: on a sudden fall of the tracker's strongest pitch, the stream stays on a pitch near the last one
when that is still strongly present (a moment of period doubling), and follows the fall when it is not."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the causalvc package

from causalvc.fast import GUARD_MAX, FastStreamingVC  # noqa: E402

BINS = 360
HIGH, LOW = 200, 140  # 60 bins of 20 cents: an octave apart


def tracker():
    cents = 20 * torch.arange(BINS, dtype=torch.float32) + 1997.3794084376191
    return SimpleNamespace(thr=0.03, cents=F.pad(cents, (4, 4)))


def salience(frames):
    """frames: [{bin: salience}] -> [1, m, BINS], each peak spread over its neighbours."""
    sal = torch.zeros(1, len(frames), BINS)
    for t, peaks in enumerate(frames):
        for b, s in peaks.items():
            for d, w in ((-1, 0.5), (0, 1.0), (1, 0.5)):
                sal[0, t, b + d] = s * w
    return sal


def hz(b):
    return 10.0 * 2.0 ** ((20 * b + 1997.3794084376191) / 1200.0)


def guard(frames, state=None):
    vc = SimpleNamespace(og=state, _bin_cents=FastStreamingVC._bin_cents)
    f0, v = FastStreamingVC._octave_guard(vc, tracker(), salience(frames))
    return f0[0], v[0], vc.og


class OctaveGuardTest(unittest.TestCase):
    def test_stays_on_the_pitch_while_it_is_still_strong(self):
        f0, _, _ = guard([{HIGH: 0.8}, {LOW: 0.7, HIGH: 0.4}, {LOW: 0.7, HIGH: 0.3}])
        for f in f0:
            self.assertAlmostEqual(float(f), hz(HIGH), delta=hz(HIGH) * 0.01)

    def test_follows_a_fall_when_the_old_pitch_is_gone(self):
        f0, _, _ = guard([{HIGH: 0.8}, {LOW: 0.7, HIGH: 0.1}])
        self.assertAlmostEqual(float(f0[1]), hz(LOW), delta=hz(LOW) * 0.01)

    def test_small_falls_are_left_alone(self):
        f0, _, _ = guard([{HIGH: 0.8}, {HIGH - 30: 0.7, HIGH: 0.6}])  # 6 semitones
        self.assertAlmostEqual(float(f0[1]), hz(HIGH - 30), delta=hz(HIGH) * 0.01)

    def test_voicing_comes_from_the_strongest_peak(self):
        _, v, _ = guard([{HIGH: 0.8}, {LOW: 0.7, HIGH: 0.4}])
        _, v_plain, _ = guard([{HIGH: 0.8}, {LOW: 0.7}])
        self.assertTrue(torch.equal(v, v_plain))

    def test_lets_go_after_its_longest_hold_and_stays_down(self):
        f0, _, _ = guard([{HIGH: 0.8}] + [{LOW: 0.7, HIGH: 0.4}] * (GUARD_MAX + 3))
        held = f0[1 : GUARD_MAX + 1]
        self.assertTrue(torch.allclose(held, torch.full_like(held, hz(HIGH)), rtol=0.01))
        after = f0[GUARD_MAX + 1 :]
        self.assertTrue(torch.allclose(after, torch.full_like(after, hz(LOW)), rtol=0.01))

    def test_carries_across_blocks_and_starts_fresh_after_a_pause(self):
        _, _, state = guard([{HIGH: 0.8}])
        f0, _, state = guard([{LOW: 0.7, HIGH: 0.4}], state)
        self.assertAlmostEqual(float(f0[0]), hz(HIGH), delta=hz(HIGH) * 0.01)
        _, _, state = guard([{}], state)  # unvoiced
        f0, _, _ = guard([{LOW: 0.7, HIGH: 0.4}], state)
        self.assertAlmostEqual(float(f0[0]), hz(LOW), delta=hz(LOW) * 0.01)


if __name__ == "__main__":
    unittest.main()
