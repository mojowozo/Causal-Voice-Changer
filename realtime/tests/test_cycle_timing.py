"""The input's own cycle-to-cycle timing reaches the excitation (causalvc.cycle_marks, Source(rate=...), ADR 0020).

The marks find each vocal-fold cycle as the input arrives and say how much shorter or longer it is than its neighbours;
the excitation holds that rate for each of its own cycles. Steady input gets no wobble, the marks follow the input's
cycles, they decide each cycle within the stream's delay and do not depend on the block size, and without them (or
with a rate of 1) the excitation is exactly what it was.
"""

import os
import unittest
from unittest import mock

import numpy as np
import torch

from causalvc.cycle_marks import FRAME, SR, CycleMarks
from causalvc.decoder.model import Source

D = 3  # the stream's delay in frames (base_delay) for a 10 ms encoder


def vowel(seconds, f0, jitter=0.0, seed=0, noise_db=None):
    """A vowel-like signal: a decaying 700 Hz + 1.9 kHz resonance on each glottal pulse, cycle lengths SR / f0 times
    (1 + jitter * N(0, 1)); f0 may be a function of time (s). Returns the samples and each pulse's position (to a
    fraction of a sample)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    tt = np.arange(int(0.012 * SR)) / SR
    ring = np.exp(-tt * 400) * np.sin(2 * np.pi * 700 * tt) + 0.5 * np.exp(-tt * 600) * np.sin(2 * np.pi * 1900 * tt)
    x, t, pulses = np.zeros(n + ring.size + 2), float(int(0.05 * SR)), []
    while t < n - ring.size:
        i, frac = int(t), t - int(t)
        x[i : i + ring.size] += np.interp(np.arange(ring.size) - frac, np.arange(ring.size), ring, left=0.0)
        pulses.append(t)
        t += SR / (f0(t / SR) if callable(f0) else f0) * (1 + jitter * rng.standard_normal())
    x = 0.1 * x[:n]
    if noise_db is not None:
        x = x + rng.standard_normal(n) * np.sqrt(np.mean(x**2)) * 10 ** (-noise_db / 20)
    return x, np.array(pulses)


class Counting(CycleMarks):
    found = 0

    def _decide(self):
        before = len(self.marks)
        super()._decide()
        self.found += len(self.marks) - before


def marks_for(x, f0_hz, block, voiced_from=0.05, count=False):
    """Run CycleMarks over x as the stream does (pitch for the last block's frames handed over before the next block)
    and return the rate on the input clock (and how many cycles were marked). f0_hz may be a function of time (s)."""
    m = block // FRAME
    t = np.arange(len(x) // FRAME) * FRAME / SR
    f0 = np.where(t >= voiced_from, np.vectorize(f0_hz)(t) if callable(f0_hz) else f0_hz, 0.0)
    cm, out, pend = Counting(look=D * FRAME, behind=D * FRAME), [], None
    for k in range(0, len(x) // block * block, block):
        if pend is not None:
            cm.add_f0(pend, f0[max(pend, 0) : pend + m] if pend + m > 0 else [])
        out.append(cm.push(x[k : k + block]))
        pend = cm.n // FRAME - D - m + 1
    r = np.concatenate(out)
    r = np.concatenate([r[cm.behind :], np.ones(cm.behind)])
    return (r, cm.found) if count else r


def cycle_truth(pulses, n):
    """Per input cycle (pulse to pulse): its 3-cycle mean length over its own length, minus 1."""
    T = np.diff(pulses)
    dev = np.zeros(len(T))
    dev[1:-1] = (T[:-2] + T[1:-1] + T[2:]) / 3 / T[1:-1] - 1
    return T, dev


class CycleMarksTest(unittest.TestCase):
    def test_silence_and_noise_get_no_marks(self):
        rng = np.random.default_rng(1)
        for x in (np.zeros(SR), 0.05 * rng.standard_normal(SR)):
            self.assertTrue(np.all(marks_for(x, 200.0, 960) == 1.0))

    def test_a_steady_voice_gets_no_wobble(self):
        for f0 in (100.0, 220.0):
            x, pulses = vowel(1.5, f0)
            r, found = marks_for(x, f0, 960, count=True)
            self.assertGreater(found, 0.8 * len(pulses), f0)  # it found the cycles...
            self.assertLess(np.abs(r - 1.0).max(), 5e-4, f0)  # ...and they are all the same length

    def test_the_marks_follow_the_input_cycles(self):
        for f0 in (110.0, 220.0):
            x, pulses = vowel(3.0, f0, jitter=0.01, seed=3)
            r = marks_for(x, f0, 960)
            T, dev = cycle_truth(pulses, len(x))
            # each mark runs from half a period before a pulse to half a period after: read it at the pulse
            got = r[pulses[1:-2].astype(int)] - 1
            want = dev[1:-1]
            keep = got != 0
            self.assertGreater(keep.mean(), 0.8, f0)
            self.assertGreater(np.corrcoef(got[keep], want[keep])[0, 1], 0.9, f0)
            self.assertAlmostEqual(np.std(got[keep]) / np.std(want[keep]), 1.0, delta=0.15)

    def test_noisy_input_still_follows_and_adds_little(self):
        x, pulses = vowel(3.0, 160.0, jitter=0.01, seed=4, noise_db=25)
        r = marks_for(x, 160.0, 960)
        T, dev = cycle_truth(pulses, len(x))
        got, want = r[pulses[1:-2].astype(int)] - 1, dev[1:-1]
        keep = got != 0
        self.assertGreater(np.corrcoef(got[keep], want[keep])[0, 1], 0.6)
        steady, _ = vowel(3.0, 160.0, seed=4, noise_db=25)
        self.assertLess(np.std(marks_for(steady, 160.0, 960) - 1), 0.2 * np.std(want))

    def test_a_glide_gets_no_push(self):
        # up to 0.8 octave per second up and down at 84-119 Hz, the pitch of a low voice, where only some cycles can
        # be decided in time: a glide moves every cycle the same way, so marks measured against earlier cycles alone
        # would all lean with it (up to about 0.5 % per cycle here)
        glide = lambda t: 100.0 * 2 ** (0.25 * np.sin(np.pi * t))
        x, pulses = vowel(4.0, glide)
        r = marks_for(x, glide, 960)
        d = r[pulses[2:-3].astype(int)] - 1
        slope = np.gradient(np.log(glide(pulses / SR)))[2:-3]
        keep = d != 0
        self.assertGreater(keep.mean(), 0.3)  # most cycles above ~92 Hz are still decided
        self.assertLess(np.abs(d).max(), 5e-4)  # and none of them leans
        self.assertLess(abs(np.mean(d[keep & (slope > 0)])), 1e-4)
        self.assertLess(abs(np.mean(d[keep & (slope < 0)])), 1e-4)

    def test_block_size_does_not_change_the_marks(self):
        x, _ = vowel(2.0, 180.0, jitter=0.01, seed=5)
        ref = marks_for(x, 180.0, 480)
        n = len(x) // 4800 * 4800 - 4 * D * FRAME
        for block in (960, 1920, 4800):
            got = marks_for(x, 180.0, block)
            # the same once the run has started; a long block may only start it later (its pitch comes a block late)
            a = int(0.05 * SR) + block + 2 * D * FRAME
            np.testing.assert_array_equal(got[a:n], ref[a:n], err_msg=str(block))
            self.assertGreater(np.mean(got[a:n] != 1.0), 0.7)

    def test_big_jumps_are_marker_errors_and_left_alone(self):
        # every 10th cycle 5 % longer: far over MAX_DEV, so those cycles and the ones measured against them keep 1
        rng = np.random.default_rng(6)
        n, t, x = int(1.5 * SR), 2400.0, None
        tt = np.arange(576) / SR
        ring = np.exp(-tt * 400) * np.sin(2 * np.pi * 700 * tt)
        x, k, pulses = np.zeros(n + 600), 0, []
        while t < n:
            x[int(t) : int(t) + ring.size] += ring
            pulses.append(t)
            t += 240.0 * (1.05 if k % 10 == 9 else 1.0)
            k += 1
        r = marks_for(0.1 * x[:n] + 1e-5 * rng.standard_normal(n), 200.0, 960)
        self.assertLess(np.abs(r - 1).max(), 4e-3)  # neither the long cycles nor their neighbours take it (1.7 % without SPREAD)
        self.assertGreater(np.mean(r[int(pulses[5]) : int(pulses[-5])] == 1.0), 0.15)

    def test_copy_keeps_the_input_history_and_this_streams_timing(self):
        x, _ = vowel(1.0, 200.0, jitter=0.01, seed=7)
        a = CycleMarks(look=3 * FRAME, behind=3 * FRAME)
        for k in range(0, SR // 2, 960):
            a.push(x[k : k + 960])
        b = CycleMarks(look=3 * FRAME, behind=4 * FRAME)
        b.copy_from(a)
        self.assertEqual((b.n, b.look, b.behind), (a.n, a.look, 4 * FRAME))
        np.testing.assert_array_equal(b.y, a.y)
        b.push(x[SR // 2 : SR // 2 + 960])
        self.assertEqual(a.n, SR // 2 // 960 * 960)  # the original is untouched


class HeldRateTest(unittest.TestCase):
    """Source(rate=...): each output cycle keeps the rate at the sample it starts on; nothing else changes."""

    def setUp(self):
        self.src = Source(harmonics=8, glide="next").eval()
        n = 200 * FRAME
        self.inc = torch.from_numpy(160 * (1 + 0.03 * np.sin(np.arange(n) / FRAME / 15)) / SR)[None]  # float64
        rng = np.random.default_rng(0)
        rate = np.ones(n)
        for p in range(0, n, 293):  # input cycles that do not line up with the output's
            rate[p : p + 293] = 1 + 0.01 * rng.standard_normal()
        self.rate = torch.from_numpy(rate).float()[None]

    def held(self, frames):
        """The held rate over the whole stretch, computed `frames` frames per call with the phase and rate carried."""
        p0, h, out = torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64), []
        for a in range(0, self.inc.shape[1], frames * FRAME):
            inc, rate = self.inc[:, a : a + frames * FRAME], self.rate[:, a : a + frames * FRAME]
            r = self.src._held_rate(inc, p0, rate, h)
            p0, h = (p0 + (inc * r).sum(1)) % 1.0, self.src.last_rate
            out.append(r)
        return torch.cat(out, 1)[0].numpy()

    def test_a_rate_of_one_changes_nothing(self):
        f = (self.inc[:, ::FRAME][:, :20] * SR).float()
        a = self.src(f, torch.zeros(1, dtype=torch.float64))
        torch.manual_seed(0)
        a = self.src(f, torch.zeros(1, dtype=torch.float64))
        torch.manual_seed(0)
        b = self.src(f, torch.zeros(1, dtype=torch.float64), rate=torch.ones(1, 20 * FRAME), rate_held=torch.ones(1, dtype=torch.float64))
        torch.manual_seed(0)
        c = self.src(f, torch.zeros(1, dtype=torch.float64))
        torch.testing.assert_close(a, c, rtol=0, atol=0)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_each_output_cycle_keeps_one_rate(self):
        h = self.held(1)
        phase = np.cumsum(self.inc[0].numpy() * h)
        w = np.nonzero(np.diff(np.floor(phase)) > 0)[0] + 1  # each output cycle's first sample
        off = sum(np.sum(h[a:b] != h[a]) for a, b in zip(w[:-1], w[1:]))
        self.assertLess(off / (w[-1] - w[0]), 0.01)  # at most a sliver of a cycle on its neighbour's rate
        self.assertGreater(np.mean(h[w[1:-1]] == self.rate[0, w[1:-1]].double().numpy()), 0.98)

    def test_block_length_does_not_matter(self):
        ref = self.held(1)
        for frames in (2, 7, 200):
            np.testing.assert_allclose(self.held(frames), ref, rtol=0, atol=1e-12, err_msg=str(frames))


def _voice():
    try:
        from test_causalvc_backend import find_voice
    except ImportError:
        from tests.test_causalvc_backend import find_voice
    return find_voice()


@unittest.skipUnless(torch.cuda.is_available() and _voice(), "needs CUDA and a CausalVC voice")
class StreamTest(unittest.TestCase):
    """Through a voice's stream: the marks reach the excitation, a recorded graph replays them, and the test switch
    (CAUSALVC_CYCLE_TIMING=0) leaves the stream as it was."""

    def convert(self, graphs, env=None, seconds=2.0):
        from infer import causalvc_backend

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        with mock.patch.dict(os.environ, env or {}):
            voice = causalvc_backend.CausalVC(0.0, str(_voice().model_path), device, cuda_graphs=graphs)
        block = 960
        voice.warm(block)
        if not graphs:  # the graph runtime starts from four seconds of silence: give this one the same start
            voice.vc.prepare(block)
            for _ in range(13):
                voice.vc.process(torch.zeros(32 * 480, device=device))
            for _ in range(3):
                voice.vc.process(torch.zeros(block, device=device))
        self.assertEqual(voice.uses_cuda_graph, graphs)
        x, _ = vowel(seconds, 200.0, jitter=0.01, seed=8)
        x = torch.from_numpy(x).float().to(device)
        rates, cr = [], getattr(voice.vc, "_cycle_rate", None)
        if cr is not None:
            def spy(block_):
                r = cr(block_)
                rates.append(r.clone())
                return r
            voice.vc._cycle_rate = spy
        torch.manual_seed(0)
        out = torch.cat([voice.process(x[i : i + block]) for i in range(0, x.shape[0] - block + 1, block)]).cpu()
        return out, (torch.cat(rates) if rates else None), voice.vc

    def test_the_marks_reach_the_excitation_and_a_graph_replays_them(self):
        a, ra, vc = self.convert(True)
        b, rb, _ = self.convert(False)
        self.assertIsNotNone(vc.marks)
        self.assertGreater(float((ra != 1).float().mean()), 0.5)  # the vowel's cycles were marked
        torch.testing.assert_close(ra, rb, rtol=0, atol=0)
        self.assertLess(float((a - b).pow(2).mean().sqrt()), 1e-3 * float(b.pow(2).mean().sqrt()))
        self.assertNotEqual(float(vc.rate_held[0]), 1.0)  # the excitation held a marked rate

    def test_the_test_switch_turns_them_off(self):
        off, r_off, vc = self.convert(False, {"CAUSALVC_CYCLE_TIMING": "0"}, seconds=1.0)
        self.assertIsNone(vc.marks)
        self.assertIsNone(r_off)
        on, _, _ = self.convert(False, seconds=1.0)
        self.assertGreater(float((on - off).abs().max()), 1e-3)  # the marks change the sound...
        silent_on = self.convert_silence({})
        silent_off = self.convert_silence({"CAUSALVC_CYCLE_TIMING": "0"})
        torch.testing.assert_close(silent_on, silent_off, rtol=0, atol=0)  # ...and nothing where there are none

    def convert_silence(self, env):
        from infer import causalvc_backend

        device = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
        with mock.patch.dict(os.environ, env):
            voice = causalvc_backend.CausalVC(0.0, str(_voice().model_path), device, cuda_graphs=False)
        voice.warm(960)
        torch.manual_seed(0)
        x = 1e-3 * torch.randn(SR // 2, generator=torch.Generator().manual_seed(1)).to(device)
        torch.manual_seed(0)
        return torch.cat([voice.process(x[i : i + 960]) for i in range(0, x.shape[0], 960)]).cpu()


if __name__ == "__main__":
    unittest.main()
