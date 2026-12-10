import unittest

import numpy as np

from tools.formant import DELAY_SECONDS, HOP, OVERLAP, SAMPLE_RATE, FormantShifter

DELAY = round(DELAY_SECONDS * SAMPLE_RATE)


def formant_vowel(seconds=0.5, f0=150.0, f1=600.0, f2=1800.0):
    """Harmonic voice-like signal with two smooth Gaussian formant peaks at f1 and f2."""
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    audio = np.zeros(n, dtype=np.float64)
    k = 1
    while k * f0 < 8000.0:
        f = k * f0
        env = (
            1.0 * np.exp(-0.5 * ((f - f1) / 140.0) ** 2)
            + 0.7 * np.exp(-0.5 * ((f - f2) / 220.0) ** 2)
            + 0.05
        )
        audio += env * np.sin(2.0 * np.pi * f * t)
        k += 1
    audio /= np.max(np.abs(audio)) + 1e-12
    return (0.25 * audio).astype(np.float32)


def stream(audio, shift_st, block=960):
    shifter = FormantShifter(shift_st)
    return np.concatenate([shifter.process(audio[i : i + block]) for i in range(0, len(audio), block)])


def spectral_centroid(audio, lo_hz=200.0, hi_hz=5000.0):
    spec = np.abs(np.fft.rfft(audio.astype(np.float64) * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / SAMPLE_RATE)
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    mag = spec[mask]
    return float(np.sum(freqs[mask] * mag) / (np.sum(mag) + 1e-12))


class FormantShifterTest(unittest.TestCase):
    def test_zero_shift_is_exact_delayed_passthrough(self):
        audio = formant_vowel(0.4)
        out = stream(audio, 0.0)
        self.assertEqual(DELAY, OVERLAP)
        np.testing.assert_allclose(out[DELAY:], audio[:-DELAY], atol=1e-6)
        np.testing.assert_array_equal(out[:DELAY], 0.0)

    def test_positive_and_negative_shift_move_formant_centroid(self):
        audio = formant_vowel(0.5, f0=150.0, f1=600.0, f2=1800.0)
        dry = stream(audio, 0.0)[DELAY + 4800 :]
        up = stream(audio, +3.0)[DELAY + 4800 :]
        down = stream(audio, -3.0)[DELAY + 4800 :]

        c_dry = spectral_centroid(dry)
        c_up = spectral_centroid(up)
        c_down = spectral_centroid(down)
        self.assertGreater(c_up, c_dry + 80.0)
        self.assertLess(c_down, c_dry - 80.0)

    def test_block_size_does_not_change_output(self):
        audio = formant_vowel(0.4)
        ref = stream(audio, +2.0, block=960)
        np.testing.assert_allclose(ref, stream(audio, +2.0, block=480), atol=1e-6)
        np.testing.assert_allclose(ref, stream(audio, +2.0, block=1920), atol=1e-6)
        np.testing.assert_allclose(ref, stream(audio, +2.0, block=HOP), atol=1e-6)

    def test_silence_stays_silent(self):
        zeros = np.zeros(960 * 5, dtype=np.float32)
        out = stream(zeros, +3.0)
        np.testing.assert_array_equal(out, 0.0)

    def test_live_shift_update_stays_finite_and_bounded(self):
        audio = formant_vowel(0.4)
        shifter = FormantShifter(0.0)
        chunks = []
        for idx, start in enumerate(range(0, len(audio), 960)):
            if idx == 3:
                shifter.set_shift(+2.5)
            elif idx == 8:
                shifter.set_shift(-2.5)
            chunks.append(shifter.process(audio[start : start + 960]))
        out = np.concatenate(chunks)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLess(float(np.max(np.abs(out))), 1.5)

    def test_blocks_must_be_whole_hops(self):
        with self.assertRaises(ValueError):
            FormantShifter(1.0).process(np.zeros(HOP + 1, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
