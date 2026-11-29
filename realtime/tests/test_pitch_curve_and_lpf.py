"""Tests for OutputLowPass (13 kHz stopband Chebyshev-II) and contour-split pitch curve."""

import math
import unittest

import numpy as np
import torch

from causalvc.stream import (
    F0_RANGE,
    PITCH_CURVE_LUT_SIZE,
    PITCH_CURVE_RANGE_ST,
    apply_pitch_curve,
    build_pitch_curve_lut,
    sanitize_pitch_curve_points,
    update_pitch_meter,
)
from engine.settings import (
    EngineSettings,
    SettingError,
    coerce_setting,
    load_pitch_curves,
    model_settings_from,
    model_settings_to_save,
    save_pitch_curves,
)
from tools.air_fill import AirFill
from tools.lowpass import OutputLowPass


def _band_db(x, lo, hi, sr=48000):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return 10 * math.log10(spec[(f >= lo) & (f < hi)].mean() + 1e-30)


def _voice_like_noise(seconds, sr=48000, seed=0):
    """Noise whose top bands sit where a real voice's do (EARS median), against 6-9 kHz."""
    n = int(seconds * sr)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    centres = [np.sqrt(a * b) for a, b in zip((9000, 11000, 13000, 16000, 20000), (11000, 13000, 16000, 20000, 24000))]
    db = np.interp(f, [7000] + centres, [0.0, -2.9, -8.6, -14.9, -19.5, -32.8])
    db[f < 2000] = -40.0
    return 0.05 * np.fft.irfft(spec * 10 ** (db / 20), n)


class AirFillTests(unittest.TestCase):
    def run_lpf(self, x, air, block=1920):
        lpf = OutputLowPass(48000, enabled=True, air=air)
        return np.concatenate([lpf.process(x[i : i + block].astype(np.float32)) for i in range(0, len(x), block)])

    def test_air_off_is_the_plain_low_pass(self):
        x = _voice_like_noise(1.0)
        a = self.run_lpf(x, air=False)
        lpf = OutputLowPass(48000, enabled=True, air=False)
        b = np.concatenate([lpf.process(x[i : i + 1920].astype(np.float32)) for i in range(0, len(x), 1920)])
        np.testing.assert_array_equal(a, b)

    def test_air_restores_the_removed_band_to_the_voices_level(self):
        x = _voice_like_noise(6.0)
        plain, filled = self.run_lpf(x, air=False), self.run_lpf(x, air=True)
        tail = slice(3 * 48000, None)  # after the shape has adapted
        for lo, hi in ((11000, 13000), (13000, 16000), (16000, 20000)):
            want = _band_db(x[tail], lo, hi) - _band_db(x[tail], 6000, 9000)
            got = _band_db(filled[tail], lo, hi) - _band_db(filled[tail], 6000, 9000)
            self.assertLess(_band_db(plain[tail], lo, hi) - _band_db(plain[tail], 6000, 9000), want - 15)
            self.assertAlmostEqual(got, want, delta=2.5, msg=f"{lo}-{hi} Hz")
        # Below the low-pass nothing changes
        self.assertAlmostEqual(_band_db(filled[tail], 1000, 6000), _band_db(plain[tail], 1000, 6000), delta=0.3)

    def test_silence_stays_silent(self):
        y = self.run_lpf(np.zeros(48000), air=True)
        self.assertEqual(float(np.abs(y).max()), 0.0)

    def test_learns_a_brighter_voice(self):
        fill = AirFill(48000, OutputLowPass(48000).sos)
        start = fill.shape_db.copy()
        bright = _voice_like_noise(1.0, seed=1)
        bright = bright + 0.5 * np.diff(bright, prepend=0.0)  # tilt up
        for i in range(0, 5 * 48000, 1920):
            fill.observe(np.roll(bright, i)[:1920])
        self.assertTrue(np.all(fill.shape_db[:4] > start[:4]))

    def test_a_new_voice_and_a_reset_start_from_the_typical_shape(self):
        lpf = OutputLowPass(48000, enabled=True, air=True)
        x = _voice_like_noise(2.0, seed=2)
        x = x + 0.5 * np.diff(x, prepend=0.0)
        for i in range(0, len(x) - 1920, 1920):
            lpf.process(x[i : i + 1920].astype(np.float32))
        self.assertFalse(np.allclose(lpf.air.shape_db, lpf.air.default_db))
        lpf.reset_air_shape()
        np.testing.assert_array_equal(lpf.air.shape_db, lpf.air.default_db)
        lpf.reset()
        np.testing.assert_array_equal(lpf.air.shape_db, lpf.air.default_db)

    def test_a_dull_6_to_9_khz_band_teaches_nothing(self):
        """Loud vowels with almost nothing at 6-9 kHz (where v4's mirror would dominate the ratio)."""
        fill = AirFill(48000, OutputLowPass(48000).sos)
        t = np.arange(1920) / 48000
        vowel = 0.3 * np.sin(2 * np.pi * 220 * t) + 1e-5 * np.sin(2 * np.pi * 14000 * t)
        for _ in range(200):
            fill.observe(vowel)
        np.testing.assert_array_equal(fill.shape_db, fill.default_db)

    def test_44k_device_rate(self):
        x = _voice_like_noise(2.0)[: 2 * 44100]
        lpf = OutputLowPass(44100, enabled=True, air=True)
        y = np.concatenate([lpf.process(x[i : i + 1764].astype(np.float32)) for i in range(0, len(x), 1764)])
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(np.isfinite(lpf.air.shape_db).all())


class OutputLowPassTests(unittest.TestCase):
    def test_passband_flat_and_stopband_attenuated(self):
        sr = 48000
        t = np.arange(sr // 2, dtype=np.float64) / sr
        lpf = OutputLowPass(sr, enabled=True)

        # 2 kHz passband sine -> should pass essentially untouched
        sine_2k = np.sin(2.0 * np.pi * 2000.0 * t).astype(np.float32)
        y_2k = np.concatenate([lpf.process(sine_2k[i : i + 480]) for i in range(0, len(sine_2k), 480)])
        self.assertEqual(y_2k.dtype, np.float32)
        rms_in = float(np.sqrt(np.mean(sine_2k[4800:] ** 2)))
        rms_out = float(np.sqrt(np.mean(y_2k[4800:] ** 2)))
        self.assertAlmostEqual(20.0 * math.log10(rms_out / rms_in), 0.0, delta=0.2)

        # 14 kHz stopband sine -> should be attenuated by >= 55 dB
        lpf.reset()
        sine_14k = np.sin(2.0 * np.pi * 14000.0 * t).astype(np.float32)
        y_14k = np.concatenate([lpf.process(sine_14k[i : i + 480]) for i in range(0, len(sine_14k), 480)])
        rms_14k_in = float(np.sqrt(np.mean(sine_14k[4800:] ** 2)))
        rms_14k_out = float(np.sqrt(np.mean(y_14k[4800:] ** 2)))
        atten_db = 20.0 * math.log10(max(rms_14k_out, 1e-12) / rms_14k_in)
        self.assertLess(atten_db, -55.0)

    def test_toggle_crossfades_without_click(self):
        sr = 48000
        lpf = OutputLowPass(sr, enabled=False)
        blk = np.full(480, 0.25, dtype=np.float32)
        y0 = lpf.process(blk)
        np.testing.assert_allclose(y0, blk, atol=1e-6)

        # Enable live: first sample starts at dry (0.25), smoothly fades to wet
        lpf.set_enabled(True)
        y1 = lpf.process(blk)
        self.assertAlmostEqual(float(y1[0]), 0.25, places=4)
        self.assertEqual(y1.dtype, np.float32)

        # Steady state, then disable live: first sample stays continuous
        y2 = lpf.process(blk)
        lpf.set_enabled(False)
        y3 = lpf.process(blk)
        self.assertLess(abs(float(y3[0]) - float(y2[-1])), 0.05)
        y4 = lpf.process(blk)
        np.testing.assert_allclose(y4, blk, atol=1e-6)


class PitchCurveTests(unittest.TestCase):
    def test_off_is_identity(self):
        lut = torch.tensor(build_pitch_curve_lut("off", 0.5), dtype=torch.float32)
        f0 = torch.tensor([0.0, 100.0, 120.0, 180.0, 0.0, 240.0])
        y, _ = apply_pitch_curve(f0, lut, torch.tensor(120.0), torch.tensor(0.0))
        torch.testing.assert_close(y, f0)

    def test_m2f_expands_monotonically_and_asymmetrically(self):
        lut = build_pitch_curve_lut("m2f", 0.65)
        self.assertEqual(len(lut), PITCH_CURVE_LUT_SIZE)
        xs = np.linspace(-PITCH_CURVE_RANGE_ST, PITCH_CURVE_RANGE_ST, PITCH_CURVE_LUT_SIZE)
        ys = xs + np.array(lut)
        # Strictly increasing (monotone)
        self.assertTrue(np.all(np.diff(ys) > 0))
        # Asymmetric: upward lift at +6 st > downward pull magnitude at -6 st
        idx_pos = int(np.argmin(np.abs(xs - 6.0)))
        idx_neg = int(np.argmin(np.abs(xs + 6.0)))
        self.assertGreater(lut[idx_pos], 0.5)
        self.assertLess(lut[idx_neg], -0.2)
        self.assertGreater(abs(lut[idx_pos]), abs(lut[idx_neg]))
        # Large rises never get compressed below input
        self.assertGreater(ys[-1], xs[-1])

    def test_f2m_compresses_monotonically(self):
        lut = build_pitch_curve_lut("f2m", 0.65)
        xs = np.linspace(-PITCH_CURVE_RANGE_ST, PITCH_CURVE_RANGE_ST, PITCH_CURVE_LUT_SIZE)
        ys = xs + np.array(lut)
        self.assertTrue(np.all(np.diff(ys) > 0))
        idx_pos = int(np.argmin(np.abs(xs - 6.0)))
        self.assertLess(lut[idx_pos], -0.5)

    def test_custom_pchip_enforces_monotonicity_and_slope1_outside_range(self):
        # Intentionally non-monotone input points
        pts = sanitize_pitch_curve_points([[-12, -10], [0, 2], [4, 0], [12, 14]])
        for i in range(1, len(pts)):
            self.assertGreaterEqual(pts[i][1], pts[i - 1][1])
        lut = torch.tensor(build_pitch_curve_lut("custom", 1.0, pts), dtype=torch.float32)
        # Extreme pitch well above +18 st should NOT freeze (slope stays 1.0)
        f0 = torch.tensor([480.0, 600.0])  # +24 st and +27.86 st above 120 Hz
        y, _ = apply_pitch_curve(f0, lut, torch.tensor(120.0), torch.tensor(1.0))
        self.assertGreater(float(y[1]), float(y[0]))

    def test_unvoiced_nan_safe_and_streaming_parity(self):
        lut = torch.tensor(build_pitch_curve_lut("m2f", 0.5), dtype=torch.float32)
        piv = torch.tensor(120.0)
        en = torch.tensor(1.0)
        f0 = torch.tensor([0.0, 0.0, 120.0, 140.0, 160.0, 0.0, 110.0, 130.0, 150.0, 170.0])

        full, _ = apply_pitch_curve(f0, lut, piv, en, None)
        self.assertTrue(torch.isfinite(full).all())
        self.assertEqual(float(full[0]), 0.0)
        self.assertEqual(float(full[5]), 0.0)

        # Streaming 2-frame chunks must match single-shot exactly
        state = None
        chunks = []
        for i in range(0, len(f0), 2):
            c, state = apply_pitch_curve(f0[i : i + 2], lut, piv, en, state)
            chunks.append(c)
        streamed = torch.cat(chunks)
        torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-5)

    def test_pitch_meter_helper(self):
        meter = torch.zeros(3)
        update_pitch_meter(meter, torch.tensor([0.0, 100.0, 140.0]), torch.tensor([0.0, 200.0, 280.0]))
        self.assertAlmostEqual(float(meter[0]), 120.0, places=4)
        self.assertAlmostEqual(float(meter[1]), 240.0, places=4)
        # Hold across 5 consecutive 3-frame (30 ms) unvoiced blocks (150 ms total), clear on the 6th
        for _ in range(5):
            update_pitch_meter(meter, torch.zeros(3), torch.zeros(3))
            self.assertAlmostEqual(float(meter[0]), 120.0, places=4)
            self.assertAlmostEqual(float(meter[1]), 240.0, places=4)
        update_pitch_meter(meter, torch.zeros(3), torch.zeros(3))
        self.assertEqual(float(meter[0]), 0.0)
        self.assertEqual(float(meter[1]), 0.0)


class SettingsPersistenceTests(unittest.TestCase):
    def test_coerce_and_roundtrip_new_settings(self):
        self.assertEqual(coerce_setting("pitch_curve_mode", "m2f"), "m2f")
        with self.assertRaises(SettingError):
            coerce_setting("pitch_curve_mode", "invalid")
        self.assertEqual(coerce_setting("pitch_curve_strength", 1.5), 1.0)
        self.assertEqual(coerce_setting("pitch_baseline_hz", 30.0), 50.0)
        self.assertEqual(coerce_setting("output_lpf", False), False)

        s = EngineSettings(
            pitch_curve_mode="custom",
            pitch_curve_strength=0.65,
            pitch_curve_points=[[-12.0, -10.0], [0.0, 1.0], [12.0, 14.0]],
            output_lpf=False,
        )
        saved = model_settings_to_save(s)
        restored = model_settings_from(saved)
        self.assertEqual(restored["pitch_curve_mode"], "custom")
        self.assertAlmostEqual(restored["pitch_curve_strength"], 0.65)
        self.assertEqual(restored["pitch_curve_points"], [[-12.0, -10.0], [0.0, 1.0], [12.0, 14.0]])
        self.assertIs(restored["output_lpf"], False)

    def test_pitch_curve_preset_save_and_load(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pitch_curves.json")
            self.assertEqual(load_pitch_curves(path), {})
            presets = {
                "Soft fem": [[-12.0, -11.0], [0.0, 0.0], [12.0, 14.5]],
                "Calm masc": [[-12.0, -9.0], [0.0, 0.0], [12.0, 8.5]],
            }
            save_pitch_curves(presets, path)
            loaded = load_pitch_curves(path)
            self.assertEqual(list(loaded.keys()), ["Calm masc", "Soft fem"])
            self.assertEqual(loaded["Soft fem"], [[-12.0, -11.0], [0.0, 0.0], [12.0, 14.5]])


if __name__ == "__main__":
    unittest.main()
