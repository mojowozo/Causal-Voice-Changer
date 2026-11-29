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
from tools.lowpass import OutputLowPass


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
