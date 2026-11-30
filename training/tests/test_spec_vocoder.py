"""The Wavehax-style spectrogram vocoder (Decoder(vocoder="spec")): exact overlap-add, causality, and
that a v4-shaped front end carries over to it."""
import unittest

import torch

from causalvc.decoder.model import FRAME, Decoder, SpecVocoder
from causalvc.decoder.train import vocoder_arch_changed

CFG = dict(dim=64, channels=64, blocks=2, bands=4, exc="bandlimit", glide="next", expressive=True)


class SpecVocoderTest(unittest.TestCase):
    def test_analysis_then_synthesis_gives_the_signal_back(self):
        torch.manual_seed(0)
        sv = SpecVocoder(2, 16, 8)  # 48 kHz: hop FRAME
        x = torch.randn(2, 2, 30 * FRAME)
        X = sv.analyse(x)
        self.assertEqual(tuple(X.shape), (2, 4, 30, sv.bins))
        for c in range(2):
            y = sv.synthesise(torch.complex(X[:, c], X[:, 2 + c]))[:, FRAME:]
            self.assertLess(float((y[:, : 29 * FRAME] - x[:, c, : 29 * FRAME]).abs().max()), 1e-5)

    def test_output_hop_depends_on_its_own_frame_and_the_next_only(self):
        torch.manual_seed(0)
        dec = Decoder(3, vocoder="spec", spec_ch=16, spec_blocks=2, **CFG).eval()
        T = 20
        h, g = torch.randn(1, 64, T), torch.randn(1, dec.speaker.embedding_dim)
        f0 = torch.full((1, T), 200.0)
        exc, reg = dec.source(f0), dec.register_vec(f0)
        with torch.no_grad():
            torch.manual_seed(1)
            a = dec.generate(h, g, exc, reg)
            h2 = h.clone()
            h2[..., 12:] += 1.0
            torch.manual_seed(1)
            b = dec.generate(h2, g, exc, reg)
        self.assertEqual(tuple(a.shape), (1, 1, T * FRAME))
        changed = (a - b).abs().flatten().gt(1e-7).nonzero()
        self.assertEqual(int(changed[0]) // FRAME, 11)  # frame 12's window starts in hop 11; nothing earlier moves

    def test_lower_working_rates_keep_the_10_ms_hop_and_48_khz_output(self):
        torch.manual_seed(0)
        for sr in (24000, 32000):
            dec = Decoder(3, vocoder="spec", spec_ch=16, spec_blocks=2, spec_sr=sr, **CFG).eval()
            self.assertEqual((dec.spec.hop, dec.spec.bins), (sr // 100, sr // 100 + 1))
            T = 20
            h, g = torch.randn(1, 64, T), torch.randn(1, dec.speaker.embedding_dim)
            f0 = torch.full((1, T), 200.0)
            exc, reg = dec.source(f0), dec.register_vec(f0)
            with torch.no_grad():
                torch.manual_seed(1)
                a = dec.generate(h, g, exc, reg)
                h2 = h.clone()
                h2[..., 12:] += 1.0
                torch.manual_seed(1)
                b = dec.generate(h2, g, exc, reg)
            self.assertEqual(tuple(a.shape), (1, 1, T * FRAME))
            first = int((a - b).abs().flatten().gt(1e-7).nonzero()[0])
            # frame 12's window starts at hop 11; the resampler's sinc reaches back well under 1 ms more
            self.assertGreater(first, 11 * FRAME - 48)
            spec = torch.fft.rfft(a[0, 0, 2 * FRAME : 18 * FRAME] * torch.hann_window(16 * FRAME)).abs()
            hz = torch.fft.rfftfreq(16 * FRAME, 1 / 48000)
            self.assertLess(float(spec[hz > 1.15 * sr / 2].max() / spec.max()), 3e-3)  # Kaiser transition: ~15 % past Nyquist

    def test_history_and_one_more_frame_give_the_crop_a_stream_would_make(self):
        """What training does: a crop with the hop before it (frame lo's window) and one frame after it
        (the crop's last hop) equals the same hops of a longer run."""
        torch.manual_seed(0)
        dec = Decoder(3, vocoder="spec", spec_ch=16, spec_blocks=2, **CFG).eval()
        for blk in dec.spec.blocks:  # no time context, so only the window and the noise matter here
            blk.dw.weight.data[:, :, :-1] = 0
        T, lo, hi = 20, 6, 14
        h, g = torch.randn(1, 64, T), torch.randn(1, dec.speaker.embedding_dim)
        f0 = torch.full((1, T), 200.0)
        exc, reg = dec.source(f0), dec.register_vec(f0)
        sv = dec.spec
        noise = torch.randn(1, 1, T * FRAME) * sv.NOISE
        sv.with_noise = lambda e: torch.cat([e, noise[..., -e.shape[-1]:] if e.shape[-1] < T * FRAME else noise], 1)
        with torch.no_grad():
            full = dec.generate(h, g, exc, reg)
            sv.with_noise = lambda e: torch.cat([e, noise[..., (lo - 1) * FRAME : (hi + 1) * FRAME]], 1)
            crop = dec.generate(h[..., lo : hi + 1], g, exc[..., (lo - 1) * FRAME : (hi + 1) * FRAME], reg[:, lo : hi + 1], hist=True)
        crop = crop[..., : (hi - lo) * FRAME]
        self.assertLess(float((crop - full[..., lo * FRAME : hi * FRAME]).abs().max()), 1e-5)

    def test_lifter_limits_each_filter_to_its_length(self):
        sv = SpecVocoder(2, 16, 8, lifter_ms=5.0)
        lw = sv.lifter
        self.assertEqual(float(lw[0]), 1.0)
        self.assertEqual(float(lw[240:-240].abs().max()), 0.0)  # 5 ms at 48 kHz
        self.assertTrue(torch.equal(lw[1:], lw[1:].flip(0)))  # same reach before and after

    def test_min_phase_rings_only_after_the_pulse_and_keeps_the_magnitude(self):
        torch.manual_seed(0)
        sv = SpecVocoder(2, 16, 8, sr=32000, lifter_ms=5.0, minphase_ms=8.0)
        # A smooth, symmetric (zero-phase) filter: a resonance at 1 kHz.
        f = torch.fft.rfftfreq(sv.win, 1 / sv.sr)
        mag = 0.2 + torch.exp(-(((f - 1000.0) / 300.0) ** 2))
        gain = torch.complex(mag, torch.zeros_like(mag))[None, None, :, None].expand(1, 3, -1, 2)
        mp = sv.min_phase(gain)
        ir = torch.fft.irfft(mp, n=sv.win, dim=2)[0, 0, :, 0]
        before = float(ir[sv.win // 2 :].pow(2).sum() / ir.pow(2).sum())
        self.assertLess(before, 1e-6)
        err = (mp.abs()[0, 0, :, 0] / mag).log().abs()
        self.assertLess(float(err[(f > 200) & (f < 14000)].max()), 0.25)  # within about 2 dB

    def test_causal_filters_ring_only_after_the_pulse_and_keep_their_sign(self):
        torch.manual_seed(0)
        sv = SpecVocoder(2, 16, 8, sr=32000, causal_ms=8.0)
        ir = torch.randn(1, 3, sv.win, 2)
        ir[..., 0, 0] = -2.0  # a channel with negative polarity
        out = torch.fft.irfft(sv.causal(torch.fft.rfft(ir, dim=2)), n=sv.win, dim=2)
        self.assertLess(float(out[:, :, sv.win // 2 :].abs().max()), 1e-5)  # nothing before the pulse
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), -2.0, places=4)  # the sign is kept
        late = int(8.0 * sv.sr / 1000) + 1
        self.assertLess(float(out[:, :, late : sv.win // 2].abs().max()), 1e-5)  # nor past 8 ms

    def test_min_phase_is_off_by_default(self):
        sv = SpecVocoder(2, 16, 8, lifter_ms=5.0)
        self.assertIsNone(sv.mp_taper)

    def test_noise_gain_is_a_magnitude(self):
        """The noise channel (last) takes a real, non-negative gain: a sign flip between frames would cancel."""
        torch.manual_seed(0)
        sv = SpecVocoder(3, 16, 8, ch=16, blocks=1)
        X = sv.analyse(sv.with_noise(torch.randn(1, 3, 10 * FRAME)))
        h, g = torch.randn(1, 16, 10), torch.randn(1, 8)
        outs = []
        for sign in (1.0, -1.0):
            with torch.no_grad():
                sv.out.weight.zero_(), sv.out.bias.zero_()
                sv.out.bias[sv.n_exc - 1] = sign  # only the noise gain's raw output is set
                outs.append(sv.spectrum(X, h, g, None))
        self.assertGreater(float(outs[0].abs().max()), 0.0)
        self.assertLess(float((outs[0] - outs[1]).abs().max()), 1e-6)

    def test_lower_rate_takes_a_sliced_excitation(self):
        """The decoder drops the F0 channel by slicing, which leaves the excitation non-contiguous."""
        sv = SpecVocoder(3, 16, 8, ch=16, blocks=1, sr=32000)
        e = torch.randn(2, 4, 10 * FRAME)[:, :-1]
        self.assertFalse(e.is_contiguous())
        self.assertEqual(tuple(sv(torch.randn(2, 16, 10), torch.randn(2, 8), e).shape), (2, 1, 10 * FRAME))

    def test_front_end_carries_over_from_a_time_domain_decoder(self):
        old = Decoder(3, **CFG)
        new_cfg = {**CFG, "vocoder": "spec", "spec_ch": 16, "spec_blocks": 2}
        self.assertTrue(vocoder_arch_changed(CFG, new_cfg))
        new = Decoder(3, **new_cfg)
        shared = set(old.state_dict()) & set(new.state_dict())
        for key in ("speaker.weight", "content.weight", "blocks.0.mix.weight"):
            if key in old.state_dict():
                self.assertIn(key, shared)
        self.assertFalse(any(k.startswith(("ups.", "res.", "post.")) for k in new.state_dict()))
        self.assertTrue(any(k.startswith("spec.") for k in new.state_dict()))

    def test_trains_one_step_without_error(self):
        torch.manual_seed(0)
        dec = Decoder(3, vocoder="spec", spec_ch=16, spec_blocks=2, **CFG).train()
        T = 8
        h = torch.randn(2, 64, T, requires_grad=True)
        f0 = torch.full((2, T), 150.0)
        y = dec.generate(h, torch.randn(2, dec.speaker.embedding_dim), dec.source(f0), dec.register_vec(f0))
        y.pow(2).mean().backward()
        self.assertIsNotNone(dec.spec.out.weight.grad)
        self.assertGreater(float(h.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
