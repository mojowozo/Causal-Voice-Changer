"""Training speed-ups: the 48 kHz audio copies for voice builds, the batched L2-SP gradient and the noise bursts."""

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from causalvc.augment import add_noise
from causalvc.decoder.train import Crops, add_anchor_grad, cache_audio_48k, write_48k_mono


def tone(sr: int, seconds: float, channels: int = 1) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    x = 0.4 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 0.7 * t) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    return np.stack([x, -0.5 * x], 1)[:, :channels].astype(np.float32)


class AudioCopyTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_chunked_conversion_matches_resampling_the_whole_file(self):
        for sr, fmt, channels in ((44100, "WAV", 2), (22050, "FLAC", 1), (48000, "FLAC", 1), (16000, "WAV", 1)):
            src = self.dir / f"in{sr}.{fmt.lower()}"
            sf.write(src, tone(sr, 3.3, channels), sr, format=fmt, subtype="PCM_16")
            dst = self.dir / f"out{sr}.wav"
            n = write_48k_mono(str(src), dst, chunk_s=0.4)  # many chunks, and a short last one
            got, got_sr = sf.read(dst, dtype="float32")
            x = torch.from_numpy(sf.read(src, dtype="float32", always_2d=True)[0][:, 0])
            want = (x if sr == 48000 else torchaudio.functional.resample(x, sr, 48000)).numpy()
            self.assertEqual((got_sr, n, len(got)), (48000, len(want), len(want)), (sr, fmt))
            self.assertLess(float(np.abs(got - want).max()), 1e-5, (sr, fmt))
            self.assertFalse(any(p.name.endswith(".part") for p in self.dir.iterdir()))

    def test_only_files_that_are_not_48k_wav_are_copied_and_copies_are_reused(self):
        ok, mp = self.dir / "ok.wav", self.dir / "other.wav"
        sf.write(ok, tone(48000, 1.0), 48000, subtype="PCM_16")
        sf.write(mp, tone(44100, 1.0), 44100, subtype="PCM_16")
        cache = self.dir / "audio48"
        copies = cache_audio_48k([str(ok), str(mp)], cache)
        self.assertEqual(list(copies), [str(mp)])
        first = Path(copies[str(mp)])
        made = first.stat().st_mtime_ns
        self.assertEqual(cache_audio_48k([str(mp)], cache)[str(mp)], str(first))
        self.assertEqual(first.stat().st_mtime_ns, made)  # reused, not rewritten
        time.sleep(0.01)
        sf.write(mp, tone(44100, 1.5), 44100, subtype="PCM_16")  # an edited file gets a new copy
        os.utime(mp, ns=(made + 10**9, made + 10**9))
        self.assertNotEqual(cache_audio_48k([str(mp)], cache)[str(mp)], str(first))

    def test_voice_build_crops_read_the_copy(self):
        src = self.dir / "voice.flac"
        sf.write(src, tone(44100, 3.0), 44100, format="FLAC", subtype="PCM_16")
        crops = Crops({"v": [str(src)]}, 1.0, 4, only=["v"], audio_cache=self.dir / "audio48")
        self.assertIn(str(src), crops.read)
        self.assertEqual(sf.info(crops.read[str(src)]).samplerate, 48000)
        wav, s = crops[0]
        self.assertEqual((wav.shape, s), ((48000,), 0))
        self.assertEqual(Crops({"v": [str(src)]}, 1.0, 4).read, {})  # base training: no copies


class AnchorGradTest(unittest.TestCase):
    def test_batched_gradient_equals_the_autograd_penalty(self):
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(5, 3)), torch.nn.Parameter(torch.randn(7)), torch.nn.Parameter(torch.randn(2, 2))]
        refs = [p.detach() + 0.1 * torch.randn_like(p) for p in params]
        numel, weight = sum(p.numel() for p in params), 25.0
        task = [torch.randn_like(p) for p in params]

        for p, g in zip(params[:2], task[:2]):  # the last one got no task gradient this step
            p.grad = g.clone()
        reg = add_anchor_grad(params, refs, weight, numel)
        batched = [p.grad.clone() for p in params]

        for p in params:
            p.grad = None
        loss = sum((p * g).sum() for p, g in zip(params[:2], task[:2]))
        penalty = sum((p - r).pow(2).sum() for p, r in zip(params, refs)) / numel
        (loss + weight * penalty).backward()
        for a, b in zip(batched, (p.grad for p in params)):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(reg, penalty.detach())


class NoiseBurstTest(unittest.TestCase):
    def test_bursts_stay_bounded_and_the_target_clean(self):
        torch.manual_seed(1)
        wav = 0.3 * torch.randn(6, 48000)
        inp, target = add_noise(wav, share=1.0, silent=0.0)
        self.assertEqual(inp.shape, wav.shape)
        self.assertTrue(torch.isfinite(inp).all())
        self.assertLessEqual(float(inp.abs().max()), 1.0)
        torch.testing.assert_close(target, wav)
        self.assertGreater(float((inp - wav).abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
