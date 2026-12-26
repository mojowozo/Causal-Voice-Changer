"""causalvc.as_app: files converted through the live engine with the app's own settings."""

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from causalvc import as_app
from engine.settings import EngineSettings
from tests.test_causalvc_backend import find_voice


class AsAppTest(unittest.TestCase):
    def test_the_defaults_are_the_apps(self):
        s = EngineSettings()
        self.assertEqual((as_app.LOOK_BACK, as_app.VOWEL_SMOOTHING, as_app.CREAK_REPAIR),
                         (s.content_look_back, s.vowel_smoothing, s.creak_repair))

    def test_only_a_voice_with_the_wide_filter_is_changed(self):
        calls = []
        for keep, taps in ((5300, 0), (5000, 128), (0, 0)):
            dec = types.SimpleNamespace(aa_ups_keep_hz=keep, aa_ups_taps=taps, set_ups_filter=lambda *a, k=keep: calls.append((k, a)))
            as_app.use_app_filter(types.SimpleNamespace(dec=dec, reset=lambda: None))
        self.assertEqual(calls, [(5300, (5000, 128))])

    @unittest.skipUnless(torch.cuda.is_available() and find_voice() is not None, "needs a GPU and an installed voice")
    def test_it_is_set_up_like_the_apps_backend_and_keeps_time(self):
        from infer.causalvc_backend import CausalVC

        device = f"cuda:{torch.cuda.device_count() - 1}"
        path, s = find_voice().model_path, EngineSettings()
        mine = as_app.AsApp(path, device)
        app = CausalVC(0, path, device, vowel_smoothing=s.vowel_smoothing, content_look_back=s.content_look_back, creak_repair=s.creak_repair)
        for name in ("look_back", "hidden_gate", "creak_repair"):
            self.assertEqual(float(getattr(mine.vc, name)), float(getattr(app.vc, name)), name)
        self.assertEqual((mine.vc.dec.aa_ups_keep_hz, mine.vc.dec.aa_ups_taps), (app.vc.dec.aa_ups_keep_hz, app.vc.dec.aa_ups_taps))
        t = torch.arange(48000 + 123) / 48000  # an odd length: 0.3 s of silence, then a 150 Hz buzz
        x = sum(torch.sin(2 * torch.pi * 150 * k * t) / k for k in range(1, 20)) * 0.05 * (t > 0.3)
        y = mine.convert(x).cpu()
        self.assertEqual(y.shape, x.shape)
        level = y[: 100 * 480].view(-1, 480).pow(2).mean(1).sqrt()
        start = int((level > 0.3 * level[60:90].median()).nonzero()[0])
        self.assertLessEqual(abs(start - 30), 4)  # in step with the input, not a delay late


if __name__ == "__main__":
    unittest.main()
