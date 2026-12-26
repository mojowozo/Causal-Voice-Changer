"""Whole files through the app's own engine with the app's settings, to judge how a voice sounds live.

    vc = AsApp("Voice.cvc")
    y = vc.convert(wav48, semitones=10)  # as long as the input and in step with it

`causalvc.infer.CausalVC` is not that: it reads pitch from RMVPE over the whole file and leaves out the tighter upsampler
filter with its "s" filter, the shorter content look-back, vowel smoothing and creak repair. A voice's 5-6.5 kHz can come
out 4-5 dB too bright there. Blocks are 100 ms instead of the app's 10 for speed; the output is the same but for the
breath noise's random draw. Left out: the app's 45 Hz high-pass, noise gate, voice index, output gain and limiter.
"""

from __future__ import annotations

import torch

from causalvc.decoder.filters import tighter_ups_filter
from causalvc.decoder.model import FRAME

LOOK_BACK = 0.5  # the app's content_look_back; a test keeps these three equal to the app's defaults
VOWEL_SMOOTHING = True
CREAK_REPAIR = True


def use_app_filter(vc) -> None:
    """Give a v4.5 voice the app's tighter filter on the 6 -> 24 kHz upsampler, so a high voice's lowest harmonics don't
    mirror into 5.2-5.7 kHz (ADR 0002). It isn't stored in the voice, whose weights load as they are."""
    dec = getattr(vc, "dec", None)
    if dec is None or not hasattr(dec, "set_ups_filter"):
        return
    tighter = tighter_ups_filter(getattr(dec, "aa_ups_keep_hz", 0), getattr(dec, "aa_ups_taps", 0))
    if tighter:
        dec.set_ups_filter(*tighter)
        vc.reset()


def use_app_defaults(vc) -> None:
    """Set a fresh streaming engine up as the app does. The classic runtime has only the filter."""
    use_app_filter(vc)
    for name, value in (("set_look_back", LOOK_BACK), ("set_hidden_gate", VOWEL_SMOOTHING), ("set_creak_repair", CREAK_REPAIR)):
        if hasattr(vc, name):
            getattr(vc, name)(value)


class AsApp:
    def __init__(self, voice, device: str = "cuda:0", denoise: bool = False, block: int = 10):
        """`voice`: a .cvc or a voice description. `denoise`: RNNoise as in the app, beside the raw mic where the voice's
        lookahead allows. `block`: frames of 10 ms per step."""
        from causalvc.fast import streaming
        from causalvc.voice import load

        spec = load(voice)
        self.vc = streaming(spec["decoder"], spec["pitch"], device, spec["encoder"], graphs=device.startswith("cuda"))
        self.speaker, self.device, self.denoise, self.n = spec["speaker"], device, denoise, block * FRAME
        use_app_defaults(self.vc)
        self.vc.set_voice(self.speaker, 0.0)
        if hasattr(self.vc, "capture"):
            self.vc.prewarm(self.n)
            self.vc.capture(self.n)

    @torch.inference_mode()
    def convert(self, wav48: torch.Tensor, semitones: float = 0.0, seed: int | None = 0) -> torch.Tensor:
        """Mono [N] at 48 kHz -> the same length, with the engine's delay taken off."""
        from causalvc.stream import DELAY

        if seed is not None:
            torch.manual_seed(seed)
        x = wav48.detach().float().to(self.device)
        size, late = x.shape[0], getattr(self.vc, "delay", DELAY) * FRAME
        shift = getattr(self.vc, "clean_shift", 0) if self.denoise else 0
        if self.denoise and not shift:
            late += 2 * FRAME  # RNNoise's own delay, which the voice's lookahead otherwise takes up
        x = torch.nn.functional.pad(x, (0, late + (-(size + late)) % self.n))
        clean = None
        if self.denoise:
            from causalvc.rnnoise import RNNoise

            clean = torch.from_numpy(RNNoise().process(x.cpu().numpy())).to(self.device)
            if not shift:
                x, clean = clean, None
        self.vc.set_voice(self.speaker, float(semitones))
        self.vc.reset()
        out = []
        for i in range(0, x.shape[0], self.n):
            kw = {} if clean is None else {"clean": clean[i : i + self.n]}
            out.append(self.vc.process(x[i : i + self.n], **kw).float())
        return torch.cat(out)[late : late + size]
