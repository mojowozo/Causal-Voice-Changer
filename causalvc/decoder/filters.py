"""Which decoders get a tighter upsampler filter than the one they were built with (no torch, so the voice library
can compare voices without loading it)."""

from __future__ import annotations

#: Bases whose widened upsampler filter lets mirror images through, by aa_ups_keep_hz (without aa_ups_taps), and the
#: tighter filter (keep Hz, taps) used instead: v4.5's 5300 / 64 taps passes the images of a high voice's lowest
#: harmonics at 5.2-5.7 kHz (6000 - k * f0); 5000 / 128 blocks them from 5.4 kHz (ADR 0002). The realtime app applies
#: it when loading such a voice, voice builds on such a base train with it, and merging treats the two as the same.
TIGHTER_UPS_FILTER = {5300: (5000, 128)}


def tighter_ups_filter(keep_hz: int, taps: int = 0) -> tuple[int, int] | None:
    """The (keep Hz, taps) to use instead of a decoder's own widened-upsampler filter, or None to keep it."""
    return None if taps else TIGHTER_UPS_FILTER.get(int(keep_hz or 0))


def effective_cfg(cfg: dict | None) -> dict | None:
    """A decoder cfg with the filter it actually runs with (the tighter one where that applies)."""
    if not isinstance(cfg, dict):
        return cfg
    tighter = tighter_ups_filter(cfg.get("aa_ups_keep_hz") or 0, cfg.get("aa_ups_taps") or 0)
    return {**cfg, "aa_ups_keep_hz": tighter[0], "aa_ups_taps": tighter[1]} if tighter else cfg
