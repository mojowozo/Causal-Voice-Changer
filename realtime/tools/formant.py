"""Streaming formant shifter via WOLA cepstral spectral-envelope warping.

Shifts the vocal-tract resonances (formants) of converted speech in semitones
without changing pitch (F0). Each 20 ms overlapping Hann frame (5 ms hop, 4x
overlap at 48 kHz) separates the smooth spectral envelope from pitch harmonics
via a raised-cosine real-cepstrum lifter, warps the envelope frequency axis by
2^(shift / 12), and applies the clamped gain ratio to the spectrum while
preserving frame RMS energy.

Algorithmic latency is N_FFT - HOP = 720 samples (15 ms at 48 kHz). When the
shift is 0, the engine bypasses the processor entirely (0 ms added delay).
"""

import math

import numpy as np

SAMPLE_RATE = 48000
N_FFT = 960  # 20 ms at 48 kHz (exact 50 Hz bin spacing; 2^6 * 3 * 5)
HOP = 240  # 5 ms hop (4x overlap; divides 480-sample 10 ms frames evenly)
OVERLAP = N_FFT - HOP  # 720 samples = 15.0 ms algorithmic latency
DELAY_SECONDS = OVERLAP / SAMPLE_RATE

#: Maximum formant shift in either direction, in semitones.
FORMANT_SHIFT_LIMIT = 4.0
#: Clamp per-bin spectral envelope gain so deep nulls never explode.
MAX_GAIN_DB = 18.0
MAX_LOG_GAIN = MAX_GAIN_DB * math.log(10.0) / 20.0
#: Minimum frame power below which the cepstral warp is skipped (silence passthrough).
SILENCE_POWER = 1e-10
#: Maximum shift change per 5 ms hop (50 st/s) so dragging the slider never clicks.
SLEW_ST_PER_HOP = 0.25

#: Cepstral lifter transition in seconds (1.33 ms .. 2.00 ms -> ~500-750 Hz cutoff).
#: Resolves F1-F2 separation cleanly while excluding pitch harmonics for speech.
LIFTER_LO_SEC = 64.0 / 48000.0
LIFTER_HI_SEC = 96.0 / 48000.0

#: Frequency band where formant warping is applied (cosine-tapered at both ends).
BAND_LOW_HZ = 80.0
BAND_HIGH_START_HZ = 9000.0
BAND_HIGH_END_HZ = 14000.0


def _build_window(n_fft: int, hop: int) -> np.ndarray:
    """Square-root periodic Hann window normalized for exact WOLA unity gain."""
    n = np.arange(n_fft, dtype=np.float64)
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / n_fft))
    # For periodic Hann with overlap factor K = n_fft / hop >= 2, sum of Hann is K / 2.
    col_sum = n_fft / (2.0 * hop)
    return np.sqrt(hann / col_sum)


def _build_lifter(n_fft: int, samplerate: int) -> np.ndarray:
    """Symmetric raised-cosine real-cepstrum lifter for smooth vocal-tract envelope."""
    q_lo = max(4, int(round(LIFTER_LO_SEC * samplerate)))
    q_hi = max(q_lo + 4, int(round(LIFTER_HI_SEC * samplerate)))
    q_hi = min(q_hi, n_fft // 2 - 1)
    q_lo = min(q_lo, q_hi - 1)
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[0] = 1.0
    lifter[1 : q_lo + 1] = 1.0
    lifter[n_fft - q_lo : n_fft] = 1.0
    span = q_hi - q_lo
    if span > 0:
        qs = np.arange(q_lo + 1, q_hi + 1, dtype=np.float64)
        taper = 0.5 * (1.0 + np.cos(np.pi * (qs - q_lo) / span))
        lifter[q_lo + 1 : q_hi + 1] = taper
        lifter[n_fft - q_hi : n_fft - q_lo] = taper[::-1]
    return lifter


def _build_band_weight(n_fft: int, samplerate: int) -> np.ndarray:
    """Smooth [0, 1] frequency mask focusing warping on vocal formants (80 Hz - 14 kHz)."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / samplerate)
    band = np.ones_like(freqs, dtype=np.float64)
    low_mask = freqs < BAND_LOW_HZ
    band[low_mask] = 0.5 * (1.0 - np.cos(np.pi * freqs[low_mask] / BAND_LOW_HZ))
    hi_taper = (freqs > BAND_HIGH_START_HZ) & (freqs < BAND_HIGH_END_HZ)
    band[hi_taper] = 0.5 * (
        1.0
        + np.cos(
            np.pi
            * (freqs[hi_taper] - BAND_HIGH_START_HZ)
            / (BAND_HIGH_END_HZ - BAND_HIGH_START_HZ)
        )
    )
    band[freqs >= BAND_HIGH_END_HZ] = 0.0
    band[0] = 0.0
    band[-1] = 0.0
    return band


class FormantShifter:
    """Streams mono 48 kHz float32 blocks (multiples of 240 samples / 5 ms)."""

    def __init__(self, shift_st: float = 0.0, samplerate: int = SAMPLE_RATE):
        self.samplerate = int(samplerate)
        self.n_fft = N_FFT
        self.hop = HOP
        self.overlap = self.n_fft - self.hop
        self._win = _build_window(self.n_fft, self.hop)
        self._lifter = _build_lifter(self.n_fft, self.samplerate)
        self._band = _build_band_weight(self.n_fft, self.samplerate)
        self._bin_indices = np.arange(self.n_fft // 2 + 1, dtype=np.float64)
        self._target_shift = self._clamp(shift_st)
        self._current_shift = self._target_shift
        self._in_buf = np.zeros(self.overlap, dtype=np.float64)
        self._out_buf = np.zeros(self.overlap, dtype=np.float64)

    @staticmethod
    def _clamp(shift_st: float) -> float:
        return max(-FORMANT_SHIFT_LIMIT, min(FORMANT_SHIFT_LIMIT, float(shift_st)))

    @property
    def shift_st(self) -> float:
        return self._target_shift

    def set_shift(self, shift_st: float) -> None:
        """Update target formant shift in semitones; slews smoothly per hop."""
        self._target_shift = self._clamp(shift_st)

    def reset(self) -> None:
        self._in_buf.fill(0.0)
        self._out_buf.fill(0.0)
        self._current_shift = self._target_shift

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        target = self._target_shift
        cur = self._current_shift
        if cur != target:
            delta = target - cur
            if abs(delta) <= SLEW_ST_PER_HOP:
                cur = target
            else:
                cur += SLEW_ST_PER_HOP if delta > 0.0 else -SLEW_ST_PER_HOP
            self._current_shift = cur

        windowed = frame * self._win
        if abs(cur) < 1e-4:
            return windowed * self._win

        spec = np.fft.rfft(windowed)
        mag = np.abs(spec)
        in_energy = float(mag[0] * mag[0] + mag[-1] * mag[-1] + 2.0 * np.dot(mag[1:-1], mag[1:-1]))
        if in_energy < SILENCE_POWER:
            return windowed * self._win

        log_mag = np.log(mag + 1e-8)
        ceps = np.fft.irfft(log_mag, n=self.n_fft)
        env = np.fft.rfft(ceps * self._lifter).real

        alpha = 2.0 ** (cur / 12.0)
        src_bins = self._bin_indices / alpha
        env_warped = np.interp(src_bins, self._bin_indices, env)

        log_gain = np.clip((env_warped - env) * self._band, -MAX_LOG_GAIN, MAX_LOG_GAIN)
        gain = np.exp(log_gain)

        out_mag = mag * gain
        out_energy = float(
            out_mag[0] * out_mag[0]
            + out_mag[-1] * out_mag[-1]
            + 2.0 * np.dot(out_mag[1:-1], out_mag[1:-1])
        )
        scale = math.sqrt(in_energy / max(out_energy, 1e-18))
        scale = min(max(scale, 0.5), 2.0)

        y = np.fft.irfft(spec * (gain * scale), n=self.n_fft)
        return y * self._win

    def process(self, block) -> np.ndarray:
        arr = np.asarray(block, dtype=np.float64)
        n = arr.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if n % self.hop:
            raise ValueError(f"blocks must be whole {self.hop}-sample hops")

        ext = np.concatenate([self._in_buf, arr])
        ola = np.zeros(self.overlap + n, dtype=np.float64)
        ola[: self.overlap] = self._out_buf

        n_hops = n // self.hop
        for i in range(n_hops):
            pos = i * self.hop
            ola[pos : pos + self.n_fft] += self._process_frame(ext[pos : pos + self.n_fft])

        self._in_buf = ext[n:].copy()
        self._out_buf = ola[n:].copy()
        return ola[:n].astype(np.float32)
