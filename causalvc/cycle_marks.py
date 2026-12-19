"""The input's own cycle-to-cycle timing, carried to the excitation (ADR 0020).

Pitch reaches the decoder as one value per 10 ms frame, already smoothed by the tracker, so the small differences
between one vocal-fold cycle and the next (about 0.5-1 % in speech) never reach the excitation, and every voice came
out steadier than the person speaking (one likely part of what listeners call "autotune"). `CycleMarks` finds each cycle in
the input as it arrives and gives the excitation a rate per sample: how much shorter or longer this cycle is than its
neighbours. `Source(rate=...)` holds that value for each output cycle. A cycle is decided from at most `look` samples
of input after its start (the stream's own delay), so this adds no latency, and the marks do not depend on the block
size, except just after a voice starts: a run starts from the tracker's pitch, which reaches the marks one block late,
so with blocks longer than about two frames the first cycles of a run can be passed before it starts.

A cycle is a waveform match at 0.3-4 kHz: normalised correlation of at least MATCH between the first WIN of one period
and the same stretch a cycle later, with the lag within LAG of the last cycle's length. A run starts where the pitch tracker hears voice, at its pitch,
half a period before the strongest point of that cycle (its pulse): each cycle then runs from half a period before its
pulse to half a period after, so the output cycle that starts nearest a pulse takes that cycle's timing (without this,
where a run happened to start inside the cycle set whether the marks led or lagged by up to a cycle).
The first two cycles of a run get nothing. A cycle's deviation is measured against the mean of itself and its two
neighbours, so a pitch glide (a steady change from cycle to cycle) reads as none. That needs the next cycle's match to
end within `look` of the cycle's start: about 2.8 periods, so with the stream's 30 ms down to about 92 Hz. A cycle
that can't be decided that way gets nothing: measured against the cycles before it alone, every cycle of a glide would
read the same way and push the glide further (about 0.3 % per cycle on low voices), which is not wobble. A deviation
over MAX_DEV is a marker error (an octave slip, creak, a consonant) and gets rate 1, and so does a cycle whose three
lengths differ by more than SPREAD (its neighbour's error would spill onto it). So steady speakers stay steady, and
nothing here adds wobble the input lacks.
"""

from __future__ import annotations

import copy
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt

SR = 48000
FRAME = 480


class CycleMarks:
    MATCH = 0.9
    MAX_DEV = 0.02
    WIN = 0.7  # the share of a period a match compares: short enough that the next cycle is known in time at low pitch
    LAG = 0.06  # how far a cycle's length may differ from the last one's (cycle to cycle, speech moves about 1 %)
    SPREAD = 0.04
    BAND = (300.0, 4000.0)
    MIN_F0 = 60.0
    KEEP = 9600  # filtered input kept: 200 ms, enough for the slowest cycle, its match and a late pitch frame
    KEEP_F0 = 64  # pitch frames kept
    ANCHOR = 0.5  # a run starts this many periods before its first cycle's pulse, so each mark is centred on a pulse

    def __init__(self, look: int, behind: int):
        """`look`: samples of input after a cycle's start that may decide it. `behind`: samples between the end of the
        newest input and the end of the excitation a block makes (the stream's delay, plus one frame when late)."""
        self.look, self.behind = int(look), int(behind)
        self.sos = butter(4, self.BAND, btype="band", fs=SR, output="sos")
        self.reset()

    def reset(self) -> None:
        self.zi = np.zeros((self.sos.shape[0], 2))
        self.y = np.zeros(0)  # the band-filtered input
        self.y0 = 0  # input sample index of y[0]
        self.n = 0  # input samples seen
        self.f0 = np.zeros(0)  # input pitch per frame (Hz, 0 unvoiced), as the stream's tracker reported it
        self.f0_base = 0  # frame index of f0[0]
        self.pos = 0.0  # where the next cycle starts, or where to look for the next run
        self.guess = 0.0  # the last cycle's length while a run goes on; 0 between runs
        self.seed = 0.0  # the pitch period a run is about to start with (its start already set on its pulse); 0 none
        self.j = 0  # index in its run of the next cycle
        self.prev: list[float] = []  # lengths of the run's last two cycles
        self.open: deque = deque()  # cycles waiting for a decision: [start, length, match end, prev2, next]
        self.last = None  # the run's newest cycle (its next is still to come)
        self.marks: deque = deque()  # decided cycles: (first sample, end sample, rate)

    def copy_from(self, other: "CycleMarks") -> None:
        """Take over another stream's input history and open cycles (a voice swap), keeping this stream's timing."""
        look, behind = self.look, self.behind
        self.__dict__.update(copy.deepcopy(other.__dict__))
        self.look, self.behind = look, behind

    def add_f0(self, start: int, f0: np.ndarray) -> None:
        """Pitch for frames start, start + 1, ... (Hz, 0 unvoiced)."""
        f0 = np.asarray(f0, dtype=np.float64).ravel()
        if start < 0:
            f0, start = f0[-start:], 0
        if f0.size == 0:
            return
        if self.f0.size == 0:
            self.f0, self.f0_base = f0.copy(), start
        else:
            end = self.f0_base + self.f0.size
            if start > end:  # frames nobody reported read as unvoiced
                self.f0 = np.concatenate([self.f0, np.zeros(start - end)])
            elif start < end:
                self.f0 = self.f0[: max(start - self.f0_base, 0)]
                if self.f0.size == 0:
                    self.f0_base = start
            self.f0 = np.concatenate([self.f0, f0])
        if self.f0.size > self.KEEP_F0:
            cut = self.f0.size - self.KEEP_F0
            self.f0, self.f0_base = self.f0[cut:], self.f0_base + cut

    def push(self, x: np.ndarray) -> np.ndarray:
        """The next block of input (48 kHz) -> the rate for the excitation span it completes: input samples
        [n - behind - len(x), n - behind), 1.0 where no cycle is marked."""
        x = np.asarray(x, dtype=np.float64).ravel()
        yb, self.zi = sosfilt(self.sos, x, zi=self.zi)
        self.y = np.concatenate([self.y, yb])
        self.n += x.size
        keep = max(self.KEEP, 3 * x.size)
        if self.y.size > keep:
            cut = self.y.size - keep
            self.y, self.y0 = self.y[cut:], self.y0 + cut
        self._advance()
        self._decide()
        s1 = self.n - self.behind
        s0 = s1 - x.size
        out = np.ones(x.size)
        while self.marks and self.marks[0][1] <= s0:
            self.marks.popleft()
        for a, b, r in self.marks:
            if a >= s1:
                break
            out[max(a, s0) - s0 : min(b, s1) - s0] = r
        return out

    # ---- the cycle chain -------------------------------------------------------------------------------------------

    def _seed(self) -> float:
        """A pitch period to start a run at or after pos, from the tracker, or 0 when none is known yet."""
        if self.f0.size == 0:
            return 0.0
        fr = int(self.pos) // FRAME
        if fr < self.f0_base:
            self.pos, fr = float(self.f0_base * FRAME), self.f0_base
        for k in range(fr - self.f0_base, self.f0.size):
            if self.f0[k] > self.MIN_F0:
                if k + self.f0_base > fr:
                    self.pos = float((k + self.f0_base) * FRAME)
                return SR / self.f0[k]
        self.pos = max(self.pos, float((self.f0_base + self.f0.size) * FRAME))  # unvoiced as far as is known
        return 0.0

    def _match(self, pos: float, period: float) -> float | None:
        """The length of the cycle starting at pos (to a fraction of a sample), or None when there is no clear match."""
        i, n0 = int(pos) - self.y0, int(self.WIN * period)
        lo, hi = int((1.0 - self.LAG) * period), int((1.0 + self.LAG) * period) + 1
        seg = self.y[i : i + n0]
        ns = float(np.linalg.norm(seg))
        if n0 < 2 or ns == 0.0:
            return None
        win = sliding_window_view(self.y[i + lo : i + hi + n0], n0)
        c = (win @ seg) / (np.sqrt(np.einsum("ij,ij->i", win, win)) * ns + 1e-12)
        k = int(np.argmax(c))
        if not (0 < k < c.size - 1 and c[k] >= self.MATCH):
            return None
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        return lo + k + (0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0)

    def _end_run(self) -> None:
        self.last, self.guess, self.seed, self.j, self.prev = None, 0.0, 0.0, 0, []

    def _advance(self) -> None:
        while True:
            if self.pos < self.y0:  # fell behind the kept audio (no pitch for a while): start over from here
                self._end_run()
                self.pos = float(self.y0)
            if not self.guess and not self.seed:  # a new run: its pitch, then its start, once
                period = self._seed()
                if period <= 0.0 or int(self.pos) + int(period) > self.n:
                    return
                e = self.y[int(self.pos) - self.y0 : int(self.pos) - self.y0 + int(period)] ** 2
                peak = int(np.argmax(np.convolve(e, np.ones(max(1, int(period) // 8)), mode="same")))
                self.pos, self.seed = max(float(self.y0), self.pos + peak - self.ANCHOR * period), period
            period = self.guess or self.seed
            need = int(self.pos) + int((1.0 + self.LAG) * period) + 1 + int(self.WIN * period)  # the audio the match reads
            if need > self.n:
                return
            length = self._match(self.pos, period)
            if length is None:
                self._end_run()
                self.pos += period
                continue
            cyc = [self.pos, length, need, list(self.prev), None]
            if self.last is not None:
                self.last[4] = (length, need)
            self.last = cyc
            if self.j >= 2:
                self.open.append(cyc)
            self.prev = (self.prev + [length])[-2:]
            self.j += 1
            self.pos += length
            self.guess = length

    def _decide(self) -> None:
        while self.open and self.open[0][0] + self.look <= self.n:
            p, length, _, (_, l1), nxt = self.open.popleft()
            if nxt is None or nxt[1] > p + self.look:  # the next cycle isn't known in time, or the run ended here
                continue
            three = (l1, length, nxt[0])
            dev = sum(three) / 3 / length - 1
            if abs(dev) <= self.MAX_DEV and max(three) / min(three) - 1 <= self.SPREAD:
                self.marks.append((int(p), int(p + length), 1.0 + dev))
