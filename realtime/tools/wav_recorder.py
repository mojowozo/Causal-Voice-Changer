"""Asynchronous WAV recording for the real-time audio path.

Each recording is a session of its own (its queue, stop flag, rate and mode): blocks that
arrive while one recording's files are still being written must not end up in the next one.
Left in a shared queue, they used to start the next recording with audio (usually silence)
from the end of the last one, timed from back then, which also moved the other track by the
whole pause between the two recordings: seconds of silence at the front of one file and the
back of the other.
"""

from __future__ import annotations

import datetime as dt
import os
import queue
import threading
import time
import wave


#: Blocks waiting to be written. ASIO can call back every 32 samples, so this is counted in
#: blocks generously: 4096 of them is still under 3 s at that rate.
QUEUE_BLOCKS = 4096


class _Session:
    """One recording: what its writer thread reads, and how it writes."""

    def __init__(self, paths, sample_rate, mode):
        self.queue = queue.Queue(maxsize=QUEUE_BLOCKS)
        self.stop = threading.Event()
        self.paths = paths
        self.sample_rate = sample_rate
        self.mode = mode
        #: Frames of each track lost to a full queue and not yet written (as silence), so a
        #: track keeps its length and stays in time with the other.
        self.dropped = {"input": 0, "output": 0}
        self.thread = None


class WavRecorder:
    """Receives short PCM blocks and writes them outside the audio callback."""

    def __init__(self):
        self._session = None
        #: (folder, name) of the last recording started, which a new one must not reuse.
        self._last_name = None
        self.mode = "separate"
        self.sample_rate = 48000
        self.started_at = None
        self.last_saved_paths = []

    @property
    def active(self):
        session = self._session
        return session is not None and session.thread is not None and session.thread.is_alive()

    def start(self, folder, sample_rate, mode):
        self.stop()
        os.makedirs(folder, exist_ok=True)
        self.mode = mode
        self.sample_rate = int(sample_rate)
        self.started_at = dt.datetime.now()
        timestamp = self.unused_name(folder, self.started_at.strftime("%Y-%m-%d_%H%M%S"))
        self._last_name = (folder, timestamp)
        paths = {"folder": folder, "timestamp": timestamp}
        if mode == "separate":
            paths["input"] = os.path.join(folder, f"{timestamp}_input.wav")
            paths["output"] = os.path.join(folder, f"{timestamp}_output.wav")
        elif mode == "mix":
            paths["combined"] = os.path.join(folder, f"{timestamp}_mix.wav")
        else:
            paths["combined"] = os.path.join(folder, f"{timestamp}_stereo.wav")
        self.last_saved_paths = [
            path for key, path in paths.items() if key in ("input", "output", "combined")
        ]
        session = _Session(paths, self.sample_rate, mode)
        session.thread = threading.Thread(
            target=self._writer, args=(session,), name="causalvc-wav-recorder", daemon=True
        )
        session.thread.start()
        self._session = session

    def unused_name(self, folder, timestamp):
        """The timestamp, or "…-2", "…-3" when a recording started in the same second: its
        files (or the temporary ones it is still writing) would otherwise be overwritten."""
        def taken(name):
            if self._last_name == (folder, name):
                return True
            suffixes = ("input.wav", "output.wav", "mix.wav", "stereo.wav")
            temporary = (f".{name}_input.tmp.wav", f".{name}_output.tmp.wav")
            return any(os.path.exists(os.path.join(folder, f"{name}_{suffix}")) for suffix in suffixes) \
                or any(os.path.exists(os.path.join(folder, path)) for path in temporary)

        name, number = timestamp, 1
        while taken(name):
            number += 1
            name = f"{timestamp}-{number}"
        return name

    def enqueue(self, kind, samples):
        session = self._session
        if session is None or kind not in ("input", "output"):
            return
        gap = session.dropped[kind]
        try:
            # Copying a short block is the only work done in the audio path.
            session.queue.put_nowait((kind, time.perf_counter(), gap, samples.copy()))
            session.dropped[kind] = 0
        except queue.Full:
            # Dropping a recording block is preferable to blocking inference; the writer puts
            # silence in its place, so the track keeps its length.
            session.dropped[kind] = gap + len(samples)

    def stop(self):
        # Nothing more is taken from here on: the writer only finishes what it was given.
        session, self._session = self._session, None
        if session is None:
            return
        session.stop.set()
        if session.thread is not None and session.thread is not threading.current_thread():
            session.thread.join(timeout=2.0)

    @staticmethod
    def _open_writer(path, sample_rate, channels=1):
        writer = wave.open(path, "wb")
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        return writer

    @staticmethod
    def _pcm16(samples):
        import numpy as np

        return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")

    def _writer(self, session):
        import numpy as np

        paths = session.paths
        rate = session.sample_rate
        writers = {}
        temp_paths = {}
        starts = {}
        try:
            # Keep both capture timelines in temporary tracks first.  Separate
            # WAV files also need this: their first callbacks can occur at
            # different real times (especially with file playback), and direct
            # writes would silently discard that offset.
            for kind in ("input", "output"):
                path = os.path.join(
                    paths["folder"], f".{paths['timestamp']}_{kind}.tmp.wav"
                )
                temp_paths[kind] = path
                writers[kind] = self._open_writer(path, rate)

            while not session.stop.is_set() or not session.queue.empty():
                try:
                    kind, captured_at, gap, samples = session.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if kind not in starts:
                    # Blocks dropped before this one started the track that much earlier.
                    starts[kind] = captured_at - gap / rate
                if gap:
                    writers[kind].writeframes(bytes(2 * gap))
                writers[kind].writeframes(self._pcm16(samples).tobytes())
        finally:
            for writer in writers.values():
                writer.close()

        try:
            if session.mode == "separate":
                self._write_aligned_separate(temp_paths, starts, paths, rate)
            else:
                self._combine_tracks(temp_paths, starts, paths["combined"], rate, session.mode)
        finally:
            for path in temp_paths.values():
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _write_aligned_separate(self, temp_paths, starts, paths, rate):
        """Write two WAVs on one common clock without latency correction."""
        readers = {kind: wave.open(path, "rb") for kind, path in temp_paths.items()}
        try:
            frames = {kind: reader.getnframes() for kind, reader in readers.items()}
            if not any(frames.values()):
                return
            origin = min(starts.values()) if starts else time.perf_counter()
            offsets = {
                kind: max(
                    0,
                    round((starts.get(kind, origin) - origin) * rate),
                )
                for kind in readers
            }
            total = max(offsets[kind] + frames[kind] for kind in readers)
            silence = b"\x00\x00" * 8192
            for kind, reader in readers.items():
                writer = self._open_writer(paths[kind], rate)
                try:
                    remaining = offsets[kind]
                    while remaining:
                        count = min(remaining, 8192)
                        writer.writeframes(silence[: count * 2])
                        remaining -= count
                    remaining = frames[kind]
                    while remaining:
                        count = min(remaining, 8192)
                        writer.writeframes(reader.readframes(count))
                        remaining -= count
                    remaining = total - offsets[kind] - frames[kind]
                    while remaining:
                        count = min(remaining, 8192)
                        writer.writeframes(silence[: count * 2])
                        remaining -= count
                finally:
                    writer.close()
        finally:
            for reader in readers.values():
                reader.close()

    def _combine_tracks(self, paths, starts, output_path, rate, mode):
        """Create a mono mix or stereo file without delay compensation."""
        import numpy as np

        readers = {kind: wave.open(path, "rb") for kind, path in paths.items()}
        try:
            frames = {kind: reader.getnframes() for kind, reader in readers.items()}
            if not any(frames.values()):
                return
            origin = min(starts.values()) if starts else time.perf_counter()
            offsets = {
                kind: max(
                    0,
                    round((starts.get(kind, origin) - origin) * rate),
                )
                for kind in readers
            }
            total = max(offsets[kind] + frames[kind] for kind in readers)
            channels = 2 if mode == "stereo" else 1
            writer = self._open_writer(output_path, rate, channels)
            try:
                block_size = 8192
                for position in range(0, total, block_size):
                    count = min(block_size, total - position)
                    tracks = {}
                    for kind, reader in readers.items():
                        data = np.zeros(count, dtype=np.int16)
                        source_pos = position - offsets[kind]
                        if source_pos < frames[kind] and source_pos + count > 0:
                            read_at = max(0, source_pos)
                            dest_at = max(0, -source_pos)
                            read_count = min(count - dest_at, frames[kind] - read_at)
                            reader.setpos(read_at)
                            data[dest_at : dest_at + read_count] = np.frombuffer(
                                reader.readframes(read_count), dtype="<i2"
                            )
                        tracks[kind] = data
                    if mode == "mix":
                        # Both tracks are already placed on the same real-time
                        # clock above.  Do not shift either one: the audible
                        # offset is the actual output-buffer delay.  Scale
                        # their sum instead of clipping it, so neither track
                        # disappears when their peaks overlap.
                        mixed = (
                            (
                                tracks["input"].astype(np.int32)
                                + tracks["output"].astype(np.int32)
                            )
                            // 2
                        ).astype("<i2")
                        writer.writeframes(mixed.tobytes())
                    else:
                        stereo = np.column_stack((tracks["input"], tracks["output"])).astype("<i2")
                        writer.writeframes(stereo.tobytes())
            finally:
                writer.close()
        finally:
            for reader in readers.values():
                reader.close()
