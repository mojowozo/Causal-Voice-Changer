"""The monitor mutes live (monitor_muted), fading over one block so it does not click."""

import unittest

import numpy as np

from tests.test_engine_pipeline import RATE, passthrough_engine
from tools.audio_fifo import AudioFrameFifo


def engine_with_monitor(block_time=0.02):
    engine = passthrough_engine(block_time=block_time)
    engine.monitor_device_index = 0
    engine.monitor_queue = AudioFrameFifo(1, max_frames=engine.block_frame * 64)
    engine.output_queue = AudioFrameFifo(1, max_frames=engine.block_frame * 64)
    engine.native_input_fifo = None
    engine.file_audio_source = None
    engine.settings.input_source = "microphone"
    engine.latest_infer_time = 5
    return engine


class MonitorMuteTest(unittest.TestCase):
    def setUp(self):
        self.engine = engine_with_monitor()
        self.block = self.engine.block_frame
        self.tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(self.block) / RATE)).astype(np.float32)

    def run_block(self):
        before = self.engine.monitor_queue.available_frames
        self.engine.audio_callback(self.tone[:, None].copy(), self.block, None, None)
        added = self.engine.monitor_queue.available_frames - before
        return self.engine.monitor_queue.read(added)[:, 0] if added else np.zeros(0, np.float32)

    def test_unmuted_monitor_hears_the_voice(self):
        self.run_block()
        monitor = self.run_block()
        self.assertGreater(np.max(np.abs(monitor)), 0.05)

    def test_muting_fades_out_then_stays_silent(self):
        self.run_block()
        self.engine.settings.monitor_muted = True
        fade = self.run_block()
        silent = self.run_block()
        # The block in which it was muted ramps down from full level to nothing, without a jump.
        self.assertGreater(np.max(np.abs(fade[: self.block // 4])), 0.02)
        self.assertLess(np.max(np.abs(fade[-self.block // 8 :])), 0.02)
        self.assertLess(np.max(np.abs(np.diff(fade))), 0.05)
        if silent.size:  # a silent block over a backlog may be dropped instead
            self.assertEqual(float(np.max(np.abs(silent))), 0.0)

    def test_unmuting_fades_back_in(self):
        self.engine.settings.monitor_muted = True
        self.run_block()
        self.engine.settings.monitor_muted = False
        fade = self.run_block()
        full = self.run_block()
        self.assertLess(np.max(np.abs(fade[: self.block // 8])), 0.02)
        self.assertGreater(np.max(np.abs(full)), 0.05)

    def test_the_main_output_is_not_muted(self):
        self.engine.settings.monitor_muted = True
        self.run_block()
        output = self.engine.audio_callback(self.tone[:, None].copy(), self.block, None, None)
        self.assertGreater(np.max(np.abs(output)), 0.05)

    def test_mute_gain_is_a_ramp_only_when_it_changes(self):
        engine = self.engine
        self.assertEqual(engine.monitor_mute_gain(4), 1.0)
        engine.settings.monitor_muted = True
        np.testing.assert_allclose(engine.monitor_mute_gain(5), [1.0, 0.75, 0.5, 0.25, 0.0])
        self.assertEqual(engine.monitor_mute_gain(4), 0.0)


class MonitorCommandTest(unittest.TestCase):
    """engine.cli monitor toggle|on|off, for a desktop keyboard shortcut (Linux)."""

    class Client:
        def __init__(self, muted):
            self.muted = muted
            self.calls = []

        def call(self, cmd, args=None):
            self.calls.append((cmd, args))
            if cmd == "get_state":
                return {"ok": True, "result": {"settings": {"monitor_muted": self.muted}}}
            self.muted = args["settings"]["monitor_muted"]
            return {"ok": True, "result": None}

    def test_toggle_on_and_off(self):
        from engine.cli import set_monitor

        for action, before, after in (("toggle", False, True), ("toggle", True, False),
                                      ("on", True, False), ("on", False, False), ("off", False, True)):
            with self.subTest(action=action, before=before):
                client = self.Client(before)
                self.assertEqual(set_monitor(client, action), 0)
                self.assertEqual(client.muted, after)
                self.assertEqual(client.calls[-1], ("update_settings", {"settings": {"monitor_muted": after}}))


if __name__ == "__main__":
    unittest.main()
