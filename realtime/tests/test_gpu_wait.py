"""Waiting for the graphics card asleep: same audio, less of a core, and never in the way where it can't be done."""

import os
import unittest
from unittest import mock

import torch

from tools.gpu_wait import GpuWait


class GpuWaitTest(unittest.TestCase):
    def test_a_block_on_the_cpu_needs_no_wait(self):
        wait = GpuWait()
        wait.wait(torch.zeros(4))
        self.assertEqual(wait.events, {})

    def test_a_driver_without_blocking_events_falls_back(self):
        wait = GpuWait()
        block = mock.Mock(device=torch.device("cuda:0"))
        with mock.patch("torch.cuda.Event", side_effect=RuntimeError("no")), mock.patch("builtins.print"):
            wait.wait(block)
        self.assertFalse(wait.sleeps)
        wait.wait(block)  # and doesn't try again

    def test_the_plain_wait_can_be_asked_for(self):
        with mock.patch.dict(os.environ, {"CAUSALVC_GPU_WAIT": "spin"}):
            self.assertFalse(GpuWait().sleeps)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a graphics card")
    def test_the_block_is_done_after_the_wait(self):
        wait, a = GpuWait(), torch.randn(1500, 1500, device="cuda")
        for _ in range(3):
            y = a
            for _ in range(10):
                y = y @ a * 1e-3
            wait.wait(y)
            self.assertTrue(torch.cuda.current_stream().query())
        self.assertEqual(len(wait.events), 1)


if __name__ == "__main__":
    unittest.main()
