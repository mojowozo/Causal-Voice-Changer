"""Waiting for a converted block without keeping a CPU core busy.

A plain ``.cpu()`` spins: the thread that converts live audio burned about half a core, mostly waiting for the graphics
card. A blocking event puts it to sleep until the card is done; the copy after it then has nothing
left to wait for. CAUSALVC_GPU_WAIT=spin goes back to the plain wait, for tests.
"""

import os

import torch


class GpuWait:
    """For one thread's blocks; keeps one event per graphics card."""

    def __init__(self):
        self.events = {}
        self.sleeps = os.environ.get("CAUSALVC_GPU_WAIT", "sleep").lower() != "spin"

    def wait(self, tensor):
        """Return when ``tensor`` (made on its device's current stream) is ready. Where that can't be done asleep, return
        at once: reading the tensor waits for it anyway."""
        if not self.sleeps or tensor.device.type != "cuda":
            return
        try:
            event = self.events.get(tensor.device)
            if event is None:
                event = self.events[tensor.device] = torch.cuda.Event(blocking=True)
            event.record(torch.cuda.current_stream(tensor.device))
            event.synchronize()
        except (RuntimeError, AssertionError) as error:  # a driver without them
            self.sleeps = False
            print(f"Waiting for the graphics card without sleeping: {error}", flush=True)
