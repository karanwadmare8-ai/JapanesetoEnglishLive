"""Capture whatever Windows is playing (WASAPI loopback) as 16 kHz mono float32.

Uses capture-system-or-process-audio (wheels for Python 3.11-3.15).
It first asks the library to convert to 16 kHz mono itself. If that errors,
it falls back to the device's native format and converts with numpy. If the
stream drops (e.g. you switch headphones), it reopens automatically.
"""
import queue
import threading
import time

import numpy as np
import capture_system_or_process_audio as cspa

TARGET_SR = 16000
BLOCK_SEC = 0.05


def to_mono(arr: np.ndarray) -> np.ndarray:
    """(frames, channels) of any dtype -> mono float32 in [-1, 1]."""
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / (np.iinfo(arr.dtype).max + 1)
    else:
        arr = arr.astype(np.float32, copy=False)
    return arr.mean(axis=1) if arr.ndim == 2 else arr


class Resampler:
    """Cheap numpy resampler to 16 kHz (block-average when the ratio is whole)."""

    def __init__(self):
        self.carry = np.zeros(0, dtype=np.float32)

    def __call__(self, x: np.ndarray, sr: int) -> np.ndarray:
        if sr == TARGET_SR:
            return x
        if sr % TARGET_SR == 0:
            k = sr // TARGET_SR
            x = np.concatenate([self.carry, x])
            n = len(x) // k * k
            self.carry = x[n:]
            return x[:n].reshape(-1, k).mean(axis=1).astype(np.float32)
        m = int(len(x) * TARGET_SR / sr)
        if m == 0:
            return np.zeros(0, dtype=np.float32)
        idx = np.linspace(0, len(x) - 1, m)
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


class LoopbackCapture:
    def __init__(self, out_queue: "queue.Queue[np.ndarray]"):
        self.q = out_queue
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _session(self, use_converter: bool):
        kwargs = dict(silence_on_idle=True)
        if use_converter:
            kwargs["output_converter"] = cspa.OutputConverter(
                rate=TARGET_SR, channels=1, sample_format="f32"
            )
        resample = Resampler()
        first = True
        with cspa.capture(cspa.default_output(), **kwargs) as stream:
            frames = int(TARGET_SR * BLOCK_SEC) if use_converter else 2400
            while self._running:
                try:
                    outcome = stream.read(frames=frames, timeout_ms=200)
                except TimeoutError:
                    continue
                for block in outcome.blocks:
                    mono = to_mono(block.to_numpy())
                    if not use_converter:
                        if first:
                            print(f"[audio capture] native {block.rate} Hz, "
                                  f"{block.channels} ch -> resampling to 16 kHz")
                            first = False
                        mono = resample(mono, int(block.rate))
                    if len(mono):
                        self.q.put(np.ascontiguousarray(mono, dtype=np.float32))

    def _run(self):
        use_converter = True
        errors = 0
        while self._running:
            try:
                self._session(use_converter)
            except Exception as e:
                errors += 1
                mode = "converter" if use_converter else "native"
                print(f"[audio capture] {mode} mode error #{errors}: "
                      f"{type(e).__name__}: {e}")
                use_converter = False       # fall back to native format + numpy
                time.sleep(min(0.5 * errors, 3.0))   # then reopen the stream
