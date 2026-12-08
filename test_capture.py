"""Step 1 check: records 5 s of whatever is playing and saves test.wav (16 kHz mono)."""
import queue
import time
import wave

import numpy as np

from audio_capture import LoopbackCapture, TARGET_SR

q = queue.Queue()
cap = LoopbackCapture(q)
cap.start()
print("Recording 5 seconds... play something with sound now.")
time.sleep(5)
cap.stop()

chunks = []
while not q.empty():
    chunks.append(q.get())
audio = np.concatenate(chunks)
print(f"Got {len(audio) / TARGET_SR:.1f}s, peak level {np.abs(audio).max():.3f}")

with wave.open("test.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(TARGET_SR)
    w.writeframes((audio * 32767).astype(np.int16).tobytes())
print("Saved test.wav")
