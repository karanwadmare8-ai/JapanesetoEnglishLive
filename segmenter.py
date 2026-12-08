"""Energy-based utterance segmenter with an adaptive noise floor."""
import numpy as np

import config

SR = 16000


class Segmenter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.buf = []
        self.in_speech = False
        self.silence = 0.0
        self.noise_floor = config.MIN_RMS / config.NOISE_MULT
        self.preroll = []          # last ~0.3 s before speech starts
        self.preroll_len = 0

    def _length(self):
        return sum(len(c) for c in self.buf) / SR

    def _finish(self):
        audio = np.concatenate(self.buf) if self.buf else None
        self.buf, self.in_speech, self.silence = [], False, 0.0
        if audio is not None and len(audio) / SR >= config.MIN_SEGMENT_SEC:
            return audio
        return None

    def feed(self, chunk: np.ndarray):
        """Feed one audio block. Returns a list of finished speech segments."""
        out = []
        dur = len(chunk) / SR
        rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0
        is_speech = rms > max(config.MIN_RMS, self.noise_floor * config.NOISE_MULT)

        if is_speech:
            if not self.in_speech:
                self.in_speech = True
                self.buf = list(self.preroll)
            self.buf.append(chunk)
            self.silence = 0.0
        else:
            self.noise_floor = 0.95 * self.noise_floor + 0.05 * rms
            if self.in_speech:
                self.buf.append(chunk)
                self.silence += dur
                if self.silence >= config.SILENCE_END_SEC:
                    seg = self._finish()
                    if seg is not None:
                        out.append(seg)

        if self.in_speech and self._length() >= config.MAX_SEGMENT_SEC:
            seg = self._finish()
            if seg is not None:
                out.append(seg)

        if not self.in_speech:
            self.preroll.append(chunk)
            self.preroll_len += len(chunk)
            while self.preroll_len > 0.3 * SR and len(self.preroll) > 1:
                self.preroll_len -= len(self.preroll.pop(0))
        return out
