"""Tweak everything here."""

# ---- Model ----
# tiny / base / small / medium / large-v3   (bigger = more accurate, slower)
# Good defaults: "small" on CPU, "medium" or "large-v3" on an NVIDIA GPU.
MODEL_SIZE = "small"   # or "base" if your CPU is still slow
DEVICE = "cpu"
BEAM_SIZE = 3          # 1 = fastest, 5 = more accurate

# "ja" = force Japanese (most reliable).
# None = auto-detect the spoken language and translate whatever it is to English.
LANGUAGE = "ja"

# ---- Speech segmentation ----
SILENCE_END_SEC = 0.8    # pause this long = sentence finished
MAX_SEGMENT_SEC = 12.0   # force a cut if someone talks non-stop
MIN_SEGMENT_SEC = 0.5    # ignore blips shorter than this
MIN_RMS = 0.008          # lowest volume that can count as speech
NOISE_MULT = 3.0         # speech must be this many times louder than the noise floor

# ---- Overlay ----
FONT_SIZE = 26
FONT_FAMILY = "Segoe UI"
BOTTOM_MARGIN = 90       # pixels above the bottom of the screen
WIDTH_FRACTION = 0.7     # overlay width as a fraction of screen width
HIDE_AFTER_SEC = 6.0     # clear the subtitle after this much time

# ---- Accuracy over speed ----
MAX_BACKLOG_SEC = 60     # if transcription falls this far behind, skip ahead
SHOW_TIMING = True       # print "X s audio -> Y s to process" so you can tune the model size
