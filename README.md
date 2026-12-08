# JP Live Subs

Live Japanese -> English subtitles for any video playing on your Windows PC.

    system audio (WASAPI loopback) -> speech segmenter -> faster-whisper (translate) -> overlay

## Setup

1. Python 3.11 or newer (64-bit). Works with 3.15.
2. In this folder:

       python -m venv venv
       venv\Scripts\activate
       pip install -r requirements.txt

3. NVIDIA GPU only (optional, much faster):

       pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*

   If you hit a missing cublas/cudnn DLL error, see the faster-whisper README
   (GPU section) or just set DEVICE = "cpu" in config.py.

## Run

    python test_capture.py   # sanity check: should report a non-zero peak level
    python main.py           # starts the subtitles

First run downloads the Whisper model. Right-click the red tray icon to Pause/Quit.

## Tips

- Play videos in windowed or borderless-fullscreen mode. Exclusive fullscreen
  hides the overlay.
- CPU: MODEL_SIZE = "small" or "base". GPU: "medium" / "large-v3" with BEAM_SIZE = 5.
- Set LANGUAGE = None in config.py to auto-detect any language.
- Too many false subtitles from music? Raise MIN_RMS / NOISE_MULT.
- Subtitles cut mid-sentence? Raise SILENCE_END_SEC or MAX_SEGMENT_SEC.
