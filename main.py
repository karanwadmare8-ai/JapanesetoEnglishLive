"""Live Japanese -> English subtitles for anything playing on your PC (Windows)."""
import queue
import sys
import threading
import time

import config

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from audio_capture import LoopbackCapture
from overlay import SubtitleOverlay
from segmenter import Segmenter


class Bridge(QObject):
    subtitle = pyqtSignal(str)


class State:
    running = True
    paused = False


def worker(q, bridge, state):
    from translator import Translator  # heavy import, keep off the UI thread

    bridge.subtitle.emit("Loading speech model...")
    tr = Translator()
    bridge.subtitle.emit(f"Ready ({tr.device}). Play a Japanese video.")
    seg = Segmenter()

    while state.running:
        try:
            chunk = q.get(timeout=0.2)
        except queue.Empty:
            continue
        if state.paused:
            continue
        # If we fall >20 s behind real time, drop the backlog instead of lagging forever.
        if q.qsize() > config.MAX_BACKLOG_SEC / 0.05:
            with q.mutex:
                q.queue.clear()
            seg.reset()
            continue
        for audio in seg.feed(chunk):
            try:
                t0 = time.time()
                text = tr.translate(audio)
                if config.SHOW_TIMING:
                    print(f"[timing] {len(audio) / 16000:.1f}s audio -> "
                          f"{time.time() - t0:.1f}s to process")
            except Exception as e:  # keep running if one chunk fails
                print(f"[translate error] {type(e).__name__}: {e}")
                continue
            if text:
                bridge.subtitle.emit(text)


def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    overlay = SubtitleOverlay()
    bridge = Bridge()
    bridge.subtitle.connect(overlay.show_text)
    state = State()

    # Tray icon with Pause / Quit
    pix = QPixmap(32, 32)
    pix.fill(QColor("#e11d48"))
    tray = QSystemTrayIcon(QIcon(pix))
    tray.setToolTip("JP Live Subs")
    menu = QMenu()
    pause = QAction("Pause")
    pause.setCheckable(True)
    pause.toggled.connect(lambda v: setattr(state, "paused", v))
    quit_ = QAction("Quit")
    menu.addAction(pause)
    menu.addAction(quit_)
    tray.setContextMenu(menu)
    tray.show()

    q = queue.Queue()
    cap = LoopbackCapture(q)
    cap.start()
    threading.Thread(target=worker, args=(q, bridge, state), daemon=True).start()

    def shutdown():
        state.running = False
        cap.stop()
        app.quit()

    quit_.triggered.connect(shutdown)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
