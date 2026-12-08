"""Transparent, click-through, always-on-top subtitle bar."""
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QGuiApplication
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

import config


class SubtitleOverlay(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setFont(QFont(config.FONT_FAMILY, config.FONT_SIZE, QFont.Weight.DemiBold))
        self.label.setStyleSheet(
            "color: white; background-color: rgba(0,0,0,170);"
            "border-radius: 10px; padding: 8px 18px;"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.label)

        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self.hide)

    def show_text(self, text: str):
        screen = QGuiApplication.primaryScreen().geometry()
        width = int(screen.width() * config.WIDTH_FRACTION)
        self.setFixedWidth(width)
        self.label.setText(text)
        self.adjustSize()
        x = screen.x() + (screen.width() - self.width()) // 2
        y = screen.y() + screen.height() - self.height() - config.BOTTOM_MARGIN
        self.move(x, y)
        self.show()
        self.raise_()
        self.timer.start(int(config.HIDE_AFTER_SEC * 1000))
