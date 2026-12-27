"""Custom real-time Qt widgets: 60fps Audio VU + VAD meter, KeyCaptureButton, StatusPill."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QLabel, QPushButton, QSizePolicy, QWidget

from ..hotkeys import get_pressed_vks, poll_any_pressed_vk, set_binding_active, vk_to_name


class StatusPill(QLabel):
    """Color-coded rounded status pill badge with automatic tooltip for long states."""

    _STYLES = {
        "idle": ("#1e2430", "#334155", "#94a3b8"),
        "loading": ("#2b2416", "#ca8a04", "#fde047"),
        "listening": ("#0f2b1e", "#16a34a", "#86efac"),
        "recording": ("#3b1218", "#ef4444", "#fca5a5"),
        "transcribing": ("#172554", "#3b82f6", "#93c5fd"),
        "speaking": ("#2e1065", "#a855f7", "#e9d5ff"),
        "online": ("#0f2b1e", "#16a34a", "#86efac"),
        "offline": ("#251a1e", "#64748b", "#94a3b8"),
        "error": ("#3b1218", "#dc2626", "#fecaca"),
    }

    def __init__(
        self,
        text: str = "Idle",
        state: str = "idle",
        max_chars: int = 38,
        parent: QWidget | None = None,
    ):
        super().__init__(text, parent)
        self._max_chars = max_chars
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_state(state, text)

    def set_state(self, state: str, text: str | None = None) -> None:
        if text is not None:
            self.setToolTip(text)
            display = text if len(text) <= self._max_chars else text[: self._max_chars - 1] + "…"
            self.setText(display)
        bg, border, fg = self._STYLES.get(state, self._STYLES["idle"])
        self.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {border}; "
            f"color: {fg}; border-radius: 11px; padding: 3px 11px; font-weight: 700; font-size: 12px;"
        )


class AudioMeterWidget(QWidget):
    """Smooth custom-painted microphone dB VU meter with peak hold and Silero VAD indicator."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(170, 24)
        self.setMaximumHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._level = 0.0  # smoothed 0..1
        self._peak = 0.0
        self._peak_ts = 0.0
        self._vad_prob = 0.0
        self._vad_threshold = 0.50

    def set_threshold(self, threshold: float) -> None:
        self._vad_threshold = max(0.05, min(0.95, float(threshold)))
        self.update()

    def update_levels(self, rms: float, vad_prob: float) -> None:
        # Convert linear RMS to perceptual dB meter scale (-55 dB .. 0 dB -> 0..1)
        if rms <= 1e-6:
            norm = 0.0
        else:
            db = 20.0 * math.log10(max(rms, 1e-6))
            norm = max(0.0, min(1.0, (db + 55.0) / 55.0))

        # Fast attack, smooth decay
        if norm >= self._level:
            self._level = norm
        else:
            self._level = self._level * 0.78 + norm * 0.22

        now = time.monotonic()
        if norm >= self._peak or (now - self._peak_ts) > 0.7:
            self._peak = max(norm, self._peak * 0.92)
            self._peak_ts = now

        self._vad_prob = max(0.0, min(1.0, float(vad_prob)))
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        bg_rect = QRectF(0.5, 0.5, w - 1, h - 1)
        p.setBrush(QColor("#0e1116"))
        p.setPen(QPen(QColor("#283042"), 1))
        p.drawRoundedRect(bg_rect, 6, 6)

        inner_x = 4.0
        inner_w = max(1.0, w - 8.0)

        # Top bar: Audio VU level
        vu_y = 4.0
        vu_h = max(8.0, h * 0.48)
        fill_w = inner_w * self._level
        if fill_w > 1.0:
            grad = QLinearGradient(inner_x, 0, inner_x + inner_w, 0)
            grad.setColorAt(0.0, QColor("#22c55e"))
            grad.setColorAt(0.7, QColor("#eab308"))
            grad.setColorAt(1.0, QColor("#ef4444"))
            p.setBrush(grad)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(inner_x, vu_y, fill_w, vu_h), 3, 3)

        # Peak hold tick
        if self._peak > 0.02:
            px = inner_x + inner_w * self._peak
            p.setPen(QPen(QColor("#f8fafc"), 1.5))
            p.drawLine(int(px), int(vu_y), int(px), int(vu_y + vu_h))

        # Bottom thin bar: Silero VAD probability + threshold tick
        vad_y = vu_y + vu_h + 3.0
        vad_h = max(4.0, h - vad_y - 4.0)
        p.setBrush(QColor("#1a2030"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(inner_x, vad_y, inner_w, vad_h), 2, 2)

        vad_w = inner_w * self._vad_prob
        if vad_w > 1.0:
            vad_color = QColor("#38bdf8") if self._vad_prob >= self._vad_threshold else QColor("#475569")
            p.setBrush(vad_color)
            p.drawRoundedRect(QRectF(inner_x, vad_y, vad_w, vad_h), 2, 2)

        # VAD threshold vertical notch
        tx = inner_x + inner_w * self._vad_threshold
        p.setPen(QPen(QColor("#f59e0b"), 1.5))
        p.drawLine(int(tx), int(vad_y - 1), int(tx), int(vad_y + vad_h + 1))

        p.end()


class KeyCaptureButton(QPushButton):
    """Interactive button that captures any keyboard key (incl. Space/Enter/Tab) or Mouse3/4/5."""

    keyChanged = Signal(str)
    _active_button: "KeyCaptureButton | None" = None

    _QT_DIRECT_MAP = {
        Qt.Key.Key_Space: "space",
        Qt.Key.Key_Return: "enter",
        Qt.Key.Key_Enter: "enter",
        Qt.Key.Key_Tab: "tab",
        Qt.Key.Key_Backtab: "tab",
    }

    def __init__(self, key_name: str = "numlock", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("KeyBtn")
        self._key_name = key_name
        self._capturing = False
        self._start_ts = 0.0
        self._initial_vks: set[int] = set()
        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._poll_key)

        self.setText(self._format_label(key_name))
        self.clicked.connect(self._toggle_capture)
        self.destroyed.connect(self._on_destroyed)

    @staticmethod
    def _format_label(key_name: str) -> str:
        return f"[ {key_name.upper()} ]"

    def key_name(self) -> str:
        return self._key_name

    def set_key_name(self, key_name: str) -> None:
        self._key_name = (key_name or "").strip().lower()
        if not self._capturing:
            self.setText(self._format_label(self._key_name))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Intercept Space/Enter/Tab/Escape while capturing so Qt doesn't click or defocus the button."""
        if not self._capturing:
            super().keyPressEvent(event)
            return
        event.accept()
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self._finish_capture(None)
            return
        direct = self._QT_DIRECT_MAP.get(key)
        if direct:
            self._finish_capture(direct)

    def hideEvent(self, event) -> None:
        if self._capturing:
            self._finish_capture(None)
        super().hideEvent(event)

    def _on_destroyed(self) -> None:
        if KeyCaptureButton._active_button is self:
            KeyCaptureButton._active_button = None
            set_binding_active(False)

    def _toggle_capture(self) -> None:
        if self._capturing:
            self._finish_capture(None)
            return

        # Cancel any other KeyCaptureButton currently capturing so only one is ever active
        prev = KeyCaptureButton._active_button
        if prev is not None and prev is not self and prev._capturing:
            prev._finish_capture(None)

        KeyCaptureButton._active_button = self
        self._capturing = True
        self._start_ts = time.monotonic()
        self._initial_vks = get_pressed_vks(ignore_mouse_primary=True)
        set_binding_active(True)
        self.setProperty("capturing", True)
        self.style().unpolish(self)
        self.style().polish(self)
        self.setText("Press key... (Esc)")
        self._timer.start()

    def _poll_key(self) -> None:
        if time.monotonic() - self._start_ts > 8.0:
            self._finish_capture(None)
            return

        # Drop any keys from _initial_vks once released so they can be bound if pressed again
        if self._initial_vks:
            still_held = get_pressed_vks(ignore_mouse_primary=True)
            self._initial_vks &= still_held

        vk = poll_any_pressed_vk(ignore_mouse_primary=True, exclude_vks=self._initial_vks)
        if vk is None:
            return
        name = vk_to_name(vk)
        if name == "esc":
            self._finish_capture(None)
            return
        self._finish_capture(name)

    def _finish_capture(self, new_key: str | None) -> None:
        self._timer.stop()
        was_capturing = self._capturing
        self._capturing = False
        self._initial_vks.clear()
        release_lock = False
        if KeyCaptureButton._active_button is self:
            KeyCaptureButton._active_button = None
            release_lock = True
        elif not was_capturing:
            return
        try:
            self.setProperty("capturing", False)
            self.style().unpolish(self)
            self.style().polish(self)
            if new_key:
                self._key_name = new_key
                self.keyChanged.emit(new_key)
            self.setText(self._format_label(self._key_name))
        finally:
            if release_lock and KeyCaptureButton._active_button is None:
                set_binding_active(False)
