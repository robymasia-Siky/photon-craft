"""Waveform & multi-stem visualization widget with drop-zone and playhead."""

from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget


class WaveformMode(str, Enum):
    MULTI = "Multi"
    STEREO = "Stereo"
    MONO = "Mono"


def _compute_peaks(audio: np.ndarray, bins: int) -> np.ndarray:
    """Downsample (N, C) audio into (bins, C) max-abs peaks."""
    if len(audio) == 0 or bins <= 0:
        return np.zeros((max(1, bins), audio.shape[1] if audio.ndim == 2 else 1), dtype=np.float32)
    step = max(1, len(audio) // bins)
    usable = (len(audio) // step) * step
    if usable == 0:
        return np.max(np.abs(audio), axis=0, keepdims=True)
    reshaped = audio[:usable].reshape(-1, step, audio.shape[1])
    return np.max(np.abs(reshaped), axis=1)


class WaveformWidget(QWidget):
    seek_requested = Signal(float)
    file_dropped = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(220)

        self._mode = WaveformMode.MULTI
        self._duration: float = 0.0
        self._playhead: float = 0.0
        self._has_audio: bool = False
        self._drop_title = "Drop an audio or video file here"
        self._drop_subtitle = "Supports WAV, MP3, FLAC, AIFF, h.264, and more"

        self._mix_peaks: Optional[np.ndarray] = None
        self._stem_peaks: List[Tuple[str, str, np.ndarray]] = []  # (label, hex_color, peaks_1d)
        self._raw_mix: Optional[np.ndarray] = None
        self._raw_stems: Dict[str, Tuple[str, str, np.ndarray]] = {}
        self._dragging = False

    def set_drop_texts(self, title: str, subtitle: str) -> None:
        self._drop_title = title
        self._drop_subtitle = subtitle
        self.update()

    def set_mode(self, mode: WaveformMode) -> None:
        self._mode = mode
        self.update()

    def cycle_mode(self) -> WaveformMode:
        order = [WaveformMode.MONO, WaveformMode.STEREO, WaveformMode.MULTI]
        idx = (order.index(self._mode) + 1) % len(order)
        self._mode = order[idx]
        self.update()
        return self._mode

    @property
    def mode(self) -> WaveformMode:
        return self._mode

    def set_audio(
        self,
        mix: Optional[np.ndarray],
        duration: float,
        stems: Optional[Dict[str, Tuple[str, str, np.ndarray]]] = None,
    ) -> None:
        self._raw_mix = mix
        self._duration = max(0.0, duration)
        self._has_audio = mix is not None and len(mix) > 0
        self._raw_stems = stems or {}
        self._rebuild_peaks()
        self.update()

    def set_playhead(self, seconds: float) -> None:
        self._playhead = max(0.0, min(self._duration, seconds))
        self.update()

    def _rebuild_peaks(self) -> None:
        bins = max(200, min(1400, self.width() or 800))
        if self._raw_mix is None or len(self._raw_mix) == 0:
            self._mix_peaks = None
            self._stem_peaks = []
            return
        self._mix_peaks = _compute_peaks(self._raw_mix, bins)
        self._stem_peaks = []
        for _id, (label, color, buf) in self._raw_stems.items():
            mono = np.mean(buf, axis=1, keepdims=True)
            p = _compute_peaks(mono, bins)[:, 0]
            self._stem_peaks.append((label, color, p))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._has_audio:
            self._rebuild_peaks()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor("#121418"))

        if not self._has_audio:
            pen = QPen(QColor("#2f3542"), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(24, 24, w - 48, h - 48, 12, 12)
            painter.setPen(QColor("#e6e8ec"))
            painter.setFont(QFont("Segoe UI", 14, QFont.Weight.DemiBold))
            painter.drawText(0, h // 2 - 22, w, 28, Qt.AlignmentFlag.AlignCenter, self._drop_title)
            painter.setPen(QColor("#8e96a6"))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(0, h // 2 + 8, w, 24, Qt.AlignmentFlag.AlignCenter, self._drop_subtitle)
            return

        ruler_h = 22
        body_h = max(40, h - ruler_h)
        painter.fillRect(0, 0, w, ruler_h, QColor("#181b21"))
        painter.setPen(QColor("#2a2e38"))
        painter.drawLine(0, ruler_h, w, ruler_h)

        # Time ticks
        if self._duration > 0:
            painter.setPen(QColor("#7f8899"))
            painter.setFont(QFont("Consolas", 8))
            steps = 8
            for i in range(steps + 1):
                x = int((i / steps) * (w - 1))
                t = (i / steps) * self._duration
                mins = int(t // 60)
                secs = t % 60
                painter.drawLine(x, ruler_h - 5, x, ruler_h)
                if i < steps:
                    painter.drawText(x + 4, 15, f"{mins:02d}:{secs:04.1f}")

        if self._mode == WaveformMode.MULTI and self._stem_peaks:
            n_stems = len(self._stem_peaks)
            lane_h = body_h / float(n_stems)
            for idx, (label, color_hex, peaks) in enumerate(self._stem_peaks):
                top = ruler_h + idx * lane_h
                mid_y = top + lane_h / 2.0
                if idx > 0:
                    painter.setPen(QColor("#20242c"))
                    painter.drawLine(0, int(top), w, int(top))
                self._draw_lane(painter, peaks, w, mid_y, lane_h * 0.42, QColor(color_hex))
                painter.setPen(QColor(color_hex))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.drawText(8, int(top + 14), label.upper())
        elif self._mode == WaveformMode.STEREO and self._mix_peaks is not None:
            lane_h = body_h / 2.0
            for ch, title in enumerate(("L", "R")):
                top = ruler_h + ch * lane_h
                mid_y = top + lane_h / 2.0
                if ch == 1:
                    painter.setPen(QColor("#20242c"))
                    painter.drawLine(0, int(top), w, int(top))
                self._draw_lane(painter, self._mix_peaks[:, ch], w, mid_y, lane_h * 0.42, QColor("#5098e8"))
                painter.setPen(QColor("#8e96a6"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.drawText(8, int(top + 14), title)
        elif self._mix_peaks is not None:
            mono = np.mean(self._mix_peaks, axis=1)
            mid_y = ruler_h + body_h / 2.0
            self._draw_lane(painter, mono, w, mid_y, body_h * 0.42, QColor("#5098e8"))

        # Playhead
        if self._duration > 0:
            px = int((self._playhead / self._duration) * w)
            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            painter.drawLine(px, 0, px, h)

    @staticmethod
    def _draw_lane(painter: QPainter, peaks: np.ndarray, width: int, mid_y: float, amp: float, color: QColor) -> None:
        if len(peaks) == 0:
            return
        painter.setPen(QPen(color, 1))
        n = len(peaks)
        for x in range(width):
            idx = min(n - 1, int((x / max(1, width)) * n))
            val = float(peaks[idx]) * amp
            painter.drawLine(x, int(mid_y - val), x, int(mid_y + val))

    def _seek_from_x(self, x: float) -> None:
        if self._duration <= 0 or self.width() <= 0:
            return
        ratio = max(0.0, min(1.0, x / float(self.width())))
        self.seek_requested.emit(ratio * self._duration)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._has_audio:
            self._dragging = True
            self._seek_from_x(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._seek_from_x(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self.file_dropped.emit(local)
