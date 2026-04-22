"""
VisualizerWidget — the image canvas with real-time scan effects.

Effects:
  • The current scan column glows with a vertical bar + outer halo.
  • Bright pixels emit expanding ring ripples as the scan passes.
  • A wave-form trail is painted just behind the scan line from the
    current amplitude data, visualising the sound directly on the image.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from PySide6.QtCore  import Qt, QTimer, QPointF, QRectF
from PySide6.QtGui   import (
    QPainter, QImage, QColor, QPen, QLinearGradient, QRadialGradient,
    QBrush,
)
from PySide6.QtWidgets import QWidget


# ---------------------------------------------------------------------------
# Ripple data class
# ---------------------------------------------------------------------------
@dataclass
class _Ripple:
    cx: float
    cy: float
    max_r: float
    color: QColor
    radius: float = 0.0
    life:   float = 1.0           # 1 → 0
    speed:  float = field(default=0.0)

    def __post_init__(self):
        self.speed = self.max_r / 25.0  # 25 ticks to expand fully

    def tick(self) -> bool:
        """Advance one animation frame. Returns False when dead."""
        self.radius += self.speed
        self.life   -= 1.0 / 25.0
        return self.life > 0.0


# ---------------------------------------------------------------------------
# Main widget
# ---------------------------------------------------------------------------
class VisualizerWidget(QWidget):
    """Displays an image with animated scan line and acoustic ripple effects."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(500, 350)

        self._image: Optional[QImage]      = None
        self._scan_x_norm: float           = 0.0   # 0-1
        self._amplitudes:  np.ndarray      = np.zeros(64, dtype=np.float32)
        self._ripples: List[_Ripple]       = []

        # Settings (controlled by UI sliders)
        self.wave_density: int   = 12    # max ripples per scan tick
        self.ripple_threshold    = 0.35  # minimum amplitude to spawn ripple

        # Kick off the animation loop
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(30)   # ~33 fps

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_image(self, img: QImage) -> None:
        self._image = img
        self._ripples.clear()
        self.update()

    def update_scan(self, x_norm: float, amplitudes: np.ndarray) -> None:
        """Called each scan frame with new position and amplitude data."""
        self._scan_x_norm = x_norm
        self._amplitudes  = amplitudes

        # Spawn ripples for loud cells
        if self._image is not None:
            self._spawn_ripples(x_norm, amplitudes)

    def clear(self) -> None:
        self._image = None
        self._ripples.clear()
        self.update()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _spawn_ripples(self, x_norm: float, amplitudes: np.ndarray) -> None:
        cx = x_norm * self.width()
        n  = len(amplitudes)
        if n == 0:
            return

        # Sort indices by amplitude descending, take top N
        loud_idx = np.argsort(amplitudes)[::-1][: self.wave_density]
        for i in loud_idx:
            amp = float(amplitudes[i])
            if amp < self.ripple_threshold:
                break
            # freq_position: top of image = high freq → small y
            y_norm = 1.0 - (i / (n - 1)) if n > 1 else 0.5
            cy     = y_norm * self.height()

            hue = int((1.0 - y_norm) * 200 + 180) % 360  # cyan → blue gradient
            color = QColor.fromHsvF(hue / 360.0, 0.85, 1.0, 0.8)
            self._ripples.append(_Ripple(
                cx=cx, cy=cy,
                max_r=40.0 + amp * 60.0,
                color=color,
            ))

    def _tick(self) -> None:
        self._ripples = [r for r in self._ripples if r.tick()]
        # Cap total ripple count to maintain performance
        if len(self._ripples) > 200:
            self._ripples = self._ripples[-200:]
        self.update()

    # ------------------------------------------------------------------
    # Paint
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        # ── Background ──────────────────────────────────────────────
        p.fillRect(self.rect(), QColor("#0b0e14"))

        if self._image is None:
            p.setPen(QColor("#374151"))
            font = p.font()
            font.setPointSize(13)
            p.setFont(font)
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Drop or load an image to begin")
            return

        # ── Image ────────────────────────────────────────────────────
        p.drawImage(self.rect(), self._image)

        # ── Ripples (draw behind the scan line) ──────────────────────
        for r in self._ripples:
            alpha = int(r.life * 160)
            c = QColor(r.color)
            c.setAlpha(alpha)
            pen = QPen(c, 1.5)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(r.cx, r.cy), r.radius, r.radius * 0.55)

        # ── Waveform trail (amplitude bars just behind the scan) ─────
        self._draw_waveform_trail(p)

        # ── Scan line ────────────────────────────────────────────────
        self._draw_scan_line(p)

        p.end()

    def _draw_waveform_trail(self, p: QPainter) -> None:
        amps = self._amplitudes
        n    = len(amps)
        if n == 0:
            return

        scan_x = self._scan_x_norm * self.width()
        h      = self.height()
        trail_w = 40   # px wide trail

        p.setBrush(Qt.NoBrush)
        for i, amp in enumerate(amps):
            if amp < 0.05:
                continue
            y  = int((1.0 - i / (n - 1)) * h) if n > 1 else h // 2
            dx = amp * trail_w
            alpha = int(amp * 140)
            hue   = int((1.0 - i / (n - 1)) * 180 + 160) % 360
            c = QColor.fromHsvF(hue / 360.0, 1.0, 1.0, alpha / 255.0)
            pen = QPen(c, 1)
            p.setPen(pen)
            # Draw a small horizontal tick proportional to amplitude
            p.drawLine(
                QPointF(scan_x - dx, y),
                QPointF(scan_x,       y),
            )

    def _draw_scan_line(self, p: QPainter) -> None:
        x  = self._scan_x_norm * self.width()
        h  = self.height()

        # Outer halo (wide, very transparent)
        grad = QLinearGradient(x - 18, 0, x + 18, 0)
        grad.setColorAt(0.0, QColor(0, 242, 255, 0))
        grad.setColorAt(0.5, QColor(0, 242, 255, 55))
        grad.setColorAt(1.0, QColor(0, 242, 255, 0))
        p.fillRect(QRectF(x - 18, 0, 36, h), grad)

        # Inner glow
        grad2 = QLinearGradient(x - 4, 0, x + 4, 0)
        grad2.setColorAt(0.0, QColor(0, 242, 255, 0))
        grad2.setColorAt(0.5, QColor(0, 242, 255, 180))
        grad2.setColorAt(1.0, QColor(0, 242, 255, 0))
        p.fillRect(QRectF(x - 4, 0, 8, h), grad2)

        # Hard core line
        p.setPen(QPen(QColor(255, 255, 255, 220), 1.2))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
