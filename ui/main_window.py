"""
Main application window.
"""

from __future__ import annotations
import dataclasses
import os
import numpy as np
from PySide6.QtCore    import Qt, QTimer
from PySide6.QtGui     import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QSplitter,
    QTabWidget, QPushButton, QSlider, QLabel, QCheckBox,
    QFileDialog, QFrame, QSpacerItem, QSizePolicy, QComboBox,
)

from core.image_processor import ImageProcessor
from core.synth_engine     import SynthEngine, SCALES
from ui.visualizer         import VisualizerWidget
from ui.catalog            import CatalogPanel


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------

_STYLE = """
QMainWindow, QWidget {
    background-color: #0b0e14;
    color: #d1d5db;
    font-family: 'Segoe UI', 'Inter', system-ui, sans-serif;
    font-size: 13px;
}

QTabWidget::pane {
    border: none;
    background: #0b0e14;
}

QTabBar {
    background: #0b0e14;
}

QTabBar::tab {
    background: transparent;
    color: #4b5563;
    padding: 10px 28px;
    border: none;
    font-weight: 500;
    letter-spacing: 0.5px;
}

QTabBar::tab:selected {
    color: #00f2ff;
    border-bottom: 2px solid #00f2ff;
}

QTabBar::tab:hover:!selected {
    color: #9ca3af;
}

/* ── Side panel ── */
QWidget#SidePanel {
    background: #111827;
    border-right: 1px solid #1a2236;
}

/* ── Buttons ── */
QPushButton {
    background: #1f2937;
    color: #e5e7eb;
    border: 1px solid #374151;
    border-radius: 6px;
    padding: 9px 14px;
    font-weight: 500;
}

QPushButton:hover   { background: #263347; border-color: #4b5563; }
QPushButton:pressed { background: #1a2a40; }

QPushButton#PrimaryBtn {
    background: #00f2ff;
    color: #0b0e14;
    border: none;
    font-weight: 700;
    letter-spacing: 0.5px;
}
QPushButton#PrimaryBtn:hover { background: #33f6ff; }
QPushButton#StopBtn {
    background: #7f1d1d;
    color: #fca5a5;
    border: 1px solid #991b1b;
}
QPushButton#StopBtn:hover { background: #991b1b; }

/* ── Labels ── */
QLabel#SectionLabel {
    color: #9ca3af;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.2px;
}

/* ── Sliders ── */
QSlider::groove:horizontal {
    height: 4px;
    background: #1f2937;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #00f2ff;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #00f2ff55;
    border-radius: 2px;
}

/* ── Checkboxes ── */
QCheckBox { color: #9ca3af; spacing: 8px; }
QCheckBox::indicator {
    width: 16px; height: 16px;
    border: 1px solid #374151;
    border-radius: 4px;
    background: #1f2937;
}
QCheckBox::indicator:checked {
    background: #00f2ff;
    border-color: #00f2ff;
}

/* ── Line edit (in catalog) ── */
QLineEdit {
    background: #1f2937;
    color: #f3f4f6;
    border: 1px solid #374151;
    border-radius: 6px;
    padding: 8px 12px;
}
QLineEdit:focus { border-color: #00f2ff88; }

/* ── Scroll bars ── */
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #1f2937;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical { background: transparent; }

QScrollArea { border: none; }
"""


# ---------------------------------------------------------------------------
# Side panel helper
# ---------------------------------------------------------------------------

def _section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("SectionLabel")
    return lbl


def _slider(lo: int, hi: int, val: int) -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    return s


def _hline() -> QFrame:
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet("background-color: #1f2937; border: none;")
    return f


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VisionSonic")
        self.resize(1180, 720)

        # Core objects
        self._processor = ImageProcessor(num_cells=64)
        self._synth     = SynthEngine()

        # Scan state
        self._scanning   = False
        self._scan_norm  = 0.0        # 0-1
        self._smooth_amps = np.zeros(64, dtype=np.float32)  # EMA buffer
        self._smooth_alpha = 0.25     # 0=no change, 1=instant (raw)

        self._build_ui()
        self.setStyleSheet(_STYLE)

        # Scan timer ~50 fps
        self._scan_timer = QTimer(self)
        self._scan_timer.timeout.connect(self._scan_tick)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        self.setCentralWidget(tabs)

        # ── Tab 1: Sonifier ──────────────────────────────────────────
        sonifier_page = QWidget()
        h_layout = QHBoxLayout(sonifier_page)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(0)

        h_layout.addWidget(self._build_side_panel())

        self._visualizer = VisualizerWidget()
        h_layout.addWidget(self._visualizer, 1)

        # ── Tab 2: Space Catalog ─────────────────────────────────────
        self._catalog = CatalogPanel()
        self._catalog.image_ready.connect(self._load_image_from_path)

        tabs.addTab(sonifier_page, "  Sonifier  ")
        tabs.addTab(self._catalog, "  Space Catalog  ")
        self._tabs = tabs

    def _build_side_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("SidePanel")
        panel.setFixedWidth(270)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 28, 20, 24)
        layout.setSpacing(0)

        # ── Title ────────────────────────────────────────────────────
        title = QLabel("VISIONSONIC")
        title.setStyleSheet(
            "color: #00f2ff; font-size: 15px; font-weight: 700;"
            "letter-spacing: 2px; margin-bottom: 4px;"
        )
        layout.addWidget(title)
        sub = QLabel("Image Sonification")
        sub.setStyleSheet("color: #4b5563; font-size: 11px; margin-bottom: 24px;")
        layout.addWidget(sub)

        # ── Load / Scan controls ─────────────────────────────────────
        layout.addWidget(_section_label("IMAGE"))
        layout.addSpacing(8)

        self._btn_load = QPushButton("Load Image…")
        self._btn_load.clicked.connect(self._on_load_clicked)
        layout.addWidget(self._btn_load)

        layout.addSpacing(8)

        self._btn_play = QPushButton("START SCAN")
        self._btn_play.setObjectName("PrimaryBtn")
        self._btn_play.setEnabled(False)
        self._btn_play.clicked.connect(self._on_play_clicked)
        layout.addWidget(self._btn_play)

        layout.addSpacing(20)
        layout.addWidget(_hline())
        layout.addSpacing(20)

        # ── Scan speed ───────────────────────────────────────────────
        layout.addWidget(_section_label("SCAN SPEED"))
        layout.addSpacing(10)
        self._sld_speed = _slider(1, 100, 40)
        self._sld_speed.valueChanged.connect(self._update_speed)
        layout.addWidget(self._sld_speed)

        layout.addSpacing(18)

        # ── Wave density ─────────────────────────────────────────────
        layout.addWidget(_section_label("WAVE DENSITY"))
        layout.addSpacing(10)
        self._sld_density = _slider(1, 40, 12)
        self._sld_density.valueChanged.connect(self._update_density)
        layout.addWidget(self._sld_density)

        layout.addSpacing(18)

        # ── Frequency range ──────────────────────────────────────────
        layout.addWidget(_section_label("FREQUENCY RANGE"))
        layout.addSpacing(4)
        self._lbl_freq = QLabel("80 Hz — 4000 Hz")
        self._lbl_freq.setStyleSheet("color: #6b7280; font-size: 11px;")
        layout.addWidget(self._lbl_freq)
        layout.addSpacing(8)
        self._sld_base = _slider(40, 400, 80)
        self._sld_base.valueChanged.connect(self._update_freq)
        layout.addWidget(self._sld_base)
        layout.addSpacing(6)
        self._sld_max = _slider(1000, 8000, 4000)
        self._sld_max.valueChanged.connect(self._update_freq)
        layout.addWidget(self._sld_max)

        # ── Smoothing ────────────────────────────────────────────────
        layout.addWidget(_section_label("SMOOTHING"))
        layout.addSpacing(6)
        self._lbl_smooth = QLabel("25 %  (EMA α)")
        self._lbl_smooth.setStyleSheet("color: #6b7280; font-size: 11px;")
        layout.addWidget(self._lbl_smooth)
        layout.addSpacing(6)
        self._sld_smooth = _slider(1, 100, 25)
        self._sld_smooth.valueChanged.connect(self._update_smooth)
        layout.addWidget(self._sld_smooth)

        layout.addSpacing(20)
        layout.addWidget(_hline())
        layout.addSpacing(20)

        # ── Melodic settings ─────────────────────────────────────────
        layout.addWidget(_section_label("SCALE"))
        layout.addSpacing(8)
        self._cmb_scale = QComboBox()
        self._cmb_scale.addItems(["Spectral Blend (natural)"])
        self._cmb_scale.setCurrentIndex(0)
        self._cmb_scale.setEnabled(False)   # cosmetic only — blend is always on
        self._cmb_scale.setStyleSheet("""
            QComboBox {
                background: #1f2937;
                color: #f3f4f6;
                border: 1px solid #374151;
                border-radius: 6px;
                padding: 6px 10px;
            }
            QComboBox::drop-down { border: none; width: 0; }
            QComboBox QAbstractItemView {
                background: #1f2937;
                color: #f3f4f6;
                selection-background-color: #374151;
                border: 1px solid #374151;
            }
        """)
        self._cmb_scale.currentTextChanged.connect(self._update_scale)
        layout.addWidget(self._cmb_scale)

        layout.addSpacing(14)
        layout.addWidget(_section_label("FREQ BANDS"))
        layout.addSpacing(6)
        self._lbl_voices = QLabel("16 bands")
        self._lbl_voices.setStyleSheet("color: #6b7280; font-size: 11px;")
        layout.addWidget(self._lbl_voices)
        layout.addSpacing(6)
        self._sld_voices = _slider(4, 32, 16)
        self._sld_voices.valueChanged.connect(self._update_voices)
        layout.addWidget(self._sld_voices)

        layout.addSpacing(14)
        layout.addWidget(_section_label("HARMONIC RICHNESS"))
        layout.addSpacing(6)
        self._lbl_harmonic = QLabel("35 %")
        self._lbl_harmonic.setStyleSheet("color: #6b7280; font-size: 11px;")
        layout.addWidget(self._lbl_harmonic)
        layout.addSpacing(6)
        self._sld_harmonic = _slider(0, 100, 35)
        self._sld_harmonic.valueChanged.connect(self._update_harmonic)
        layout.addWidget(self._sld_harmonic)

        layout.addSpacing(20)
        layout.addWidget(_hline())
        layout.addSpacing(20)

        layout.addWidget(_section_label("OPTIONS"))
        layout.addSpacing(10)
        self._chk_color = QCheckBox("Color influence on timbre")
        self._chk_color.stateChanged.connect(self._update_color_influence)
        layout.addWidget(self._chk_color)

        layout.addStretch()
        return panel

    # ------------------------------------------------------------------
    # Slots / handlers
    # ------------------------------------------------------------------

    def _on_load_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)"
        )
        if path:
            self._load_image_from_path(path)

    def _load_image_from_path(self, path: str) -> None:
        try:
            rgb = self._processor.load(path)
        except FileNotFoundError as exc:
            print(f"[MainWindow] {exc}")
            return

        h, w, ch = rgb.shape
        q_img = QImage(rgb.data.tobytes(), w, h, ch * w, QImage.Format_RGB888)
        self._visualizer.set_image(q_img.copy())
        self._btn_play.setEnabled(True)
        self._scan_norm = 0.0
        # Switch to Sonifier tab
        self._tabs.setCurrentIndex(0)

    def _on_play_clicked(self) -> None:
        if not self._scanning:
            self._start_scan()
        else:
            self._stop_scan()

    def _start_scan(self) -> None:
        self._scanning = True
        self._btn_play.setText("STOP SCAN")
        self._btn_play.setObjectName("StopBtn")
        self._btn_play.setStyleSheet("")   # force re-apply from stylesheet
        self._synth.start()
        interval_ms = max(10, int(1000 / 60))
        self._scan_timer.start(interval_ms)

    def _stop_scan(self) -> None:
        self._scanning = False
        self._scan_timer.stop()
        self._synth.stop()
        self._btn_play.setText("START SCAN")
        self._btn_play.setObjectName("PrimaryBtn")
        self._btn_play.setStyleSheet("")

    def _scan_tick(self) -> None:
        if not self._scanning:
            return

        speed = self._sld_speed.value() / 2000.0
        self._scan_norm = (self._scan_norm + speed) % 1.0

        sl = self._processor.get_slice(self._scan_norm)

        # Exponential Moving Average smoothing on amplitudes
        α = self._smooth_alpha
        self._smooth_amps = α * sl.amplitudes + (1.0 - α) * self._smooth_amps

        # Feed smoothed amplitudes to synth and visualizer
        smooth_sl = dataclasses.replace(sl, amplitudes=self._smooth_amps.copy())
        self._synth.push_slice(smooth_sl)
        self._visualizer.update_scan(self._scan_norm, self._smooth_amps)

    def _update_speed(self, _: int) -> None:
        pass  # speed is read live in _scan_tick

    def _update_density(self, val: int) -> None:
        self._visualizer.wave_density = val

    def _update_freq(self, _: int) -> None:
        base = self._sld_base.value()
        top  = self._sld_max.value()
        self._lbl_freq.setText(f"{base} Hz — {top} Hz")
        self._synth.set_frequency_range(float(base), float(top))

    def _update_scale(self, name: str) -> None:
        self._synth.scale_name = name

    def _update_voices(self, val: int) -> None:
        self._synth.max_voices = val
        self._lbl_voices.setText(f"{val} bands")

    def _update_harmonic(self, val: int) -> None:
        self._synth.harmonic_gain = val / 100.0
        self._lbl_harmonic.setText(f"{val} %")

    def _update_smooth(self, val: int) -> None:
        self._smooth_alpha = val / 100.0
        self._lbl_smooth.setText(f"{val} %  (EMA α)")

    def _update_color_influence(self, state: int) -> None:
        self._synth.color_influence = bool(state)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        self._stop_scan()
        event.accept()
