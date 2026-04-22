"""
Space Catalog panel — search NASA images and click to sonify.

Fixes vs previous version:
  • _SearchWorker / _ThumbWorker store both thread AND worker as instance vars
    so neither gets GC'd while running (fixes "QThread destroyed while running").
  • "Searching…" is a centred, animated overlay over the grid area.
  • Thumbnail fetches are batched into a single thread.
"""

from __future__ import annotations
import tempfile
from typing import List, Optional

from PySide6.QtCore    import Qt, QThread, Signal, QObject, QTimer
from PySide6.QtGui     import QImage, QPixmap, QMovie
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton,
    QScrollArea, QGridLayout, QLabel, QFrame, QStackedLayout,
)

from api.nasa_client import NasaClient, NasaImage


# ---------------------------------------------------------------------------
# Worker objects (QObject, moved to QThread)
# ---------------------------------------------------------------------------

class _SearchWorker(QObject):
    finished = Signal(list)    # List[NasaImage]

    def __init__(self, client: NasaClient, query: str, limit: int):
        super().__init__()
        self._client = client
        self._query  = query
        self._limit  = limit

    def run(self) -> None:
        results = self._client.search(self._query, self._limit)
        self.finished.emit(results)


class _ThumbWorker(QObject):
    one_ready = Signal(str, bytes)   # nasa_id, thumb bytes
    done      = Signal()             # emitted after all thumbs are fetched

    def __init__(self, client: NasaClient, images: List[NasaImage]):
        super().__init__()
        self._client = client
        self._images = images

    def run(self) -> None:
        for img in self._images:
            data = self._client.fetch_thumb_bytes(img.thumb_url)
            if data:
                self.one_ready.emit(img.nasa_id, data)
        self.done.emit()   # signal the thread it can quit


class _DownloadWorker(QObject):
    finished = Signal(str)   # local temp file path ("" on failure)

    def __init__(self, client: NasaClient, image: NasaImage):
        super().__init__()
        self._client = client
        self._image  = image

    def run(self) -> None:
        data = self._client.get_image_bytes(self._image)
        if data:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.write(data)
            tmp.close()
            self.finished.emit(tmp.name)
        else:
            self.finished.emit("")


# ---------------------------------------------------------------------------
# Helper: spinning "Loading…" overlay
# ---------------------------------------------------------------------------

class _LoadingOverlay(QWidget):
    """Semi-transparent centred loading indicator drawn on top of the grid."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hide()

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)

        self._dots_lbl = QLabel("Searching")
        self._dots_lbl.setAlignment(Qt.AlignCenter)
        self._dots_lbl.setStyleSheet(
            "color: #00f2ff; font-size: 20px; font-weight: 600;"
            "background: transparent; border: none;"
        )
        layout.addWidget(self._dots_lbl)

        hint = QLabel("Connecting to NASA Image Library…")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet(
            "color: #4b5563; font-size: 12px;"
            "background: transparent; border: none;"
        )
        layout.addWidget(hint)

        # Animate the dots
        self._dot_count = 0
        self._dot_timer = QTimer(self)
        self._dot_timer.timeout.connect(self._tick_dots)

    def show_loading(self) -> None:
        self.resize(self.parent().size())
        self._dot_count = 0
        self._dot_timer.start(400)
        self.raise_()
        self.show()

    def hide_loading(self) -> None:
        self._dot_timer.stop()
        self.hide()

    def _tick_dots(self) -> None:
        self._dot_count = (self._dot_count + 1) % 4
        self._dots_lbl.setText("Searching" + "." * self._dot_count)

    def resizeEvent(self, ev) -> None:        # noqa: N802
        if self.parent():
            self.resize(self.parent().size())


# ---------------------------------------------------------------------------
# Image card
# ---------------------------------------------------------------------------

class _ImageCard(QFrame):
    sonify_requested = Signal(object)    # NasaImage

    _THUMB_W, _THUMB_H = 224, 138

    def __init__(self, image: NasaImage, parent=None):
        super().__init__(parent)
        self.nasa_image = image
        self.setFixedSize(248, 228)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("""
            QFrame {
                background: #161d2b;
                border: 1px solid #1f2937;
                border-radius: 10px;
            }
            QFrame:hover { border: 1px solid #00f2ff55; }
        """)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 10)
        lay.setSpacing(6)

        self._thumb = QLabel()
        self._thumb.setFixedSize(self._THUMB_W, self._THUMB_H)
        self._thumb.setAlignment(Qt.AlignCenter)
        self._thumb.setStyleSheet("border-radius: 6px; background: #0b0e14; border: none;")
        lay.addWidget(self._thumb)

        lbl = QLabel(image.title[:44] + ("…" if len(image.title) > 44 else ""))
        lbl.setWordWrap(True)
        lbl.setFixedHeight(32)
        lbl.setStyleSheet("color: #d1d5db; font-size: 11px; border: none;")
        lay.addWidget(lbl)

        btn = QPushButton("Sonify")
        btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #00f2ff;
                border: 1px solid #00f2ff55;
                border-radius: 5px;
                padding: 5px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover { background: #00f2ff22; }
        """)
        btn.clicked.connect(lambda: self.sonify_requested.emit(image))
        lay.addWidget(btn)

    def set_thumbnail(self, data: bytes) -> None:
        qimg = QImage.fromData(data)
        if not qimg.isNull():
            pix = QPixmap.fromImage(qimg).scaled(
                self._THUMB_W, self._THUMB_H,
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self._thumb.setPixmap(pix)


# ---------------------------------------------------------------------------
# Catalog panel
# ---------------------------------------------------------------------------

class CatalogPanel(QWidget):
    """Tab panel: search + grid of NASA image cards."""
    image_ready = Signal(str)   # local file path → load into sonifier

    def __init__(self, parent=None):
        super().__init__(parent)
        self._client = NasaClient()
        self._cards: dict[str, _ImageCard] = {}

        # Keep strong refs to threads + workers while running
        self._search_thread: Optional[QThread]  = None
        self._search_worker: Optional[_SearchWorker] = None
        self._thumb_thread:  Optional[QThread]  = None
        self._thumb_worker:  Optional[_ThumbWorker]  = None
        self._dl_thread:     Optional[QThread]  = None
        self._dl_worker:     Optional[_DownloadWorker] = None

        self._build_ui()
        # Load defaults after the event loop starts so the overlay can resize
        QTimer.singleShot(200, self._load_defaults)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 20)
        root.setSpacing(14)

        # Search bar row
        bar_row = QHBoxLayout()
        bar_row.setSpacing(10)

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText(
            "Search NASA image library  (e.g. Nebula, Mars, Jupiter…)"
        )
        self._search_edit.setFixedHeight(40)
        self._search_edit.returnPressed.connect(self._on_search)

        self._search_btn = QPushButton("Search")
        self._search_btn.setFixedSize(90, 40)
        self._search_btn.setCursor(Qt.PointingHandCursor)
        self._search_btn.clicked.connect(self._on_search)

        bar_row.addWidget(self._search_edit)
        bar_row.addWidget(self._search_btn)
        root.addLayout(bar_row)

        # Grid area with overlay — use a container widget so overlay can cover it
        self._grid_container = QWidget()
        self._grid_container.setStyleSheet("background: transparent;")
        grid_vlayout = QVBoxLayout(self._grid_container)
        grid_vlayout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        self._grid_host = QWidget()
        self._grid_host.setStyleSheet("background: transparent;")
        self._grid = QGridLayout(self._grid_host)
        self._grid.setSpacing(16)
        self._grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll.setWidget(self._grid_host)
        grid_vlayout.addWidget(scroll)

        # Overlay sits on top of the scroll area inside grid_container
        self._overlay = _LoadingOverlay(self._grid_container)

        root.addWidget(self._grid_container, 1)

        # Status bar
        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._status.setStyleSheet("color: #4b5563; font-size: 11px;")
        root.addWidget(self._status)

    def resizeEvent(self, ev) -> None:      # noqa: N802
        super().resizeEvent(ev)
        # Keep overlay in sync with its parent
        if hasattr(self, "_overlay"):
            self._overlay.resize(self._grid_container.size())

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _load_defaults(self) -> None:
        self._search_edit.setText("nebula Hubble deep space")
        self._run_search("nebula Hubble deep space", limit=12)

    def _on_search(self) -> None:
        q = self._search_edit.text().strip()
        if q:
            self._run_search(q)

    def _run_search(self, query: str, limit: int = 12) -> None:
        self._clear_grid()
        self._overlay.show_loading()
        self._search_btn.setEnabled(False)
        self._set_status("")

        # Create thread + worker, keep strong refs
        self._search_thread = QThread()
        self._search_worker = _SearchWorker(self._client, query, limit)
        self._search_worker.moveToThread(self._search_thread)

        self._search_thread.started.connect(self._search_worker.run)
        self._search_worker.finished.connect(self._on_search_done)
        self._search_worker.finished.connect(self._search_thread.quit)
        self._search_thread.finished.connect(self._on_search_thread_done)
        self._search_thread.start()

    def _on_search_done(self, results: List[NasaImage]) -> None:
        self._overlay.hide_loading()
        self._search_btn.setEnabled(True)
        if not results:
            self._set_status("No results found.")
            return
        self._set_status(f"{len(results)} images")
        self._populate_grid(results)

    def _on_search_thread_done(self) -> None:
        # Safe to release now
        self._search_thread = None
        self._search_worker = None

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------

    def _clear_grid(self) -> None:
        self._cards.clear()
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    def _populate_grid(self, images: List[NasaImage]) -> None:
        cols = 3
        for idx, img in enumerate(images):
            card = _ImageCard(img)
            card.sonify_requested.connect(self._on_sonify_requested)
            self._cards[img.nasa_id] = card
            self._grid.addWidget(card, idx // cols, idx % cols)
        self._fetch_thumbs(images)

    # ------------------------------------------------------------------
    # Thumbnails
    # ------------------------------------------------------------------

    def _fetch_thumbs(self, images: List[NasaImage]) -> None:
        self._thumb_thread = QThread()
        self._thumb_worker = _ThumbWorker(self._client, images)
        self._thumb_worker.moveToThread(self._thumb_thread)

        self._thumb_thread.started.connect(self._thumb_worker.run)
        self._thumb_worker.one_ready.connect(self._on_thumb_ready)
        self._thumb_worker.done.connect(self._thumb_thread.quit)   # ← fix: quit the thread
        self._thumb_thread.finished.connect(self._on_thumb_thread_done)
        self._thumb_thread.start()

    def _on_thumb_ready(self, nasa_id: str, data: bytes) -> None:
        card = self._cards.get(nasa_id)
        if card:
            card.set_thumbnail(data)

    def _on_thumb_thread_done(self) -> None:
        self._thumb_thread = None
        self._thumb_worker = None

    # ------------------------------------------------------------------
    # Download & sonify
    # ------------------------------------------------------------------

    def _on_sonify_requested(self, image: NasaImage) -> None:
        self._set_status(f'Downloading "{image.title[:36]}"…')
        self._dl_thread = QThread()
        self._dl_worker = _DownloadWorker(self._client, image)
        self._dl_worker.moveToThread(self._dl_thread)

        self._dl_thread.started.connect(self._dl_worker.run)
        self._dl_worker.finished.connect(self._on_download_done)
        self._dl_thread.finished.connect(self._on_dl_thread_done)
        self._dl_thread.start()

    def _on_download_done(self, path: str) -> None:
        if path:
            self._set_status("Ready — switching to Sonifier.")
            self.image_ready.emit(path)
        else:
            self._set_status("Download failed. Try another image.")
        self._dl_thread.quit()

    def _on_dl_thread_done(self) -> None:
        self._dl_thread = None
        self._dl_worker = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set_status(self, msg: str) -> None:
        self._status.setText(msg)
