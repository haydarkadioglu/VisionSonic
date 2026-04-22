"""
Image processor: loads an image, extracts per-column data for the sonifier.
"""
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional


@dataclass
class ScanSlice:
    """One vertical slice of the image, ready to drive the synthesizer."""
    # Normalized 0-1 frequency positions (0=low, 1=high); one per cell
    freq_positions: np.ndarray
    # Normalized 0-1 amplitudes; one per cell
    amplitudes: np.ndarray
    # HSV hue values 0-1 for color influence; one per cell
    hues: np.ndarray


class ImageProcessor:
    """Loads an image and vends ScanSlice objects for any x position."""

    def __init__(self, num_cells: int = 64):
        """
        Parameters
        ----------
        num_cells : int
            How many vertical bins to divide the image into.
            Each bin maps to one simultaneous frequency.
        """
        self.num_cells = num_cells
        self._gray: Optional[np.ndarray] = None
        self._hsv: Optional[np.ndarray] = None
        self.width = 0
        self.height = 0
        self.filepath: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, path: str) -> np.ndarray:
        """Load image from *path*.  Returns the RGB uint8 array."""
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(f"Cannot open image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        self._hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        self._hsv[..., 0] /= 180.0   # hue → 0-1
        self._hsv[..., 1] /= 255.0   # saturation → 0-1
        self._hsv[..., 2] /= 255.0   # value → 0-1
        self.height, self.width = self._gray.shape
        self.filepath = path
        return rgb

    def is_loaded(self) -> bool:
        return self._gray is not None

    def get_slice(self, x_norm: float) -> ScanSlice:
        """
        Return a ScanSlice for the given normalised x position [0, 1].
        The image column is divided into *num_cells* bins; each bin is
        averaged so we get one frequency+amplitude pair per bin.
        """
        if not self.is_loaded():
            empty = np.zeros(self.num_cells, dtype=np.float32)
            return ScanSlice(empty.copy(), empty.copy(), empty.copy())

        col_idx = int(np.clip(x_norm, 0.0, 1.0) * (self.width - 1))

        gray_col = self._gray[:, col_idx]          # shape (H,)
        hue_col  = self._hsv[:, col_idx, 0]        # shape (H,)

        cell_h = self.height / self.num_cells
        freq_positions = np.zeros(self.num_cells, dtype=np.float32)
        amplitudes     = np.zeros(self.num_cells, dtype=np.float32)
        hues           = np.zeros(self.num_cells, dtype=np.float32)

        for i in range(self.num_cells):
            y0 = int(i * cell_h)
            y1 = int((i + 1) * cell_h)
            y1 = max(y1, y0 + 1)  # at least one pixel

            amplitudes[i]     = float(np.mean(gray_col[y0:y1]))
            hues[i]           = float(np.mean(hue_col[y0:y1]))
            # Invert so top of image = high frequency (musical convention)
            freq_positions[i] = 1.0 - (i / (self.num_cells - 1))

        return ScanSlice(freq_positions, amplitudes, hues)
