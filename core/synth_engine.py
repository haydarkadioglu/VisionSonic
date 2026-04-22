"""
Audio synthesizer engine — spectral band mixer.

Approach
--------
Rather than one oscillator per image cell (noisy) or scale-quantized notes
(artificial), we divide the full frequency range into N *spectral bands*.
Every image cell is mapped to a band by its frequency position; the band's
driving amplitude is the **weighted mean** of all cells that fall into it.
This produces a smooth, natural blend — like a low-resolution spectrogram
played back in real time.

No scale quantization, no polyphony limit.  The blending is inherent.
"""

import math
import numpy as np
import sounddevice as sd
import threading
from typing import Optional
from core.image_processor import ScanSlice


_SAMPLE_RATE = 44100
_BLOCKSIZE   = 1024       # ~23 ms — avoids underflow
_DTYPE       = "float32"

# Expose this so the UI can display scale names (kept as no-op for compat)
SCALES = {"None (raw blend)": []}


class SynthEngine:
    """
    Spectral-band additive synthesizer.

    The frequency axis is divided into *num_bands* logarithmically-spaced
    bands.  Image cells are bucketed into bands and the resulting mean
    amplitude drives one sine oscillator per band.  Smooth, no artifacts.
    """

    def __init__(
        self,
        base_hz:     float = 80.0,
        max_hz:      float = 4000.0,
        num_bands:   int   = 16,
        sample_rate: int   = _SAMPLE_RATE,
        blocksize:   int   = _BLOCKSIZE,
    ):
        self.sample_rate = sample_rate
        self.blocksize   = blocksize
        self.base_hz     = base_hz
        self.max_hz      = max_hz
        self.num_bands   = num_bands

        # UI-exposed tunables
        self.harmonic_gain   = 0.0    # 2nd harmonic (0 = off, more natural)
        self.color_influence = False
        self.scale_name      = "None (raw blend)"   # API compat, not used
        self._max_voices_val = num_bands             # backing field

        # Continuous phases per band (fundamental + harmonic)
        self._phases_f = np.zeros(num_bands, dtype=np.float64)
        self._phases_h = np.zeros(num_bands, dtype=np.float64)

        # Band center frequencies (log-spaced, fixed until range changes)
        self._band_freqs = self._compute_band_freqs()

        # Double-buffer
        self._lock = threading.Lock()
        self._pending: Optional[ScanSlice] = None

        # Current + previous band amplitudes for linear interpolation
        self._cur_amps  = np.zeros(num_bands, dtype=np.float64)
        self._prev_amps = np.zeros(num_bands, dtype=np.float64)

        self._stream: Optional[sd.OutputStream] = None

    # ------------------------------------------------------------------
    # max_voices ↔ num_bands bridge (UI compatibility)
    # ------------------------------------------------------------------

    @property
    def max_voices(self) -> int:
        return self.num_bands

    @max_voices.setter
    def max_voices(self, v: int) -> None:
        v = max(2, int(v))
        if v != self.num_bands:
            with self._lock:
                self.num_bands   = v
                self._phases_f   = np.zeros(v, dtype=np.float64)
                self._phases_h   = np.zeros(v, dtype=np.float64)
                self._cur_amps   = np.zeros(v, dtype=np.float64)
                self._prev_amps  = np.zeros(v, dtype=np.float64)
                self._band_freqs = self._compute_band_freqs()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._stream is not None:
            return
        self._phases_f[:] = 0.0
        self._phases_h[:] = 0.0
        self._stream = sd.OutputStream(
            samplerate = self.sample_rate,
            blocksize  = self.blocksize,
            channels   = 1,
            dtype      = _DTYPE,
            callback   = self._audio_callback,
            latency    = "low",
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None

    def push_slice(self, sl: ScanSlice) -> None:
        with self._lock:
            self._pending = sl

    def set_frequency_range(self, base_hz: float, max_hz: float) -> None:
        with self._lock:
            self.base_hz      = base_hz
            self.max_hz       = max_hz
            self._band_freqs  = self._compute_band_freqs()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_band_freqs(self) -> np.ndarray:
        """Log-spaced center frequencies for each band."""
        return np.geomspace(self.base_hz, self.max_hz, self.num_bands)

    def _slice_to_band_amps(self, sl: ScanSlice) -> np.ndarray:
        """
        Bucket each image cell into the nearest band and return the
        weighted-mean amplitude for every band.
        """
        n = len(sl.freq_positions)
        band_sum   = np.zeros(self.num_bands, dtype=np.float64)
        band_count = np.zeros(self.num_bands, dtype=np.float64)

        log_base   = math.log(self.base_hz)
        log_range  = math.log(self.max_hz) - log_base

        for i in range(n):
            fp  = float(sl.freq_positions[i])
            amp = float(sl.amplitudes[i])

            # Which band? (freq_position is already 0-1 in log space)
            b = int(fp * (self.num_bands - 1) + 0.5)
            b = max(0, min(self.num_bands - 1, b))

            # Weight by amplitude so bright pixels dominate the blend
            band_sum[b]   += amp * amp   # squared = energy-weighted
            band_count[b] += amp if amp > 0 else 1e-9

        # Amplitude = sqrt(energy / count)  → RMS-like blend
        result = np.zeros(self.num_bands, dtype=np.float64)
        mask = band_count > 0
        result[mask] = np.sqrt(band_sum[mask] / band_count[mask])

        # Optional hue modulation
        if self.color_influence:
            # Map each band's average hue to a small boost
            hue_sum   = np.zeros(self.num_bands, dtype=np.float64)
            hue_cnt   = np.zeros(self.num_bands, dtype=np.float64)
            for i in range(n):
                fp = float(sl.freq_positions[i])
                b  = int(fp * (self.num_bands - 1) + 0.5)
                b  = max(0, min(self.num_bands - 1, b))
                hue_sum[b] += float(sl.hues[i])
                hue_cnt[b] += 1
            hue_avg = np.where(hue_cnt > 0, hue_sum / hue_cnt, 0.5)
            warmth  = 1.0 - np.abs(hue_avg)   # peaks at hue=0 (red)
            result  = np.clip(result * (0.85 + 0.3 * warmth), 0.0, 1.0)

        return result

    # ------------------------------------------------------------------
    # Audio callback
    # ------------------------------------------------------------------

    def _audio_callback(self, outdata, frames, time, status) -> None:
        with self._lock:
            sl = self._pending
            self._pending = None

            if sl is not None:
                self._prev_amps[:] = self._cur_amps
                self._cur_amps[:]  = self._slice_to_band_amps(sl)

            n      = self.num_bands
            t      = np.arange(frames, dtype=np.float64) / self.sample_rate
            mixed  = np.zeros(frames,  dtype=np.float64)
            TWO_PI = 2.0 * np.pi

            for i in range(n):
                freq      = float(self._band_freqs[i])
                amp_start = self._prev_amps[i]
                amp_end   = self._cur_amps[i]
                ramp      = np.linspace(amp_start, amp_end, frames)

                # Fundamental
                pf   = self._phases_f[i]
                wave = np.sin(TWO_PI * (freq * t + pf))
                mixed += ramp * wave
                self._phases_f[i] = (pf + freq * frames / self.sample_rate) % 1.0

                # Optional 2nd harmonic
                if self.harmonic_gain > 0.0:
                    freq2 = freq * 2.0
                    ph    = self._phases_h[i]
                    mixed += ramp * self.harmonic_gain * np.sin(TWO_PI * (freq2 * t + ph))
                    self._phases_h[i] = (ph + freq2 * frames / self.sample_rate) % 1.0

            # RMS normalise + soft-clip
            if n > 0:
                mixed *= 1.0 / (n ** 0.5)
            mixed  = np.tanh(mixed * 1.8) * 0.5
            outdata[:, 0] = mixed.astype(np.float32)
