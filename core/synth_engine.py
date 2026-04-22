"""
Audio synthesizer engine.

Design goals
------------
* Zero-copy, low-latency callback (sounddevice OutputStream).
* No "output underflow": the callback always produces exactly *frames* samples,
  even if parameters haven't been updated yet.
* Smooth parameter interpolation to avoid clicks when frequencies/amplitudes
  change between frames.
* Thread-safe parameter handoff via a simple double-buffer (no locks in the
  hot path; Python GIL is sufficient here).
"""

import numpy as np
import sounddevice as sd
import threading
from typing import Optional
from core.image_processor import ScanSlice


# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------
_SAMPLE_RATE   = 44100
_BLOCKSIZE     = 1024      # ~23 ms – large enough to avoid underflow on most systems
_DTYPE         = "float32"
_MAX_CELLS     = 128       # upper bound for pre-allocated phase array


class SynthEngine:
    """
    Real-time additive synthesizer driven by ScanSlice data.

    Each cell in the slice maps to one sine-wave partial:
      • freq_position → frequency on a log scale between base_hz and max_hz
      • amplitude     → gain of that partial
      • hue           → (optional) small harmonic distortion / timbre shift
    """

    def __init__(
        self,
        base_hz: float = 80.0,
        max_hz: float  = 4000.0,
        sample_rate: int = _SAMPLE_RATE,
        blocksize: int   = _BLOCKSIZE,
    ):
        self.sample_rate = sample_rate
        self.blocksize   = blocksize
        self.base_hz     = base_hz
        self.max_hz      = max_hz
        self.color_influence = False   # toggled by UI

        # Pre-allocate per-partial state (phase is continuous across blocks)
        self._phases = np.zeros(_MAX_CELLS, dtype=np.float64)

        # "Back-buffer" written by the UI thread, swapped in callback
        self._lock          = threading.Lock()
        self._pending_slice: Optional[ScanSlice] = None

        # Current working slice (only touched in callback)
        self._cur_freqs: np.ndarray = np.zeros(_MAX_CELLS, dtype=np.float32)
        self._cur_amps:  np.ndarray = np.zeros(_MAX_CELLS, dtype=np.float32)
        self._cur_n      = 0          # active cell count

        # Smooth-over: previous amplitudes for linear cross-fade per block
        self._prev_amps: np.ndarray = np.zeros(_MAX_CELLS, dtype=np.float32)

        self._stream: Optional[sd.OutputStream] = None

    # ------------------------------------------------------------------
    # Public API (called from UI thread)
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Open and start the audio output stream."""
        if self._stream is not None:
            return
        self._stream = sd.OutputStream(
            samplerate  = self.sample_rate,
            blocksize   = self.blocksize,
            channels    = 1,
            dtype       = _DTYPE,
            callback    = self._audio_callback,
            latency     = "low",
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop and close the audio output stream."""
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self._phases[:] = 0.0

    def push_slice(self, sl: ScanSlice) -> None:
        """Send new scan data to the synthesizer (UI → audio thread)."""
        with self._lock:
            self._pending_slice = sl

    def set_frequency_range(self, base_hz: float, max_hz: float) -> None:
        self.base_hz = base_hz
        self.max_hz  = max_hz

    # ------------------------------------------------------------------
    # Private: audio callback (runs in audio thread, must not block)
    # ------------------------------------------------------------------

    def _audio_callback(
        self,
        outdata: np.ndarray,
        frames:  int,
        time,
        status,
    ) -> None:
        # --- Swap in new parameters if available ---
        with self._lock:
            sl = self._pending_slice
            self._pending_slice = None

        if sl is not None:
            n = len(sl.freq_positions)
            n = min(n, _MAX_CELLS)

            # Compute new target frequencies
            log_ratio = np.log(self.max_hz / self.base_hz)
            self._cur_freqs[:n] = self.base_hz * np.exp(
                sl.freq_positions[:n] * log_ratio
            ).astype(np.float32)

            # Optionally modulate amplitude with hue
            new_amps = sl.amplitudes[:n].copy()
            if self.color_influence:
                # Hue shifts the harmonic content; here we use it to add
                # a subtle amplitude envelope shaped by colour warmth.
                # Warm hues (red ≈ 0) boost amplitude slightly.
                warmth = 1.0 - np.abs(sl.hues[:n] - 0.0)  # peaks at hue=0
                new_amps = np.clip(new_amps * (0.85 + 0.3 * warmth), 0.0, 1.0)

            self._prev_amps[:n] = self._cur_amps[:n]
            self._cur_amps[:n]  = new_amps.astype(np.float32)
            self._cur_n = n

        # --- Synthesize samples ---
        n = self._cur_n
        if n == 0:
            outdata[:] = 0.0
            return

        # Time axis (use float64 for phase accumulation accuracy)
        t = np.arange(frames, dtype=np.float64) / self.sample_rate

        mixed = np.zeros(frames, dtype=np.float64)

        for i in range(n):
            freq = float(self._cur_freqs[i])
            amp_start = float(self._prev_amps[i])
            amp_end   = float(self._cur_amps[i])

            # Linear amplitude ramp → prevents click on parameter change
            amp_ramp = np.linspace(amp_start, amp_end, frames, dtype=np.float64)

            # Continuous-phase sine
            phase_start = self._phases[i]
            wave  = np.sin(2.0 * np.pi * (freq * t + phase_start))
            mixed += amp_ramp * wave

            # Advance phase (keep in [0,1) to avoid float64 drift)
            self._phases[i] = (phase_start + freq * frames / self.sample_rate) % 1.0

        # Soft-clip and normalise
        if n > 0:
            # Scale by 1/sqrt(n) to approximate equal-loudness mix
            mixed *= (1.0 / (n ** 0.5))
        mixed = np.tanh(mixed * 2.0) * 0.5   # soft saturation, max ±0.5

        outdata[:, 0] = mixed.astype(np.float32)
