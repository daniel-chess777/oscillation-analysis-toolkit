"""
The analysis itself: rolling windows, Welch's method, and the strongest peak per band.

A power-grid oscillation is hard to see in a raw time series, because it is small next to the
signal it rides on. In the frequency domain it is a peak. This module cuts a signal into
five-minute windows, estimates each window's power spectrum, and reports the strongest peak in
each of four engineering-defined frequency bands.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import welch

FS = 60.0                # PMU reporting rate, samples per second
WINDOW_SECONDS = 300     # five-minute windows
SEGMENT = 1024           # Welch segment length: 60 / 1024 = 0.059 Hz between frequency points


@dataclass(frozen=True)
class Band:
    label: str
    fmin: float
    fmax: float
    colour: str


BANDS = (
    Band("0.01-0.15 Hz", 0.01, 0.15, "#B48CFF"),
    Band("0.15-1 Hz", 0.15, 1.0, "#7FB0FF"),
    Band("1-5 Hz", 1.0, 5.0, "#6EDC82"),
    Band("5-15 Hz", 5.0, 15.0, "#FF8A3D"),
)


def clean(values) -> np.ndarray:
    """Fill gaps by interpolation. Filling them with zeros would add a step to the signal, and a
    step spreads power across every frequency."""
    x = np.asarray(values, dtype=float).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        raise ValueError("signal has no valid samples")
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def welch_spectrum(values, fs: float = FS, segment: int = SEGMENT) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density: overlapping segments, averaged. SciPy removes each segment's mean,
    so the signal's constant level does not hide the oscillations."""
    x = clean(values)
    return welch(x, fs=fs, nperseg=min(segment, x.size))


def band_peaks(freqs: np.ndarray, psd: np.ndarray) -> list[tuple[float, float] | None]:
    """(frequency, power) of the strongest point in each band; None if a band has no points."""
    peaks = []
    for band in BANDS:
        mask = (freqs >= band.fmin) & (freqs < band.fmax)
        if not mask.any():
            peaks.append(None)
            continue
        i = int(np.argmax(psd[mask]))
        peaks.append((float(freqs[mask][i]), float(psd[mask][i])))
    return peaks


def dominant_band(peaks) -> int:
    """Index of the band whose peak is the strongest."""
    return int(np.argmax([p[1] if p else 0.0 for p in peaks]))


def split_windows(values, fs: float = FS, seconds: int = WINDOW_SECONDS) -> list[np.ndarray]:
    """Whole windows only: a short remainder at the end would have a different resolution."""
    x = np.asarray(values, dtype=float)
    n = int(fs * seconds)
    return [x[i:i + n] for i in range(0, x.size - n + 1, n)]


def _spectrum_record(values, fs: float) -> dict:
    freqs, psd = welch_spectrum(values, fs)
    peaks = band_peaks(freqs, psd)
    return {"freqs": freqs, "psd": psd, "peaks": peaks, "dominant": dominant_band(peaks)}


def analyse_signal(values, fs: float = FS) -> dict:
    """The full signal plus every five-minute window, so a short oscillation shows up in its own
    window instead of being averaged away."""
    x = clean(values)
    return {"fs": fs, "values": x, "full": _spectrum_record(x, fs),
            "windows": [_spectrum_record(w, fs) for w in split_windows(x, fs)]}
