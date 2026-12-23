"""Oscillation Analysis Toolkit: find the dominant oscillations in PMU signals."""

from .spectral import BANDS, analyse_signal, band_peaks, dominant_band, split_windows, welch_spectrum

__all__ = ["BANDS", "analyse_signal", "band_peaks", "dominant_band", "split_windows", "welch_spectrum"]
