"""Artifact-safe real-world audio conditioning for microphone and uploaded speech.

Addresses real-world microphone gain variance (e.g., quiet laptop microphones at
-35 dBFS) and DC offset without introducing spectral or phase artifacts that could
confuse acoustic anti-spoofing detectors.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def remove_dc_offset(
    samples: np.ndarray[Any, np.dtype[np.float32]],
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Remove constant DC bias from a 1D float32 waveform."""
    if samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    centered = samples.astype(np.float64) - float(np.mean(samples, dtype=np.float64))
    return np.ascontiguousarray(centered, dtype=np.float32)


def apply_target_rms_gain(
    samples: np.ndarray[Any, np.dtype[np.float32]],
    target_rms: float = 0.08,
    min_active_rms: float = 0.001,
    max_gain_db: float = 24.0,
    peak_ceiling: float = 0.95,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Normalize quiet microphone speech toward target RMS while avoiding clipping.

    Uses linear scalar gain (zero phase distortion, zero harmonic distortion) bounded by
    both `max_gain_db` and `peak_ceiling` so quiet human speech (-35 to -25 dBFS) reaches
    the detector's optimal dynamic range without amplifying near-silence or clipping peaks.

    Args:
        samples: 1D float32 waveform in [-1.0, 1.0].
        target_rms: Desired RMS amplitude (default 0.08 ~ -22 dBFS).
        min_active_rms: Floor below which signal is treated as silence and left unamplified.
        max_gain_db: Maximum upward gain in dB to prevent boosting pure room noise.
        peak_ceiling: Maximum permitted absolute sample peak after scaling.

    Returns:
        Conditioned 1D float32 waveform.
    """
    if samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)

    x = samples.astype(np.float64)
    rms = float(np.sqrt(np.mean(x**2)))
    if rms < min_active_rms:
        return np.ascontiguousarray(samples, dtype=np.float32)

    peak = float(np.max(np.abs(x)))
    if peak <= 1e-12:
        return np.ascontiguousarray(samples, dtype=np.float32)

    desired_gain = target_rms / rms
    max_linear_gain = 10.0 ** (max_gain_db / 20.0)
    peak_safe_gain = peak_ceiling / peak
    gain = min(desired_gain, max_linear_gain, peak_safe_gain)

    # Only adjust when gain is meaningful (> 5% change)
    if abs(gain - 1.0) < 0.05:
        return np.ascontiguousarray(samples, dtype=np.float32)

    scaled = np.clip(x * gain, -peak_ceiling, peak_ceiling)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def condition_audio_window(
    samples: np.ndarray[Any, np.dtype[np.float32]],
    enable_gain_normalization: bool = True,
    target_rms: float = 0.08,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Apply DC-offset removal and optional peak-safe RMS gain conditioning."""
    conditioned = remove_dc_offset(samples)
    if enable_gain_normalization:
        conditioned = apply_target_rms_gain(conditioned, target_rms=target_rms)
    return conditioned
