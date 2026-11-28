"""Deterministic audio quality and obvious-interference diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field

# Conservative deterministic heuristics for obvious non-speech interference.
# These are input-reliability gates, not empirical speech-origin classifiers.
QUALITY_ANALYSIS_FRAME_SECONDS = 0.02
NOISE_ENTROPY_THRESHOLD = 0.84
NOISE_RMS_VARIABILITY_THRESHOLD = 0.30
IMPULSIVE_CREST_FACTOR_THRESHOLD = 12.0
LOW_FREQUENCY_ZCR_THRESHOLD = 0.008
LOW_FREQUENCY_ENTROPY_THRESHOLD = 0.60
HIGH_FREQUENCY_ZCR_THRESHOLD = 0.35
TONAL_ENTROPY_THRESHOLD = 0.40
MIN_INTERFERENCE_RMS = 0.01


class AudioQualityMetrics(BaseModel):
    """Untouched and transformed audio quality diagnostics."""

    peak_level: float = Field(description="Maximum absolute sample amplitude.")
    rms: float = Field(description="Root-mean-square energy.")
    clipping_fraction: float = Field(
        description="Fraction of samples with absolute amplitude >= 0.999.",
    )
    is_clipped: bool = Field(description="Whether the audio exhibits digital clipping distortion.")
    is_silent: bool = Field(description="Whether audio energy is effectively silence (RMS < 1e-4).")
    snr_db_estimate: float = Field(description="Estimated signal-to-noise ratio in decibels.")
    spectral_entropy: float = Field(
        default=0.0,
        description="Normalized spectral entropy in [0, 1]; high values indicate diffuse spectra.",
    )
    spectral_flatness: float = Field(
        default=0.0,
        description="Power-spectrum geometric-to-arithmetic mean ratio in [0, 1].",
    )
    spectral_centroid_hz: float = Field(
        default=0.0,
        description="Power-weighted spectral centroid over the 80–7600 Hz analysis band.",
    )
    zero_crossing_rate: float = Field(
        default=0.0,
        description="Fraction of adjacent centered samples whose signs differ.",
    )
    rms_variability: float = Field(
        default=0.0,
        description="Coefficient of variation of 20 ms frame RMS values.",
    )
    crest_factor: float = Field(
        default=0.0,
        description="Centered waveform peak divided by centered RMS.",
    )
    interference_features_computed: bool = Field(
        default=False,
        description="Whether spectral, crossing, variability, and crest diagnostics were computed.",
    )
    is_noise_like: bool = Field(
        default=False,
        description="Whether conservative entropy and stationarity gates indicate noise-dominated input.",
    )
    is_tonal_interference: bool = Field(
        default=False,
        description="Whether extreme low/high-rate stationary tonal interference is present.",
    )
    is_impulsive: bool = Field(
        default=False,
        description="Whether a high crest factor indicates impulse-dominated interference.",
    )
    quality_status: str = Field(description="Summary quality classification string.")


def _compute_interference_features(
    samples: np.ndarray[Any, np.dtype[np.float32]],
    sample_rate: int,
) -> tuple[float, float, float, float, float, float]:
    """Compute bounded, deterministic non-speech interference diagnostics."""
    flattened = np.asarray(samples, dtype=np.float64).ravel()
    if flattened.size < 2 or sample_rate <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    centered = flattened - float(np.mean(flattened))
    centered_rms = float(np.sqrt(np.mean(centered**2)))
    if centered_rms <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    signs = centered >= 0.0
    zero_crossing_rate = float(np.mean(signs[1:] != signs[:-1]))
    crest_factor = float(np.max(np.abs(centered)) / centered_rms)

    frame_samples = max(1, int(round(QUALITY_ANALYSIS_FRAME_SECONDS * sample_rate)))
    frame_count = centered.size // frame_samples
    if frame_count > 0:
        framed = centered[: frame_count * frame_samples].reshape(frame_count, frame_samples)
        frame_rms = np.sqrt(np.mean(framed**2, axis=1))
        mean_frame_rms = float(np.mean(frame_rms))
        rms_variability = (
            float(np.std(frame_rms) / mean_frame_rms) if mean_frame_rms > 1e-12 else 0.0
        )
    else:
        rms_variability = 0.0

    windowed = centered * np.hanning(centered.size)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    frequencies = np.fft.rfftfreq(centered.size, d=1.0 / sample_rate)
    analysis_mask = (frequencies >= 80.0) & (frequencies <= min(7600.0, sample_rate / 2.0))
    band_power = power[analysis_mask]
    band_frequencies = frequencies[analysis_mask]
    if band_power.size == 0 or float(np.sum(band_power)) <= 1e-18:
        return 0.0, 0.0, 0.0, zero_crossing_rate, rms_variability, crest_factor

    stabilized_power = band_power + 1e-18
    probability = stabilized_power / float(np.sum(stabilized_power))
    if probability.size > 1:
        spectral_entropy = float(
            -np.sum(probability * np.log(probability)) / np.log(probability.size)
        )
    else:
        spectral_entropy = 0.0
    spectral_entropy = float(np.clip(spectral_entropy, 0.0, 1.0))
    spectral_flatness = float(np.exp(np.mean(np.log(stabilized_power))) / np.mean(stabilized_power))
    spectral_flatness = float(np.clip(spectral_flatness, 0.0, 1.0))
    spectral_centroid_hz = float(np.sum(band_frequencies * probability))

    return (
        spectral_entropy,
        spectral_flatness,
        spectral_centroid_hz,
        zero_crossing_rate,
        rms_variability,
        crest_factor,
    )


def compute_quality_metrics(
    samples: np.ndarray[Any, np.dtype[np.float32]],
    clipping_threshold: float = 0.999,
    sample_rate: int = 16000,
) -> AudioQualityMetrics:
    """Compute untouched physical quality metrics for 1D or 2D audio samples.

    Args:
        samples: Audio sample array (float32).
        clipping_threshold: Absolute value threshold considered a clipped sample.
        sample_rate: Sampling rate used for deterministic spectral diagnostics.

    Returns:
        Populated AudioQualityMetrics instance.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a strict positive integer, got {sample_rate!r}.")
    if (
        isinstance(clipping_threshold, bool)
        or not isinstance(clipping_threshold, (int, float, np.floating))
        or not np.isfinite(clipping_threshold)
        or not (0.0 < float(clipping_threshold) <= 1.0)
    ):
        raise ValueError(
            f"clipping_threshold must be finite and in (0, 1], got {clipping_threshold!r}."
        )

    if samples.size == 0:
        return AudioQualityMetrics(
            peak_level=0.0,
            rms=0.0,
            clipping_fraction=0.0,
            is_clipped=False,
            is_silent=True,
            snr_db_estimate=0.0,
            interference_features_computed=True,
            quality_status="empty",
        )

    if not np.all(np.isfinite(samples)):
        raise ValueError("samples must contain only finite values.")

    flat = np.abs(samples.ravel())
    peak = float(np.max(flat))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))

    # Detect clipping: count samples at or above clipping threshold
    clipping_mask = flat >= clipping_threshold
    clipping_fraction = float(np.mean(clipping_mask))
    is_clipped = bool(clipping_fraction > 0.0005)  # > 0.05% clipped

    is_silent = bool(rms < 1e-4)

    # Robust SNR estimation: 95th percentile (signal) vs 10th percentile (noise floor)
    # in logarithmic power domain
    p95 = float(np.percentile(flat, 95))
    p10 = float(np.percentile(flat, 10))
    if p10 > 1e-6:
        snr_est = float(20.0 * np.log10(max(p95 / p10, 1.0)))
    else:
        snr_est = float(20.0 * np.log10(max(p95 / 1e-6, 1.0))) if p95 > 1e-6 else 0.0

    (
        spectral_entropy,
        spectral_flatness,
        spectral_centroid_hz,
        zero_crossing_rate,
        rms_variability,
        crest_factor,
    ) = _compute_interference_features(samples, sample_rate)

    has_interference_energy = rms >= MIN_INTERFERENCE_RMS
    is_noise_like = bool(
        has_interference_energy
        and spectral_entropy >= NOISE_ENTROPY_THRESHOLD
        and rms_variability <= NOISE_RMS_VARIABILITY_THRESHOLD
    )
    is_tonal_interference = bool(
        has_interference_energy
        and rms_variability <= NOISE_RMS_VARIABILITY_THRESHOLD
        and (
            (
                zero_crossing_rate < LOW_FREQUENCY_ZCR_THRESHOLD
                and spectral_entropy <= LOW_FREQUENCY_ENTROPY_THRESHOLD
            )
            or (
                zero_crossing_rate >= HIGH_FREQUENCY_ZCR_THRESHOLD
                and spectral_entropy <= TONAL_ENTROPY_THRESHOLD
            )
        )
    )
    is_impulsive = bool(
        has_interference_energy and crest_factor >= IMPULSIVE_CREST_FACTOR_THRESHOLD
    )

    # Determine qualitative status. Physical failures precede heuristic
    # interference categories so legacy clipping/silence contracts remain stable.
    if is_silent:
        status = "silent"
    elif is_clipped:
        status = "clipped"
    elif rms < 0.01:
        status = "low_energy"
    elif is_impulsive:
        status = "impulsive_interference"
    elif is_tonal_interference:
        status = "tonal_interference"
    elif is_noise_like:
        status = "noise_like"
    elif snr_est < 12.0:
        status = "marginal_snr"
    else:
        status = "clean"

    return AudioQualityMetrics(
        peak_level=peak,
        rms=rms,
        clipping_fraction=clipping_fraction,
        is_clipped=is_clipped,
        is_silent=is_silent,
        snr_db_estimate=snr_est,
        spectral_entropy=spectral_entropy,
        spectral_flatness=spectral_flatness,
        spectral_centroid_hz=spectral_centroid_hz,
        zero_crossing_rate=zero_crossing_rate,
        rms_variability=rms_variability,
        crest_factor=crest_factor,
        interference_features_computed=True,
        is_noise_like=is_noise_like,
        is_tonal_interference=is_tonal_interference,
        is_impulsive=is_impulsive,
        quality_status=status,
    )
