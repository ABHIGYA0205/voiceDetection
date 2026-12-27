"""Replaceable Voice Activity Detection (VAD) interface and default energy-based implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseVAD(ABC):
    """Abstract interface for Voice Activity Detection."""

    @abstractmethod
    def compute_speech_duration(
        self,
        samples: np.ndarray[Any, np.dtype[np.float32]],
        sample_rate: int = 16000,
    ) -> float:
        """Compute the total duration of active speech in the given audio window in seconds.

        Args:
            samples: 1D float32 audio waveform.
            sample_rate: Sampling rate in Hz (default: 16,000 Hz).

        Returns:
            Total active speech duration in seconds.
        """
        ...

    def is_speech(
        self,
        samples: np.ndarray[Any, np.dtype[np.float32]],
        min_duration_seconds: float = 0.8,
        sample_rate: int = 16000,
    ) -> bool:
        """Check if audio contains at least the required minimum duration of active speech."""
        return self.compute_speech_duration(samples, sample_rate) >= min_duration_seconds

    def reset(self) -> None:  # noqa: B027
        """Reset internal state for stateful VAD implementations.

        Default implementation is an intentional no-op for stateless VADs.
        """
        pass


class EnergyVAD(BaseVAD):
    """Frame-level Root-Mean-Square (RMS) energy-based Voice Activity Detector."""

    def reset(self) -> None:
        """Reset internal state. EnergyVAD is stateless, so this is a no-op."""
        pass

    def __init__(
        self,
        energy_threshold: float = 0.015,
        subframe_duration_seconds: float = 0.02,
    ) -> None:
        """Initialize EnergyVAD.

        Args:
            energy_threshold: RMS amplitude threshold above which a subframe is classified as speech.
            subframe_duration_seconds: Duration of analysis subframes in seconds (default: 20 ms).
        """
        if energy_threshold < 0:
            raise ValueError(f"energy_threshold must be non-negative, got {energy_threshold}.")
        if subframe_duration_seconds <= 0:
            raise ValueError(
                f"subframe_duration_seconds must be positive, got {subframe_duration_seconds}."
            )

        self.energy_threshold = float(energy_threshold)
        self.subframe_duration_seconds = float(subframe_duration_seconds)

    def compute_speech_duration(
        self,
        samples: np.ndarray[Any, np.dtype[np.float32]],
        sample_rate: int = 16000,
    ) -> float:
        """Compute speech duration by measuring RMS energy across contiguous subframes."""
        if samples.size == 0 or sample_rate <= 0:
            return 0.0

        subframe_samples = max(1, int(round(self.subframe_duration_seconds * sample_rate)))
        num_subframes = samples.size // subframe_samples
        if num_subframes == 0:
            # Single partial frame
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            return (samples.size / sample_rate) if rms >= self.energy_threshold else 0.0

        # Reshape to 2D for vectorised subframe RMS calculation
        truncated_len = num_subframes * subframe_samples
        frames = samples[:truncated_len].reshape(num_subframes, subframe_samples).astype(np.float64)
        rms_per_frame = np.sqrt(np.mean(frames**2, axis=1))

        speech_subframes_count = int(np.sum(rms_per_frame >= self.energy_threshold))
        speech_duration = speech_subframes_count * (subframe_samples / sample_rate)

        # Handle any leftover trailing samples
        remainder = samples[truncated_len:]
        if remainder.size > 0:
            rms_rem = float(np.sqrt(np.mean(remainder.astype(np.float64) ** 2)))
            if rms_rem >= self.energy_threshold:
                speech_duration += remainder.size / sample_rate

        return float(speech_duration)


class AdaptiveSpectralVAD(BaseVAD):
    """Adaptive noise-floor + speech-band spectral Voice Activity Detector.

    Solves two major real-world failure modes of fixed-threshold ``EnergyVAD``:
    1. Quiet laptop/mobile microphones (-30 dBFS) where speech RMS sits below
       the fixed 0.015 threshold.
    2. Steady background noise (fans, hum, traffic) whose broadband RMS exceeds
       a fixed threshold even when nobody is speaking.

    Combines:
    - Adaptive per-window noise floor (20th percentile subframe RMS) with an
      absolute floor (``min_rms_floor``) so near-silence is never promoted.
    - Speech-band energy ratio in 300-3400 Hz (telephone/voice formant band).
    - Spectral flatness (Wiener entropy) to reject white/broadband fan noise.
    """

    def __init__(
        self,
        min_rms_floor: float = 0.002,
        snr_margin_db: float = 6.0,
        speech_band_ratio_threshold: float = 0.45,
        max_spectral_flatness: float = 0.45,
        subframe_duration_seconds: float = 0.025,
    ) -> None:
        if min_rms_floor < 0:
            raise ValueError(f"min_rms_floor must be non-negative, got {min_rms_floor}.")
        if snr_margin_db < 0:
            raise ValueError(f"snr_margin_db must be non-negative, got {snr_margin_db}.")
        if not (0.0 <= speech_band_ratio_threshold <= 1.0):
            raise ValueError(
                f"speech_band_ratio_threshold must be in [0, 1], got {speech_band_ratio_threshold}."
            )
        if not (0.0 <= max_spectral_flatness <= 1.0):
            raise ValueError(
                f"max_spectral_flatness must be in [0, 1], got {max_spectral_flatness}."
            )
        if subframe_duration_seconds <= 0:
            raise ValueError(
                f"subframe_duration_seconds must be positive, got {subframe_duration_seconds}."
            )

        self.min_rms_floor = float(min_rms_floor)
        self.snr_margin_linear = float(10.0 ** (snr_margin_db / 20.0))
        self.speech_band_ratio_threshold = float(speech_band_ratio_threshold)
        self.max_spectral_flatness = float(max_spectral_flatness)
        self.subframe_duration_seconds = float(subframe_duration_seconds)

    def reset(self) -> None:
        """Stateless per-window VAD; reset is a no-op."""
        pass

    def compute_speech_duration(
        self,
        samples: np.ndarray[Any, np.dtype[np.float32]],
        sample_rate: int = 16000,
    ) -> float:
        """Compute active speech duration using adaptive energy + spectral cues."""
        if samples.size == 0 or sample_rate <= 0:
            return 0.0

        x = np.asarray(samples, dtype=np.float64)
        x = x - float(np.mean(x))

        subframe_samples = max(64, int(round(self.subframe_duration_seconds * sample_rate)))
        num_subframes = x.size // subframe_samples
        if num_subframes == 0:
            rms = float(np.sqrt(np.mean(x**2)))
            return (x.size / sample_rate) if rms >= self.min_rms_floor else 0.0

        truncated_len = num_subframes * subframe_samples
        frames = x[:truncated_len].reshape(num_subframes, subframe_samples)
        rms_per_frame = np.sqrt(np.mean(frames**2, axis=1))

        noise_floor_rms = float(np.percentile(rms_per_frame, 20))
        p80_rms = float(np.percentile(rms_per_frame, 80))
        if p80_rms < self.min_rms_floor:
            return 0.0

        if noise_floor_rms > 0.0 and (p80_rms / noise_floor_rms) < 1.8:
            adaptive_threshold = max(self.min_rms_floor, 0.35 * p80_rms)
        else:
            adaptive_threshold = max(
                self.min_rms_floor,
                min(noise_floor_rms * self.snr_margin_linear, 0.5 * p80_rms),
            )

        hann = np.hanning(subframe_samples)
        windowed = frames * hann[None, :]
        spec = np.fft.rfft(windowed, axis=1)
        power = (spec.real**2 + spec.imag**2) + 1e-12
        freqs = np.fft.rfftfreq(subframe_samples, d=1.0 / sample_rate)

        speech_band_mask = (freqs >= 100.0) & (freqs <= 3400.0)
        total_power = np.sum(power, axis=1)
        speech_band_power = np.sum(power[:, speech_band_mask], axis=1)
        speech_band_ratio = speech_band_power / total_power

        pos_power = power[:, 1:] if power.shape[1] > 1 else power
        geo_mean = np.exp(np.mean(np.log(pos_power), axis=1))
        arith_mean = np.mean(pos_power, axis=1)
        flatness = geo_mean / arith_mean

        is_speech_frame = (
            (rms_per_frame >= adaptive_threshold)
            & (speech_band_ratio >= self.speech_band_ratio_threshold)
            & (flatness <= self.max_spectral_flatness)
        )

        speech_subframes_count = int(np.sum(is_speech_frame))
        return float(speech_subframes_count * (subframe_samples / sample_rate))
