"""Deterministic telephone-channel simulation for robustness evaluation.

Scam calls reach a detector after 300-3400 Hz band-limiting, 8 kHz sampling, lossy
companding, and packet loss. Clean studio audio therefore overstates field accuracy.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy import signal

ChannelCondition = Literal["clean", "phone", "phone_loss5"]
CHANNEL_CONDITIONS: tuple[ChannelCondition, ...] = ("clean", "phone", "phone_loss5")

_PHONE_SAMPLE_RATE = 8000
_PACKET_SAMPLES = 160  # 20 ms at 8 kHz
_A_LAW = 87.6

FloatArray = np.ndarray[Any, np.dtype[np.float32]]


def a_law_round_trip(samples: np.ndarray[Any, Any]) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Apply G.711-style A-law companding with 8-bit quantization."""
    x = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    magnitude = np.abs(x)
    log_a = 1.0 + np.log(_A_LAW)
    compressed = np.where(
        magnitude < 1.0 / _A_LAW,
        _A_LAW * magnitude / log_a,
        (1.0 + np.log(np.maximum(_A_LAW * magnitude, 1.0))) / log_a,
    )
    quantized = (np.minimum(np.floor(compressed * 128.0), 127.0) + 0.5) / 128.0
    expanded = np.where(
        quantized < 1.0 / log_a,
        quantized * log_a / _A_LAW,
        np.exp(quantized * log_a - 1.0) / _A_LAW,
    )
    result: np.ndarray[Any, np.dtype[np.float64]] = np.sign(x) * expanded
    return result


def drop_packets(
    samples: np.ndarray[Any, np.dtype[np.float64]], loss_rate: float, seed: int
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Drop 20 ms packets, concealing each with an attenuated repeat of the previous one."""
    if not 0.0 <= loss_rate < 1.0:
        raise ValueError(f"loss_rate must be in [0, 1), got {loss_rate}.")
    output = samples.copy()
    packets = samples.size // _PACKET_SAMPLES
    lost = np.random.default_rng(seed).random(packets) < loss_rate
    for index in np.flatnonzero(lost):
        start = int(index) * _PACKET_SAMPLES
        stop = start + _PACKET_SAMPLES
        output[start:stop] = 0.5 * output[start - _PACKET_SAMPLES : start] if index else 0.0
    return output


def simulate_channel(
    samples: FloatArray, sample_rate: int, condition: ChannelCondition, seed: int = 0
) -> FloatArray:
    """Pass a mono waveform through `condition`, preserving sample rate and length."""
    if condition == "clean":
        return np.ascontiguousarray(samples, dtype=np.float32)
    if condition not in CHANNEL_CONDITIONS:
        raise ValueError(f"Unknown channel condition: {condition!r}")
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("simulate_channel requires a non-empty 1D waveform.")

    narrow = signal.resample_poly(samples.astype(np.float64), _PHONE_SAMPLE_RATE, sample_rate)
    bandpass = signal.butter(4, (300.0, 3400.0), "bandpass", fs=_PHONE_SAMPLE_RATE, output="sos")
    narrow = a_law_round_trip(signal.sosfilt(bandpass, narrow))
    if condition == "phone_loss5":
        narrow = drop_packets(narrow, 0.05, seed)
    wide = signal.resample_poly(narrow, sample_rate, _PHONE_SAMPLE_RATE)
    fitted = np.zeros(samples.size, dtype=np.float32)
    count = min(samples.size, wide.size)
    fitted[:count] = np.clip(wide[:count], -1.0, 1.0)
    return fitted
