"""Procedural regression tests for noise/fuzzy false-HIGH prevention.

No external corpus, recording, checkpoint, or model output is used. The signals
are deterministic mathematical fixtures. An adversarial spy detector returns a
HIGH raw score whenever called, proving that obvious interference is blocked
before inference rather than cosmetically relabelled afterward.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from voiceshield.dsp.quality import AudioQualityMetrics, compute_quality_metrics
from voiceshield.dsp.reliability import (
    ReliabilityReason,
    ReliabilityState,
    assess_input_reliability,
)
from voiceshield.models.base import BaseDetector, DetectorOutput
from voiceshield.pipeline.file_evaluator import evaluate_audio
from voiceshield.streaming.policy import DecisionState, ReasonCode
from voiceshield.streaming.session import StreamingSession
from voiceshield.streaming.vad import EnergyVAD

SAMPLE_RATE = 16_000
DURATION_SECONDS = 4.0
SAMPLE_COUNT = int(SAMPLE_RATE * DURATION_SECONDS)
SignalFactory = Callable[[], np.ndarray[Any, np.dtype[np.float32]]]


class AlwaysHighSpyDetector(BaseDetector):
    """Detector proving abstained signals never reach model inference."""

    is_mock = True

    def __init__(self) -> None:
        self.predict_calls = 0
        self.model_id = "always-high-spy"
        self.device = "cpu"

    def predict(self, audio: Any) -> DetectorOutput:
        self.predict_calls += 1
        samples = np.asarray(audio, dtype=np.float32)
        return DetectorOutput.from_scores(
            raw_logits=(9.0, -9.0),
            bonafide_score=-18.0,
            synthetic_score=0.999,
            is_synthetic_suspected=True,
            input_samples=len(samples),
            device_used="cpu",
            model_id=self.model_id,
        )

    def predict_batch(self, batch: Any) -> list[DetectorOutput]:
        return [self.predict(item) for item in batch]


def _time_axis() -> np.ndarray[Any, np.dtype[np.float64]]:
    return np.arange(SAMPLE_COUNT, dtype=np.float64) / SAMPLE_RATE


def make_clean_control() -> np.ndarray[Any, np.dtype[np.float32]]:
    """Legacy-compatible deterministic tonal control that passes the quality gate."""
    return np.asarray(0.4 * np.sin(2.0 * np.pi * 300.0 * _time_axis()), dtype=np.float32)


def make_white_noise() -> np.ndarray[Any, np.dtype[np.float32]]:
    rng = np.random.default_rng(7)
    return np.asarray(rng.normal(0.0, 0.08, SAMPLE_COUNT), dtype=np.float32)


def make_pink_noise() -> np.ndarray[Any, np.dtype[np.float32]]:
    rng = np.random.default_rng(11)
    source = rng.normal(size=SAMPLE_COUNT)
    frequencies = np.fft.rfftfreq(SAMPLE_COUNT)
    scale = np.ones_like(frequencies)
    scale[1:] = 1.0 / np.sqrt(frequencies[1:])
    shaped = np.fft.irfft(np.fft.rfft(source) * scale, n=SAMPLE_COUNT)
    shaped = 0.08 * shaped / np.std(shaped)
    return np.asarray(shaped, dtype=np.float32)


def make_band_limited_noise() -> np.ndarray[Any, np.dtype[np.float32]]:
    rng = np.random.default_rng(17)
    spectrum = np.fft.rfft(rng.normal(size=SAMPLE_COUNT))
    frequencies = np.fft.rfftfreq(SAMPLE_COUNT, d=1.0 / SAMPLE_RATE)
    spectrum[(frequencies < 300.0) | (frequencies > 3400.0)] = 0.0
    shaped = np.fft.irfft(spectrum, n=SAMPLE_COUNT)
    shaped = 0.08 * shaped / np.std(shaped)
    return np.asarray(shaped, dtype=np.float32)


def make_noise_dominated_fuzzy_signal() -> np.ndarray[Any, np.dtype[np.float32]]:
    rng = np.random.default_rng(23)
    tone = 0.015 * np.sin(2.0 * np.pi * 220.0 * _time_axis())
    noise = rng.normal(0.0, 0.08, SAMPLE_COUNT)
    return np.asarray(tone + noise, dtype=np.float32)


def make_low_frequency_hum() -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.asarray(0.08 * np.sin(2.0 * np.pi * 50.0 * _time_axis()), dtype=np.float32)


def make_60_hz_hum() -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.asarray(0.08 * np.sin(2.0 * np.pi * 60.0 * _time_axis()), dtype=np.float32)


def make_high_frequency_buzz() -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.asarray(0.08 * np.sin(2.0 * np.pi * 4000.0 * _time_axis()), dtype=np.float32)


def make_impulse_train() -> np.ndarray[Any, np.dtype[np.float32]]:
    samples = np.zeros(SAMPLE_COUNT, dtype=np.float32)
    samples[::320] = 0.9
    return samples


INTERFERENCE_CASES: tuple[
    tuple[str, SignalFactory, str, ReliabilityReason],
    ...,
] = (
    ("white", make_white_noise, "noise_like", ReliabilityReason.NOISE_LIKE_SIGNAL),
    ("pink", make_pink_noise, "noise_like", ReliabilityReason.NOISE_LIKE_SIGNAL),
    ("band", make_band_limited_noise, "noise_like", ReliabilityReason.NOISE_LIKE_SIGNAL),
    (
        "fuzzy",
        make_noise_dominated_fuzzy_signal,
        "noise_like",
        ReliabilityReason.NOISE_LIKE_SIGNAL,
    ),
    (
        "hum",
        make_low_frequency_hum,
        "tonal_interference",
        ReliabilityReason.TONAL_INTERFERENCE,
    ),
    (
        "hum_60hz",
        make_60_hz_hum,
        "tonal_interference",
        ReliabilityReason.TONAL_INTERFERENCE,
    ),
    (
        "buzz",
        make_high_frequency_buzz,
        "tonal_interference",
        ReliabilityReason.TONAL_INTERFERENCE,
    ),
    (
        "impulses",
        make_impulse_train,
        "impulsive_interference",
        ReliabilityReason.IMPULSIVE_INTERFERENCE,
    ),
)


@pytest.mark.parametrize(("name", "factory", "status", "reason"), INTERFERENCE_CASES)
def test_procedural_interference_is_limited_before_model(
    name: str,
    factory: SignalFactory,
    status: str,
    reason: ReliabilityReason,
) -> None:
    samples = factory()
    metrics = compute_quality_metrics(samples, sample_rate=SAMPLE_RATE)
    speech_seconds = EnergyVAD().compute_speech_duration(samples, SAMPLE_RATE)
    assessment = assess_input_reliability(metrics, speech_seconds, 0.8)

    assert metrics.quality_status == status, name
    assert assessment.state == ReliabilityState.LIMITED
    assert reason in assessment.reasons
    assert assessment.origin_verdict_allowed is False
    assert speech_seconds >= 0.8  # Proves energy-only VAD would otherwise allow inference.


@pytest.mark.parametrize(("name", "factory", "status", "reason"), INTERFERENCE_CASES)
def test_file_pipeline_never_calls_detector_or_emits_high_for_interference(
    tmp_path: Path,
    name: str,
    factory: SignalFactory,
    status: str,
    reason: ReliabilityReason,
) -> None:
    path = tmp_path / f"{name}.wav"
    sf.write(path, factory(), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    detector = AlwaysHighSpyDetector()

    result = evaluate_audio(
        path,
        detector=detector,
        window_seconds=DURATION_SECONDS,
        hop_seconds=DURATION_SECONDS,
    )

    assert detector.predict_calls == 0
    assert result.status == "limited_reliability"
    assert result.final_decision_state == DecisionState.UNCERTAIN.value
    assert result.is_synthetic_suspected is False
    assert result.quality_origin_verdict_allowed is False
    assert result.eligible_windows == 0
    assert result.mean_synthetic_score is None
    assert result.max_synthetic_score is None
    assert len(result.windows) == 1

    window = result.windows[0]
    assert window.quality_status.quality_status == status
    assert reason in window.input_reliability.reasons
    assert window.is_eligible is False
    assert window.synthetic_score is None
    assert window.raw_spoof_logit is None
    assert window.raw_bonafide_logit is None
    assert window.decision_state == DecisionState.UNCERTAIN.value
    assert window.decision_reason == ReasonCode.SIGNAL_QUALITY_DEGRADED.value


@pytest.mark.parametrize(("name", "factory", "status", "reason"), INTERFERENCE_CASES)
def test_streaming_and_file_quality_gates_have_reason_parity(
    name: str,
    factory: SignalFactory,
    status: str,
    reason: ReliabilityReason,
) -> None:
    session = StreamingSession()
    result = session.ingest_pcm(factory(), sample_rate=SAMPLE_RATE, dtype="float32")

    assert result.window_ready is True
    assert result.pending_window_available is False
    assert session.has_pending_window is False
    assert session.reliable_window_count == 0
    assert session.limited_reliability_window_count == 1
    assert session.insufficient_reliability_window_count == 0
    assert len(result.immediate_abstentions) == 1

    abstention = result.immediate_abstentions[0]
    assert abstention.quality_metrics.quality_status == status, name
    assert reason in abstention.input_reliability.reasons
    assert abstention.input_reliability.origin_verdict_allowed is False
    assert abstention.decision.state == DecisionState.UNCERTAIN
    assert abstention.decision.synthetic_score is None
    assert abstention.decision.reason == ReasonCode.SIGNAL_QUALITY_DEGRADED


def test_resampled_chunked_stream_noise_abstains_with_live_parity() -> None:
    input_rate = 44_100
    rng = np.random.default_rng(31)
    samples = np.asarray(
        rng.normal(0.0, 0.08, int(input_rate * DURATION_SECONDS)), dtype=np.float32
    )
    session = StreamingSession()
    chunk_samples = int(input_rate * 0.1)
    immediate = []
    for start in range(0, samples.size, chunk_samples):
        result = session.ingest_pcm(
            samples[start : start + chunk_samples],
            sample_rate=input_rate,
            dtype="float32",
        )
        immediate.extend(result.immediate_abstentions)
    _, finalized = session.finalize()
    abstentions = [*immediate, *finalized]

    assert session.reliable_window_count == 0
    assert session.limited_reliability_window_count == 1
    assert len(abstentions) == 1
    assert abstentions[0].quality_metrics.quality_status == "noise_like"
    assert ReliabilityReason.NOISE_LIKE_SIGNAL in abstentions[0].input_reliability.reasons
    assert abstentions[0].decision.synthetic_score is None


def test_low_pitch_harmonic_control_is_not_mistaken_for_low_frequency_hum() -> None:
    time_axis = _time_axis()
    samples = np.zeros(SAMPLE_COUNT, dtype=np.float32)
    for harmonic in range(1, 6):
        component = (1.0 / harmonic) * np.sin(2.0 * np.pi * 100.0 * harmonic * time_axis)
        samples += np.asarray(component, dtype=np.float32)
    samples *= np.float32(0.08 / np.std(samples))

    metrics = compute_quality_metrics(samples, sample_rate=SAMPLE_RATE)
    assessment = assess_input_reliability(metrics, DURATION_SECONDS, 0.8)

    assert metrics.quality_status == "clean"
    assert metrics.is_tonal_interference is False
    assert assessment.state == ReliabilityState.RELIABLE


def test_clean_control_remains_eligible_and_reaches_detector(tmp_path: Path) -> None:
    samples = make_clean_control()
    metrics = compute_quality_metrics(samples, sample_rate=SAMPLE_RATE)
    speech_seconds = EnergyVAD().compute_speech_duration(samples, SAMPLE_RATE)
    assessment = assess_input_reliability(metrics, speech_seconds, 0.8)
    assert metrics.quality_status == "clean"
    assert assessment.state == ReliabilityState.RELIABLE
    assert assessment.origin_verdict_allowed is True

    path = tmp_path / "control.wav"
    sf.write(path, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    detector = AlwaysHighSpyDetector()
    result = evaluate_audio(
        path,
        detector=detector,
        window_seconds=DURATION_SECONDS,
        hop_seconds=DURATION_SECONDS,
    )
    assert detector.predict_calls == 1
    assert result.eligible_windows == 1
    assert result.windows[0].synthetic_score == pytest.approx(0.999)


def test_mixed_clean_and_noise_file_fails_closed_at_file_level(tmp_path: Path) -> None:
    samples = np.concatenate([make_clean_control(), make_white_noise()])
    path = tmp_path / "mixed.wav"
    sf.write(path, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    detector = AlwaysHighSpyDetector()

    result = evaluate_audio(
        path,
        detector=detector,
        window_seconds=DURATION_SECONDS,
        hop_seconds=DURATION_SECONDS,
    )

    assert detector.predict_calls == 1
    assert result.total_windows == 2
    assert result.reliable_window_count == 1
    assert result.limited_reliability_window_count == 1
    assert result.status == "limited_reliability"
    assert result.final_decision_state == DecisionState.UNCERTAIN.value
    assert result.is_synthetic_suspected is False
    assert result.quality_origin_verdict_allowed is False
    assert result.windows[0].synthetic_score == pytest.approx(0.999)
    assert result.windows[1].synthetic_score is None


def test_quality_features_are_deterministic_and_json_serializable() -> None:
    first = compute_quality_metrics(make_white_noise(), sample_rate=SAMPLE_RATE)
    second = compute_quality_metrics(make_white_noise(), sample_rate=SAMPLE_RATE)
    assert first == second
    assert first.model_dump_json()
    assert 0.0 <= first.spectral_entropy <= 1.0
    assert 0.0 <= first.spectral_flatness <= 1.0
    assert 0.0 <= first.zero_crossing_rate <= 1.0
    assert first.spectral_centroid_hz >= 0.0
    assert first.rms_variability >= 0.0
    assert first.crest_factor >= 0.0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_quality_analysis_rejects_non_finite_samples(value: float) -> None:
    samples = make_clean_control()
    samples[100] = value
    with pytest.raises(ValueError, match="finite values"):
        compute_quality_metrics(samples, sample_rate=SAMPLE_RATE)


@pytest.mark.parametrize("sample_rate", [0, -1, True, 16_000.0, "16000"])
def test_quality_analysis_rejects_invalid_sample_rate(sample_rate: Any) -> None:
    with pytest.raises(ValueError, match="strict positive integer"):
        compute_quality_metrics(make_white_noise(), sample_rate=sample_rate)


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.1, float("nan"), float("inf"), True, "0.999"])
def test_quality_analysis_rejects_invalid_clipping_threshold(threshold: Any) -> None:
    with pytest.raises(ValueError, match="clipping_threshold"):
        compute_quality_metrics(make_white_noise(), clipping_threshold=threshold)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("spectral_entropy", float("nan")),
        ("spectral_flatness", 1.01),
        ("zero_crossing_rate", -0.01),
        ("spectral_centroid_hz", float("inf")),
        ("rms_variability", -0.01),
        ("crest_factor", float("nan")),
    ],
)
def test_reliability_policy_rejects_invalid_interference_metrics(field: str, value: float) -> None:
    metrics = AudioQualityMetrics(
        peak_level=0.5,
        rms=0.1,
        clipping_fraction=0.0,
        is_clipped=False,
        is_silent=False,
        snr_db_estimate=20.0,
        quality_status="clean",
    ).model_copy(update={field: value})
    with pytest.raises(ValueError, match=field):
        assess_input_reliability(metrics, 2.0, 0.8)


@pytest.mark.parametrize(
    ("factory", "flag_updates", "reason"),
    [
        (
            make_white_noise,
            {"is_noise_like": False, "quality_status": "clean"},
            ReliabilityReason.NOISE_LIKE_SIGNAL,
        ),
        (
            make_low_frequency_hum,
            {"is_tonal_interference": False, "quality_status": "clean"},
            ReliabilityReason.TONAL_INTERFERENCE,
        ),
        (
            make_impulse_train,
            {"is_impulsive": False, "quality_status": "clean"},
            ReliabilityReason.IMPULSIVE_INTERFERENCE,
        ),
    ],
)
def test_reliability_policy_derives_interference_fail_closed_when_flags_are_inconsistent(
    factory: SignalFactory,
    flag_updates: dict[str, Any],
    reason: ReliabilityReason,
) -> None:
    metrics = compute_quality_metrics(factory(), sample_rate=SAMPLE_RATE).model_copy(
        update=flag_updates
    )
    assessment = assess_input_reliability(metrics, 4.0, 0.8)
    assert assessment.state == ReliabilityState.LIMITED
    assert reason in assessment.reasons
    assert assessment.origin_verdict_allowed is False


def test_interference_reasons_preserve_deterministic_order() -> None:
    metrics = AudioQualityMetrics(
        peak_level=0.9,
        rms=0.05,
        clipping_fraction=0.0,
        is_clipped=False,
        is_silent=False,
        snr_db_estimate=5.0,
        spectral_entropy=0.95,
        spectral_flatness=0.6,
        spectral_centroid_hz=3000.0,
        zero_crossing_rate=0.5,
        rms_variability=0.05,
        crest_factor=15.0,
        is_noise_like=True,
        is_tonal_interference=True,
        is_impulsive=True,
        quality_status="impulsive_interference",
    )
    assessment = assess_input_reliability(metrics, 4.0, 0.8)
    assert assessment.reasons == (
        ReliabilityReason.IMPULSIVE_INTERFERENCE,
        ReliabilityReason.TONAL_INTERFERENCE,
        ReliabilityReason.NOISE_LIKE_SIGNAL,
        ReliabilityReason.MARGINAL_SNR,
    )
    assert assessment.state == ReliabilityState.LIMITED
