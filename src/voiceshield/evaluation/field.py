"""Replay labeled product audio through the file and streaming decision paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pydantic
import soundfile as sf
import torch
import torchaudio
from scipy.stats import chi2

from voiceshield.config.loader import ConfigError, load_config
from voiceshield.config.schema import VoiceShieldConfig
from voiceshield.core.device import resolve_device_status
from voiceshield.data.io import ManifestIOError, load_manifest
from voiceshield.data.leakage import check_leakage
from voiceshield.data.schema import ManifestRecord
from voiceshield.dsp.exceptions import AudioPreprocessingError
from voiceshield.dsp.preprocessor import load_audio
from voiceshield.dsp.quality import AudioQualityMetrics
from voiceshield.dsp.reliability import (
    InputReliabilityAssessment,
    ReliabilityState,
    assess_input_reliability,
)
from voiceshield.evaluation.evaluator import get_duration_bucket
from voiceshield.models.aasist_adapter import AASISTLDetector
from voiceshield.models.base import BaseDetector
from voiceshield.pipeline.file_evaluator import FileInferenceResult, evaluate_audio
from voiceshield.reproducibility.metadata import _compute_file_sha256
from voiceshield.streaming.policy import DecisionState, TemporalDecision
from voiceshield.streaming.session import StreamingSession, WindowForInference
from voiceshield.streaming.vad import EnergyVAD

REPORT_SCHEMA_VERSION = "1.0.0"
DURATION_TOLERANCE_SECONDS = 0.020
WILSON_Z_95 = 1.959963984540054

# Mechanical evidence-sufficiency thresholds (advisory, non-clinical).
MIN_SLICE_EVIDENCE_TRIALS = 30
MIN_SLICE_CLASS_TRIALS = 10
MIN_EXPLORATORY_CLASS_TRIALS = 30
MIN_RECOMMENDED_CLASS_TRIALS = 100
MIN_RECOMMENDED_BONAFIDE_HOURS = 1.0

_QUALITY_SEVERITY_ORDER: dict[str, int] = {
    "empty": 0,
    "silent": 1,
    "clipped": 2,
    "impulsive_interference": 3,
    "tonal_interference": 4,
    "noise_like": 5,
    "low_energy": 6,
    "marginal_snr": 7,
    "clean": 8,
}


@dataclass(frozen=True)
class Observation:
    """Policy outcome on one trial. Timings use the audio timeline."""

    covered: bool
    alert_times: tuple[float, ...]


@dataclass(frozen=True)
class VerifiedAudio:
    """Pre-inference integrity and decoded metadata for an audio file."""

    sha256: str
    duration_seconds: float
    sample_rate: int
    channels: int
    pre_norm_quality_status: str
    fallback_reliability: InputReliabilityAssessment


@dataclass(frozen=True)
class PathOutcome:
    """Detailed path-level diagnostics recorded in trial ledgers and slices."""

    status: str
    decision_state: str
    covered: bool
    abstained: bool
    alert_times: tuple[float, ...]
    reliability_states: tuple[str, ...]
    primary_reliability: str
    reliability_reasons: tuple[str, ...]
    quality_statuses: tuple[str, ...]
    primary_quality_status: str
    total_windows: int
    eligible_windows: int
    limited_windows: int
    insufficient_windows: int
    window_scores: tuple[float | None, ...]


@dataclass(frozen=True)
class Trial:
    record: ManifestRecord
    seconds: float
    file: Observation
    stream: Observation
    file_candidates: tuple[tuple[float, float], ...]
    file_partial: bool
    stream_candidates: tuple[tuple[float, float], ...]
    sample_rate: int = 16000
    channels: int = 1
    file_outcome: PathOutcome | None = None
    short_file_outcome: PathOutcome | None = None
    stream_outcome: PathOutcome | None = None


def first_high_times(decisions: list[TemporalDecision]) -> tuple[float, ...]:
    """Count a transition into sustained HIGH as one alert episode."""
    previous_high = False
    alerts = []
    for decision in decisions:
        high = decision.state == DecisionState.HIGH
        if high and not previous_high:
            alerts.append(decision.window_end_sec)
        previous_high = high
    return tuple(alerts)


def _select_primary_reliability(
    eligible_count: int,
    limited_count: int,
    total_windows: int,
    fallback_state: ReliabilityState = ReliabilityState.INSUFFICIENT,
) -> str:
    """Select one deterministic clip-level reliability category."""
    if total_windows == 0:
        return fallback_state.value
    if limited_count > 0:
        return ReliabilityState.LIMITED.value
    if eligible_count > 0:
        return ReliabilityState.RELIABLE.value
    return ReliabilityState.INSUFFICIENT.value


def _select_primary_quality_status(
    observed_statuses: list[str],
    fallback_status: str,
) -> str:
    """Select the modal quality status, breaking ties toward higher severity."""
    if not observed_statuses:
        return fallback_status
    counts = Counter(observed_statuses)
    best_status, _ = min(
        counts.items(),
        key=lambda item: (-item[1], _QUALITY_SEVERITY_ORDER.get(item[0], 99), item[0]),
    )
    return best_status


def _summarize_file_outcome(
    file_res: FileInferenceResult,
    observation: Observation,
    verified: VerifiedAudio,
) -> PathOutcome:
    """Summarize FileInferenceResult diagnostics without exposing paths."""
    window_reliabilities = [w.input_reliability.state.value for w in file_res.windows]
    window_qualities = [w.quality_status.quality_status for w in file_res.windows]
    reason_set: set[str] = set()
    for window in file_res.windows:
        reason_set.update(r.value for r in window.input_reliability.reasons)
    rel_states: tuple[str, ...]
    qual_states: tuple[str, ...]
    if not file_res.windows:
        reason_set.update(r.value for r in verified.fallback_reliability.reasons)
        rel_states = (verified.fallback_reliability.state.value,)
        qual_states = (verified.pre_norm_quality_status,)
    else:
        rel_states = tuple(sorted(set(window_reliabilities)))
        qual_states = tuple(sorted(set(window_qualities)))

    primary_reliability = _select_primary_reliability(
        eligible_count=file_res.reliable_window_count,
        limited_count=file_res.limited_reliability_window_count,
        total_windows=len(file_res.windows),
        fallback_state=verified.fallback_reliability.state,
    )
    primary_quality = _select_primary_quality_status(
        window_qualities, verified.pre_norm_quality_status
    )
    window_scores = tuple(
        float(w.synthetic_score) if (w.is_eligible and w.synthetic_score is not None) else None
        for w in file_res.windows
    )
    return PathOutcome(
        status=file_res.status,
        decision_state=str(file_res.final_decision_state),
        covered=observation.covered,
        abstained=not observation.covered,
        alert_times=observation.alert_times,
        reliability_states=rel_states,
        primary_reliability=primary_reliability,
        reliability_reasons=tuple(sorted(reason_set)),
        quality_statuses=qual_states,
        primary_quality_status=primary_quality,
        total_windows=len(file_res.windows),
        eligible_windows=file_res.reliable_window_count,
        limited_windows=file_res.limited_reliability_window_count,
        insufficient_windows=file_res.insufficient_reliability_window_count,
        window_scores=window_scores,
    )


def _replay_stream(
    path: Path,
    detector: BaseDetector,
    config: VoiceShieldConfig,
    verified: VerifiedAudio | None = None,
    sample_id: str | None = None,
) -> tuple[list[TemporalDecision], PathOutcome]:
    """Run synchronous streaming replay and capture per-window diagnostics."""
    session = StreamingSession(config=config)
    decisions: list[TemporalDecision] = []
    window_diagnostics: dict[int, tuple[InputReliabilityAssessment, AudioQualityMetrics]] = {}
    abstained_indices: set[int] = set()

    def score(window: WindowForInference) -> None:
        window_diagnostics[window.window_index] = (window.input_reliability, window.quality_metrics)
        decision = session.complete_inference(
            synthetic_score=detector.predict(window.samples).synthetic_score, window=window
        )
        if decision is not None:
            decisions.append(decision)

    try:
        with sf.SoundFile(path) as audio:
            rate = audio.samplerate
            offset = 0
            for frame in audio.blocks(
                blocksize=max(1, rate // 50), dtype="float32", always_2d=True
            ):
                ingested = session.ingest_pcm(
                    frame.tobytes(),
                    sample_rate=rate,
                    channels=audio.channels,
                    timestamp=offset / rate,
                    dtype="float32",
                )
                offset += len(frame)
                for abstention in ingested.immediate_abstentions:
                    window_diagnostics[abstention.window_index] = (
                        abstention.input_reliability,
                        abstention.quality_metrics,
                    )
                    abstained_indices.add(abstention.window_index)
                    decisions.append(abstention.decision)
                if window := session.pop_pending_window():
                    score(window)
    except (OSError, sf.LibsndfileError, AudioPreprocessingError, ValueError, RuntimeError) as exc:
        label = sample_id or "trial"
        raise ValueError(f"Streaming replay failed for {label}: {type(exc).__name__}") from exc

    windows, abstentions = session.finalize()
    for abstention in abstentions:
        window_diagnostics[abstention.window_index] = (
            abstention.input_reliability,
            abstention.quality_metrics,
        )
        abstained_indices.add(abstention.window_index)
        decisions.append(abstention.decision)
    for window in windows:
        score(window)

    sorted_decisions = sorted(decisions, key=lambda decision: decision.window_index)
    stream_alerts = first_high_times(sorted_decisions)
    covered = bool(stream_alerts) or any(d.state == DecisionState.LOW for d in sorted_decisions)

    fallback_rel = (
        verified.fallback_reliability.state
        if verified is not None
        else ReliabilityState.INSUFFICIENT
    )
    fallback_qual = verified.pre_norm_quality_status if verified is not None else "empty"

    rel_list: list[str] = []
    qual_list: list[str] = []
    reason_set: set[str] = set()
    for win_idx in sorted(window_diagnostics):
        rel_obj, qual_obj = window_diagnostics[win_idx]
        rel_list.append(rel_obj.state.value)
        qual_list.append(qual_obj.quality_status)
        reason_set.update(r.value for r in rel_obj.reasons)
    if not rel_list and verified is not None:
        reason_set.update(r.value for r in verified.fallback_reliability.reasons)

    if session.total_windows_generated == 0:
        stream_status = (
            "limited_reliability"
            if fallback_rel == ReliabilityState.LIMITED
            else "insufficient_evidence"
        )
    elif session.reliable_window_count > 0:
        stream_status = "success"
    elif session.limited_reliability_window_count > 0:
        stream_status = "limited_reliability"
    else:
        stream_status = "insufficient_evidence"

    primary_reliability = _select_primary_reliability(
        eligible_count=session.reliable_window_count,
        limited_count=session.limited_reliability_window_count,
        total_windows=session.total_windows_generated,
        fallback_state=fallback_rel,
    )
    primary_quality = _select_primary_quality_status(qual_list, fallback_qual)
    window_scores = tuple(
        float(d.synthetic_score)
        if (d.window_index not in abstained_indices and d.synthetic_score is not None)
        else None
        for d in sorted_decisions
    )
    outcome = PathOutcome(
        status=stream_status,
        decision_state=session.temporal_policy.current_state.value,
        covered=covered,
        abstained=not covered,
        alert_times=stream_alerts,
        reliability_states=tuple(sorted(set(rel_list))) if rel_list else (fallback_rel.value,),
        primary_reliability=primary_reliability,
        reliability_reasons=tuple(sorted(reason_set)),
        quality_statuses=tuple(sorted(set(qual_list))) if qual_list else (fallback_qual,),
        primary_quality_status=primary_quality,
        total_windows=session.total_windows_generated,
        eligible_windows=session.reliable_window_count,
        limited_windows=session.limited_reliability_window_count,
        insufficient_windows=session.insufficient_reliability_window_count,
        window_scores=window_scores,
    )
    return sorted_decisions, outcome


def stream_decisions(
    path: Path, detector: BaseDetector, config: VoiceShieldConfig
) -> list[TemporalDecision]:
    """Run the production streaming core with 20 ms PCM frames and synchronous inference."""
    decisions, _ = _replay_stream(path, detector, config)
    return decisions


def _verify_trial_audio(
    record: ManifestRecord,
    path: Path,
    config: VoiceShieldConfig,
) -> VerifiedAudio:
    """Verify hash, decoding, sample rate, duration, and channels before inference."""
    if not path.is_file():
        raise ValueError(f"Audio file missing or unreadable for {record.sample_id}.")

    try:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
    except OSError as exc:
        raise ValueError(
            f"Audio file read failed for {record.sample_id}: {type(exc).__name__}"
        ) from exc

    if digest != record.sha256:
        raise ValueError(f"Audio SHA-256 mismatch for {record.sample_id}.")

    try:
        preprocessed = load_audio(
            path,
            target_sr=config.audio.sample_rate,
            normalize=False,
        )
    except (AudioPreprocessingError, OSError, sf.LibsndfileError, ValueError, RuntimeError) as exc:
        raise ValueError(
            f"Audio decoding failed for {record.sample_id}: {type(exc).__name__}"
        ) from exc

    metadata = preprocessed.metadata
    actual_duration = float(metadata.duration_seconds)
    actual_sr = int(metadata.original_sample_rate)
    actual_channels = int(metadata.original_channels)

    if not math.isfinite(actual_duration) or actual_duration <= 0.0:
        raise ValueError(f"Invalid decoded audio duration for {record.sample_id}.")
    if actual_sr != record.original_sample_rate:
        raise ValueError(
            f"Sample rate mismatch for {record.sample_id}: "
            f"manifest={record.original_sample_rate}, decoded={actual_sr}."
        )
    if abs(actual_duration - record.duration) > DURATION_TOLERANCE_SECONDS:
        raise ValueError(
            f"Duration mismatch for {record.sample_id}: "
            f"manifest={record.duration:.6f}s, decoded={actual_duration:.6f}s "
            f"(tolerance={DURATION_TOLERANCE_SECONDS:.3f}s)."
        )
    if record.original_channels is not None and actual_channels != record.original_channels:
        raise ValueError(
            f"Channel count mismatch for {record.sample_id}: "
            f"manifest={record.original_channels}, decoded={actual_channels}."
        )

    vad = EnergyVAD(energy_threshold=config.windowing.energy_threshold)
    active_speech = vad.compute_speech_duration(preprocessed.waveform, config.audio.sample_rate)
    fallback_reliability = assess_input_reliability(
        metrics=metadata.pre_norm_quality,
        active_speech_seconds=active_speech,
        required_min_speech_seconds=config.windowing.min_speech_seconds,
    )
    return VerifiedAudio(
        sha256=digest,
        duration_seconds=actual_duration,
        sample_rate=actual_sr,
        channels=actual_channels,
        pre_norm_quality_status=metadata.pre_norm_quality.quality_status,
        fallback_reliability=fallback_reliability,
    )


def replay_trial(
    record: ManifestRecord,
    path: Path,
    detector: BaseDetector,
    config: VoiceShieldConfig,
    short_config: VoiceShieldConfig,
) -> Trial:
    """Verify integrity and evaluate the configured file and streaming modes."""
    verified = _verify_trial_audio(record, path, config)

    try:
        file = evaluate_audio(path, detector, config, file_name=record.sample_id)
    except (AudioPreprocessingError, OSError, ValueError, RuntimeError) as exc:
        raise ValueError(
            f"Upload evaluation failed for {record.sample_id}: {type(exc).__name__}"
        ) from exc

    if file.status == "error":
        raise ValueError(f"Upload failed for {record.sample_id}: {file.error_message}")

    seconds = verified.duration_seconds
    alerted = file.final_decision_state == DecisionState.HIGH
    file_observation = Observation(
        covered=file.final_decision_state in (DecisionState.LOW, DecisionState.HIGH),
        alert_times=(seconds,) if alerted else (),
    )
    file_outcome = _summarize_file_outcome(file, file_observation, verified)

    candidate_file = file
    short_file_outcome = file_outcome
    if not file.windows and seconds < config.windowing.window_seconds:
        try:
            candidate_file = evaluate_audio(
                path, detector, short_config, file_name=record.sample_id
            )
        except (AudioPreprocessingError, OSError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Short-file upload evaluation failed for {record.sample_id}: {type(exc).__name__}"
            ) from exc
        if candidate_file.status == "error":
            raise ValueError(
                f"Short-file upload failed for {record.sample_id}: {candidate_file.error_message}"
            )
        short_obs = Observation(
            covered=candidate_file.final_decision_state in (DecisionState.LOW, DecisionState.HIGH),
            alert_times=(seconds,)
            if candidate_file.final_decision_state == DecisionState.HIGH
            else (),
        )
        short_file_outcome = _summarize_file_outcome(candidate_file, short_obs, verified)

    file_candidates: tuple[tuple[float, float], ...] = ()
    if candidate_file.status == "success":
        top = sorted(
            (w.synthetic_score for w in candidate_file.windows if w.synthetic_score is not None),
            reverse=True,
        )[:2]
        if top:
            file_candidates = ((sum(top) / len(top), seconds),)

    stream, stream_outcome = _replay_stream(
        path,
        detector,
        config,
        verified=verified,
        sample_id=record.sample_id,
    )
    stream_observation = Observation(
        covered=stream_outcome.covered,
        alert_times=stream_outcome.alert_times,
    )

    recent: list[float] = []
    previous_index = -1
    candidate_stream: list[tuple[float, float]] = []
    for decision in stream:
        if decision.window_index != previous_index + 1:
            recent.clear()
        previous_index = decision.window_index
        if decision.synthetic_score is None:
            recent.clear()
        else:
            recent = [*recent[-2:], decision.synthetic_score]
        # A missing or ineligible window breaks the candidate's run.
        if len(recent) >= 2:
            candidate_stream.append((sorted(recent)[-2], decision.window_end_sec))
        else:
            candidate_stream.append((-1.0, decision.window_end_sec))
    return Trial(
        record=record,
        seconds=seconds,
        file=file_observation,
        stream=stream_observation,
        file_candidates=file_candidates,
        file_partial=any(window.is_partial for window in candidate_file.windows),
        stream_candidates=tuple(candidate_stream),
        sample_rate=verified.sample_rate,
        channels=verified.channels,
        file_outcome=file_outcome,
        short_file_outcome=short_file_outcome,
        stream_outcome=stream_outcome,
    )


def select_threshold(scores: list[float], target_fpr: float) -> float:
    """Choose the lowest supported threshold under the dev bona fide clip FPR cap."""
    descending = sorted(scores, reverse=True)
    allowed = math.floor(len(descending) * target_fpr)
    if allowed == len(descending):
        return 0.0
    return max(0.0, math.nextafter(descending[allowed], math.inf))


def candidate_observation(trace: tuple[tuple[float, float], ...], threshold: float) -> Observation:
    alerts = []
    previous_high = False
    for score, end in trace:
        high = score >= threshold
        if high and not previous_high:
            alerts.append(end)
        previous_high = high
    return Observation(any(score >= 0.0 for score, _ in trace), tuple(alerts))


def wilson_ci_95(successes: int, total: int) -> dict[str, Any] | None:
    """Compute a deterministic 95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return None
    p = successes / total
    z2 = WILSON_Z_95 * WILSON_Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (
        WILSON_Z_95 * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    ) / denom
    return {
        "lower": 0.0 if successes == 0 else max(0.0, center - half_width),
        "upper": 1.0 if successes == total else min(1.0, center + half_width),
        "numerator": successes,
        "denominator": total,
        "method": "wilson_95",
    }


def poisson_rate_ci_95(events: int, exposure_hours: float) -> dict[str, Any] | None:
    """Compute an exact two-sided 95% Garwood Poisson interval for events per exposure hour."""
    if exposure_hours <= 0.0 or not math.isfinite(exposure_hours):
        return None
    lower = 0.0 if events == 0 else float(chi2.ppf(0.025, 2 * events)) / (2.0 * exposure_hours)
    upper = float(chi2.ppf(0.975, 2 * (events + 1))) / (2.0 * exposure_hours)
    return {
        "lower": max(0.0, lower),
        "upper": upper,
        "events": events,
        "exposure_hours": exposure_hours,
        "rate": events / exposure_hours,
        "method": "garwood_exact_poisson_95",
    }


def summarize(rows: list[tuple[Trial, Observation]]) -> dict[str, Any]:
    """Use all labeled clips as denominators, including cases with abstentions."""
    spoof = [(trial, result) for trial, result in rows if trial.record.label == "spoof"]
    genuine = [(trial, result) for trial, result in rows if trial.record.label == "bonafide"]
    first_alerts = [result.alert_times[0] for _, result in spoof if result.alert_times]
    tp = len(first_alerts)
    fn = len(spoof) - tp
    fp = sum(bool(result.alert_times) for _, result in genuine)
    tn = len(genuine) - fp
    false_alerts = sum(len(result.alert_times) for _, result in genuine)
    genuine_seconds = sum(trial.seconds for trial, _ in genuine)
    genuine_hours = genuine_seconds / 3600.0
    covered = sum(result.covered for _, result in rows)
    abstentions = len(rows) - covered
    return {
        "trials": len(rows),
        "spoof_trials": len(spoof),
        "bonafide_trials": len(genuine),
        "covered": covered,
        "abstentions": abstentions,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "detected_spoof": tp,
        "missed_spoof": fn,
        "genuine_false_positive": fp,
        "genuine_non_alert": tn,
        "denominators": {
            "trials": len(rows),
            "spoof_trials": len(spoof),
            "bonafide_trials": len(genuine),
            "bonafide_audio_hours": genuine_hours,
        },
        "spoof_recall": tp / len(spoof) if spoof else None,
        "spoof_recall_ci_95": wilson_ci_95(tp, len(spoof)),
        "bonafide_clip_fpr": fp / len(genuine) if genuine else None,
        "bonafide_clip_fpr_ci_95": wilson_ci_95(fp, len(genuine)),
        "abstention_rate": abstentions / len(rows) if rows else None,
        "abstention_rate_ci_95": wilson_ci_95(abstentions, len(rows)),
        "false_alerts": false_alerts,
        "bonafide_audio_hours": genuine_hours,
        "false_alerts_per_bonafide_hour": (
            false_alerts / genuine_hours if genuine_hours > 0 else None
        ),
        "false_alerts_per_bonafide_hour_ci_95": poisson_rate_ci_95(false_alerts, genuine_hours),
        "median_seconds_to_first_spoof_alert": median(first_alerts) if first_alerts else None,
    }


def _summarize_slice(rows: list[tuple[Trial, Observation]]) -> dict[str, Any]:
    """Summarize one slice and annotate mechanical small-sample warnings."""
    summary = summarize(rows)
    reasons: list[str] = []
    if summary["trials"] < MIN_SLICE_EVIDENCE_TRIALS:
        reasons.append(f"trials<{MIN_SLICE_EVIDENCE_TRIALS}")
    if summary["spoof_trials"] < MIN_SLICE_CLASS_TRIALS:
        reasons.append(f"spoof_trials<{MIN_SLICE_CLASS_TRIALS}")
    if summary["bonafide_trials"] < MIN_SLICE_CLASS_TRIALS:
        reasons.append(f"bonafide_trials<{MIN_SLICE_CLASS_TRIALS}")
    return {
        **summary,
        "limited_evidence": bool(reasons),
        "limited_evidence_reasons": reasons,
    }


def _build_evidence_sufficiency(trials: list[Trial], target_fpr: float) -> dict[str, Any]:
    """Summarize split sample counts, genuine exposure hours, and empirical FPR resolution."""
    dev = [t for t in trials if t.record.split == "dev"]
    test = [t for t in trials if t.record.split == "test"]
    dev_spoof = [t for t in dev if t.record.label == "spoof"]
    dev_genuine = [t for t in dev if t.record.label == "bonafide"]
    test_spoof = [t for t in test if t.record.label == "spoof"]
    test_genuine = [t for t in test if t.record.label == "bonafide"]

    dev_genuine_hours = sum(t.seconds for t in dev_genuine) / 3600.0
    test_genuine_hours = sum(t.seconds for t in test_genuine) / 3600.0
    max_dev_fp = math.floor(len(dev_genuine) * target_fpr)
    dev_min_fpr = 1.0 / len(dev_genuine) if dev_genuine else None
    test_min_fpr = 1.0 / len(test_genuine) if test_genuine else None

    warnings: list[str] = []
    if len(dev_genuine) < MIN_RECOMMENDED_CLASS_TRIALS:
        warnings.append(
            f"dev bona fide trial count ({len(dev_genuine)}) is below {MIN_RECOMMENDED_CLASS_TRIALS}."
        )
    if len(dev_spoof) < MIN_RECOMMENDED_CLASS_TRIALS:
        warnings.append(
            f"dev spoof trial count ({len(dev_spoof)}) is below {MIN_RECOMMENDED_CLASS_TRIALS}."
        )
    if len(test_genuine) < MIN_RECOMMENDED_CLASS_TRIALS:
        warnings.append(
            f"test bona fide trial count ({len(test_genuine)}) is below {MIN_RECOMMENDED_CLASS_TRIALS}."
        )
    if len(test_spoof) < MIN_RECOMMENDED_CLASS_TRIALS:
        warnings.append(
            f"test spoof trial count ({len(test_spoof)}) is below {MIN_RECOMMENDED_CLASS_TRIALS}."
        )
    if dev_genuine_hours < MIN_RECOMMENDED_BONAFIDE_HOURS:
        warnings.append(
            f"dev bona fide audio duration ({dev_genuine_hours:.4f} h) is below "
            f"{MIN_RECOMMENDED_BONAFIDE_HOURS:.1f} h."
        )
    if test_genuine_hours < MIN_RECOMMENDED_BONAFIDE_HOURS:
        warnings.append(
            f"test bona fide audio duration ({test_genuine_hours:.4f} h) is below "
            f"{MIN_RECOMMENDED_BONAFIDE_HOURS:.1f} h."
        )
    if target_fpr > 0.0 and len(dev_genuine) * target_fpr < 1.0:
        warnings.append(
            f"Requested target_fpr ({target_fpr}) is finer than dev empirical resolution "
            f"({dev_min_fpr}); max_allowed_dev_false_positives collapses to 0."
        )

    min_class_count = min(len(dev_genuine), len(dev_spoof), len(test_genuine), len(test_spoof))
    if min_class_count < MIN_EXPLORATORY_CLASS_TRIALS:
        status = "exploratory"
    elif warnings:
        status = "limited"
    else:
        status = "sufficient"

    return {
        "status": status,
        "warnings": warnings,
        "dev": {
            "trials": len(dev),
            "spoof_trials": len(dev_spoof),
            "bonafide_trials": len(dev_genuine),
            "bonafide_audio_hours": dev_genuine_hours,
            "min_resolvable_empirical_fpr": dev_min_fpr,
            "max_allowed_dev_false_positives": max_dev_fp,
        },
        "test": {
            "trials": len(test),
            "spoof_trials": len(test_spoof),
            "bonafide_trials": len(test_genuine),
            "bonafide_audio_hours": test_genuine_hours,
            "min_resolvable_empirical_fpr": test_min_fpr,
        },
    }


def _policy_reliability_category(trial: Trial, policy_name: str) -> str:
    if policy_name == "file_top_2_with_short_files":
        outcome = trial.short_file_outcome or trial.file_outcome
    elif policy_name.startswith("stream_"):
        outcome = trial.stream_outcome
    else:
        outcome = trial.file_outcome
    if outcome is not None:
        return outcome.primary_reliability
    obs = trial.stream if policy_name.startswith("stream_") else trial.file
    return ReliabilityState.RELIABLE.value if obs.covered else ReliabilityState.INSUFFICIENT.value


def _policy_quality_category(trial: Trial, policy_name: str) -> str:
    if policy_name == "file_top_2_with_short_files":
        outcome = trial.short_file_outcome or trial.file_outcome
    elif policy_name.startswith("stream_"):
        outcome = trial.stream_outcome
    else:
        outcome = trial.file_outcome
    if outcome is not None:
        return outcome.primary_quality_status
    return "unknown"


def compare(trials: list[Trial], target_fpr: float) -> dict[str, Any]:
    """Fit candidate thresholds on dev and report each policy on unseen test data."""
    dev_genuine = [t for t in trials if t.record.split == "dev" and t.record.label == "bonafide"]
    test = [t for t in trials if t.record.split == "test"]
    candidate_traces: dict[str, Callable[[Trial], tuple[tuple[float, float], ...]]] = {
        "file_top_2": lambda trial: () if trial.file_partial else trial.file_candidates,
        "file_top_2_with_short_files": lambda trial: trial.file_candidates,
        "stream_unsmoothed_2_of_3": lambda trial: trial.stream_candidates,
    }
    thresholds = {
        name: select_threshold(
            [max((score for score, _ in trace(trial)), default=-1.0) for trial in dev_genuine],
            target_fpr,
        )
        for name, trace in candidate_traces.items()
    }
    policies = {
        "file_current": [trial.file for trial in test],
        "stream_current": [trial.stream for trial in test],
        **{
            name: [candidate_observation(trace(trial), thresholds[name]) for trial in test]
            for name, trace in candidate_traces.items()
        },
    }
    slice_dimensions = (
        "generator",
        "codec",
        "language",
        "duration",
        "source_dataset",
        "replay_condition",
        "accent_locale",
        "reliability",
        "quality_status",
    )
    # Keep source labels and durations in the report as aggregates only.
    results: dict[str, Any] = {}
    for name, observations in policies.items():
        rows = list(zip(test, observations, strict=True))
        slices: dict[str, dict[str, list[tuple[Trial, Observation]]]] = {
            dimension: defaultdict(list) for dimension in slice_dimensions
        }
        for trial, result in rows:
            record = trial.record
            accent = (record.accent_locale or "").strip() or "unknown"
            slices["generator"][record.generator_family or record.label].append((trial, result))
            slices["codec"][record.codec_channel_condition].append((trial, result))
            slices["language"][record.language].append((trial, result))
            slices["duration"][get_duration_bucket(trial.seconds)].append((trial, result))
            slices["source_dataset"][record.source_dataset].append((trial, result))
            slices["replay_condition"][record.replay_condition].append((trial, result))
            slices["accent_locale"][accent].append((trial, result))
            slices["reliability"][_policy_reliability_category(trial, name)].append((trial, result))
            slices["quality_status"][_policy_quality_category(trial, name)].append((trial, result))
        results[name] = {
            "test": summarize(rows),
            "test_slices": {
                dimension: {
                    value: _summarize_slice(group) for value, group in sorted(groups.items())
                }
                for dimension, groups in slices.items()
            },
        }
    return {
        "dev_target_bonafide_clip_fpr": target_fpr,
        "dev_bonafide_trials": len(dev_genuine),
        "evidence_sufficiency": _build_evidence_sufficiency(trials, target_fpr),
        "candidate_thresholds": thresholds,
        "candidate_dev_bonafide_clip_fpr": {
            name: sum(
                bool(candidate_observation(trace(trial), thresholds[name]).alert_times)
                for trial in dev_genuine
            )
            / len(dev_genuine)
            for name, trace in candidate_traces.items()
        },
        "policies": results,
    }


def _outcome_to_ledger_dict(outcome: PathOutcome | None) -> dict[str, Any] | None:
    if outcome is None:
        return None
    return {
        "status": outcome.status,
        "decision_state": outcome.decision_state,
        "covered": outcome.covered,
        "abstained": outcome.abstained,
        "alert_times": list(outcome.alert_times),
        "primary_reliability_state": outcome.primary_reliability,
        "reliability_states": list(outcome.reliability_states),
        "reliability_reasons": list(outcome.reliability_reasons),
        "primary_quality_status": outcome.primary_quality_status,
        "quality_statuses": list(outcome.quality_statuses),
        "window_counts": {
            "total": outcome.total_windows,
            "eligible": outcome.eligible_windows,
            "limited": outcome.limited_windows,
            "insufficient": outcome.insufficient_windows,
        },
        "window_scores": list(outcome.window_scores),
        "score_is_calibrated": False,
    }


def build_trial_ledger_entry(trial: Trial) -> dict[str, Any]:
    """Serialize one privacy-safe per-trial record without paths, speaker IDs, or audio bytes."""
    record = trial.record
    return {
        "sample_id": record.sample_id,
        "label": record.label,
        "split": record.split,
        "source_dataset": record.source_dataset,
        "generator_family": record.generator_family,
        "generator_version": record.generator_version,
        "attack_type": record.attack_type,
        "language": record.language,
        "accent_locale": record.accent_locale,
        "codec_channel_condition": record.codec_channel_condition,
        "replay_condition": record.replay_condition,
        "duration": trial.seconds,
        "sample_rate": trial.sample_rate,
        "channels": trial.channels,
        "score_is_calibrated": False,
        "file_result": _outcome_to_ledger_dict(trial.file_outcome),
        "stream_result": _outcome_to_ledger_dict(trial.stream_outcome),
    }


def _atomic_write_text(dest: Path, content: str) -> None:
    """Write text atomically to dest using flush, fsync, and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _write_trials_ledger(trials: list[Trial], dest: Path) -> None:
    """Write deterministic privacy-safe per-trial JSONL records atomically."""
    lines = [
        json.dumps(build_trial_ledger_entry(trial), sort_keys=True, allow_nan=False)
        for trial in trials
    ]
    payload = ("\n".join(lines) + "\n") if lines else ""
    _atomic_write_text(dest, payload)


def _compute_working_tree_patch_sha256(repo_root: Path) -> str:
    """Hash git diff HEAD plus sorted untracked files deterministically."""
    hasher = hashlib.sha256()
    diff_res = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        check=False,
        timeout=15.0,
    )
    if diff_res.returncode != 0:
        raise ValueError("Unable to compute deterministic working tree diff against HEAD.")
    hasher.update(b"DIFF\0")
    hasher.update(diff_res.stdout)

    untracked_res = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=False,
        timeout=15.0,
    )
    if untracked_res.returncode != 0:
        raise ValueError("Unable to enumerate untracked files for patch hash.")
    untracked_paths = sorted(p for p in untracked_res.stdout.split(b"\0") if p)
    for rel_bytes in untracked_paths:
        rel_path = rel_bytes.decode("utf-8", errors="surrogateescape")
        target = repo_root / rel_path
        hasher.update(b"UNTRACKED\0")
        hasher.update(rel_bytes)
        hasher.update(b"\0")
        if target.is_symlink():
            hasher.update(b"SYMLINK\0")
            hasher.update(os.readlink(target).encode("utf-8", errors="surrogateescape"))
        elif target.is_file():
            hasher.update(b"FILE\0")
            with target.open("rb") as handle:
                for chunk in iter(lambda: handle.read(65536), b""):
                    hasher.update(chunk)
        else:
            hasher.update(b"MISSING\0")
    return hasher.hexdigest()


def collect_git_provenance(
    allow_dirty: bool,
    repo_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve exact git commit and working-tree cleanliness, failing closed on dirty trees."""
    repo_root_hint = repo_path or Path(__file__).resolve().parents[3]
    root_res = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=repo_root_hint,
        capture_output=True,
        text=True,
        check=False,
        timeout=5.0,
    )
    if root_res.returncode != 0 or not root_res.stdout.strip():
        raise ValueError("Field evaluation requires a valid git repository for provenance.")
    repo_root = Path(root_res.stdout.strip())

    head_res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=5.0,
    )
    if head_res.returncode != 0 or not head_res.stdout.strip():
        raise ValueError("Unable to resolve git HEAD commit SHA.")
    commit_sha = head_res.stdout.strip()

    status_res = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=5.0,
    )
    if status_res.returncode != 0:
        raise ValueError("Unable to inspect git working tree status.")
    is_dirty = bool(status_res.stdout.strip())

    if is_dirty and not allow_dirty:
        raise ValueError(
            "Refusing field evaluation on a dirty git working tree. Commit changes cleanly or pass "
            "--allow-dirty to emit a non_final=true exploratory report."
        )

    patch_sha256 = _compute_working_tree_patch_sha256(repo_root) if is_dirty else None
    return {
        "commit_sha": commit_sha,
        "dirty": is_dirty,
        "allow_dirty": allow_dirty,
        "non_final": is_dirty,
        "working_tree_patch_sha256": patch_sha256,
    }


def _collect_environment_provenance(
    detector: BaseDetector, config: VoiceShieldConfig
) -> dict[str, Any]:
    """Collect runtime library versions, platform details, device selection, and checkpoint provenance."""
    raw_device = getattr(detector, "device", None)
    if raw_device is not None:
        selected_device = str(raw_device)
    else:
        selected_device = resolve_device_status(
            preferred=config.model.device_preferred,
            fallback_to_cpu=config.model.fallback_to_cpu,
        ).device_name

    provenance_obj = getattr(detector, "provenance", None)
    model_dump: dict[str, Any] = (
        provenance_obj.model_dump(mode="json") if provenance_obj is not None else {}
    )
    ckpt_sha256 = model_dump.get("checkpoint_sha256")
    if ckpt_sha256 is None:
        ckpt_path = getattr(detector, "checkpoint_path", None) or config.model.checkpoint_path
        if ckpt_path is not None:
            ckpt_sha256 = _compute_file_sha256(Path(ckpt_path))

    return {
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "torch": str(torch.__version__),
            "torchaudio": str(torchaudio.__version__),
            "soundfile": str(getattr(sf, "__version__", "unknown")),
            "pydantic": str(pydantic.__version__),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "inference_device": selected_device,
        "checkpoint": {
            "model_id": model_dump.get("model_id"),
            "provenance_status": model_dump.get("provenance_status"),
            "checkpoint_sha256": ckpt_sha256,
            "checkpoint_verified": bool(model_dump.get("checkpoint_verified", False)),
            "expected_checkpoint_sha256": model_dump.get("expected_checkpoint_sha256"),
            "is_mock": bool(model_dump.get("is_mock", False)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Labeled CSV or JSONL.")
    parser.add_argument("--config", type=Path, help="Optional VoiceShield YAML config.")
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.01,
        help="Maximum candidate false-positive clip rate on development audio (default: 0.01).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional destination path for atomic JSON report output (defaults to stdout).",
    )
    parser.add_argument(
        "--trials-output",
        type=Path,
        help="Optional destination path for atomic privacy-safe per-trial JSONL ledger.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow evaluation on a dirty git working tree; marks report non_final=true.",
    )
    args = parser.parse_args(argv)
    try:
        if not 0.0 <= args.target_fpr <= 1.0:
            raise ValueError("--target-fpr must be between 0 and 1.")
        git_provenance = collect_git_provenance(allow_dirty=args.allow_dirty)
        manifest_bytes = args.manifest.read_bytes()
        records = load_manifest(args.manifest)
        for split in ("dev", "test"):
            if {record.label for record in records if record.split == split} != {
                "bonafide",
                "spoof",
            }:
                raise ValueError(f"The {split} split must contain bona fide and spoof trials.")
        if any(
            record.split is None or not record.consent_licence_ref.strip() for record in records
        ):
            raise ValueError("Each trial needs a split and a consent or license reference.")
        leakage = check_leakage(records)
        if leakage.has_leakage:
            raise ValueError("Manifest leakage detected. " + " ".join(leakage.summary_messages[:5]))
        dev_generators = {r.generator_family for r in records if r.split != "test"}
        held_out = {r.generator_family for r in records if r.split == "test"} - dev_generators
        config = load_config(args.config)
        short_config = VoiceShieldConfig.model_validate(
            {
                **config.model_dump(),
                "windowing": {**config.windowing.model_dump(), "allow_short_files": True},
            }
        )
        detector = AASISTLDetector(
            checkpoint_path=config.model.checkpoint_path,
            model_id=config.model.model_id,
            preferred_device=config.model.device_preferred,
            fallback_to_cpu=config.model.fallback_to_cpu,
        )
        trials = [
            replay_trial(record, args.manifest.parent / record.path, detector, config, short_config)
            for record in records
            if record.split in ("dev", "test")
        ]
        env_provenance = _collect_environment_provenance(detector, config)
        report = {
            "report_schema_version": REPORT_SCHEMA_VERSION,
            "non_final": git_provenance["non_final"],
            "git": git_provenance,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "config_hash": config.compute_hash(),
            "short_file_config_hash": short_config.compute_hash(),
            "target_fpr": args.target_fpr,
            "model": detector.provenance.model_dump(mode="json"),
            "environment": env_provenance,
            "held_out_generators": sorted(g for g in held_out if g),
            "stream_replay": "20 ms PCM frames through StreamingSession with synchronous inference",
            **compare(trials, args.target_fpr),
        }
        report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        report_sha256 = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
        if args.trials_output is not None:
            _write_trials_ledger(trials, args.trials_output)
        if args.output is not None:
            _atomic_write_text(args.output, report_text)
    except (
        AudioPreprocessingError,
        ConfigError,
        ManifestIOError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(f"Field evaluation failed: {exc}", file=sys.stderr)
        return 1

    if args.output is not None:
        print(f"Report SHA-256: {report_sha256}")
    else:
        print(report_text, end="")
        print(f"Report SHA-256: {report_sha256}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
