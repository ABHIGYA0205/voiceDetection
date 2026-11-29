"""Replay labeled product audio through the file and streaming decision paths."""

from __future__ import annotations

import argparse
import hashlib
import inspect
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
from voiceshield.data.leakage import LeakageReport, check_leakage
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
from voiceshield.streaming.finalization import finalize_streaming_verdict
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
    origin_verdict_allowed: bool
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


class _FieldError(ValueError):
    """Privacy-safe domain error carrying a stable error code and no host paths."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{message} [{code}]")


def derive_opaque_trial_ref(
    sample_id: str,
    audio_sha256: str,
    manifest_sha256: str = "",
) -> str:
    """Derive a deterministic, non-reversible opaque trial identifier for ledger joins."""
    digest = hashlib.sha256(
        f"voiceshield-trial-ref:v1\0{manifest_sha256}\0{sample_id}\0{audio_sha256}".encode()
    ).hexdigest()
    return f"trial-{digest[:24]}"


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
    trial_ref: str = ""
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
        origin_verdict_allowed=bool(file_res.quality_origin_verdict_allowed),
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
    eligible_evaluated = 0

    def score(window: WindowForInference) -> None:
        nonlocal eligible_evaluated
        window_diagnostics[window.window_index] = (window.input_reliability, window.quality_metrics)
        decision = session.complete_inference(
            synthetic_score=detector.predict(window.samples).synthetic_score, window=window
        )
        eligible_evaluated += 1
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
        raise _FieldError(
            "ERR_STREAM_REPLAY",
            f"Streaming replay failed for {label} ({type(exc).__name__}).",
        ) from exc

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
    finalization = finalize_streaming_verdict(
        total_windows_generated=session.total_windows_generated,
        limited_reliability_window_count=session.limited_reliability_window_count,
        degraded_quality_window_count=session.degraded_quality_window_count,
        total_eligible_evaluated=eligible_evaluated,
        policy_decision_state=session.temporal_policy.current_state,
        had_model_inference_error=False,
    )
    stream_status = finalization.status
    final_decision_state = finalization.final_decision_state
    stream_origin_allowed = finalization.quality_origin_verdict_allowed
    covered = bool(
        stream_origin_allowed
        and final_decision_state in (DecisionState.LOW.value, DecisionState.HIGH.value)
    )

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

    if not stream_origin_allowed and stream_status == "limited_reliability":
        primary_reliability = ReliabilityState.LIMITED.value
    else:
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
        decision_state=final_decision_state,
        origin_verdict_allowed=stream_origin_allowed,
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


def _snapshot_and_verify_audio(
    record: ManifestRecord,
    source_path: Path,
    snapshot_path: Path,
    config: VoiceShieldConfig,
    trial_ref: str,
) -> VerifiedAudio:
    """Create a private trial snapshot while hashing, then verify audio metadata before inference."""
    if not source_path.is_file():
        raise _FieldError("ERR_AUDIO_MISSING", f"Audio file missing or unreadable for {trial_ref}.")

    hasher = hashlib.sha256()
    try:
        with source_path.open("rb") as src, snapshot_path.open("wb") as dst:
            for chunk in iter(lambda: src.read(65536), b""):
                hasher.update(chunk)
                dst.write(chunk)
            dst.flush()
    except OSError as exc:
        raise _FieldError(
            "ERR_AUDIO_READ",
            f"Audio file read failed for {trial_ref} ({type(exc).__name__}).",
        ) from exc

    digest = hasher.hexdigest()
    if digest != record.sha256:
        raise _FieldError("ERR_AUDIO_SHA256_MISMATCH", f"Audio SHA-256 mismatch for {trial_ref}.")

    try:
        preprocessed = load_audio(
            snapshot_path,
            target_sr=config.audio.sample_rate,
            normalize=False,
        )
    except (AudioPreprocessingError, OSError, sf.LibsndfileError, ValueError, RuntimeError) as exc:
        raise _FieldError(
            "ERR_AUDIO_DECODE",
            f"Audio decoding failed for {trial_ref} ({type(exc).__name__}).",
        ) from exc

    metadata = preprocessed.metadata
    actual_duration = float(metadata.duration_seconds)
    actual_sr = int(metadata.original_sample_rate)
    actual_channels = int(metadata.original_channels)

    if not math.isfinite(actual_duration) or actual_duration <= 0.0:
        raise _FieldError("ERR_AUDIO_DURATION", f"Invalid decoded audio duration for {trial_ref}.")
    if actual_sr != record.original_sample_rate:
        raise _FieldError(
            "ERR_AUDIO_SAMPLE_RATE",
            f"Sample rate mismatch for {trial_ref}: "
            f"manifest={record.original_sample_rate}, decoded={actual_sr}.",
        )
    if abs(actual_duration - record.duration) > DURATION_TOLERANCE_SECONDS:
        raise _FieldError(
            "ERR_AUDIO_DURATION",
            f"Duration mismatch for {trial_ref}: "
            f"manifest={record.duration:.6f}s, decoded={actual_duration:.6f}s "
            f"(tolerance={DURATION_TOLERANCE_SECONDS:.3f}s).",
        )
    if record.original_channels is not None and actual_channels != record.original_channels:
        raise _FieldError(
            "ERR_AUDIO_CHANNELS",
            f"Channel count mismatch for {trial_ref}: "
            f"manifest={record.original_channels}, decoded={actual_channels}.",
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
    *,
    manifest_sha256: str = "",
) -> Trial:
    """Snapshot and verify audio bytes, then evaluate file and streaming modes on the snapshot."""
    trial_ref = derive_opaque_trial_ref(record.sample_id, record.sha256, manifest_sha256)
    safe_suffix = (
        path.suffix.lower() if path.suffix.isalnum() or path.suffix.startswith(".") else ""
    )
    if safe_suffix and not safe_suffix[1:].isalnum():
        safe_suffix = ".audio"

    with tempfile.TemporaryDirectory(prefix="vs_trial_") as tmp_dir:
        snapshot_path = Path(tmp_dir) / f"trial{safe_suffix}"
        verified = _snapshot_and_verify_audio(record, path, snapshot_path, config, trial_ref)

        try:
            file = evaluate_audio(snapshot_path, detector, config, file_name=trial_ref)
        except (AudioPreprocessingError, OSError, ValueError, RuntimeError) as exc:
            raise _FieldError(
                "ERR_FILE_EVAL",
                f"Upload evaluation failed for {trial_ref} ({type(exc).__name__}).",
            ) from exc

        if file.status == "error":
            err_code = file.error_code or "evaluation_error"
            raise _FieldError(
                "ERR_FILE_EVAL",
                f"Upload evaluation failed for {trial_ref} ({err_code}).",
            )

        seconds = verified.duration_seconds
        alerted = bool(
            file.quality_origin_verdict_allowed and file.final_decision_state == DecisionState.HIGH
        )
        file_observation = Observation(
            covered=bool(
                file.quality_origin_verdict_allowed
                and file.final_decision_state in (DecisionState.LOW, DecisionState.HIGH)
            ),
            alert_times=(seconds,) if alerted else (),
        )
        file_outcome = _summarize_file_outcome(file, file_observation, verified)

        candidate_file = file
        short_file_outcome = file_outcome
        if not file.windows and seconds < config.windowing.window_seconds:
            try:
                candidate_file = evaluate_audio(
                    snapshot_path, detector, short_config, file_name=trial_ref
                )
            except (AudioPreprocessingError, OSError, ValueError, RuntimeError) as exc:
                raise _FieldError(
                    "ERR_SHORT_FILE_EVAL",
                    f"Short-file evaluation failed for {trial_ref} ({type(exc).__name__}).",
                ) from exc
            if candidate_file.status == "error":
                err_code = candidate_file.error_code or "evaluation_error"
                raise _FieldError(
                    "ERR_SHORT_FILE_EVAL",
                    f"Short-file evaluation failed for {trial_ref} ({err_code}).",
                )
            short_obs = Observation(
                covered=bool(
                    candidate_file.quality_origin_verdict_allowed
                    and candidate_file.final_decision_state
                    in (DecisionState.LOW, DecisionState.HIGH)
                ),
                alert_times=(seconds,)
                if (
                    candidate_file.quality_origin_verdict_allowed
                    and candidate_file.final_decision_state == DecisionState.HIGH
                )
                else (),
            )
            short_file_outcome = _summarize_file_outcome(candidate_file, short_obs, verified)

        file_candidates: tuple[tuple[float, float], ...] = ()
        if candidate_file.status == "success":
            top = sorted(
                (
                    w.synthetic_score
                    for w in candidate_file.windows
                    if w.synthetic_score is not None
                ),
                reverse=True,
            )[:2]
            if top:
                file_candidates = ((sum(top) / len(top), seconds),)

        stream, stream_outcome = _replay_stream(
            snapshot_path,
            detector,
            config,
            verified=verified,
            sample_id=trial_ref,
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
        trial_ref=trial_ref,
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


def candidate_observation(
    trace: tuple[tuple[float, float], ...],
    threshold: float,
    *,
    path_origin_allowed: bool = True,
) -> Observation:
    alerts = []
    previous_high = False
    for score, end in trace:
        high = score >= threshold
        if high and not previous_high:
            alerts.append(end)
        previous_high = high
    return Observation(
        path_origin_allowed and any(score >= 0.0 for score, _ in trace),
        tuple(alerts),
    )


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


def _class_coverage_stats(rows: list[tuple[Trial, Observation]]) -> dict[str, Any]:
    """Summarize trial coverage and abstention for a group of trials."""
    total = len(rows)
    covered = sum(result.covered for _, result in rows)
    abstained = total - covered
    return {
        "trials": total,
        "covered": covered,
        "abstained": abstained,
        "coverage_rate": covered / total if total else None,
        "coverage_rate_ci_95": wilson_ci_95(covered, total),
        "abstention_rate": abstained / total if total else None,
        "abstention_rate_ci_95": wilson_ci_95(abstained, total),
    }


def summarize(rows: list[tuple[Trial, Observation]]) -> dict[str, Any]:
    """Summarize operational alert behavior (all trials) and covered origin verdicts separately."""
    spoof = [(trial, result) for trial, result in rows if trial.record.label == "spoof"]
    genuine = [(trial, result) for trial, result in rows if trial.record.label == "bonafide"]
    cov_spoof = [(trial, result) for trial, result in spoof if result.covered]
    cov_genuine = [(trial, result) for trial, result in genuine if result.covered]

    # Group A: operational_alert_metrics (all labeled trials; alert vs no alert).
    first_alerts = [result.alert_times[0] for _, result in spoof if result.alert_times]
    spoof_alerted = len(first_alerts)
    spoof_missed_alerts = len(spoof) - spoof_alerted
    spoof_abstained_no_alert = sum(
        (not result.covered) and (not result.alert_times) for _, result in spoof
    )
    spoof_covered_no_alert = spoof_missed_alerts - spoof_abstained_no_alert

    bonafide_false_alert_clips = sum(bool(result.alert_times) for _, result in genuine)
    bonafide_no_alert_clips = len(genuine) - bonafide_false_alert_clips
    bonafide_abstained_no_alert_clips = sum(
        (not result.covered) and (not result.alert_times) for _, result in genuine
    )
    bonafide_covered_no_alert_clips = bonafide_no_alert_clips - bonafide_abstained_no_alert_clips

    false_alerts = sum(len(result.alert_times) for _, result in genuine)
    genuine_seconds = sum(trial.seconds for trial, _ in genuine)
    genuine_hours = genuine_seconds / 3600.0

    # Group B: covered_origin_verdict_metrics (only covered trials with LOW/HIGH origin decision).
    cov_tp = sum(bool(result.alert_times) for _, result in cov_spoof)
    cov_fn = len(cov_spoof) - cov_tp
    cov_fp = sum(bool(result.alert_times) for _, result in cov_genuine)
    cov_tn = len(cov_genuine) - cov_fp
    cov_false_alerts = sum(len(result.alert_times) for _, result in cov_genuine)
    cov_genuine_hours = sum(trial.seconds for trial, _ in cov_genuine) / 3600.0

    coverage_overall = _class_coverage_stats(rows)
    coverage_spoof = _class_coverage_stats(spoof)
    coverage_bonafide = _class_coverage_stats(genuine)

    return {
        "trials": len(rows),
        "spoof_trials": len(spoof),
        "bonafide_trials": len(genuine),
        "covered": coverage_overall["covered"],
        "abstentions": coverage_overall["abstained"],
        "coverage_by_class": {
            "overall": coverage_overall,
            "spoof": coverage_spoof,
            "bonafide": coverage_bonafide,
        },
        "operational_alert_metrics": {
            "scope_note": (
                "Evaluated across all labeled trials (alert vs no alert). Abstained spoof trials "
                "count as missed operational alerts; abstained bona fide trials produce no alert "
                "and are NOT counted as authenticated or correctly classified human speech."
            ),
            "trials": len(rows),
            "spoof_trials": len(spoof),
            "bonafide_trials": len(genuine),
            "spoof_alerted": spoof_alerted,
            "spoof_missed_alerts": spoof_missed_alerts,
            "spoof_covered_no_alert": spoof_covered_no_alert,
            "spoof_abstained_no_alert": spoof_abstained_no_alert,
            "bonafide_false_alert_clips": bonafide_false_alert_clips,
            "bonafide_no_alert_clips": bonafide_no_alert_clips,
            "bonafide_covered_no_alert_clips": bonafide_covered_no_alert_clips,
            "bonafide_abstained_no_alert_clips": bonafide_abstained_no_alert_clips,
            "spoof_recall": spoof_alerted / len(spoof) if spoof else None,
            "spoof_recall_ci_95": wilson_ci_95(spoof_alerted, len(spoof)),
            "bonafide_clip_fpr": (bonafide_false_alert_clips / len(genuine) if genuine else None),
            "bonafide_clip_fpr_ci_95": wilson_ci_95(bonafide_false_alert_clips, len(genuine)),
            "false_alerts": false_alerts,
            "bonafide_audio_hours": genuine_hours,
            "false_alerts_per_bonafide_hour": (
                false_alerts / genuine_hours if genuine_hours > 0 else None
            ),
            "false_alerts_per_bonafide_hour_ci_95": poisson_rate_ci_95(false_alerts, genuine_hours),
            "median_seconds_to_first_spoof_alert": median(first_alerts) if first_alerts else None,
            "denominators": {
                "trials": len(rows),
                "spoof_trials": len(spoof),
                "bonafide_trials": len(genuine),
                "bonafide_audio_hours": genuine_hours,
            },
        },
        "covered_origin_verdict_metrics": {
            "scope_note": (
                "Selective confusion metrics restricted strictly to trials where "
                "origin_verdict_allowed was true and a LOW or HIGH origin decision was produced. "
                "Abstained trials are excluded from TP, FP, TN, and FN."
            ),
            "covered_trials": len(cov_spoof) + len(cov_genuine),
            "covered_spoof_trials": len(cov_spoof),
            "covered_bonafide_trials": len(cov_genuine),
            "tp": cov_tp,
            "fp": cov_fp,
            "tn": cov_tn,
            "fn": cov_fn,
            "detected_spoof": cov_tp,
            "covered_spoof_missed": cov_fn,
            "covered_bonafide_false_positive": cov_fp,
            "covered_bonafide_low_verdict": cov_tn,
            "selective_spoof_recall": cov_tp / len(cov_spoof) if cov_spoof else None,
            "selective_spoof_recall_ci_95": wilson_ci_95(cov_tp, len(cov_spoof)),
            "selective_spoof_miss_rate": cov_fn / len(cov_spoof) if cov_spoof else None,
            "selective_spoof_miss_rate_ci_95": wilson_ci_95(cov_fn, len(cov_spoof)),
            "selective_bonafide_fpr": cov_fp / len(cov_genuine) if cov_genuine else None,
            "selective_bonafide_fpr_ci_95": wilson_ci_95(cov_fp, len(cov_genuine)),
            "selective_bonafide_low_verdict_rate": (
                cov_tn / len(cov_genuine) if cov_genuine else None
            ),
            "selective_bonafide_low_verdict_rate_ci_95": wilson_ci_95(cov_tn, len(cov_genuine)),
            "covered_false_alerts": cov_false_alerts,
            "covered_bonafide_audio_hours": cov_genuine_hours,
            "selective_false_alerts_per_bonafide_hour": (
                cov_false_alerts / cov_genuine_hours if cov_genuine_hours > 0 else None
            ),
            "selective_false_alerts_per_bonafide_hour_ci_95": poisson_rate_ci_95(
                cov_false_alerts, cov_genuine_hours
            ),
            "denominators": {
                "covered_trials": len(cov_spoof) + len(cov_genuine),
                "covered_spoof_trials": len(cov_spoof),
                "covered_bonafide_trials": len(cov_genuine),
                "covered_bonafide_audio_hours": cov_genuine_hours,
            },
        },
        "denominators": {
            "trials": len(rows),
            "spoof_trials": len(spoof),
            "bonafide_trials": len(genuine),
            "bonafide_audio_hours": genuine_hours,
        },
        "spoof_recall": spoof_alerted / len(spoof) if spoof else None,
        "spoof_recall_ci_95": wilson_ci_95(spoof_alerted, len(spoof)),
        "bonafide_clip_fpr": bonafide_false_alert_clips / len(genuine) if genuine else None,
        "bonafide_clip_fpr_ci_95": wilson_ci_95(bonafide_false_alert_clips, len(genuine)),
        "abstention_rate": coverage_overall["abstention_rate"],
        "abstention_rate_ci_95": coverage_overall["abstention_rate_ci_95"],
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

    scope_warning = (
        "Mechanical sample-support status only ('sufficient' means solely that the documented "
        "minimum clip counts, genuine audio hours, and dev target_fpr resolution thresholds were "
        "met; it does NOT imply production validity, broad representativeness, calibrated "
        "accuracy, or universal real-world reliability)."
    )
    warnings.append(scope_warning)

    return {
        "status": status,
        "status_meaning": scope_warning,
        "criteria": {
            "exploratory_below_trials_per_split_class": MIN_EXPLORATORY_CLASS_TRIALS,
            "sufficient_min_trials_per_split_class": MIN_RECOMMENDED_CLASS_TRIALS,
            "sufficient_min_bonafide_hours_per_split": MIN_RECOMMENDED_BONAFIDE_HOURS,
            "slice_limited_evidence_min_trials": MIN_SLICE_EVIDENCE_TRIALS,
            "slice_limited_evidence_min_per_class": MIN_SLICE_CLASS_TRIALS,
            "require_dev_target_fpr_resolution": True,
        },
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


def _candidate_origin_allowed(trial: Trial, policy_name: str) -> bool:
    if policy_name == "file_top_2_with_short_files":
        outcome = trial.short_file_outcome or trial.file_outcome
    elif policy_name.startswith("stream_"):
        outcome = trial.stream_outcome
    else:
        outcome = trial.file_outcome
    return outcome.origin_verdict_allowed if outcome is not None else True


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
            name: [
                candidate_observation(
                    trace(trial),
                    thresholds[name],
                    path_origin_allowed=_candidate_origin_allowed(trial, name),
                )
                for trial in test
            ]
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
        "origin_verdict_allowed": outcome.origin_verdict_allowed,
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


def build_trial_ledger_entry(
    trial: Trial,
    *,
    manifest_sha256: str | None = None,
    config_hash: str | None = None,
    source_commit: str | None = None,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Serialize one privacy-safe per-trial record without raw IDs, paths, or audio bytes."""
    record = trial.record
    trial_ref = trial.trial_ref or derive_opaque_trial_ref(
        record.sample_id,
        record.sha256,
        manifest_sha256 or "",
    )
    return {
        "manifest_sha256": manifest_sha256,
        "config_hash": config_hash,
        "source_commit": source_commit,
        "checkpoint_sha256": checkpoint_sha256,
        "trial_ref": trial_ref,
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


def _canonical_path(path: Path) -> Path:
    """Resolve symlinks deterministically even when trailing files do not exist yet."""
    return Path(os.path.realpath(path))


def _paths_alias(first: Path, second: Path) -> bool:
    """Detect direct, symlink, or hard-link path aliases safely."""
    if _canonical_path(first) == _canonical_path(second):
        return True
    try:
        if first.exists() and second.exists():
            return os.path.samefile(first, second)
    except OSError:
        return False
    return False


def _validate_output_paths(
    report_dest: Path | None,
    trials_dest: Path | None,
    protected_paths: list[Path],
) -> None:
    """Fail closed when output destinations alias each other or any input artifact."""
    if report_dest is not None and trials_dest is not None:
        if _paths_alias(report_dest, trials_dest):
            raise _FieldError(
                "ERR_OUTPUT_PATH_CONFLICT",
                "Refusing evaluation: --output and --trials-output resolve to the same target.",
            )
    for label, dest in (("--output", report_dest), ("--trials-output", trials_dest)):
        if dest is None:
            continue
        for protected in protected_paths:
            if _paths_alias(dest, protected):
                raise _FieldError(
                    "ERR_INPUT_OVERWRITE_REFUSED",
                    f"Refusing evaluation: {label} aliases an input, config, or model artifact.",
                )


def _fsync_dir(directory: Path) -> None:
    """Fsync parent directory where supported by the host OS/filesystem."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _stage_text(dest: Path, content: str, *, role: str) -> Path:
    """Write staged content to a private temp file in dest.parent, flush, and fsync."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.{role}-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        return tmp_path
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _stage_existing_backup(dest: Path) -> Path | None:
    """Stage an fsynced backup copy of an existing destination file for rollback safety."""
    if not dest.exists():
        return None
    tmp_path: Path | None = None
    try:
        data = dest.read_bytes()
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.backup-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return tmp_path
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(dest: Path, content: str) -> None:
    """Write text atomically to dest using flush, fsync, directory fsync, and os.replace."""
    tmp_path: Path | None = None
    try:
        tmp_path = _stage_text(dest, content, role="atomic")
        os.replace(tmp_path, dest)
        tmp_path = None
        _fsync_dir(dest.parent)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _format_trials_ledger_payload(
    trials: list[Trial],
    *,
    manifest_sha256: str,
    config_hash: str,
    source_commit: str,
    checkpoint_sha256: str | None,
) -> tuple[str, str, int]:
    """Serialize deterministic JSONL ledger payload and return (payload, sha256, record_count)."""
    lines = [
        json.dumps(
            build_trial_ledger_entry(
                trial,
                manifest_sha256=manifest_sha256,
                config_hash=config_hash,
                source_commit=source_commit,
                checkpoint_sha256=checkpoint_sha256,
            ),
            sort_keys=True,
            allow_nan=False,
        )
        for trial in trials
    ]
    payload = ("\n".join(lines) + "\n") if lines else ""
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return payload, digest, len(trials)


def _publish_outputs_transactionally(
    *,
    report_dest: Path | None,
    trials_dest: Path | None,
    ledger_payload: str | None,
    expected_ledger_sha256: str | None,
    build_report_text: Callable[[], str],
    verify_git_before_commit: Callable[[list[Path]], None],
) -> tuple[str, str]:
    """Stage outputs, re-verify provenance, commit report+ledger safely, and verify ledger hash.

    Returns (report_text, report_sha256). Any failure publishing the report leaves any
    pre-existing report/ledger pair intact and cleans up unpublished staged temp files.
    """
    staged_trials: Path | None = None
    staged_report: Path | None = None
    backup_report: Path | None = None
    report_committed = False
    try:
        temp_paths: list[Path] = []
        if trials_dest is not None and ledger_payload is not None:
            staged_trials = _stage_text(trials_dest, ledger_payload, role="staged")
            temp_paths.append(staged_trials)

        report_text = build_report_text()
        report_sha256 = hashlib.sha256(report_text.encode("utf-8")).hexdigest()

        if report_dest is not None:
            staged_report = _stage_text(report_dest, report_text, role="staged")
            temp_paths.append(staged_report)
            backup_report = _stage_existing_backup(report_dest)
            if backup_report is not None:
                temp_paths.append(backup_report)

        verify_git_before_commit(temp_paths)

        # Explicit commit point: commit report first when both targets exist so any failure
        # replacing report_dest leaves an existing (report_dest, trials_dest) pair untouched.
        # If trials_dest replacement subsequently fails, rollback restores backup_report.
        if report_dest is not None and staged_report is not None:
            os.replace(staged_report, report_dest)
            staged_report = None
            report_committed = True

        if trials_dest is not None and staged_trials is not None:
            os.replace(staged_trials, trials_dest)
            staged_trials = None

        if report_dest is not None:
            _fsync_dir(report_dest.parent)
        if trials_dest is not None:
            _fsync_dir(trials_dest.parent)

        if trials_dest is not None and expected_ledger_sha256 is not None:
            if not trials_dest.is_file():
                raise _FieldError(
                    "ERR_LEDGER_MISSING_POST_COMMIT",
                    "Trials ledger missing after publication commit.",
                )
            committed_sha = hashlib.sha256(trials_dest.read_bytes()).hexdigest()
            if committed_sha != expected_ledger_sha256:
                raise _FieldError(
                    "ERR_LEDGER_HASH_MISMATCH_POST_COMMIT",
                    "Committed trials ledger SHA-256 verification failed.",
                )
        return report_text, report_sha256
    except BaseException:
        if report_committed and report_dest is not None:
            try:
                if backup_report is not None and backup_report.exists():
                    os.replace(backup_report, report_dest)
                    backup_report = None
                else:
                    report_dest.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        for tmp in (staged_trials, staged_report, backup_report):
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def _run_git_bytes(args: list[str], cwd: Path, code: str, error_message: str) -> bytes:
    """Execute a git command returning raw stdout bytes, raising _FieldError on failure."""
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        check=False,
        timeout=15.0,
    )
    if res.returncode != 0:
        raise _FieldError(code, error_message)
    return res.stdout


def _to_repo_relative_bytes(repo_root: Path, candidate: Path) -> bytes | None:
    """Return raw git-style POSIX relative path bytes if candidate resides under repo_root."""
    repo_real = os.path.realpath(os.fsencode(repo_root))
    cand_real = os.path.realpath(os.fsencode(candidate))
    prefix = repo_real.rstrip(os.fsencode(os.sep)) + os.fsencode(os.sep)
    if not cand_real.startswith(prefix):
        return None
    rel = cand_real[len(prefix) :]
    sep_bytes = os.fsencode(os.sep)
    if sep_bytes != b"/":
        rel = rel.replace(sep_bytes, b"/")
    return rel


def _filter_porcelain_status_z(status_bytes: bytes, ignored_rel_bytes: frozenset[bytes]) -> bool:
    """Return True if git status -z reports any dirty entry excluding declared untracked paths."""
    tokens = status_bytes.split(b"\0")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        if not entry:
            idx += 1
            continue
        status_code = entry[:2]
        path_bytes = entry[3:] if len(entry) > 3 else b""
        if status_code[:1] in (b"R", b"C"):
            idx += 2
            return True
        idx += 1
        if status_code == b"??" and path_bytes in ignored_rel_bytes:
            continue
        return True
    return False


def _collect_dirty_tree_details(
    repo_root: Path,
    ignored_rel_bytes: frozenset[bytes] = frozenset(),
) -> dict[str, Any]:
    """Compute lossless byte-level hashes for staged diffs, unstaged diffs, and untracked files."""
    staged_bytes = _run_git_bytes(
        ["diff", "--binary", "--cached", "HEAD"],
        repo_root,
        "ERR_GIT_PROVENANCE",
        "Unable to compute deterministic staged git diff against HEAD.",
    )
    unstaged_bytes = _run_git_bytes(
        ["diff", "--binary"],
        repo_root,
        "ERR_GIT_PROVENANCE",
        "Unable to compute deterministic unstaged git diff.",
    )
    untracked_raw = _run_git_bytes(
        ["ls-files", "--others", "--exclude-standard", "-z"],
        repo_root,
        "ERR_GIT_PROVENANCE",
        "Unable to enumerate untracked files for patch hash.",
    )

    untracked_rel_paths = sorted(
        p for p in untracked_raw.split(b"\0") if p and p not in ignored_rel_bytes
    )
    repo_root_bytes = os.fsencode(repo_root)
    untracked_entries: list[dict[str, str]] = []
    untracked_hasher = hashlib.sha256()
    for rel_bytes in untracked_rel_paths:
        path_sha256 = hashlib.sha256(b"PATH\0" + rel_bytes).hexdigest()
        raw_target = os.path.join(repo_root_bytes, rel_bytes)
        file_hasher = hashlib.sha256()
        if os.path.islink(raw_target):
            kind = "symlink"
            file_hasher.update(b"SYMLINK\0")
            file_hasher.update(os.readlink(raw_target))
        elif os.path.isfile(raw_target):
            kind = "file"
            with open(raw_target, "rb") as handle:
                for chunk in iter(lambda: handle.read(65536), b""):
                    file_hasher.update(chunk)
        else:
            kind = "missing"
            file_hasher.update(b"MISSING\0")
        entry_sha = file_hasher.hexdigest()
        untracked_entries.append({"path_sha256": path_sha256, "kind": kind, "sha256": entry_sha})
        untracked_hasher.update(b"UNTRACKED\0")
        untracked_hasher.update(rel_bytes)
        untracked_hasher.update(b"\0")
        untracked_hasher.update(kind.encode("ascii"))
        untracked_hasher.update(b"\0")
        untracked_hasher.update(entry_sha.encode("ascii"))
        untracked_hasher.update(b"\0")

    staged_sha = hashlib.sha256(staged_bytes).hexdigest() if staged_bytes else None
    unstaged_sha = hashlib.sha256(unstaged_bytes).hexdigest() if unstaged_bytes else None
    untracked_sha = untracked_hasher.hexdigest() if untracked_entries else None

    combined = hashlib.sha256()
    combined.update(b"STAGED\0")
    combined.update(staged_bytes)
    combined.update(b"UNSTAGED\0")
    combined.update(unstaged_bytes)
    combined.update(b"UNTRACKED_TREE\0")
    combined.update((untracked_sha or "").encode("ascii"))

    return {
        "staged_dirty": bool(staged_bytes),
        "unstaged_dirty": bool(unstaged_bytes),
        "untracked_dirty": bool(untracked_entries),
        "staged_diff_sha256": staged_sha,
        "unstaged_diff_sha256": unstaged_sha,
        "untracked_files_sha256": untracked_sha,
        "untracked_files": untracked_entries,
        "working_tree_patch_sha256": combined.hexdigest(),
    }


def collect_git_provenance(
    allow_dirty: bool,
    repo_path: Path | None = None,
    ignored_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Resolve exact git commit and working-tree cleanliness, failing closed on dirty trees."""
    repo_root_hint = repo_path or Path(__file__).resolve().parents[3]
    root_res = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=repo_root_hint,
        capture_output=True,
        check=False,
        timeout=5.0,
    )
    if root_res.returncode != 0 or not root_res.stdout.strip():
        raise _FieldError(
            "ERR_GIT_PROVENANCE",
            "Field evaluation requires a valid git repository for provenance.",
        )
    repo_root = Path(os.fsdecode(root_res.stdout.rstrip(b"\r\n")))

    head_res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=5.0,
    )
    if head_res.returncode != 0 or not head_res.stdout.strip():
        raise _FieldError("ERR_GIT_PROVENANCE", "Unable to resolve git HEAD commit SHA.")
    commit_sha = head_res.stdout.strip()

    ignored_rel_bytes = frozenset(
        rel
        for path in (ignored_paths or [])
        if (rel := _to_repo_relative_bytes(repo_root, path)) is not None
    )

    status_bytes = _run_git_bytes(
        ["status", "--porcelain", "-z", "--untracked-files=all"],
        repo_root,
        "ERR_GIT_PROVENANCE",
        "Unable to inspect git working tree status.",
    )
    is_dirty = _filter_porcelain_status_z(status_bytes, ignored_rel_bytes)

    if is_dirty and not allow_dirty:
        raise _FieldError(
            "ERR_GIT_DIRTY",
            "Refusing field evaluation on a dirty git working tree. Commit changes cleanly or pass "
            "--allow-dirty to emit a non_final=true exploratory report.",
        )

    if is_dirty:
        dirty_details = _collect_dirty_tree_details(repo_root, ignored_rel_bytes)
    else:
        dirty_details = {
            "staged_dirty": False,
            "unstaged_dirty": False,
            "untracked_dirty": False,
            "staged_diff_sha256": None,
            "unstaged_diff_sha256": None,
            "untracked_files_sha256": None,
            "untracked_files": [],
            "working_tree_patch_sha256": None,
        }

    return {
        "commit_sha": commit_sha,
        "dirty": is_dirty,
        "allow_dirty": allow_dirty,
        "non_final": is_dirty,
        **dirty_details,
    }


def _invoke_git_provenance(
    allow_dirty: bool,
    ignored_paths: list[Path],
) -> dict[str, Any]:
    """Call collect_git_provenance, forwarding ignored_paths when supported by mocks/impl."""
    sig = inspect.signature(collect_git_provenance)
    if "ignored_paths" in sig.parameters:
        return collect_git_provenance(allow_dirty=allow_dirty, ignored_paths=ignored_paths)
    return collect_git_provenance(allow_dirty)


def _load_manifest_from_bytes(manifest_bytes: bytes, suffix: str) -> list[ManifestRecord]:
    """Parse captured manifest bytes from an isolated verified snapshot without reopening source."""
    normalized_suffix = suffix.lower()
    if normalized_suffix not in (".csv", ".jsonl"):
        raise _FieldError(
            "ERR_MANIFEST_FORMAT",
            "Unsupported manifest format; expected .csv or .jsonl.",
        )
    expected_sha = hashlib.sha256(manifest_bytes).hexdigest()
    try:
        with tempfile.TemporaryDirectory(prefix="vs_manifest_") as tmp_dir:
            snap_path = Path(tmp_dir) / f"manifest{normalized_suffix}"
            with snap_path.open("wb") as handle:
                handle.write(manifest_bytes)
                handle.flush()
            if hashlib.sha256(snap_path.read_bytes()).hexdigest() != expected_sha:
                raise _FieldError(
                    "ERR_MANIFEST_SNAPSHOT",
                    "Manifest snapshot verification failed.",
                )
            return load_manifest(snap_path)
    except _FieldError:
        raise
    except ManifestIOError as exc:
        raise _FieldError(
            "ERR_MANIFEST_INVALID",
            "Manifest schema, format, or sample uniqueness validation failed.",
        ) from exc
    except OSError as exc:
        raise _FieldError(
            "ERR_MANIFEST_SNAPSHOT",
            f"Manifest snapshot creation failed ({type(exc).__name__}).",
        ) from exc


def _format_safe_leakage_error(leakage: LeakageReport) -> str:
    """Format leakage diagnostics using counts and split-pair categories only (no raw IDs)."""
    parts: list[str] = []
    if leakage.speaker_leakage:
        spk_counts = {k: len(v) for k, v in sorted(leakage.speaker_leakage.items())}
        parts.append(f"speaker_overlap_counts={spk_counts}")
    if leakage.source_utterance_leakage:
        utt_counts = {k: len(v) for k, v in sorted(leakage.source_utterance_leakage.items())}
        parts.append(f"utterance_overlap_counts={utt_counts}")
    if leakage.generator_leakage:
        gen_counts = {k: len(v) for k, v in sorted(leakage.generator_leakage.items())}
        parts.append(f"generator_overlap_counts={gen_counts}")
    if leakage.codec_leakage:
        codec_counts = {k: len(v) for k, v in sorted(leakage.codec_leakage.items())}
        parts.append(f"codec_overlap_counts={codec_counts}")
    if leakage.duplicate_checksums:
        parts.append(f"duplicate_checksum_groups={len(leakage.duplicate_checksums)}")
    detail = "; ".join(parts) if parts else "partition disjointness violated"
    return f"Manifest leakage detected: {detail}."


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
            raise _FieldError("ERR_INVALID_TARGET_FPR", "--target-fpr must be between 0 and 1.")

        protected_inputs: list[Path] = [args.manifest]
        if args.config is not None:
            protected_inputs.append(args.config)
        _validate_output_paths(args.output, args.trials_output, protected_inputs)

        declared_outputs: list[Path] = [
            p for p in (args.output, args.trials_output) if p is not None
        ]
        initial_git = _invoke_git_provenance(args.allow_dirty, declared_outputs)

        try:
            if not args.manifest.is_file():
                raise OSError("manifest_not_file")
            manifest_bytes = args.manifest.read_bytes()
        except OSError as exc:
            raise _FieldError(
                "ERR_MANIFEST_READ",
                f"Unable to read manifest file ({type(exc).__name__}).",
            ) from exc

        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        records = _load_manifest_from_bytes(manifest_bytes, args.manifest.suffix)

        for split in ("dev", "test"):
            if {record.label for record in records if record.split == split} != {
                "bonafide",
                "spoof",
            }:
                raise _FieldError(
                    "ERR_MANIFEST_SPLITS",
                    f"The {split} split must contain bona fide and spoof trials.",
                )
        if any(
            record.split is None or not record.consent_licence_ref.strip() for record in records
        ):
            raise _FieldError(
                "ERR_MANIFEST_CONSENT",
                "Each trial needs a split and a consent or license reference.",
            )
        leakage = check_leakage(records)
        if leakage.has_leakage:
            raise _FieldError("ERR_MANIFEST_LEAKAGE", _format_safe_leakage_error(leakage))

        dev_generators = {r.generator_family for r in records if r.split != "test"}
        held_out = {r.generator_family for r in records if r.split == "test"} - dev_generators

        try:
            config = load_config(args.config)
            short_config = VoiceShieldConfig.model_validate(
                {
                    **config.model_dump(),
                    "windowing": {**config.windowing.model_dump(), "allow_short_files": True},
                }
            )
        except (ConfigError, OSError, ValueError) as exc:
            raise _FieldError(
                "ERR_CONFIG_LOAD",
                f"Failed to load evaluation configuration ({type(exc).__name__}).",
            ) from exc

        if config.model.checkpoint_path is not None:
            protected_inputs.append(Path(config.model.checkpoint_path))
        protected_inputs.extend(args.manifest.parent / record.path for record in records)
        _validate_output_paths(args.output, args.trials_output, protected_inputs)

        try:
            detector = AASISTLDetector(
                checkpoint_path=config.model.checkpoint_path,
                model_id=config.model.model_id,
                preferred_device=config.model.device_preferred,
                fallback_to_cpu=config.model.fallback_to_cpu,
            )
        except (OSError, RuntimeError, ValueError, ConfigError) as exc:
            raise _FieldError(
                "ERR_MODEL_INIT",
                f"Detector initialization failed ({type(exc).__name__}).",
            ) from exc

        trials = [
            replay_trial(
                record,
                args.manifest.parent / record.path,
                detector,
                config,
                short_config,
                manifest_sha256=manifest_sha256,
            )
            for record in records
            if record.split in ("dev", "test")
        ]
        config_hash = config.compute_hash()
        short_config_hash = short_config.compute_hash()
        env_provenance = _collect_environment_provenance(detector, config)
        checkpoint_sha256 = env_provenance["checkpoint"]["checkpoint_sha256"]

        ledger_payload: str | None = None
        expected_ledger_sha256: str | None = None
        if args.trials_output is not None:
            ledger_payload, expected_ledger_sha256, ledger_count = _format_trials_ledger_payload(
                trials,
                manifest_sha256=manifest_sha256,
                config_hash=config_hash,
                source_commit=str(initial_git["commit_sha"]),
                checkpoint_sha256=checkpoint_sha256,
            )
            trials_ledger_info: dict[str, Any] = {
                "written": True,
                "sha256": expected_ledger_sha256,
                "record_count": ledger_count,
            }
        else:
            trials_ledger_info = {
                "written": False,
                "sha256": None,
                "record_count": 0,
            }

        compared = compare(trials, args.target_fpr)

        def build_report_text() -> str:
            report = {
                "report_schema_version": REPORT_SCHEMA_VERSION,
                "non_final": initial_git["non_final"],
                "git": initial_git,
                "manifest_sha256": manifest_sha256,
                "config_hash": config_hash,
                "short_file_config_hash": short_config_hash,
                "target_fpr": args.target_fpr,
                "model": detector.provenance.model_dump(mode="json"),
                "environment": env_provenance,
                "trials_ledger": trials_ledger_info,
                "held_out_generators": sorted(g for g in held_out if g),
                "stream_replay": (
                    "20 ms PCM frames through StreamingSession with synchronous inference"
                ),
                **compared,
            }
            return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"

        def verify_git_before_commit(temp_paths: list[Path]) -> None:
            try:
                current_git = _invoke_git_provenance(
                    args.allow_dirty,
                    [*declared_outputs, *temp_paths],
                )
            except _FieldError as exc:
                if exc.code == "ERR_GIT_DIRTY":
                    raise _FieldError(
                        "ERR_GIT_PROVENANCE_DRIFT",
                        "Git repository state changed during evaluation; aborting publication.",
                    ) from exc
                raise
            if current_git != initial_git:
                raise _FieldError(
                    "ERR_GIT_PROVENANCE_DRIFT",
                    "Git repository state changed during evaluation; aborting publication.",
                )

        try:
            report_text, report_sha256 = _publish_outputs_transactionally(
                report_dest=args.output,
                trials_dest=args.trials_output,
                ledger_payload=ledger_payload,
                expected_ledger_sha256=expected_ledger_sha256,
                build_report_text=build_report_text,
                verify_git_before_commit=verify_git_before_commit,
            )
        except _FieldError:
            raise
        except OSError as exc:
            raise _FieldError(
                "ERR_PUBLICATION_FAILED",
                f"Atomic publication of evaluation artifacts failed ({type(exc).__name__}).",
            ) from exc
    except _FieldError as exc:
        print(f"Field evaluation failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(
            f"Field evaluation failed: Unexpected failure ({type(exc).__name__}) [ERR_INTERNAL].",
            file=sys.stderr,
        )
        return 1

    if args.output is not None:
        print(f"Report SHA-256: {report_sha256}")
    else:
        print(report_text, end="")
        print(f"Report SHA-256: {report_sha256}", file=sys.stderr)
    return 0
