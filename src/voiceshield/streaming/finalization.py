"""Shared fail-closed streaming session finalization logic."""

from __future__ import annotations

from dataclasses import dataclass

from voiceshield.streaming.policy import DecisionState, ReasonCode


@dataclass(frozen=True)
class StreamingFinalizationResult:
    """Canonical final verdict envelope produced at streaming stop/end-of-stream."""

    status: str
    final_reason: str | None
    final_decision_state: str
    quality_origin_verdict_allowed: bool


def finalize_streaming_verdict(
    *,
    total_windows_generated: int,
    limited_reliability_window_count: int,
    degraded_quality_window_count: int,
    total_eligible_evaluated: int,
    policy_decision_state: DecisionState | str,
    had_model_inference_error: bool = False,
) -> StreamingFinalizationResult:
    """Compute final streaming stop status and origin-verdict permission fail-closed.

    Both the FastAPI WebSocket streaming endpoint and offline field streaming replay call
    this pure helper so stop-time abstention semantics cannot drift.
    """
    policy_state = (
        policy_decision_state.value
        if isinstance(policy_decision_state, DecisionState)
        else str(policy_decision_state)
    )
    if had_model_inference_error:
        return StreamingFinalizationResult(
            status="error",
            final_reason="model_inference_error",
            final_decision_state=policy_state,
            quality_origin_verdict_allowed=False,
        )
    if total_windows_generated == 0:
        return StreamingFinalizationResult(
            status="insufficient_evidence",
            final_reason=ReasonCode.INSUFFICIENT_CONTIGUOUS_AUDIO.value,
            final_decision_state=DecisionState.INSUFFICIENT_EVIDENCE.value,
            quality_origin_verdict_allowed=False,
        )
    if limited_reliability_window_count > 0:
        return StreamingFinalizationResult(
            status="limited_reliability",
            final_reason=ReasonCode.SIGNAL_QUALITY_DEGRADED.value,
            final_decision_state=DecisionState.UNCERTAIN.value,
            quality_origin_verdict_allowed=False,
        )
    if total_eligible_evaluated > 0 and degraded_quality_window_count > 0:
        return StreamingFinalizationResult(
            status="limited_reliability",
            final_reason=ReasonCode.SIGNAL_QUALITY_DEGRADED.value,
            final_decision_state=DecisionState.UNCERTAIN.value,
            quality_origin_verdict_allowed=False,
        )
    if total_eligible_evaluated > 0:
        return StreamingFinalizationResult(
            status="success",
            final_reason=None,
            final_decision_state=policy_state,
            quality_origin_verdict_allowed=True,
        )
    return StreamingFinalizationResult(
        status="insufficient_evidence",
        final_reason=ReasonCode.INSUFFICIENT_SPEECH_DURATION.value,
        final_decision_state=DecisionState.INSUFFICIENT_EVIDENCE.value,
        quality_origin_verdict_allowed=False,
    )
