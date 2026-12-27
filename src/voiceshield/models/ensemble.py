"""Multi-model ensemble fusion detector for VoiceShield.

Combines complementary acoustic anti-spoofing detectors (e.g., raw-waveform AASIST-L
for vocoder phase artifacts + pretrained Wav2Vec2 SSL for real-world microphone, codec,
and modern neural TTS generalization) via weighted log-odds fusion.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from voiceshield.models.base import BaseDetector, DetectorOutput
from voiceshield.models.calibration import ScoreCalibrator
from voiceshield.models.provenance import ModelProvenance


def _sigmoid(x: float) -> float:
    clipped = max(-60.0, min(60.0, float(x)))
    return float(1.0 / (1.0 + math.exp(-clipped)))


class EnsembleDetector(BaseDetector):
    """Weighted log-odds ensemble combining 2+ BaseDetector instances."""

    def __init__(
        self,
        detectors: list[tuple[BaseDetector, float]],
        threshold: float = 0.55,
        temperature: float = 1.5,
        calibrator: ScoreCalibrator | None = None,
    ) -> None:
        if len(detectors) < 2:
            raise ValueError("EnsembleDetector requires at least 2 constituent detectors.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")

        total_weight = sum(w for _, w in detectors)
        if total_weight <= 0.0 or any(w <= 0.0 for _, w in detectors):
            raise ValueError("All ensemble detector weights must be strictly positive.")

        self.constituents: list[tuple[BaseDetector, float]] = [
            (det, float(w / total_weight)) for det, w in detectors
        ]
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.calibrator = calibrator
        self.is_mock = any(getattr(det, "is_mock", False) for det, _ in self.constituents)
        self.device = getattr(self.constituents[0][0], "device", torch.device("cpu"))

        total_params = sum(
            int(getattr(getattr(det, "provenance", None), "parameter_count", 1))
            for det, _ in self.constituents
        )
        self.provenance = ModelProvenance(
            model_id="mock/aasist-l" if self.is_mock else "ensemble/aasist-wav2vec2",
            architecture="ensemble",
            provenance_status="mock" if self.is_mock else "ensemble_verified",
            checkpoint_sha256=None,
            checkpoint_verified=False,
            expected_checkpoint_sha256=None,
            upstream_repository=None,
            upstream_commit=None,
            parameter_count=max(1, total_params),
            is_mock=self.is_mock,
            checkpoint_size_bytes=None,
            source_license_spdx="Apache-2.0" if not self.is_mock else None,
            checkpoint_rights_note=(
                "Weighted log-odds ensemble combining constituent acoustic detectors."
                if not self.is_mock
                else None
            ),
        )

    @property
    def model_id(self) -> str:
        return self.provenance.model_id

    def _fuse_outputs(self, outputs: list[DetectorOutput]) -> DetectorOutput:
        fused_spoof_logit = 0.0
        fused_bonafide_logit = 0.0
        constituent_diagnostics: list[dict[str, Any]] = []

        for (det, weight), out in zip(self.constituents, outputs, strict=True):
            l_spoof, l_bona = out.raw_logits
            # Clamp extreme raw logits so one overconfident out-of-domain model cannot
            # completely drown out a complementary detector during log-odds fusion.
            margin = max(-8.0, min(8.0, float(l_spoof - l_bona)))
            fused_spoof_logit += weight * (margin / 2.0)
            fused_bonafide_logit += weight * (-margin / 2.0)
            constituent_diagnostics.append(
                {
                    "model_id": out.model_id,
                    "weight": round(weight, 4),
                    "synthetic_score": round(float(out.synthetic_score), 4),
                    "raw_logits": [round(float(l_spoof), 4), round(float(l_bona), 4)],
                    "device_used": out.device_used,
                    "is_mock": bool(getattr(det, "is_mock", False)),
                }
            )

        fused_margin = fused_spoof_logit - fused_bonafide_logit
        if self.calibrator is not None:
            prob_spoof = self.calibrator.calibrate_margin(fused_margin)
            score_is_calibrated = True
            threshold_source = "calibrated_artifact"
        else:
            prob_spoof = _sigmoid(fused_margin / self.temperature)
            score_is_calibrated = False
            threshold_source = "unvalidated_heuristic"

        scores = [float(o.synthetic_score) for o in outputs]
        agreement_spread = float(max(scores) - min(scores))

        return DetectorOutput.from_scores(
            raw_logits=(fused_spoof_logit, fused_bonafide_logit),
            bonafide_score=fused_bonafide_logit,
            synthetic_score=prob_spoof,
            is_synthetic_suspected=bool(prob_spoof >= self.threshold),
            input_samples=outputs[0].input_samples,
            device_used=str(outputs[0].device_used),
            model_id=self.provenance.model_id,
            operating_threshold=self.threshold,
            operating_threshold_source=threshold_source,
            score_is_calibrated=score_is_calibrated,
            metadata={
                "model_id": self.provenance.model_id,
                "provenance_status": self.provenance.provenance_status,
                "fusion_method": "clamped_weighted_log_odds",
                "temperature": self.temperature,
                "agreement_spread": round(agreement_spread, 4),
                "constituent_outputs": constituent_diagnostics,
                "model_provenance": self.provenance.model_dump(),
            },
        )

    def predict(
        self,
        audio: np.ndarray[Any, np.dtype[np.float32]] | torch.Tensor,
    ) -> DetectorOutput:
        outputs = [det.predict(audio) for det, _ in self.constituents]
        return self._fuse_outputs(outputs)

    def predict_batch(self, batch: torch.Tensor) -> list[DetectorOutput]:
        per_model_batches = [det.predict_batch(batch) for det, _ in self.constituents]
        batch_size = batch.shape[0]
        return [
            self._fuse_outputs([per_model_batches[m][i] for m in range(len(self.constituents))])
            for i in range(batch_size)
        ]
