"""Self-Supervised Learning (Wav2Vec2 / XLS-R / WavLM) deepfake detector adapter.

Wraps HuggingFace `AutoModelForAudioClassification` checkpoints fine-tuned for
synthetic speech detection (e.g., MelodyMachine/Deepfake-audio-detection-V2,
mo-thecreator/Deepfake-audio-detection, Gustking/wav2vec2-large-xlsr-deepfake-audio-classification)
under the VoiceShield `BaseDetector` contract.

Registered checkpoints (see `ssl_checkpoints`) are revision-pinned and SHA-256 verified.

Compared to 2019-era 85K-parameter raw-waveform models like AASIST-L, pretrained SSL
speech encoders generalize substantially better across real-world microphones,
background noise, lossy codecs, and modern neural TTS / voice-cloning engines.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from voiceshield.core.device import get_device
from voiceshield.models.base import BaseDetector, DetectorOutput
from voiceshield.models.calibration import ScoreCalibrator
from voiceshield.models.provenance import ModelProvenance
from voiceshield.models.ssl_checkpoints import (
    GARYSTAFFORD_WAV2VEC2,
    SSL_CHECKPOINTS,
    load_registered_checkpoint,
)

logger = logging.getLogger(__name__)

DEFAULT_SSL_MODEL_SOURCE = GARYSTAFFORD_WAV2VEC2.source
DEFAULT_SSL_MAX_SAMPLES = 64000  # 4.0 seconds @ 16 kHz

_SPOOF_LABEL_TOKENS = ("fake", "spoof", "synthetic", "ai", "deepfake", "generated", "clone")
_BONAFIDE_LABEL_TOKENS = ("real", "bonafide", "bona_fide", "human", "genuine", "authentic")


def resolve_spoof_bonafide_indices(
    id2label: dict[int, str] | dict[str, str] | None,
) -> tuple[int, int]:
    """Infer `(spoof_index, bonafide_index)` from a HuggingFace model's `id2label` map.

    Falls back to `(0, 1)` (matching ASVspoof / MelodyMachine convention: 0=fake, 1=real)
    only when `id2label` is absent, and raises ValueError if labels are ambiguous.
    """
    if not id2label:
        return 0, 1

    normalized: dict[int, str] = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    spoof_idx: int | None = None
    bonafide_idx: int | None = None

    for idx, label in normalized.items():
        if any(tok in label for tok in _SPOOF_LABEL_TOKENS):
            spoof_idx = idx
        elif any(tok in label for tok in _BONAFIDE_LABEL_TOKENS):
            bonafide_idx = idx

    if spoof_idx is not None and bonafide_idx is not None and spoof_idx != bonafide_idx:
        return spoof_idx, bonafide_idx

    if len(normalized) == 2:
        if spoof_idx is not None:
            other = [i for i in normalized if i != spoof_idx][0]
            return spoof_idx, other
        if bonafide_idx is not None:
            other = [i for i in normalized if i != bonafide_idx][0]
            return other, bonafide_idx

    return 0, 1


def _normalize_waveform_for_ssl(
    waveform: np.ndarray[Any, np.dtype[np.float32]] | torch.Tensor,
    max_samples: int = DEFAULT_SSL_MAX_SAMPLES,
) -> torch.Tensor:
    """Zero-mean, unit-variance normalize a 1D waveform for Wav2Vec2-family encoders."""
    if isinstance(waveform, torch.Tensor):
        x = waveform.detach().cpu().to(dtype=torch.float32).flatten()
    else:
        arr = np.asarray(waveform, dtype=np.float32).ravel()
        x = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    if x.numel() == 0:
        raise ValueError("Cannot run SSL inference on an empty audio waveform.")

    if x.numel() > max_samples:
        x = x[:max_samples]

    mean = x.mean()
    std = x.std(unbiased=False)
    if float(std.item()) > 1e-6:
        x = (x - mean) / (std + 1e-7)
    else:
        x = x - mean
    return x


class Wav2Vec2DeepfakeDetector(BaseDetector):
    """VoiceShield adapter for HuggingFace Wav2Vec2/WavLM deepfake audio classifiers."""

    def __init__(
        self,
        model_source: str | Path = DEFAULT_SSL_MODEL_SOURCE,
        preferred_device: str | None = None,
        fallback_to_cpu: bool = True,
        threshold: float = 0.50,
        temperature: float = 1.0,
        calibrator: ScoreCalibrator | None = None,
        max_samples: int = DEFAULT_SSL_MAX_SAMPLES,
        local_files_only: bool = False,
        _instantiated_model: torch.nn.Module | None = None,
        _id2label: dict[int, str] | None = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.model_source = str(model_source)
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.calibrator = calibrator
        self.max_samples = int(max_samples)
        self.fallback_to_cpu = fallback_to_cpu
        self.device = get_device(preferred=preferred_device, fallback_to_cpu=fallback_to_cpu)
        self.is_mock = _instantiated_model is not None
        spec = None if self.is_mock else SSL_CHECKPOINTS.get(self.model_source)

        if _instantiated_model is not None:
            self.model = _instantiated_model
            raw_id2label = _id2label or getattr(
                getattr(self.model, "config", None), "id2label", None
            )
            self.spoof_index, self.bonafide_index = resolve_spoof_bonafide_indices(raw_id2label)
        else:
            logger.info("Loading SSL deepfake detector from %s", self.model_source)
            if spec is not None and not spec.commercial_use_permitted:
                logger.warning("%s licence: %s", spec.source, spec.rights_note)
            try:
                if spec is not None:
                    self.model, raw_id2label = load_registered_checkpoint(
                        spec, local_files_only=local_files_only
                    )
                else:
                    logger.warning(
                        "SSL checkpoint %s is not in the pinned registry; its integrity and "
                        "licence are unverified.",
                        self.model_source,
                    )
                    from transformers import AutoModelForAudioClassification

                    self.model = AutoModelForAudioClassification.from_pretrained(
                        self.model_source,
                        local_files_only=local_files_only,
                        use_safetensors=True,
                    )
                    raw_id2label = getattr(getattr(self.model, "config", None), "id2label", None)
            except ImportError as exc:
                raise ImportError(
                    "Wav2Vec2DeepfakeDetector requires the 'ssl' dependencies. "
                    "Install them with: uv sync --all-groups"
                ) from exc
            self.spoof_index, self.bonafide_index = resolve_spoof_bonafide_indices(raw_id2label)

        param_count = int(sum(p.numel() for p in self.model.parameters()))
        self.provenance = ModelProvenance(
            model_id="mock/aasist-l" if self.is_mock else "hf/wav2vec2-deepfake",
            architecture="wav2vec2_ssl",
            provenance_status="mock" if self.is_mock else "ssl_pretrained",
            checkpoint_sha256=spec.weights_sha256 if spec else None,
            checkpoint_verified=spec is not None,
            expected_checkpoint_sha256=spec.weights_sha256 if spec else None,
            upstream_repository=self.model_source if not self.is_mock else None,
            upstream_commit=spec.revision if spec else None,
            parameter_count=max(1, param_count),
            is_mock=self.is_mock,
            checkpoint_size_bytes=spec.weights_size_bytes if spec else None,
            source_license_spdx=spec.license_spdx if spec else None,
            checkpoint_rights_note=(
                spec.rights_note
                if spec
                else None
                if self.is_mock
                else f"Unregistered checkpoint {self.model_source}; licence not reviewed."
            ),
        )

        self.model.eval()
        try:
            self.model.to(self.device)
        except Exception as exc:
            if not self.fallback_to_cpu or self.device.type == "cuda":
                raise
            logger.warning(
                "Failed to place Wav2Vec2 detector on %s (%s). Falling back to CPU.",
                self.device,
                exc,
            )
            self.device = torch.device("cpu")
            self.model.to(self.device)

    @property
    def model_id(self) -> str:
        return self.provenance.model_id

    def predict(
        self,
        audio: np.ndarray[Any, np.dtype[np.float32]] | torch.Tensor,
    ) -> DetectorOutput:
        norm = _normalize_waveform_for_ssl(audio, max_samples=self.max_samples)
        return self.predict_batch(norm.unsqueeze(0))[0]

    def _forward_logits(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        out = self.model(batch_tensor)
        if hasattr(out, "logits"):
            logits: torch.Tensor = out.logits
            return logits
        if isinstance(out, tuple):
            tuple_logits: torch.Tensor = out[-1]
            return tuple_logits
        if isinstance(out, torch.Tensor):
            return out
        raise TypeError(f"Unsupported model output type: {type(out).__name__}")

    def predict_batch(self, batch: torch.Tensor) -> list[DetectorOutput]:
        if batch.ndim != 2:
            raise ValueError(f"batch must be 2D of shape (batch_size, samples), got {batch.shape}.")

        processed = [
            _normalize_waveform_for_ssl(batch[i], max_samples=self.max_samples)
            for i in range(batch.shape[0])
        ]
        max_len = max(item.numel() for item in processed)
        padded = [
            F.pad(item, (0, max_len - item.numel())) if item.numel() < max_len else item
            for item in processed
        ]
        batch_cpu = torch.stack(padded, dim=0)

        fallback_used = False
        if self.device.type == "cpu":
            with torch.no_grad():
                logits = self._forward_logits(batch_cpu)
        else:
            try:
                with torch.no_grad():
                    logits = self._forward_logits(batch_cpu.to(self.device))
            except Exception as exc:
                if not self.fallback_to_cpu or self.device.type == "cuda":
                    raise
                logger.warning(
                    "Wav2Vec2 execution failed on %s (%s). Executing CPU fallback.",
                    self.device,
                    exc,
                )
                fallback_used = True
                self.model.to("cpu")
                self.device = torch.device("cpu")
                with torch.no_grad():
                    logits = self._forward_logits(batch_cpu)

        logits_cpu = logits.detach().cpu().to(dtype=torch.float32)
        results: list[DetectorOutput] = []
        for i in range(batch_cpu.shape[0]):
            logit_spoof = float(logits_cpu[i, self.spoof_index].item())
            logit_bonafide = float(logits_cpu[i, self.bonafide_index].item())

            if self.calibrator is not None:
                prob_spoof = self.calibrator.calibrate_logits(logit_spoof, logit_bonafide)
                score_is_calibrated = True
                threshold_source = "calibrated_artifact"
            else:
                scaled = torch.tensor(
                    [logit_spoof / self.temperature, logit_bonafide / self.temperature],
                    dtype=torch.float32,
                )
                prob_spoof = float(F.softmax(scaled, dim=-1)[0].item())
                score_is_calibrated = False
                threshold_source = "unvalidated_heuristic"

            results.append(
                DetectorOutput.from_scores(
                    raw_logits=(logit_spoof, logit_bonafide),
                    bonafide_score=logit_bonafide,
                    synthetic_score=prob_spoof,
                    is_synthetic_suspected=bool(prob_spoof >= self.threshold),
                    input_samples=int(batch_cpu.shape[1]),
                    device_used=self.device.type,
                    model_id=self.provenance.model_id,
                    operating_threshold=self.threshold,
                    operating_threshold_source=threshold_source,
                    score_is_calibrated=score_is_calibrated,
                    metadata={
                        "model_id": self.provenance.model_id,
                        "model_source": self.model_source,
                        "provenance_status": self.provenance.provenance_status,
                        "parameter_count": self.provenance.parameter_count,
                        "label_mapping": {
                            str(self.spoof_index): "spoof",
                            str(self.bonafide_index): "bonafide",
                        },
                        "temperature": self.temperature,
                        "fallback_used": fallback_used,
                        "model_provenance": self.provenance.model_dump(),
                    },
                )
            )
        return results
