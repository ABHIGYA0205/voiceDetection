"""Unified detector factory for VoiceShield runtime backends.

Constructs the configured acoustic deepfake detector (AASIST-L, Wav2Vec2 SSL,
Ensemble fusion, or Mock) with optional calibration artifact loading and graceful
fallback when optional SSL dependencies are unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path

from voiceshield.config.schema import VoiceShieldConfig
from voiceshield.models.aasist_adapter import AASIST_L_DEFAULT_CONFIG, AASISTLDetector
from voiceshield.models.base import BaseDetector
from voiceshield.models.calibration import ScoreCalibrator
from voiceshield.models.ensemble import EnsembleDetector
from voiceshield.models.ssl_detector import (
    DEFAULT_SSL_MODEL_SOURCE,
    Wav2Vec2DeepfakeDetector,
)
from voiceshield.vendor.aasist import AASISTModel

logger = logging.getLogger(__name__)


def _load_optional_calibrator(config: VoiceShieldConfig) -> ScoreCalibrator | None:
    cal_path = config.model.calibrator_path
    if not cal_path:
        return None
    return ScoreCalibrator.load(Path(cal_path))


def create_detector(
    config: VoiceShieldConfig,
    *,
    force_mock: bool = False,
) -> BaseDetector:
    """Instantiate the configured VoiceShield detector from a validated config.

    Args:
        config: Validated VoiceShieldConfig instance.
        force_mock: When True, construct a mock AASIST-L detector for testing/UI demo.

    Returns:
        Instantiated BaseDetector matching the configured model_id.
    """
    preferred_device = config.model.device_preferred
    fallback_to_cpu = config.model.fallback_to_cpu
    threshold = config.temporal_policy.threshold_high
    temperature = config.model.temperature
    calibrator = _load_optional_calibrator(config)

    if force_mock:
        mock_raw = AASISTModel(AASIST_L_DEFAULT_CONFIG)
        return AASISTLDetector(
            _instantiated_model=mock_raw,
            model_id="mock/aasist-l",
            preferred_device=preferred_device,
            fallback_to_cpu=fallback_to_cpu,
            threshold=threshold,
            temperature=temperature,
            calibrator=calibrator,
        )

    model_id = config.model.model_id
    checkpoint_path = Path(config.model.checkpoint_path)

    if model_id in ("clovaai/aasist-l", "custom/aasist-l"):
        return AASISTLDetector(
            checkpoint_path=checkpoint_path,
            model_id=model_id,
            preferred_device=preferred_device,
            fallback_to_cpu=fallback_to_cpu,
            threshold=threshold,
            temperature=temperature,
            calibrator=calibrator,
        )

    if model_id == "hf/wav2vec2-deepfake":
        ssl_source = config.model.ssl_model_source or DEFAULT_SSL_MODEL_SOURCE
        return Wav2Vec2DeepfakeDetector(
            model_source=ssl_source,
            preferred_device=preferred_device,
            fallback_to_cpu=fallback_to_cpu,
            threshold=threshold,
            temperature=temperature,
            calibrator=calibrator,
        )

    if model_id == "ensemble/aasist-wav2vec2":
        aasist_det = AASISTLDetector(
            checkpoint_path=checkpoint_path,
            model_id="clovaai/aasist-l",
            preferred_device=preferred_device,
            fallback_to_cpu=fallback_to_cpu,
            threshold=threshold,
        )
        ssl_source = config.model.ssl_model_source or DEFAULT_SSL_MODEL_SOURCE
        ssl_det = Wav2Vec2DeepfakeDetector(
            model_source=ssl_source,
            preferred_device=preferred_device,
            fallback_to_cpu=fallback_to_cpu,
            threshold=threshold,
        )
        # Weight SSL higher (0.70) for real-world microphone/modern-TTS robustness while
        # retaining AASIST-L (0.30) for raw-waveform vocoder artifact sensitivity.
        return EnsembleDetector(
            detectors=[
                (ssl_det, config.model.ensemble_ssl_weight),
                (aasist_det, config.model.ensemble_aasist_weight),
            ],
            threshold=threshold,
            temperature=temperature,
            calibrator=calibrator,
        )

    raise ValueError(f"Unsupported configured model_id: {model_id!r}")
