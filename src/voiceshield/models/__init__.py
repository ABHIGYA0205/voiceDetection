"""Acoustic detector architectures, calibration, ensemble fusion, and factory."""

from voiceshield.models.aasist_adapter import (
    AASIST_L_DEFAULT_CONFIG,
    AASISTLDetector,
    pad_for_aasist,
)
from voiceshield.models.base import BaseDetector, DetectorOutput
from voiceshield.models.calibration import (
    CalibratorArtifact,
    ScoreCalibrator,
    compute_brier_score,
    compute_ece,
)
from voiceshield.models.ensemble import EnsembleDetector
from voiceshield.models.factory import create_detector
from voiceshield.models.provenance import ModelProvenance, ProvenanceStatus
from voiceshield.models.registry import (
    OFFICIAL_AASIST_L,
    OFFICIAL_MODEL_REGISTRY,
    CheckpointError,
    CheckpointIntegrityError,
    CheckpointLoadError,
    CheckpointNotFoundError,
    ModelRegistryEntry,
    ModelRegistryError,
    UnsupportedModelIdentityError,
    get_official_model_ids,
    get_official_registry_entry,
)
from voiceshield.models.ssl_detector import (
    DEFAULT_SSL_MODEL_SOURCE,
    Wav2Vec2DeepfakeDetector,
)

__all__ = [
    "AASISTLDetector",
    "AASIST_L_DEFAULT_CONFIG",
    "BaseDetector",
    "CalibratorArtifact",
    "CheckpointError",
    "CheckpointIntegrityError",
    "CheckpointLoadError",
    "CheckpointNotFoundError",
    "DEFAULT_SSL_MODEL_SOURCE",
    "DetectorOutput",
    "EnsembleDetector",
    "ModelProvenance",
    "ModelRegistryEntry",
    "ModelRegistryError",
    "OFFICIAL_AASIST_L",
    "OFFICIAL_MODEL_REGISTRY",
    "ProvenanceStatus",
    "ScoreCalibrator",
    "UnsupportedModelIdentityError",
    "Wav2Vec2DeepfakeDetector",
    "compute_brier_score",
    "compute_ece",
    "create_detector",
    "get_official_model_ids",
    "get_official_registry_entry",
    "pad_for_aasist",
]
