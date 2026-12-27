"""Score calibration engine for VoiceShield acoustic deepfake detectors.

Implements temperature scaling and Platt (logistic) calibration over raw detector
logit margins (`logit_spoof - logit_bonafide`), along with Expected Calibration Error
(ECE), Brier score evaluation, and deterministic SHA-256-verified JSON artifact
serialization.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.optimize import minimize

CalibrationMethod = Literal["temperature", "platt"]


def _sigmoid(x: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(x, -60.0, 60.0)
    result: np.ndarray[Any, np.dtype[np.float64]] = 1.0 / (1.0 + np.exp(-clipped))
    return result


def _sigmoid_scalar(x: float) -> float:
    """Numerically stable scalar logistic sigmoid."""
    clipped = max(-60.0, min(60.0, float(x)))
    return float(1.0 / (1.0 + math.exp(-clipped)))


def compute_ece(
    probabilities: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform confidence bins."""
    probs = np.asarray(probabilities, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if probs.size == 0 or probs.size != y.size:
        raise ValueError("probabilities and labels must be non-empty arrays of equal length.")
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}.")

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    total = float(probs.size)
    for idx in range(num_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == num_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(probs[mask]))
        avg_acc = float(np.mean(y[mask]))
        ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier_score(
    probabilities: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
) -> float:
    """Compute Brier score (mean squared error between probabilities and binary labels)."""
    probs = np.asarray(probabilities, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if probs.size == 0 or probs.size != y.size:
        raise ValueError("probabilities and labels must be non-empty arrays of equal length.")
    return float(np.mean((probs - y) ** 2))


class CalibratorArtifact(BaseModel):
    """Serializable, deterministic score calibration artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: CalibrationMethod = Field(description="Calibration method ('temperature' or 'platt').")
    temperature: float = Field(
        default=1.0,
        gt=0.0,
        description="Temperature divisor applied to logit margin (logit_spoof - logit_bonafide).",
    )
    platt_scale: float = Field(
        default=1.0,
        description="Linear slope for Platt scaling on logit margin.",
    )
    platt_bias: float = Field(
        default=0.0,
        description="Intercept for Platt scaling on logit margin.",
    )
    source_model_id: str = Field(
        default="unknown",
        description="Model identifier this calibrator was fitted against.",
    )
    fit_sample_count: int = Field(
        default=0,
        ge=0,
        description="Number of validation samples used to fit this calibrator.",
    )
    pre_calibration_ece: float | None = Field(default=None, ge=0.0, le=1.0)
    post_calibration_ece: float | None = Field(default=None, ge=0.0, le=1.0)
    pre_calibration_brier: float | None = Field(default=None, ge=0.0, le=1.0)
    post_calibration_brier: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("temperature", "platt_scale", "platt_bias")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(f"Calibration parameter must be finite, got {v}.")
        return float(v)

    def compute_sha256(self) -> str:
        """Compute deterministic SHA-256 fingerprint of this artifact."""
        canonical = json.dumps(
            self.model_dump(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ScoreCalibrator:
    """Calibrates raw detector logits into well-calibrated synthetic speech probabilities."""

    def __init__(self, artifact: CalibratorArtifact) -> None:
        self.artifact = artifact

    @property
    def method(self) -> CalibrationMethod:
        return self.artifact.method

    @property
    def sha256(self) -> str:
        return self.artifact.compute_sha256()

    def calibrate_margin(self, logit_margin: float) -> float:
        """Calibrate a scalar logit margin (`logit_spoof - logit_bonafide`) into [0, 1]."""
        if not math.isfinite(logit_margin):
            raise ValueError(f"logit_margin must be finite, got {logit_margin}.")
        if self.artifact.method == "temperature":
            return _sigmoid_scalar(logit_margin / self.artifact.temperature)
        return _sigmoid_scalar(self.artifact.platt_scale * logit_margin + self.artifact.platt_bias)

    def calibrate_logits(self, logit_spoof: float, logit_bonafide: float) -> float:
        """Calibrate a `(logit_spoof, logit_bonafide)` pair into a spoof probability."""
        return self.calibrate_margin(float(logit_spoof) - float(logit_bonafide))

    def calibrate_margins_batch(
        self,
        logit_margins: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Calibrate a 1D array of logit margins into probabilities."""
        margins = np.asarray(logit_margins, dtype=np.float64).ravel()
        if not np.all(np.isfinite(margins)):
            raise ValueError("logit_margins must contain only finite values.")
        if self.artifact.method == "temperature":
            return _sigmoid(margins / self.artifact.temperature)
        return _sigmoid(self.artifact.platt_scale * margins + self.artifact.platt_bias)

    @classmethod
    def fit_temperature(
        cls,
        logit_margins: np.ndarray[Any, Any],
        labels: np.ndarray[Any, Any],
        source_model_id: str = "unknown",
        num_bins: int = 10,
    ) -> ScoreCalibrator:
        """Fit optimal temperature scaling parameter T > 0 by minimizing NLL on dev logits."""
        margins = np.asarray(logit_margins, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if margins.size < 2 or margins.size != y.size:
            raise ValueError("Need at least 2 paired logit_margins and binary labels to fit.")
        if not np.all(np.isfinite(margins)) or not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("logit_margins must be finite and labels must be binary (0 or 1).")

        raw_probs = _sigmoid(margins)
        pre_ece = compute_ece(raw_probs, y, num_bins=num_bins)
        pre_brier = compute_brier_score(raw_probs, y)

        def nll(log_t: np.ndarray[Any, np.dtype[np.float64]]) -> float:
            t_val = float(np.exp(np.clip(log_t[0], -3.0, 4.0)))
            probs = np.clip(_sigmoid(margins / t_val), 1e-12, 1.0 - 1e-12)
            return float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))

        res = minimize(nll, x0=np.array([0.0], dtype=np.float64), method="BFGS")
        best_t = float(np.exp(np.clip(float(res.x[0]), -3.0, 4.0)))

        cal_probs = _sigmoid(margins / best_t)
        post_ece = compute_ece(cal_probs, y, num_bins=num_bins)
        post_brier = compute_brier_score(cal_probs, y)

        artifact = CalibratorArtifact(
            method="temperature",
            temperature=best_t,
            source_model_id=source_model_id,
            fit_sample_count=int(margins.size),
            pre_calibration_ece=pre_ece,
            post_calibration_ece=post_ece,
            pre_calibration_brier=pre_brier,
            post_calibration_brier=post_brier,
        )
        return cls(artifact)

    @classmethod
    def fit_platt(
        cls,
        logit_margins: np.ndarray[Any, Any],
        labels: np.ndarray[Any, Any],
        source_model_id: str = "unknown",
        num_bins: int = 10,
    ) -> ScoreCalibrator:
        """Fit Platt scaling (a * margin + b) by minimizing regularized NLL on dev logits."""
        margins = np.asarray(logit_margins, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if margins.size < 2 or margins.size != y.size:
            raise ValueError("Need at least 2 paired logit_margins and binary labels to fit.")
        if not np.all(np.isfinite(margins)) or not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("logit_margins must be finite and labels must be binary (0 or 1).")

        raw_probs = _sigmoid(margins)
        pre_ece = compute_ece(raw_probs, y, num_bins=num_bins)
        pre_brier = compute_brier_score(raw_probs, y)

        def nll(params: np.ndarray[Any, np.dtype[np.float64]]) -> float:
            a, b = float(params[0]), float(params[1])
            probs = np.clip(_sigmoid(a * margins + b), 1e-12, 1.0 - 1e-12)
            reg = 1e-4 * (a * a + b * b)
            return float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)) + reg)

        res = minimize(nll, x0=np.array([1.0, 0.0], dtype=np.float64), method="BFGS")
        best_a = float(res.x[0])
        best_b = float(res.x[1])

        cal_probs = _sigmoid(best_a * margins + best_b)
        post_ece = compute_ece(cal_probs, y, num_bins=num_bins)
        post_brier = compute_brier_score(cal_probs, y)

        artifact = CalibratorArtifact(
            method="platt",
            platt_scale=best_a,
            platt_bias=best_b,
            source_model_id=source_model_id,
            fit_sample_count=int(margins.size),
            pre_calibration_ece=pre_ece,
            post_calibration_ece=post_ece,
            pre_calibration_brier=pre_brier,
            post_calibration_brier=post_brier,
        )
        return cls(artifact)

    def save(self, path: str | Path) -> str:
        """Save calibrator artifact deterministically to JSON and return its SHA-256."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.artifact.model_dump()
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        target.write_text(canonical, encoding="utf-8")
        return self.sha256

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_sha256: str | None = None,
    ) -> ScoreCalibrator:
        """Load calibrator artifact from JSON with optional SHA-256 integrity check."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Calibrator artifact not found: {target}")
        raw = json.loads(target.read_text(encoding="utf-8"))
        artifact = CalibratorArtifact.model_validate(raw)
        calibrator = cls(artifact)
        if expected_sha256 is not None:
            actual = calibrator.sha256
            if actual != expected_sha256.strip().lower():
                raise ValueError(
                    f"Calibrator artifact SHA-256 mismatch for {target}: "
                    f"expected {expected_sha256.strip().lower()}, got {actual}."
                )
        return calibrator
