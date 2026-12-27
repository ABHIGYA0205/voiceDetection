"""Unit and integration tests for VoiceShield v2 product accuracy upgrades.

Covers:
1. ScoreCalibrator (temperature scaling, Platt scaling, ECE/Brier improvement, JSON SHA-256 save/load).
2. Audio conditioning (DC offset removal, peak-safe linear gain for quiet mics, silence/clipping preservation).
3. AdaptiveSpectralVAD (quiet mic speech detection vs broadband fan/white noise rejection).
4. Wav2Vec2DeepfakeDetector (mocked HF model with automatic id2label index resolution & calibration).
5. EnsembleDetector (weighted log-odds fusion & per-model agreement diagnostics).
6. create_detector factory & configs/product.yaml end-to-end file + streaming evaluation.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

from voiceshield.config.loader import load_config
from voiceshield.config.schema import VoiceShieldConfig
from voiceshield.dsp.conditioning import (
    apply_target_rms_gain,
    condition_audio_window,
    remove_dc_offset,
)
from voiceshield.models.aasist_adapter import AASISTLDetector
from voiceshield.models.base import BaseDetector, DetectorOutput
from voiceshield.models.calibration import (
    ScoreCalibrator,
    compute_brier_score,
    compute_ece,
)
from voiceshield.models.ensemble import EnsembleDetector
from voiceshield.models.factory import create_detector
from voiceshield.models.provenance import ModelProvenance
from voiceshield.models.ssl_detector import Wav2Vec2DeepfakeDetector
from voiceshield.pipeline.file_evaluator import evaluate_audio
from voiceshield.streaming.session import StreamingSession
from voiceshield.streaming.vad import AdaptiveSpectralVAD, EnergyVAD


def _make_speech_like_signal(
    duration_sec: float = 4.0,
    sample_rate: int = 16000,
    target_rms: float = 0.08,
    seed: int = 42,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Generate a harmonic formant-like speech proxy with syllabic amplitude modulation."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    # Pitch + formants in 300-2800 Hz speech band
    sig = (
        0.55 * np.sin(2 * np.pi * 420.0 * t)
        + 0.35 * np.sin(2 * np.pi * 920.0 * t + 0.4)
        + 0.25 * np.sin(2 * np.pi * 1680.0 * t + 1.1)
        + 0.15 * np.sin(2 * np.pi * 2450.0 * t + 2.0)
    )
    # 3.5 Hz syllabic envelope (active speech bursts + natural micro-pauses)
    envelope = 0.35 + 0.65 * np.clip(np.sin(2 * np.pi * 3.5 * t), 0.0, 1.0)
    sig = sig * envelope + 0.01 * rng.standard_normal(n)
    rms = float(np.sqrt(np.mean(sig**2)))
    if rms > 0:
        sig = sig * (target_rms / rms)
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def _to_wav_bytes(samples: np.ndarray[Any, np.dtype[np.float32]], sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _ConstantDetector(BaseDetector):
    """Deterministic stub detector for ensemble unit tests."""

    def __init__(self, spoof_prob: float, model_id: str = "mock/aasist-l") -> None:
        self._prob = float(spoof_prob)
        self._model_id = model_id
        self.device = torch.device("cpu")
        self.is_mock = True
        self.provenance = ModelProvenance(
            model_id="mock/aasist-l",
            architecture="aasist_l",
            provenance_status="mock",
            checkpoint_sha256=None,
            checkpoint_verified=False,
            expected_checkpoint_sha256=None,
            upstream_repository=None,
            upstream_commit=None,
            parameter_count=100,
            is_mock=True,
            checkpoint_size_bytes=None,
            source_license_spdx=None,
            checkpoint_rights_note=None,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    def predict(
        self, audio: np.ndarray[Any, np.dtype[np.float32]] | torch.Tensor
    ) -> DetectorOutput:
        return DetectorOutput.from_scores(
            raw_logits=(self._prob * 4.0 - 2.0, 2.0 - self._prob * 4.0),
            bonafide_score=1.0 - self._prob,
            synthetic_score=self._prob,
            is_synthetic_suspected=self._prob >= 0.65,
            input_samples=len(audio),
            device_used="cpu",
            model_id=self._model_id,
            operating_threshold=0.65,
            operating_threshold_source="unvalidated_heuristic",
            score_is_calibrated=False,
        )

    def predict_batch(self, batch: torch.Tensor) -> list[DetectorOutput]:
        return [self.predict(batch[i]) for i in range(batch.shape[0])]


class _FakeHFOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _FakeHFModel(torch.nn.Module):
    """Minimal HuggingFace-like audio classification model for offline tests."""

    def __init__(self, id2label: dict[int, str], fixed_logits: tuple[float, float]) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)
        self.config = type("Cfg", (), {"id2label": id2label})()
        self._fixed = fixed_logits

    def forward(self, input_values: torch.Tensor) -> _FakeHFOutput:
        bsz = input_values.shape[0]
        logits = torch.tensor(
            [list(self._fixed) for _ in range(bsz)],
            dtype=torch.float32,
            device=input_values.device,
        )
        return _FakeHFOutput(logits)


# ---------------------------------------------------------------------------
# 1. Calibration Tests
# ---------------------------------------------------------------------------
def test_temperature_and_platt_calibration_reduce_ece_and_brier(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # Overconfident logits (scale 6x too large) with 15% label noise
    n = 400
    labels = rng.integers(0, 2, size=n)
    true_signal = np.where(labels == 1, 1.5, -1.5) + rng.normal(0.0, 1.0, size=n)
    overconfident_diff = 6.0 * true_signal
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(overconfident_diff, -40, 40)))

    raw_ece = compute_ece(raw_probs, labels)
    raw_brier = compute_brier_score(raw_probs, labels)

    temp_cal = ScoreCalibrator.fit_temperature(
        overconfident_diff, labels, source_model_id="clovaai/aasist-l"
    )
    temp_probs = np.array([temp_cal.calibrate_margin(float(d)) for d in overconfident_diff])
    assert temp_cal.artifact.temperature > 1.2
    assert compute_ece(temp_probs, labels) < raw_ece
    assert compute_brier_score(temp_probs, labels) < raw_brier

    platt_cal = ScoreCalibrator.fit_platt(
        overconfident_diff, labels, source_model_id="clovaai/aasist-l"
    )
    platt_probs = np.array([platt_cal.calibrate_margin(float(d)) for d in overconfident_diff])
    assert compute_ece(platt_probs, labels) < raw_ece
    assert compute_brier_score(platt_probs, labels) < raw_brier

    # Save/load round-trip with SHA-256 verification
    cal_path = tmp_path / "calibrator.json"
    saved_sha = temp_cal.save(cal_path)
    loaded = ScoreCalibrator.load(cal_path, expected_sha256=saved_sha)
    assert loaded.artifact.temperature == pytest.approx(temp_cal.artifact.temperature)
    assert loaded.calibrate_logits(4.0, -4.0) == pytest.approx(temp_cal.calibrate_logits(4.0, -4.0))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ScoreCalibrator.load(cal_path, expected_sha256="0" * 64)


# ---------------------------------------------------------------------------
# 2. Audio Conditioning Tests
# ---------------------------------------------------------------------------
def test_audio_conditioning_boosts_quiet_mic_and_preserves_silence() -> None:
    quiet_speech = _make_speech_like_signal(duration_sec=2.0, target_rms=0.006)
    with_dc = (quiet_speech + 0.05).astype(np.float32)

    dc_clean = remove_dc_offset(with_dc)
    assert abs(float(np.mean(dc_clean))) < 1e-5

    conditioned = condition_audio_window(with_dc)
    cond_rms = float(np.sqrt(np.mean(conditioned.astype(np.float64) ** 2)))
    assert cond_rms >= 0.05
    assert float(np.max(np.abs(conditioned))) <= 0.90 + 1e-4

    # True silence below min_rms_floor must NOT be boosted into noise
    silence = (np.random.default_rng(1).normal(0.0, 0.0002, size=16000)).astype(np.float32)
    cond_silence = apply_target_rms_gain(silence)
    assert float(np.sqrt(np.mean(cond_silence.astype(np.float64) ** 2))) < 0.001


# ---------------------------------------------------------------------------
# 3. AdaptiveSpectralVAD Tests
# ---------------------------------------------------------------------------
def test_adaptive_spectral_vad_detects_quiet_speech_and_rejects_broadband_noise() -> None:
    quiet_speech = _make_speech_like_signal(duration_sec=4.0, target_rms=0.0065)
    # Fixed EnergyVAD (0.015) fails completely on quiet laptop mic (-30 dBFS)
    legacy_vad = EnergyVAD(energy_threshold=0.015)
    assert legacy_vad.compute_speech_duration(quiet_speech, 16000) < 0.2

    # AdaptiveSpectralVAD recovers the quiet speech reliably (~50% syllabic duty cycle -> ~1.9s)
    adaptive_vad = AdaptiveSpectralVAD()
    assert adaptive_vad.compute_speech_duration(quiet_speech, 16000) >= 1.5

    # Steady white/broadband fan noise at higher RMS should be rejected by spectral flatness
    rng = np.random.default_rng(99)
    fan_noise = (0.04 * rng.standard_normal(4 * 16000)).astype(np.float32)
    assert adaptive_vad.compute_speech_duration(fan_noise, 16000) < 0.3


# ---------------------------------------------------------------------------
# 4. Wav2Vec2DeepfakeDetector & EnsembleDetector Tests
# ---------------------------------------------------------------------------
def test_wav2vec2_detector_resolves_swapped_id2label_and_calibrates() -> None:
    # Case A: fake=0, real=1 (like MelodyMachine/Deepfake-audio-detection-V2)
    m_a = _FakeHFModel(id2label={0: "fake", 1: "real"}, fixed_logits=(3.0, -3.0))
    det_a = Wav2Vec2DeepfakeDetector(_instantiated_model=m_a, preferred_device="cpu")
    sig = _make_speech_like_signal(duration_sec=2.0)
    out_a = det_a.predict(sig)
    assert out_a.synthetic_score > 0.99
    assert out_a.is_synthetic_suspected is True

    # Case B: real=0, fake=1 (swapped label order)
    m_b = _FakeHFModel(id2label={0: "bonafide", 1: "spoof"}, fixed_logits=(3.0, -3.0))
    det_b = Wav2Vec2DeepfakeDetector(_instantiated_model=m_b, preferred_device="cpu")
    out_b = det_b.predict(sig)
    assert out_b.synthetic_score < 0.01
    assert out_b.is_synthetic_suspected is False

    # Case C: temperature scaling softens saturated logits
    det_t = Wav2Vec2DeepfakeDetector(
        _instantiated_model=m_a, preferred_device="cpu", temperature=3.0
    )
    out_t = det_t.predict(sig)
    assert 0.80 < out_t.synthetic_score < out_a.synthetic_score


def test_ensemble_detector_log_odds_fusion_and_agreement_diagnostics() -> None:
    det_ssl = _ConstantDetector(spoof_prob=0.90, model_id="hf/wav2vec2-deepfake")
    det_aasist = _ConstantDetector(spoof_prob=0.20, model_id="clovaai/aasist-l")
    ensemble = EnsembleDetector(
        detectors=[(det_ssl, 0.75), (det_aasist, 0.25)],
        threshold=0.65,
        temperature=1.0,
    )
    sig = _make_speech_like_signal(duration_sec=2.0)
    out = ensemble.predict(sig)
    assert 0.70 < out.synthetic_score < 0.95
    assert out.is_synthetic_suspected is True
    assert out.metadata["agreement_spread"] == pytest.approx(0.70, abs=1e-4)
    assert len(out.metadata["constituent_outputs"]) == 2


# ---------------------------------------------------------------------------
# 5. Product Config & Factory Integration Tests
# ---------------------------------------------------------------------------
def test_default_config_hash_unchanged_and_product_config_loads() -> None:
    default_cfg = load_config("configs/default.yaml")
    # Default config must remain on legacy settings so existing hashes & contracts never drift
    assert default_cfg.windowing.vad_method == "energy"
    assert default_cfg.windowing.enable_gain_normalization is False
    assert default_cfg.model.temperature == 1.0

    product_cfg = load_config("configs/product.yaml")
    assert product_cfg.windowing.vad_method == "adaptive_spectral"
    assert product_cfg.windowing.enable_gain_normalization is True
    assert product_cfg.windowing.allow_short_files is True
    assert product_cfg.windowing.window_seconds == 3.0
    assert product_cfg.windowing.hop_seconds == 0.5
    assert product_cfg.model.temperature == 1.5
    assert product_cfg.compute_hash() != default_cfg.compute_hash()


def test_product_config_evaluates_short_quiet_mic_clip_and_streams() -> None:
    product_cfg = load_config("configs/product.yaml")
    det = create_detector(product_cfg, force_mock=True)
    assert isinstance(det, AASISTLDetector)
    assert det.temperature == 1.5

    # Short (2.0s) quiet mic recording (-30 dBFS) that fails under default.yaml
    quiet_short = _make_speech_like_signal(duration_sec=2.0, target_rms=0.0065)
    wav_bytes = _to_wav_bytes(quiet_short)

    legacy_res = evaluate_audio(wav_bytes, detector=det, config=VoiceShieldConfig())
    assert legacy_res.status == "insufficient_evidence"

    product_res = evaluate_audio(wav_bytes, detector=det, config=product_cfg)
    assert product_res.status == "success"
    assert product_res.reliable_window_count == 1
    assert product_res.quality_origin_verdict_allowed is True

    # Streaming session with product config accepts quiet mic audio and produces a reliable window
    session = StreamingSession(config=product_cfg)
    assert isinstance(session.vad, AdaptiveSpectralVAD)
    quiet_stream = _make_speech_like_signal(duration_sec=3.5, target_rms=0.0065)
    pcm16 = (np.clip(quiet_stream, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    ingest = session.ingest_pcm(pcm16, sample_rate=16000, channels=1, dtype="int16")
    assert ingest.window_ready is True
    win = session.pop_pending_window()
    assert win is not None
    assert win.is_eligible is True


# ---------------------------------------------------------------------------
# 6. Compressed Audio Uploads & Readiness Supported Extensions Tests
# ---------------------------------------------------------------------------
def test_readiness_supported_extensions_and_mp3_upload_in_product_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import shutil
    import subprocess

    from fastapi.testclient import TestClient

    from services.api.main import create_app

    monkeypatch.setenv("VOICESHIELD_MOCK_MODEL", "true")

    # 1. Default config exposes only lossless WAV/FLAC
    default_app = create_app(config_path="configs/default.yaml")
    with TestClient(default_app) as client:
        ready = client.get("/api/v1/ready")
        assert ready.status_code == 200
        assert ready.json()["supported_extensions"] == [".flac", ".wav"]

    # 2. Product config exposes compressed extensions as well
    product_app = create_app(config_path="configs/product.yaml")
    with TestClient(product_app) as client:
        ready = client.get("/api/v1/ready")
        assert ready.status_code == 200
        exts = ready.json()["supported_extensions"]
        assert ".wav" in exts
        assert ".flac" in exts
        assert ".mp3" in exts
        assert ".m4a" in exts
        assert ".ogg" in exts

        # Unsupported non-audio extension still rejected with 415
        bad_resp = client.post(
            "/api/v1/analyze/file",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert bad_resp.status_code == 415

        # Real MP3 upload transcoded via ffmpeg when ffmpeg is available
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            sig = _make_speech_like_signal(duration_sec=3.5, target_rms=0.08)
            wav_path = tmp_path / "sample.wav"
            mp3_path = tmp_path / "sample.mp3"
            sf.write(wav_path, sig, 16000, format="WAV", subtype="PCM_16")
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(wav_path), "-b:a", "128k", str(mp3_path)],
                check=True,
                capture_output=True,
            )
            mp3_resp = client.post(
                "/api/v1/analyze/file",
                files={"file": ("sample.mp3", mp3_path.read_bytes(), "audio/mpeg")},
            )
            assert mp3_resp.status_code == 200, mp3_resp.text
            payload = mp3_resp.json()
            assert payload["status"] == "success"
            assert payload["reliable_window_count"] >= 1
            assert payload["metadata"]["transcoded_from"] == ".mp3"
