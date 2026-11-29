"""Regression coverage for field replay and short upload scoring."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from services.api.main import app
from tests.test_file_reliability_integration import (
    CountingSpyDetector,
    make_clean_wav,
    make_clipped_wav,
    make_silence_wav,
)
from tests.test_streaming_reliability_integration import RecordingDetector
from voiceshield.config.schema import VoiceShieldConfig, WindowingConfig
from voiceshield.data.io import save_manifest
from voiceshield.data.schema import ManifestRecord
from voiceshield.evaluation import field
from voiceshield.pipeline.file_evaluator import evaluate_audio


class WavFactory(Protocol):
    def __call__(self, path: Path, duration_s: float) -> Path: ...


@pytest.mark.parametrize(
    ("make_audio", "duration", "status", "calls"),
    [
        (make_clean_wav, 2.0, "success", 1),
        (make_clean_wav, 0.5, "insufficient_evidence", 0),
        (make_silence_wav, 2.0, "insufficient_evidence", 0),
        (make_clipped_wav, 2.0, "limited_reliability", 0),
    ],
)
def test_short_uploads_use_unpadded_audio_for_reliability(
    tmp_path: Path, make_audio: WavFactory, duration: float, status: str, calls: int
) -> None:
    wav = make_audio(tmp_path / "short.wav", duration_s=duration)
    detector = CountingSpyDetector()
    assert evaluate_audio(wav, detector).total_windows == 0

    config = VoiceShieldConfig(windowing=WindowingConfig(allow_short_files=True))
    result = evaluate_audio(wav, detector, config)

    assert result.status == status
    assert detector.predict_calls == calls
    assert len(result.windows) == 1
    assert result.windows[0].is_partial is True
    assert result.windows[0].end_seconds == pytest.approx(duration)
    if calls:
        assert detector.input_windows[0].size == round(16_000 * duration)


def make_manifest(directory: Path) -> Path:
    records = []
    for index, (split, label, duration) in enumerate(
        [
            ("dev", "bonafide", 6),
            ("dev", "spoof", 7),
            ("test", "bonafide", 8),
            ("test", "spoof", 2),
        ]
    ):
        path = make_clean_wav(directory / f"{index}.wav", duration_s=duration)
        spoof = label == "spoof"
        records.append(
            ManifestRecord.model_validate(
                {
                    "sample_id": f"trial-{index}",
                    "path": path.name,
                    "label": label,
                    "speaker_id": f"speaker-{index}",
                    "source_utterance_id": f"source-{index}",
                    "source_dataset": "test-fixtures",
                    "generator_family": f"synthetic-{index}" if spoof else None,
                    "attack_type": "TTS" if spoof else "none",
                    "original_sample_rate": 16000,
                    "duration": duration,
                    "consent_licence_ref": "generated-testing-fixtures",
                    "split": split,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        )
    manifest = directory / "manifest.jsonl"
    save_manifest(records, manifest)
    return manifest


class FixtureProvenance:
    model_id = "fixture"
    provenance_status = "mock"
    checkpoint_verified = False
    checkpoint_sha256 = None
    expected_checkpoint_sha256 = None

    def model_dump(self, *, mode: str = "python") -> dict[str, str]:
        return {"model_id": self.model_id}


class FieldDetector(CountingSpyDetector):
    provenance = FixtureProvenance()


def _clean_git_provenance(allow_dirty: bool = False) -> dict[str, object]:
    return {
        "commit_sha": "ea03a9d9c6b378c8a09b80e147e12b9ca3b7d845",
        "dirty": False,
        "allow_dirty": allow_dirty,
        "non_final": False,
        "working_tree_patch_sha256": None,
    }


def _make_speech_like_wav(
    path: Path,
    duration_s: float = 5.0,
    sample_rate: int = 16000,
    channels: int = 1,
    f0_hz: float = 180.0,
) -> Path:
    n_samples = round(duration_s * sample_rate)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    # Speech-like amplitude-modulated harmonic mix so VAD/quality classify as clean speech.
    envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.0 * t)
    mono = (
        0.25
        * envelope
        * (
            np.sin(2.0 * np.pi * f0_hz * t)
            + 0.6 * np.sin(2.0 * np.pi * (f0_hz * 2.4) * t)
            + 0.35 * np.sin(2.0 * np.pi * (f0_hz * 5.1) * t)
        )
    ).astype(np.float32)
    data = mono if channels == 1 else np.tile(mono[:, None], (1, channels))
    sf.write(path, data, sample_rate)
    return path


def _build_record(
    directory: Path,
    *,
    sample_id: str,
    audio_path: Path,
    split: str,
    label: str,
    duration: float | None = None,
    original_sample_rate: int = 16000,
    original_channels: int | None = None,
    source_dataset: str = "test-fixtures",
    generator_family: str | None = None,
    generator_version: str | None = None,
    codec_channel_condition: str = "pcm_clean",
    replay_condition: str = "none",
    language: str = "en",
    accent_locale: str | None = None,
    speaker_id: str | None = None,
    source_utterance_id: str | None = None,
) -> ManifestRecord:
    info = sf.info(audio_path)
    return ManifestRecord.model_validate(
        {
            "sample_id": sample_id,
            "path": audio_path.name,
            "label": label,
            "speaker_id": speaker_id or f"priv-speaker-{sample_id}",
            "source_utterance_id": source_utterance_id or f"priv-utt-{sample_id}",
            "source_dataset": source_dataset,
            "generator_family": generator_family
            if generator_family is not None
            else (f"gen-{sample_id}" if label == "spoof" else None),
            "generator_version": generator_version,
            "attack_type": "TTS" if label == "spoof" else "none",
            "language": language,
            "accent_locale": accent_locale,
            "original_sample_rate": original_sample_rate,
            "original_channels": original_channels,
            "codec_channel_condition": codec_channel_condition,
            "replay_condition": replay_condition,
            "duration": float(info.duration) if duration is None else duration,
            "consent_licence_ref": "generated-testing-fixtures",
            "split": split,
            "sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
        }
    )


def test_field_report_replays_both_paths_and_uses_dev_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = FieldDetector(default_score=0.9)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)
    manifest = make_manifest(tmp_path)

    assert field.main(["--manifest", str(manifest), "--target-fpr", "0"]) == 0
    report = json.loads(capsys.readouterr().out)
    policies = report["policies"]
    assert report["config_hash"] != report["short_file_config_hash"]
    assert report["dev_bonafide_trials"] == 1
    assert report["held_out_generators"] == ["synthetic-3"]
    assert policies["stream_current"]["test"]["false_alerts_per_bonafide_hour"] == 450
    assert policies["stream_current"]["test"]["abstention_rate"] == 0.5
    assert policies["file_current"]["test"]["abstention_rate"] == 0.5
    assert policies["file_top_2"]["test"]["abstention_rate"] == 0.5
    assert policies["file_top_2_with_short_files"]["test"]["abstention_rate"] == 0
    assert policies["file_top_2_with_short_files"]["test"]["bonafide_clip_fpr"] == 0
    assert (
        policies["file_top_2_with_short_files"]["test_slices"]["generator"]["synthetic-3"]["trials"]
        == 1
    )
    assert report["candidate_thresholds"]["file_top_2_with_short_files"] > 0.9
    assert set(report["candidate_dev_bonafide_clip_fpr"].values()) == {0.0}

    (tmp_path / "2.wav").write_bytes(b"changed audio")
    assert field.main(["--manifest", str(manifest)]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_candidate_threshold_keeps_ties_below_false_alert_budget() -> None:
    assert field.select_threshold([0.9, 0.9, 0.3, -1.0], 0.25) > 0.9
    assert field.select_threshold([0.9, -1.0], 0.5) == 0.0
    assert field.select_threshold([0.9], 1.0) == 0.0
    trace = ((0.9, 4.0), (0.91, 5.0), (0.5, 6.0), (0.9, 7.0))
    assert field.candidate_observation(trace, 0.9).alert_times == (4.0, 7.0)
    assert field.candidate_observation(((-1.0, 4.0),), 0.0) == field.Observation(False, ())


@pytest.mark.parametrize(
    ("case_name", "expected_fragment"),
    [
        ("sample_rate_mismatch", "Sample rate mismatch for bad-trial"),
        ("duration_mismatch", "Duration mismatch for bad-trial"),
        ("channel_mismatch", "Channel count mismatch for bad-trial"),
        ("hash_mismatch", "Audio SHA-256 mismatch for bad-trial"),
        ("corrupt_audio", "Audio decoding failed for bad-trial"),
        ("missing_audio", "Audio file missing or unreadable for bad-trial"),
    ],
)
def test_audio_integrity_gates_fail_closed_without_exposing_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    expected_fragment: str,
) -> None:
    detector = FieldDetector(default_score=0.9)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)

    dev_g = _make_speech_like_wav(tmp_path / "dev_g.wav", 5.0, f0_hz=175.0)
    dev_s = _make_speech_like_wav(tmp_path / "dev_s.wav", 5.0, f0_hz=185.0)
    test_g = _make_speech_like_wav(tmp_path / "test_g.wav", 5.0, f0_hz=195.0)
    bad_wav = tmp_path / "bad_audio.wav"

    original_sr = 16000
    manifest_duration = 5.0
    manifest_channels: int | None = None
    if case_name == "sample_rate_mismatch":
        _make_speech_like_wav(bad_wav, 5.0, sample_rate=48000)
        original_sr = 16000
    elif case_name == "duration_mismatch":
        _make_speech_like_wav(bad_wav, 5.0, sample_rate=16000)
        manifest_duration = 4.5
    elif case_name == "channel_mismatch":
        _make_speech_like_wav(bad_wav, 5.0, sample_rate=16000, channels=1)
        manifest_channels = 2
    elif case_name == "corrupt_audio":
        bad_wav.write_bytes(b"not-a-valid-wav-payload" * 20)
    elif case_name == "missing_audio":
        bad_wav.write_bytes(b"temporary")
    else:
        _make_speech_like_wav(bad_wav, 5.0)

    bad_sha = hashlib.sha256(bad_wav.read_bytes()).hexdigest()
    if case_name == "hash_mismatch":
        bad_sha = "0" * 64
    elif case_name == "missing_audio":
        bad_wav.unlink()

    records = [
        _build_record(tmp_path, sample_id="dev-g", audio_path=dev_g, split="dev", label="bonafide"),
        _build_record(tmp_path, sample_id="dev-s", audio_path=dev_s, split="dev", label="spoof"),
        _build_record(
            tmp_path, sample_id="test-g", audio_path=test_g, split="test", label="bonafide"
        ),
        ManifestRecord.model_validate(
            {
                "sample_id": "bad-trial",
                "path": bad_wav.name,
                "label": "spoof",
                "speaker_id": "secret-spk-bad",
                "source_utterance_id": "secret-utt-bad",
                "source_dataset": "field-test",
                "generator_family": "tts-a",
                "attack_type": "TTS",
                "original_sample_rate": original_sr,
                "original_channels": manifest_channels,
                "duration": manifest_duration,
                "consent_licence_ref": "generated-testing-fixtures",
                "split": "test",
                "sha256": bad_sha,
            }
        ),
    ]
    manifest = tmp_path / "manifest.jsonl"
    save_manifest(records, manifest)

    rc = field.main(["--manifest", str(manifest)])
    captured = capsys.readouterr()
    assert rc == 1
    assert expected_fragment in captured.err
    assert str(tmp_path) not in captured.err
    assert bad_wav.name not in captured.err


def test_original_channels_optional_and_explicit_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = FieldDetector(default_score=0.8)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)

    dev_g = _make_speech_like_wav(tmp_path / "dev_g.wav", 5.0, channels=1, f0_hz=170.0)
    dev_s = _make_speech_like_wav(tmp_path / "dev_s.wav", 5.0, channels=2, f0_hz=180.0)
    test_g = _make_speech_like_wav(tmp_path / "test_g.wav", 5.0, channels=2, f0_hz=190.0)
    # 10 ms difference lies within conservative 20 ms tolerance.
    test_s = _make_speech_like_wav(tmp_path / "test_s.wav", 5.0, channels=1, f0_hz=200.0)

    records = [
        _build_record(
            tmp_path,
            sample_id="dev-g",
            audio_path=dev_g,
            split="dev",
            label="bonafide",
            original_channels=None,
        ),
        _build_record(
            tmp_path,
            sample_id="dev-s",
            audio_path=dev_s,
            split="dev",
            label="spoof",
            original_channels=None,
        ),
        _build_record(
            tmp_path,
            sample_id="test-g",
            audio_path=test_g,
            split="test",
            label="bonafide",
            original_channels=2,
        ),
        _build_record(
            tmp_path,
            sample_id="test-s",
            audio_path=test_s,
            split="test",
            label="spoof",
            duration=5.010,
            original_channels=1,
        ),
    ]
    manifest_csv = tmp_path / "manifest.csv"
    save_manifest(records, manifest_csv)
    trials_out = tmp_path / "trials.jsonl"
    report_out = tmp_path / "report.json"

    rc = field.main(
        [
            "--manifest",
            str(manifest_csv),
            "--output",
            str(report_out),
            "--trials-output",
            str(trials_out),
        ]
    )
    assert rc == 0
    ledger = [json.loads(line) for line in trials_out.read_text(encoding="utf-8").splitlines()]
    by_id = {row["sample_id"]: row for row in ledger}
    assert by_id["dev-g"]["channels"] == 1
    assert by_id["dev-s"]["channels"] == 2
    assert by_id["test-g"]["channels"] == 2
    assert by_id["test-s"]["channels"] == 1


def test_ledger_privacy_abstained_null_scores_slices_uncertainty_and_determinism(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = RecordingDetector(score=0.92)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)

    dev_g = _make_speech_like_wav(tmp_path / "dev_g.wav", 6.0, f0_hz=165.0)
    dev_s = _make_speech_like_wav(tmp_path / "dev_s.wav", 6.0, f0_hz=175.0)
    test_g_clean = _make_speech_like_wav(tmp_path / "test_g_clean.wav", 7.0, f0_hz=185.0)
    test_s_clean = _make_speech_like_wav(tmp_path / "test_s_clean.wav", 7.0, f0_hz=195.0)
    test_s_clipped = make_clipped_wav(tmp_path / "test_s_clipped.wav", 5.0)
    test_g_silent = make_silence_wav(tmp_path / "test_g_silent.wav", 5.0)

    records = [
        _build_record(
            tmp_path,
            sample_id="dev-g",
            audio_path=dev_g,
            split="dev",
            label="bonafide",
            speaker_id="SENSITIVE-SPK-01",
            source_utterance_id="SENSITIVE-UTT-01",
            source_dataset="corpus-dev",
            accent_locale="en-IN",
            replay_condition="none",
        ),
        _build_record(
            tmp_path,
            sample_id="dev-s",
            audio_path=dev_s,
            split="dev",
            label="spoof",
            speaker_id="SENSITIVE-SPK-02",
            source_utterance_id="SENSITIVE-UTT-02",
            source_dataset="corpus-dev",
            generator_family="tts-alpha",
            generator_version="v2",
            accent_locale=None,
            replay_condition="simulated_room",
        ),
        _build_record(
            tmp_path,
            sample_id="test-g-clean",
            audio_path=test_g_clean,
            split="test",
            label="bonafide",
            speaker_id="SENSITIVE-SPK-03",
            source_utterance_id="SENSITIVE-UTT-03",
            source_dataset="field-a",
            codec_channel_condition="opus_16k",
            accent_locale="",
            replay_condition="none",
        ),
        _build_record(
            tmp_path,
            sample_id="test-s-clean",
            audio_path=test_s_clean,
            split="test",
            label="spoof",
            speaker_id="SENSITIVE-SPK-04",
            source_utterance_id="SENSITIVE-UTT-04",
            source_dataset="field-a",
            generator_family="tts-beta",
            generator_version="v1",
            codec_channel_condition="opus_16k",
            accent_locale="en-US",
            replay_condition="none",
        ),
        _build_record(
            tmp_path,
            sample_id="test-s-clipped",
            audio_path=test_s_clipped,
            split="test",
            label="spoof",
            speaker_id="SENSITIVE-SPK-05",
            source_utterance_id="SENSITIVE-UTT-05",
            source_dataset="field-b",
            generator_family="tts-beta",
            codec_channel_condition="g711_alaw",
            accent_locale=None,
            replay_condition="physical_recording",
        ),
        _build_record(
            tmp_path,
            sample_id="test-g-silent",
            audio_path=test_g_silent,
            split="test",
            label="bonafide",
            speaker_id="SENSITIVE-SPK-06",
            source_utterance_id="SENSITIVE-UTT-06",
            source_dataset="field-b",
            codec_channel_condition="g711_alaw",
            accent_locale="en-GB",
            replay_condition="physical_recording",
        ),
    ]
    manifest = tmp_path / "manifest.jsonl"
    save_manifest(records, manifest)

    report_1 = tmp_path / "out1" / "report.json"
    trials_1 = tmp_path / "out1" / "trials.jsonl"
    rc1 = field.main(
        [
            "--manifest",
            str(manifest),
            "--target-fpr",
            "0.01",
            "--output",
            str(report_1),
            "--trials-output",
            str(trials_1),
        ]
    )
    assert rc1 == 0
    out_stdout = capsys.readouterr().out
    expected_sha = hashlib.sha256(report_1.read_bytes()).hexdigest()
    assert expected_sha in out_stdout

    report_2 = tmp_path / "out2" / "report.json"
    trials_2 = tmp_path / "out2" / "trials.jsonl"
    rc2 = field.main(
        [
            "--manifest",
            str(manifest),
            "--target-fpr",
            "0.01",
            "--output",
            str(report_2),
            "--trials-output",
            str(trials_2),
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()

    # Exact byte-for-byte determinism.
    assert report_1.read_bytes() == report_2.read_bytes()
    assert trials_1.read_bytes() == trials_2.read_bytes()

    report_text = report_1.read_text(encoding="utf-8")
    trials_text = trials_1.read_text(encoding="utf-8")
    for forbidden in (str(tmp_path), "SENSITIVE-SPK", "SENSITIVE-UTT", "test_g_clean.wav"):
        assert forbidden not in report_text
        assert forbidden not in trials_text

    payload = json.loads(report_text)
    assert payload["report_schema_version"] == field.REPORT_SCHEMA_VERSION
    assert payload["non_final"] is False
    assert payload["target_fpr"] == 0.01
    assert set(payload["environment"]["versions"]) == {
        "python",
        "numpy",
        "torch",
        "torchaudio",
        "soundfile",
        "pydantic",
    }
    assert payload["environment"]["inference_device"]
    assert payload["trials_ledger"]["written"] is True
    assert payload["trials_ledger"]["record_count"] == 6
    assert payload["trials_ledger"]["sha256"] == hashlib.sha256(trials_1.read_bytes()).hexdigest()

    suff = payload["evidence_sufficiency"]
    assert suff["status"] == "exploratory"
    assert "does NOT imply production validity" in suff["status_meaning"]
    assert suff["criteria"]["sufficient_min_trials_per_split_class"] == 100
    assert suff["criteria"]["sufficient_min_bonafide_hours_per_split"] == 1.0
    assert suff["dev"]["min_resolvable_empirical_fpr"] == 1.0
    assert suff["dev"]["max_allowed_dev_false_positives"] == 0
    assert any("does NOT imply production validity" in w for w in suff["warnings"])

    file_test = payload["policies"]["file_current"]["test"]
    assert file_test["trials"] == 4
    assert file_test["spoof_trials"] == 2
    assert file_test["bonafide_trials"] == 2
    assert file_test["covered"] == 2
    assert file_test["abstentions"] == 2
    assert "tn" not in file_test
    assert "genuine_non_alert" not in file_test

    op = file_test["operational_alert_metrics"]
    assert op["spoof_alerted"] == 1
    assert op["spoof_missed_alerts"] == 1
    assert op["spoof_abstained_no_alert"] == 1
    assert op["spoof_covered_no_alert"] == 0
    assert op["bonafide_false_alert_clips"] == 1
    assert op["bonafide_no_alert_clips"] == 1
    assert op["bonafide_abstained_no_alert_clips"] == 1
    assert op["bonafide_covered_no_alert_clips"] == 0
    assert "tn" not in op

    cov = file_test["covered_origin_verdict_metrics"]
    assert cov["covered_trials"] == 2
    assert cov["covered_spoof_trials"] == 1
    assert cov["covered_bonafide_trials"] == 1
    assert cov["tp"] == 1
    assert cov["fn"] == 0
    assert cov["fp"] == 1
    # Abstained bona fide silent clip is excluded; only covered trials contribute to TN.
    assert cov["tn"] == 0

    # Candidate policy fitted on dev suppresses test-g-clean alert -> covered LOW verdict (TN=1),
    # while test-g-silent remains abstained (bonafide_abstained_no_alert_clips=1) and excluded from TN.
    top2_test = payload["policies"]["file_top_2"]["test"]
    assert top2_test["coverage_by_class"]["bonafide"]["covered"] == 1
    assert top2_test["coverage_by_class"]["bonafide"]["abstained"] == 1
    assert top2_test["operational_alert_metrics"]["bonafide_covered_no_alert_clips"] == 1
    assert top2_test["operational_alert_metrics"]["bonafide_abstained_no_alert_clips"] == 1
    assert top2_test["covered_origin_verdict_metrics"]["tn"] == 1
    assert top2_test["covered_origin_verdict_metrics"]["fp"] == 0

    assert file_test["spoof_recall_ci_95"]["denominator"] == 2
    assert file_test["bonafide_clip_fpr_ci_95"]["denominator"] == 2
    assert file_test["abstention_rate_ci_95"]["denominator"] == 4
    rate_ci = file_test["false_alerts_per_bonafide_hour_ci_95"]
    assert rate_ci["events"] == file_test["false_alerts"]
    assert rate_ci["exposure_hours"] == pytest.approx(file_test["bonafide_audio_hours"])
    assert rate_ci["lower"] < rate_ci["rate"] < rate_ci["upper"]

    slices = payload["policies"]["file_current"]["test_slices"]
    for required_dim in (
        "generator",
        "codec",
        "language",
        "duration",
        "source_dataset",
        "replay_condition",
        "accent_locale",
        "reliability",
        "quality_status",
    ):
        assert required_dim in slices
    assert "unknown" in slices["accent_locale"]
    assert "field-a" in slices["source_dataset"]
    assert "physical_recording" in slices["replay_condition"]
    assert "limited" in slices["reliability"]
    assert "clipped" in slices["quality_status"]
    assert slices["generator"]["tts-beta"]["limited_evidence"] is True

    ledger_rows = [json.loads(line) for line in trials_text.splitlines()]
    assert len(ledger_rows) == 6
    by_id = {row["sample_id"]: row for row in ledger_rows}
    for row in ledger_rows:
        assert row["manifest_sha256"] == payload["manifest_sha256"]
        assert row["config_hash"] == payload["config_hash"]
        assert row["source_commit"] == payload["git"]["commit_sha"]
        assert row["checkpoint_sha256"] == payload["environment"]["checkpoint"]["checkpoint_sha256"]
        assert row["score_is_calibrated"] is False
        assert "speaker_id" not in row
        assert "source_utterance_id" not in row
        assert "path" not in row
    assert by_id["test-s-clipped"]["file_result"]["abstained"] is True
    assert by_id["test-s-clipped"]["file_result"]["origin_verdict_allowed"] is False
    assert all(s is None for s in by_id["test-s-clipped"]["file_result"]["window_scores"])
    assert all(s is None for s in by_id["test-s-clipped"]["stream_result"]["window_scores"])
    assert by_id["test-g-silent"]["file_result"]["abstained"] is True
    assert all(s is None for s in by_id["test-g-silent"]["file_result"]["window_scores"])
    assert any(s is not None for s in by_id["test-s-clean"]["file_result"]["window_scores"])


@pytest.mark.parametrize(
    ("successes", "total", "expected_lower", "expected_upper"),
    [
        (0, 1, 0.0, 0.793451),
        (1, 1, 0.206549, 1.0),
        (0, 10, 0.0, 0.277533),
        (10, 10, 0.722467, 1.0),
        (0, 100, 0.0, 0.036993),
        (100, 100, 0.963007, 1.0),
    ],
)
def test_wilson_ci_numerical_boundaries(
    successes: int, total: int, expected_lower: float, expected_upper: float
) -> None:
    interval = field.wilson_ci_95(successes, total)
    assert interval is not None
    assert interval["lower"] == pytest.approx(expected_lower, abs=1e-5)
    assert interval["upper"] == pytest.approx(expected_upper, abs=1e-5)
    assert interval["numerator"] == successes
    assert interval["denominator"] == total
    assert interval["upper"] > interval["lower"]


def test_wilson_and_poisson_ci_boundaries() -> None:
    mid = field.wilson_ci_95(5, 10)
    assert mid is not None
    assert mid["lower"] == pytest.approx(1.0 - mid["upper"], abs=1e-9)

    # Zero denominator returns unavailable/null instead of fabricated [0, 0].
    assert field.wilson_ci_95(0, 0) is None

    # Zero events over 1.0 exposure hour yields Garwood exact 95% upper rate ~ 3.688879 alerts/hr.
    p_one_hour = field.poisson_rate_ci_95(0, 1.0)
    assert p_one_hour is not None
    assert p_one_hour["lower"] == 0.0
    assert p_one_hour["upper"] == pytest.approx(3.688879, abs=1e-6)
    assert p_one_hour["events"] == 0
    assert p_one_hour["exposure_hours"] == 1.0

    p_nonzero = field.poisson_rate_ci_95(3, 2.5)
    assert p_nonzero is not None
    assert 0.0 < p_nonzero["lower"] < p_nonzero["rate"] < p_nonzero["upper"]

    # Zero or non-positive exposure returns unavailable/null.
    assert field.poisson_rate_ci_95(0, 0.0) is None
    assert field.poisson_rate_ci_95(1, 0.0) is None
    assert field.poisson_rate_ci_95(1, -1.0) is None


def test_atomic_write_leaves_no_partial_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "report.json"
    target.write_text('{"previous": true}\n', encoding="utf-8")

    def failing_replace(src: str | Path, dst: str | Path) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        field._atomic_write_text(target, '{"corrupt": false}\n')

    assert target.read_text(encoding="utf-8") == '{"previous": true}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


def _init_temp_git_repo(repo: Path) -> Path:
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    tracked = repo / "tracked.py"
    tracked.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return tracked


def test_git_provenance_staged_unstaged_untracked_spaces_ordering_and_no_abs_paths(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    tracked = _init_temp_git_repo(repo)

    clean = field.collect_git_provenance(allow_dirty=False, repo_path=repo)
    assert clean["dirty"] is False
    assert clean["non_final"] is False
    assert clean["staged_dirty"] is False
    assert clean["unstaged_dirty"] is False
    assert clean["untracked_dirty"] is False
    assert clean["staged_diff_sha256"] is None
    assert clean["unstaged_diff_sha256"] is None
    assert clean["untracked_files"] == []
    assert clean["working_tree_patch_sha256"] is None
    assert len(str(clean["commit_sha"])) == 40

    # 1. Staged-only change
    tracked.write_text("VALUE = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True)
    with pytest.raises(ValueError, match="Refusing field evaluation on a dirty git working tree"):
        field.collect_git_provenance(allow_dirty=False, repo_path=repo)
    staged_only = field.collect_git_provenance(allow_dirty=True, repo_path=repo)
    assert staged_only["staged_dirty"] is True
    assert staged_only["unstaged_dirty"] is False
    assert staged_only["staged_diff_sha256"] is not None
    assert staged_only["unstaged_diff_sha256"] is None
    assert "VALUE = 2" not in json.dumps(staged_only)

    # 2. Unstaged change on top of staged change
    tracked.write_text("VALUE = 3\n", encoding="utf-8")
    both_diffs = field.collect_git_provenance(allow_dirty=True, repo_path=repo)
    assert both_diffs["staged_dirty"] is True
    assert both_diffs["unstaged_dirty"] is True
    assert both_diffs["staged_diff_sha256"] == staged_only["staged_diff_sha256"]
    assert both_diffs["unstaged_diff_sha256"] is not None
    assert both_diffs["working_tree_patch_sha256"] != staged_only["working_tree_patch_sha256"]

    # 3. Untracked Python source, untracked config, and filename with spaces
    untracked_py = repo / "src_extra.py"
    untracked_py.write_text("SECRET_CONTENT = 'do-not-embed'\n", encoding="utf-8")
    untracked_cfg = repo / "config override.yaml"
    untracked_cfg.write_text("threshold: 0.77\n", encoding="utf-8")
    spaced_dir = repo / "dir with spaces"
    spaced_dir.mkdir()
    spaced_file = spaced_dir / "nested file.py"
    spaced_file.write_text("# spaced python\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing field evaluation on a dirty git working tree"):
        field.collect_git_provenance(allow_dirty=False, repo_path=repo)

    full_a = field.collect_git_provenance(allow_dirty=True, repo_path=repo)
    full_b = field.collect_git_provenance(allow_dirty=True, repo_path=repo)
    assert full_a == full_b
    rel_paths = [entry["relative_path"] for entry in full_a["untracked_files"]]
    assert rel_paths == sorted(rel_paths)
    assert rel_paths == [
        "config override.yaml",
        "dir with spaces/nested file.py",
        "src_extra.py",
    ]
    assert {entry["relative_path"]: entry["sha256"] for entry in full_a["untracked_files"]} == {
        "config override.yaml": hashlib.sha256(untracked_cfg.read_bytes()).hexdigest(),
        "dir with spaces/nested file.py": hashlib.sha256(spaced_file.read_bytes()).hexdigest(),
        "src_extra.py": hashlib.sha256(untracked_py.read_bytes()).hexdigest(),
    }

    serialized = json.dumps(full_a)
    assert str(repo) not in serialized
    assert str(tmp_path) not in serialized
    assert "SECRET_CONTENT" not in serialized
    assert "threshold: 0.77" not in serialized

    spaced_file.write_text("# modified spaced python\n", encoding="utf-8")
    full_c = field.collect_git_provenance(allow_dirty=True, repo_path=repo)
    assert full_c["untracked_files_sha256"] != full_a["untracked_files_sha256"]
    assert full_c["working_tree_patch_sha256"] != full_a["working_tree_patch_sha256"]


def test_git_provenance_unstaged_only_and_untracked_only(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    tracked = _init_temp_git_repo(repo)

    tracked.write_text("VALUE = 99\n", encoding="utf-8")
    unstaged_only = field.collect_git_provenance(allow_dirty=True, repo_path=repo)
    assert unstaged_only["staged_dirty"] is False
    assert unstaged_only["unstaged_dirty"] is True
    assert unstaged_only["staged_diff_sha256"] is None
    assert unstaged_only["unstaged_diff_sha256"] is not None

    # Restore tracked file so only an untracked config remains.
    subprocess.run(["git", "checkout", "--", "tracked.py"], cwd=repo, check=True)
    cfg = repo / "extra.yaml"
    cfg.write_text("mode: test\n", encoding="utf-8")
    untracked_only = field.collect_git_provenance(allow_dirty=True, repo_path=repo)
    assert untracked_only["staged_dirty"] is False
    assert untracked_only["unstaged_dirty"] is False
    assert untracked_only["untracked_dirty"] is True
    assert untracked_only["untracked_files"] == [
        {
            "relative_path": "extra.yaml",
            "kind": "file",
            "sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
        }
    ]
    assert untracked_only["working_tree_patch_sha256"] is not None


def test_cli_allow_dirty_marks_report_non_final(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = FieldDetector(default_score=0.9)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    manifest = make_manifest(tmp_path)

    repo = tmp_path / "dirty_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "base.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    (repo / "base.txt").write_text("dirty\n", encoding="utf-8")

    orig_collect = field.collect_git_provenance
    monkeypatch.setattr(
        field,
        "collect_git_provenance",
        lambda allow_dirty: orig_collect(allow_dirty=allow_dirty, repo_path=repo),
    )

    assert field.main(["--manifest", str(manifest)]) == 1
    assert "--allow-dirty" in capsys.readouterr().err

    assert field.main(["--manifest", str(manifest), "--allow-dirty"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["non_final"] is True
    assert payload["git"]["dirty"] is True
    assert payload["git"]["working_tree_patch_sha256"] is not None
    assert "Report SHA-256:" in captured.err


def test_finalize_streaming_verdict_covers_all_branches() -> None:
    from voiceshield.streaming import DecisionState, finalize_streaming_verdict

    err = finalize_streaming_verdict(
        total_windows_generated=3,
        limited_reliability_window_count=0,
        degraded_quality_window_count=0,
        total_eligible_evaluated=2,
        policy_decision_state=DecisionState.HIGH,
        had_model_inference_error=True,
    )
    assert (err.status, err.final_reason, err.quality_origin_verdict_allowed) == (
        "error",
        "model_inference_error",
        False,
    )

    empty = finalize_streaming_verdict(
        total_windows_generated=0,
        limited_reliability_window_count=0,
        degraded_quality_window_count=0,
        total_eligible_evaluated=0,
        policy_decision_state=DecisionState.INSUFFICIENT_EVIDENCE,
    )
    assert (
        empty.status,
        empty.final_decision_state,
        empty.quality_origin_verdict_allowed,
    ) == ("insufficient_evidence", "insufficient_evidence", False)

    limited = finalize_streaming_verdict(
        total_windows_generated=4,
        limited_reliability_window_count=1,
        degraded_quality_window_count=1,
        total_eligible_evaluated=3,
        policy_decision_state=DecisionState.HIGH,
    )
    assert (
        limited.status,
        limited.final_reason,
        limited.final_decision_state,
        limited.quality_origin_verdict_allowed,
    ) == ("limited_reliability", "signal_quality_degraded", "uncertain", False)

    degraded = finalize_streaming_verdict(
        total_windows_generated=4,
        limited_reliability_window_count=0,
        degraded_quality_window_count=1,
        total_eligible_evaluated=3,
        policy_decision_state=DecisionState.LOW,
    )
    assert (
        degraded.status,
        degraded.final_reason,
        degraded.final_decision_state,
        degraded.quality_origin_verdict_allowed,
    ) == ("limited_reliability", "signal_quality_degraded", "uncertain", False)

    success = finalize_streaming_verdict(
        total_windows_generated=3,
        limited_reliability_window_count=0,
        degraded_quality_window_count=0,
        total_eligible_evaluated=3,
        policy_decision_state=DecisionState.HIGH,
    )
    assert (
        success.status,
        success.final_reason,
        success.final_decision_state,
        success.quality_origin_verdict_allowed,
    ) == ("success", None, "high", True)

    insuff = finalize_streaming_verdict(
        total_windows_generated=2,
        limited_reliability_window_count=0,
        degraded_quality_window_count=0,
        total_eligible_evaluated=0,
        policy_decision_state=DecisionState.INSUFFICIENT_EVIDENCE,
    )
    assert (
        insuff.status,
        insuff.final_decision_state,
        insuff.quality_origin_verdict_allowed,
    ) == ("insufficient_evidence", "insufficient_evidence", False)


def test_mixed_reliable_and_limited_stream_matches_websocket_and_excludes_covered_confusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mixed recording retaining an earlier HIGH alert must abstain at stop parity with WS."""
    sr = 16000
    t_clean = np.arange(6 * sr, dtype=np.float32) / sr
    clean_part = (
        0.25
        * (0.55 + 0.45 * np.sin(2.0 * np.pi * 3.0 * t_clean))
        * (
            np.sin(2.0 * np.pi * 190.0 * t_clean)
            + 0.6 * np.sin(2.0 * np.pi * 456.0 * t_clean)
            + 0.35 * np.sin(2.0 * np.pi * 969.0 * t_clean)
        )
    ).astype(np.float32)
    t_clip = np.arange(sr, dtype=np.float32) / sr
    clipped_part = np.clip(1.8 * np.sin(2.0 * np.pi * 220.0 * t_clip), -1.0, 1.0).astype(np.float32)
    mixed_samples = np.concatenate([clean_part, clipped_part])
    mixed_wav = tmp_path / "mixed_spoof.wav"
    sf.write(mixed_wav, mixed_samples, sr, subtype="FLOAT")

    dev_g = _make_speech_like_wav(tmp_path / "dev_g.wav", 6.0, f0_hz=160.0)
    dev_s = _make_speech_like_wav(tmp_path / "dev_s.wav", 6.0, f0_hz=170.0)
    test_g = _make_speech_like_wav(tmp_path / "test_g.wav", 7.0, f0_hz=180.0)

    detector = RecordingDetector(score=0.92)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)

    # Run identical 20 ms float32 frames through real FastAPI WebSocket /api/v1/stream.
    with TestClient(app) as client:
        orig_det = getattr(app.state, "detector", None)
        app.state.detector = detector
        try:
            with client.websocket_connect("/api/v1/stream") as ws:
                ws.send_json(
                    {
                        "type": "start",
                        "sample_rate": sr,
                        "channels": 1,
                        "pcm_encoding": "float32",
                    }
                )
                assert ws.receive_json()["type"] == "session_started"
                block = sr // 50
                for start in range(0, mixed_samples.size, block):
                    ws.send_bytes(mixed_samples[start : start + block].tobytes())
                ws.send_json({"type": "stop"})
                ws_events = []
                stop_ack = None
                while True:
                    msg = ws.receive_json()
                    if msg["type"] == "session_stopped":
                        stop_ack = msg
                        break
                    ws_events.append(msg)
        finally:
            app.state.detector = orig_det

    assert stop_ack is not None
    assert stop_ack["status"] == "limited_reliability"
    assert stop_ack["final_reason"] == "signal_quality_degraded"
    assert stop_ack["final_decision_state"] == "uncertain"
    assert stop_ack["quality_origin_verdict_allowed"] is False
    assert stop_ack["reliable_window_count"] > 0
    assert stop_ack["limited_reliability_window_count"] > 0

    records = [
        _build_record(tmp_path, sample_id="dev-g", audio_path=dev_g, split="dev", label="bonafide"),
        _build_record(tmp_path, sample_id="dev-s", audio_path=dev_s, split="dev", label="spoof"),
        _build_record(
            tmp_path, sample_id="test-g", audio_path=test_g, split="test", label="bonafide"
        ),
        _build_record(
            tmp_path,
            sample_id="mixed-spoof",
            audio_path=mixed_wav,
            split="test",
            label="spoof",
        ),
    ]
    manifest = tmp_path / "manifest.jsonl"
    save_manifest(records, manifest)
    report_out = tmp_path / "report.json"
    assert (
        field.main(
            ["--manifest", str(manifest), "--target-fpr", "1.0", "--output", str(report_out)]
        )
        == 0
    )

    from voiceshield.config.loader import load_config
    from voiceshield.config.schema import VoiceShieldConfig

    cfg = load_config(None)
    short_cfg = VoiceShieldConfig.model_validate(
        {**cfg.model_dump(), "windowing": {**cfg.windowing.model_dump(), "allow_short_files": True}}
    )
    mixed_trial = field.replay_trial(records[-1], mixed_wav, detector, cfg, short_cfg)
    assert mixed_trial.stream_outcome is not None
    assert mixed_trial.stream_outcome.status == stop_ack["status"]
    assert mixed_trial.stream_outcome.decision_state == stop_ack["final_decision_state"]
    assert mixed_trial.stream_outcome.origin_verdict_allowed is False
    assert mixed_trial.stream_outcome.covered is False
    assert mixed_trial.stream_outcome.total_windows == stop_ack["total_windows_generated"]
    assert mixed_trial.stream_outcome.eligible_windows == stop_ack["reliable_window_count"]
    assert (
        mixed_trial.stream_outcome.limited_windows == stop_ack["limited_reliability_window_count"]
    )
    assert mixed_trial.stream.covered is False
    assert mixed_trial.stream.alert_times == (6.0,)

    report = json.loads(report_out.read_text(encoding="utf-8"))
    for policy_name in ("stream_current", "stream_unsmoothed_2_of_3", "file_current"):
        policy_test = report["policies"][policy_name]["test"]
        # Operational alert from earlier reliable HIGH windows is still counted operationally:
        if policy_name.startswith("stream_"):
            assert policy_test["operational_alert_metrics"]["spoof_alerted"] == 1
        # Mixed/degraded recording is strictly excluded from covered TP/FP/TN/FN:
        assert policy_test["coverage_by_class"]["spoof"]["covered"] == 0
        assert policy_test["coverage_by_class"]["spoof"]["abstained"] == 1
        assert policy_test["covered_origin_verdict_metrics"]["covered_spoof_trials"] == 0
        assert policy_test["covered_origin_verdict_metrics"]["tp"] == 0
        assert policy_test["covered_origin_verdict_metrics"]["fn"] == 0
        # Clean test bonafide clip remains covered (FP=1 under default 0.92 spoof score):
        assert policy_test["covered_origin_verdict_metrics"]["covered_bonafide_trials"] == 1
