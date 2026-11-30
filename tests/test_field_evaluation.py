"""Regression coverage for field replay and short upload scoring."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Protocol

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
from voiceshield.models.base import DetectorOutput
from voiceshield.pipeline.file_evaluator import evaluate_audio


def test_field_benchmark_runs_as_documented_module() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-m", "voiceshield.evaluation.field", "--help"],
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--manifest" in result.stdout
    assert "--trials-output" in result.stdout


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
    directory.mkdir(parents=True, exist_ok=True)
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
    path.parent.mkdir(parents=True, exist_ok=True)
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
        ("sample_rate_mismatch", "Sample rate mismatch for "),
        ("duration_mismatch", "Duration mismatch for "),
        ("channel_mismatch", "Channel count mismatch for "),
        ("hash_mismatch", "Audio SHA-256 mismatch for "),
        ("corrupt_audio", "Audio decoding failed for "),
        ("missing_audio", "Audio file missing or unreadable for "),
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
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    opaque_ref = field.derive_opaque_trial_ref("bad-trial", bad_sha, manifest_sha)
    assert f"{expected_fragment}{opaque_ref}" in captured.err
    assert "bad-trial" not in captured.err
    assert "secret-spk-bad" not in captured.err
    assert "secret-utt-bad" not in captured.err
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
    manifest_sha = hashlib.sha256(manifest_csv.read_bytes()).hexdigest()
    ledger = [json.loads(line) for line in trials_out.read_text(encoding="utf-8").splitlines()]
    by_ref = {row["trial_ref"]: row for row in ledger}
    for rec, expected_channels in zip(records, (1, 2, 2, 1), strict=True):
        ref = field.derive_opaque_trial_ref(rec.sample_id, rec.sha256, manifest_sha)
        assert by_ref[ref]["channels"] == expected_channels
        assert "sample_id" not in by_ref[ref]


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
    manifest_sha = payload["manifest_sha256"]
    by_ref = {row["trial_ref"]: row for row in ledger_rows}
    for row in ledger_rows:
        assert row["manifest_sha256"] == payload["manifest_sha256"]
        assert row["config_hash"] == payload["config_hash"]
        assert row["source_commit"] == payload["git"]["commit_sha"]
        assert row["checkpoint_sha256"] == payload["environment"]["checkpoint"]["checkpoint_sha256"]
        assert row["score_is_calibrated"] is False
        assert "sample_id" not in row
        assert "speaker_id" not in row
        assert "source_utterance_id" not in row
        assert "path" not in row
    for forbidden_id in (
        "dev-g",
        "dev-s",
        "test-g-clean",
        "test-s-clean",
        "test-s-clipped",
        "test-g-silent",
    ):
        assert forbidden_id not in trials_text
    rec_by_id = {rec.sample_id: rec for rec in records}
    clipped_ref = field.derive_opaque_trial_ref(
        "test-s-clipped", rec_by_id["test-s-clipped"].sha256, manifest_sha
    )
    silent_ref = field.derive_opaque_trial_ref(
        "test-g-silent", rec_by_id["test-g-silent"].sha256, manifest_sha
    )
    clean_spoof_ref = field.derive_opaque_trial_ref(
        "test-s-clean", rec_by_id["test-s-clean"].sha256, manifest_sha
    )
    assert by_ref[clipped_ref]["file_result"]["abstained"] is True
    assert by_ref[clipped_ref]["file_result"]["origin_verdict_allowed"] is False
    assert all(s is None for s in by_ref[clipped_ref]["file_result"]["window_scores"])
    assert all(s is None for s in by_ref[clipped_ref]["stream_result"]["window_scores"])
    assert by_ref[silent_ref]["file_result"]["abstained"] is True
    assert all(s is None for s in by_ref[silent_ref]["file_result"]["window_scores"])
    assert any(s is not None for s in by_ref[clean_spoof_ref]["file_result"]["window_scores"])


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
    expected_hashes = {
        hashlib.sha256(b"PATH\0config override.yaml").hexdigest(): hashlib.sha256(
            untracked_cfg.read_bytes()
        ).hexdigest(),
        hashlib.sha256(b"PATH\0dir with spaces/nested file.py").hexdigest(): hashlib.sha256(
            spaced_file.read_bytes()
        ).hexdigest(),
        hashlib.sha256(b"PATH\0src_extra.py").hexdigest(): hashlib.sha256(
            untracked_py.read_bytes()
        ).hexdigest(),
    }
    assert {entry["path_sha256"]: entry["sha256"] for entry in full_a["untracked_files"]} == (
        expected_hashes
    )
    assert all("relative_path" not in entry for entry in full_a["untracked_files"])

    serialized = json.dumps(full_a)
    assert str(repo) not in serialized
    assert str(tmp_path) not in serialized
    assert "SECRET_CONTENT" not in serialized
    assert "threshold: 0.77" not in serialized
    assert "src_extra.py" not in serialized
    assert "config override.yaml" not in serialized
    assert "nested file.py" not in serialized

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
            "path_sha256": hashlib.sha256(b"PATH\0extra.yaml").hexdigest(),
            "kind": "file",
            "sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
        }
    ]
    assert "extra.yaml" not in json.dumps(untracked_only)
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


def test_output_path_conflicts_and_aliases_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = RecordingDetector(score=0.9)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)

    manifest = make_manifest(tmp_path / "dataset")
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text("audio:\n  sample_rate: 16000\n", encoding="utf-8")

    # 1. Identical --output and --trials-output path
    same_path = tmp_path / "shared.json"
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--output",
                str(same_path),
                "--trials-output",
                str(same_path),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "ERR_OUTPUT_PATH_CONFLICT" in err
    assert str(tmp_path) not in err

    # 2. Symlink aliases pointing to the same target (even before target exists)
    sym_report = tmp_path / "report_link.json"
    sym_trials = tmp_path / "trials_link.jsonl"
    sym_report.symlink_to(tmp_path / "real_target.out")
    sym_trials.symlink_to(tmp_path / "real_target.out")
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--output",
                str(sym_report),
                "--trials-output",
                str(sym_trials),
            ]
        )
        == 1
    )
    assert "ERR_OUTPUT_PATH_CONFLICT" in capsys.readouterr().err

    # 3. Hard-link alias between report and trials targets
    hard_a = tmp_path / "hard_a.json"
    hard_a.write_text("", encoding="utf-8")
    hard_b = tmp_path / "hard_b.jsonl"
    os.link(hard_a, hard_b)
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--output",
                str(hard_a),
                "--trials-output",
                str(hard_b),
            ]
        )
        == 1
    )
    assert "ERR_OUTPUT_PATH_CONFLICT" in capsys.readouterr().err

    # 4. Aliasing manifest, config, or evaluated audio input
    audio_link = tmp_path / "audio_alias.wav"
    audio_link.symlink_to(tmp_path / "dataset" / "0.wav")
    manifest_hard = tmp_path / "manifest_hard.jsonl"
    os.link(manifest, manifest_hard)
    for bad_flag, bad_target in (
        ("--output", manifest_hard),
        ("--trials-output", cfg_file),
        ("--output", audio_link),
        ("--trials-output", tmp_path / "dataset" / "0.wav"),
    ):
        assert (
            field.main(
                ["--manifest", str(manifest), "--config", str(cfg_file), bad_flag, str(bad_target)]
            )
            == 1
        )
        assert "ERR_INPUT_OVERWRITE_REFUSED" in capsys.readouterr().err


def test_transaction_publication_preserves_prior_pair_on_report_and_ledger_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = RecordingDetector(score=0.9)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)

    manifest = make_manifest(tmp_path / "data_v1")
    out_dir = tmp_path / "published"
    report_dest = out_dir / "report.json"
    trials_dest = out_dir / "trials.jsonl"

    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--target-fpr",
                "0.0",
                "--output",
                str(report_dest),
                "--trials-output",
                str(trials_dest),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    prior_report_bytes = report_dest.read_bytes()
    prior_trials_bytes = trials_dest.read_bytes()
    prior_report = json.loads(prior_report_bytes.decode("utf-8"))
    assert prior_report["trials_ledger"]["written"] is True
    assert prior_report["trials_ledger"]["sha256"] == hashlib.sha256(prior_trials_bytes).hexdigest()
    assert prior_report["trials_ledger"]["record_count"] == 4

    # Prepare a distinct valid run (v2) and inject a failure when publishing report_dest.
    detector_v2 = RecordingDetector(score=0.81)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector_v2)
    real_replace = os.replace

    def fail_on_report_replace(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == report_dest:
            raise OSError("injected report publication failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_report_replace)
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--target-fpr",
                "0.0",
                "--output",
                str(report_dest),
                "--trials-output",
                str(trials_dest),
            ]
        )
        == 1
    )
    assert "ERR_PUBLICATION_FAILED" in capsys.readouterr().err
    assert report_dest.read_bytes() == prior_report_bytes
    assert trials_dest.read_bytes() == prior_trials_bytes
    assert sorted(p.name for p in out_dir.iterdir()) == ["report.json", "trials.jsonl"]

    # Inject a failure on the ledger os.replace (after report_dest replaced) -> rollback restores report!
    def fail_on_ledger_replace(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == trials_dest:
            raise OSError("injected ledger publication failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_ledger_replace)
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--target-fpr",
                "0.0",
                "--output",
                str(report_dest),
                "--trials-output",
                str(trials_dest),
            ]
        )
        == 1
    )
    _ = capsys.readouterr()
    assert report_dest.read_bytes() == prior_report_bytes
    assert trials_dest.read_bytes() == prior_trials_bytes
    assert sorted(p.name for p in out_dir.iterdir()) == ["report.json", "trials.jsonl"]


@pytest.mark.parametrize("existing_pair", [True, False])
def test_transaction_rolls_back_both_outputs_on_post_commit_verification_failure(
    tmp_path: Path, existing_pair: bool
) -> None:
    report_dest = tmp_path / "report.json"
    trials_dest = tmp_path / "trials.jsonl"
    if existing_pair:
        report_dest.write_text("prior report", encoding="utf-8")
        trials_dest.write_text("prior ledger", encoding="utf-8")

    with pytest.raises(ValueError, match="Committed trials ledger SHA-256 verification failed"):
        field._publish_outputs_transactionally(
            report_dest=report_dest,
            trials_dest=trials_dest,
            ledger_payload="replacement ledger",
            expected_ledger_sha256=hashlib.sha256(b"expected ledger").hexdigest(),
            build_report_text=lambda: "replacement report",
            verify_git_before_commit=lambda _: None,
        )

    if existing_pair:
        assert report_dest.read_text(encoding="utf-8") == "prior report"
        assert trials_dest.read_text(encoding="utf-8") == "prior ledger"
        assert set(tmp_path.iterdir()) == {report_dest, trials_dest}
    else:
        assert list(tmp_path.iterdir()) == []


def test_snapshot_isolation_on_manifest_and_audio_mutations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    dev_g = _make_speech_like_wav(tmp_path / "dev_g.wav", 6.0, f0_hz=160.0)
    dev_s = _make_speech_like_wav(tmp_path / "dev_s.wav", 6.0, f0_hz=170.0)
    test_g = _make_speech_like_wav(tmp_path / "test_g.wav", 7.0, f0_hz=180.0)
    test_s = _make_speech_like_wav(tmp_path / "test_s.wav", 7.0, f0_hz=190.0)
    records = [
        _build_record(tmp_path, sample_id="dev-g", audio_path=dev_g, split="dev", label="bonafide"),
        _build_record(tmp_path, sample_id="dev-s", audio_path=dev_s, split="dev", label="spoof"),
        _build_record(
            tmp_path, sample_id="test-g", audio_path=test_g, split="test", label="bonafide"
        ),
        _build_record(tmp_path, sample_id="test-s", audio_path=test_s, split="test", label="spoof"),
    ]
    manifest = tmp_path / "manifest.jsonl"
    save_manifest(records, manifest)
    initial_manifest_bytes = manifest.read_bytes()
    expected_manifest_sha = hashlib.sha256(initial_manifest_bytes).hexdigest()

    # Overwrite manifest and audio on disk mid-execution; snapshot isolation must keep outputs bound
    # strictly to the verified initial manifest and per-trial hashed audio snapshots.
    class MutatingDetector(RecordingDetector):
        def predict(self, audio: Any) -> DetectorOutput:
            if self.call_count == 0:
                manifest.write_text("CORRUPTED AFTER CAPTURE\n", encoding="utf-8")
                dev_g.write_bytes(b"corrupted mid trial audio bytes")
                test_s.write_bytes(b"corrupted later audio bytes")
            return super().predict(audio)

    # Corrupting test_s BEFORE test_s snapshot runs must fail SHA verification!
    detector_fail = MutatingDetector(score=0.9)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector_fail)
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)
    assert field.main(["--manifest", str(manifest)]) == 1
    assert "ERR_AUDIO_SHA256_MISMATCH" in capsys.readouterr().err

    # Restore clean manifest and audio; corrupt manifest right after initial capture and corrupt
    # source audio ONLY while that same trial's file vs stream replay is in progress.
    manifest.write_bytes(initial_manifest_bytes)
    _make_speech_like_wav(dev_g, 6.0, f0_hz=160.0)
    _make_speech_like_wav(test_s, 7.0, f0_hz=190.0)
    records = [
        _build_record(tmp_path, sample_id="dev-g", audio_path=dev_g, split="dev", label="bonafide"),
        _build_record(tmp_path, sample_id="dev-s", audio_path=dev_s, split="dev", label="spoof"),
        _build_record(
            tmp_path, sample_id="test-g", audio_path=test_g, split="test", label="bonafide"
        ),
        _build_record(tmp_path, sample_id="test-s", audio_path=test_s, split="test", label="spoof"),
    ]
    save_manifest(records, manifest)
    expected_manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()

    orig_load_from_bytes = field._load_manifest_from_bytes

    def corrupt_manifest_after_read(manifest_bytes: bytes, suffix: str) -> list[ManifestRecord]:
        parsed = orig_load_from_bytes(manifest_bytes, suffix)
        manifest.write_text("NOT VALID JSONL ANYMORE\n", encoding="utf-8")
        return parsed

    class InTrialAudioMutator(RecordingDetector):
        def predict(self, audio: Any) -> DetectorOutput:
            if self.call_count == 0:
                dev_g.write_bytes(b"mutated-during-dev-g-replay")
            return super().predict(audio)

    monkeypatch.setattr(field, "_load_manifest_from_bytes", corrupt_manifest_after_read)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: InTrialAudioMutator(score=0.9))
    report_out = tmp_path / "snapshot_report.json"
    assert field.main(["--manifest", str(manifest), "--output", str(report_out)]) == 0
    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["manifest_sha256"] == expected_manifest_sha
    assert report["policies"]["file_current"]["test"]["trials"] == 2
    assert report["policies"]["stream_current"]["test"]["trials"] == 2


def test_git_provenance_drift_aborts_publication_and_declared_outputs_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "git_repo"
    tracked = _init_temp_git_repo(repo)
    data_dir = tmp_path / "data"
    manifest = make_manifest(data_dir)
    out_report = repo / "artifacts" / "report.json"
    out_ledger = repo / "artifacts" / "trials.jsonl"

    orig_collect = field.collect_git_provenance
    monkeypatch.setattr(
        field,
        "collect_git_provenance",
        lambda allow_dirty, ignored_paths=None: orig_collect(
            allow_dirty=allow_dirty, repo_path=repo, ignored_paths=ignored_paths
        ),
    )

    # 1. Declared outputs inside a clean git repo must NOT trip git comparison.
    detector = RecordingDetector(score=0.9)
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: detector)
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--target-fpr",
                "0.0",
                "--output",
                str(out_report),
                "--trials-output",
                str(out_ledger),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    prior_report = out_report.read_bytes()
    prior_ledger = out_ledger.read_bytes()

    # Re-running cleanly with declared outputs already present inside repo also passes.
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--target-fpr",
                "0.0",
                "--output",
                str(out_report),
                "--trials-output",
                str(out_ledger),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # 2. Mutating tracked source during evaluation aborts publication and preserves prior artifacts.
    class GitMutatingDetector(RecordingDetector):
        def predict(self, audio: Any) -> DetectorOutput:
            if self.call_count == 0:
                tracked.write_text("MUTATED_DURING_EVAL = True\n", encoding="utf-8")
            return super().predict(audio)

    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: GitMutatingDetector(score=0.7))
    assert (
        field.main(
            [
                "--manifest",
                str(manifest),
                "--target-fpr",
                "0.0",
                "--output",
                str(out_report),
                "--trials-output",
                str(out_ledger),
            ]
        )
        == 1
    )
    assert "ERR_GIT_PROVENANCE_DRIFT" in capsys.readouterr().err
    assert out_report.read_bytes() == prior_report
    assert out_ledger.read_bytes() == prior_ledger


def test_privacy_redaction_across_errors_and_sensitive_identifiers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_collect_git_provenance = field.collect_git_provenance
    monkeypatch.setattr(field, "collect_git_provenance", _clean_git_provenance)

    # 1. Speaker & utterance cross-split leakage must never print IDs.
    wav_dir = tmp_path / "secret_audio_dir"
    a0 = _make_speech_like_wav(wav_dir / "clip0.wav", 6.0, f0_hz=160.0)
    a1 = _make_speech_like_wav(wav_dir / "clip1.wav", 6.0, f0_hz=170.0)
    a2 = _make_speech_like_wav(wav_dir / "clip2.wav", 6.0, f0_hz=180.0)
    a3 = _make_speech_like_wav(wav_dir / "clip3.wav", 6.0, f0_hz=190.0)
    leaked_records = [
        _build_record(
            wav_dir,
            sample_id="SECRET-SPK-SHARED",
            audio_path=a0,
            split="dev",
            label="bonafide",
            speaker_id="SECRET-SPK-SHARED",
            source_utterance_id="SECRET-UTT-SHARED",
        ),
        _build_record(
            wav_dir,
            sample_id="dev-s",
            audio_path=a1,
            split="dev",
            label="spoof",
            speaker_id="dev-spk-2",
        ),
        _build_record(
            wav_dir,
            sample_id="/private/host/voice.wav",
            audio_path=a2,
            split="test",
            label="bonafide",
            speaker_id="SECRET-SPK-SHARED",
            source_utterance_id="SECRET-UTT-SHARED",
        ),
        _build_record(
            wav_dir,
            sample_id="test-s",
            audio_path=a3,
            split="test",
            label="spoof",
            speaker_id="test-spk-2",
        ),
    ]
    leaked_manifest = tmp_path / "secret_manifest_dir" / "leaked.jsonl"
    save_manifest(leaked_records, leaked_manifest)
    assert field.main(["--manifest", str(leaked_manifest)]) == 1
    captured = capsys.readouterr()
    assert "ERR_MANIFEST_LEAKAGE" in captured.err
    assert "speaker_overlap_counts={'dev_vs_test': 1}" in captured.err
    assert "utterance_overlap_counts={'dev_vs_test': 1}" in captured.err
    for secret in (
        "SECRET-SPK-SHARED",
        "SECRET-UTT-SHARED",
        "/private/host/voice.wav",
        "secret_manifest_dir",
        str(tmp_path),
    ):
        assert secret not in captured.err

    # 2. Missing manifest, malformed manifest, bad config, and missing checkpoint never leak paths.
    missing_manifest = tmp_path / "secret_missing_dir" / "missing.jsonl"
    assert field.main(["--manifest", str(missing_manifest)]) == 1
    err = capsys.readouterr().err
    assert "ERR_MANIFEST_READ" in err
    assert "secret_missing_dir" not in err

    malformed = tmp_path / "secret_bad_manifest_dir" / "bad.jsonl"
    malformed.parent.mkdir(parents=True, exist_ok=True)
    malformed.write_text('{"not": "valid"}\n', encoding="utf-8")
    assert field.main(["--manifest", str(malformed)]) == 1
    err = capsys.readouterr().err
    assert "ERR_MANIFEST_INVALID" in err
    assert "vs_manifest_" not in err
    assert "secret_bad_manifest_dir" not in err

    clean_manifest = make_manifest(tmp_path / "clean_manifest")
    bad_cfg = tmp_path / "secret_cfg_dir" / "missing.yaml"
    assert field.main(["--manifest", str(clean_manifest), "--config", str(bad_cfg)]) == 1
    err = capsys.readouterr().err
    assert "ERR_CONFIG_LOAD" in err
    assert "secret_cfg_dir" not in err

    ckpt_cfg = tmp_path / "secret_ckpt_cfg.yaml"
    ckpt_cfg.write_text(
        f"model:\n  model_id: clovaai/aasist-l\n  checkpoint_path: {tmp_path}/secret_weights/AASIST-L.pth\n",
        encoding="utf-8",
    )
    assert field.main(["--manifest", str(clean_manifest), "--config", str(ckpt_cfg)]) == 1
    err = capsys.readouterr().err
    assert "ERR_MODEL_INIT" in err
    assert "secret_weights" not in err
    assert str(tmp_path) not in err

    # 3. sample_id aliasing speaker_id / utterance / path + sensitive untracked filename + temp paths.
    repo = tmp_path / "privacy_repo"
    _init_temp_git_repo(repo)
    (repo / "SENSITIVE_PERSON_NAME.py").write_text("# private\n", encoding="utf-8")
    monkeypatch.setattr(
        field,
        "collect_git_provenance",
        lambda allow_dirty, ignored_paths=None: real_collect_git_provenance(
            allow_dirty=allow_dirty, repo_path=repo, ignored_paths=ignored_paths
        ),
    )
    monkeypatch.setattr(field, "AASISTLDetector", lambda **kwargs: RecordingDetector(score=0.9))

    priv_dir = tmp_path / "priv_run"
    p0 = _make_speech_like_wav(priv_dir / "p0.wav", 6.0, f0_hz=160.0)
    p1 = _make_speech_like_wav(priv_dir / "p1.wav", 6.0, f0_hz=170.0)
    p2 = _make_speech_like_wav(priv_dir / "p2.wav", 7.0, f0_hz=180.0)
    p3 = _make_speech_like_wav(priv_dir / "p3.wav", 7.0, f0_hz=190.0)
    priv_records = [
        _build_record(
            priv_dir,
            sample_id="SECRET_SPK_ALIAS",
            audio_path=p0,
            split="dev",
            label="bonafide",
            speaker_id="SECRET_SPK_ALIAS",
            source_utterance_id="SECRET_UTT_0",
        ),
        _build_record(
            priv_dir,
            sample_id="SECRET_UTT_ALIAS",
            audio_path=p1,
            split="dev",
            label="spoof",
            generator_family="tts-dev",
            speaker_id="spk-p1",
            source_utterance_id="SECRET_UTT_ALIAS",
        ),
        _build_record(
            priv_dir,
            sample_id="/Users/private/person_clip.wav",
            audio_path=p2,
            split="test",
            label="bonafide",
            speaker_id="spk-p2",
            source_utterance_id="utt-p2",
        ),
        _build_record(
            priv_dir,
            sample_id="test-p3",
            audio_path=p3,
            split="test",
            label="spoof",
            speaker_id="spk-p3",
            source_utterance_id="utt-p3",
        ),
    ]
    priv_manifest = priv_dir / "manifest.jsonl"
    save_manifest(priv_records, priv_manifest)
    out_r = priv_dir / "report.json"
    out_l = priv_dir / "trials.jsonl"
    assert (
        field.main(
            [
                "--manifest",
                str(priv_manifest),
                "--allow-dirty",
                "--output",
                str(out_r),
                "--trials-output",
                str(out_l),
            ]
        )
        == 0
    )
    out_caps = capsys.readouterr()
    combined_artifacts = (
        out_r.read_text(encoding="utf-8")
        + out_l.read_text(encoding="utf-8")
        + out_caps.out
        + out_caps.err
    )
    for secret in (
        "SECRET_SPK_ALIAS",
        "SECRET_UTT_ALIAS",
        "/Users/private/person_clip.wav",
        "SENSITIVE_PERSON_NAME.py",
        "vs_trial_",
        "vs_manifest_",
        str(tmp_path),
    ):
        assert secret not in combined_artifacts


def test_non_utf8_byte_filenames_lossless_unit_and_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Deterministic lossless byte-sorting and hashing unit test (runs on all POSIX hosts).
    raw_dir = tmp_path / "lossless_root"
    raw_dir.mkdir()
    byte_names = [b"mod_\xff_a.py", b"mod_\xfe_b.py"]
    content_map: dict[bytes, bytes] = {
        os.path.join(os.fsencode(raw_dir), byte_names[0]): b"print('first')\n",
        os.path.join(os.fsencode(raw_dir), byte_names[1]): b"print('second')\n",
    }

    def fake_run_git(args: list[str], cwd: Path, code: str, msg: str) -> bytes:
        if args == ["diff", "--binary", "--cached", "HEAD"]:
            return b""
        if args == ["diff", "--binary"]:
            return b""
        if args == ["ls-files", "--others", "--exclude-standard", "-z"]:
            return b"\0".join(byte_names) + b"\0"
        raise AssertionError(args)

    monkeypatch.setattr(field, "_run_git_bytes", fake_run_git)
    monkeypatch.setattr(os.path, "islink", lambda p: False)
    monkeypatch.setattr(os.path, "isfile", lambda p: p in content_map)

    import io

    real_open = open

    def fake_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, bytes) and file in content_map and mode == "rb":
            return io.BytesIO(content_map[file])
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    first = field._collect_dirty_tree_details(raw_dir)
    assert [e["path_sha256"] for e in first["untracked_files"]] == [
        hashlib.sha256(b"PATH\0" + b"mod_\xfe_b.py").hexdigest(),
        hashlib.sha256(b"PATH\0" + b"mod_\xff_a.py").hexdigest(),
    ]

    # Changing either byte-named file updates both untracked_files_sha256 and working_tree_patch_sha256.
    content_map[os.path.join(os.fsencode(raw_dir), byte_names[0])] = b"print('changed-first')\n"
    second = field._collect_dirty_tree_details(raw_dir)
    assert second["untracked_files_sha256"] != first["untracked_files_sha256"]
    assert second["working_tree_patch_sha256"] != first["working_tree_patch_sha256"]

    content_map[os.path.join(os.fsencode(raw_dir), byte_names[1])] = b"print('changed-second')\n"
    third = field._collect_dirty_tree_details(raw_dir)
    assert third["untracked_files_sha256"] != second["untracked_files_sha256"]
    assert third["working_tree_patch_sha256"] != second["working_tree_patch_sha256"]


def test_non_utf8_byte_filenames_real_filesystem(tmp_path: Path) -> None:
    # Real filesystem test when the host filesystem allows raw invalid-UTF-8 byte filenames.
    fs_repo = tmp_path / "byte_fs_repo"
    _init_temp_git_repo(fs_repo)
    fs_root_bytes = os.fsencode(fs_repo)
    f1 = os.path.join(fs_root_bytes, b"bad_\xff_1.py")
    f2 = os.path.join(fs_root_bytes, b"bad_\xfe_2.py")
    try:
        with open(f1, "wb") as handle:
            handle.write(b"a = 1\n")
        with open(f2, "wb") as handle:
            handle.write(b"b = 2\n")
    except OSError:
        pytest.skip("Host filesystem does not support raw non-UTF-8 byte filenames.")

    base_prov = field.collect_git_provenance(allow_dirty=True, repo_path=fs_repo)
    with open(f1, "wb") as handle:
        handle.write(b"a = 10\n")
    changed_1 = field.collect_git_provenance(allow_dirty=True, repo_path=fs_repo)
    assert changed_1["untracked_files_sha256"] != base_prov["untracked_files_sha256"]
    assert changed_1["working_tree_patch_sha256"] != base_prov["working_tree_patch_sha256"]

    with open(f2, "wb") as handle:
        handle.write(b"b = 20\n")
    changed_2 = field.collect_git_provenance(allow_dirty=True, repo_path=fs_repo)
    assert changed_2["untracked_files_sha256"] != changed_1["untracked_files_sha256"]
    assert changed_2["working_tree_patch_sha256"] != changed_1["working_tree_patch_sha256"]
