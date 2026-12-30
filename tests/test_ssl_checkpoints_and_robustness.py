"""Tests for pinned SSL checkpoints, phone-channel simulation, and the robustness benchmark."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

from voiceshield.config.loader import load_config
from voiceshield.data.schema import ManifestRecord
from voiceshield.evaluation.channel import a_law_round_trip, drop_packets, simulate_channel
from voiceshield.evaluation.robustness import main, run_benchmark
from voiceshield.models import ssl_checkpoints, ssl_detector
from voiceshield.models.base import BaseDetector, DetectorOutput
from voiceshield.models.registry import CheckpointIntegrityError, CheckpointLoadError
from voiceshield.models.ssl_checkpoints import (
    NII_ANTIDEEPFAKE_MMS_300M,
    AntiDeepfakeClassifier,
    SSLCheckpointSpec,
    convert_antideepfake_state_dict,
    load_registered_checkpoint,
    verify_weights,
)
from voiceshield.models.ssl_detector import Wav2Vec2DeepfakeDetector

SR = 16000


def _tone(seconds: float, frequency: float) -> np.ndarray[Any, np.dtype[np.float32]]:
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def _speech_like(seconds: float) -> np.ndarray[Any, np.dtype[np.float32]]:
    t = np.arange(int(seconds * SR)) / SR
    carrier = sum(np.sin(2 * np.pi * f * t) for f in (420.0, 920.0, 1680.0, 2450.0))
    envelope = 0.35 + 0.65 * np.clip(np.sin(2 * np.pi * 3.5 * t), 0.0, 1.0)
    return (0.08 * carrier * envelope).astype(np.float32)


def _spec_for(path: Path, **updates: Any) -> SSLCheckpointSpec:
    data = path.read_bytes()
    values: dict[str, Any] = {
        "weights_sha256": hashlib.sha256(data).hexdigest(),
        "weights_size_bytes": len(data),
        "local_dir": path.parent,
        **updates,
    }
    return NII_ANTIDEEPFAKE_MMS_300M.model_copy(update=values)


def test_verify_weights_rejects_truncated_and_tampered_files(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")
    spec = _spec_for(path)
    assert verify_weights(path, spec) == spec.weights_sha256

    path.write_bytes(b"weight")
    with pytest.raises(CheckpointIntegrityError, match="incomplete"):
        verify_weights(path, spec)
    path.write_bytes(b"weightz")
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        verify_weights(path, spec)


def test_tampered_registered_checkpoint_is_never_deserialized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")
    spec = _spec_for(path)
    path.write_bytes(b"weightz")
    monkeypatch.setattr(
        ssl_checkpoints, "_load_antideepfake", lambda _: pytest.fail("loaded tampered weights")
    )
    with pytest.raises(CheckpointIntegrityError):
        load_registered_checkpoint(spec)


def test_antideepfake_conversion_loads_every_encoder_parameter() -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8,) * 7,
        num_conv_pos_embedding_groups=2,
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        conv_bias=True,
    )
    model = AntiDeepfakeClassifier(transformers.Wav2Vec2Model(config), hidden_size=16).eval()
    target = model.state_dict()

    inverse = [
        ("encoder.feature_projection.layer_norm.", "layer_norm."),
        ("encoder.feature_projection.projection.", "post_extract_proj."),
        ("encoder.masked_spec_embed", "mask_emb"),
        (".conv.parametrizations.weight.original0", ".0.weight_g"),
        (".conv.parametrizations.weight.original1", ".0.weight_v"),
        ("pos_conv_embed.conv.bias", "pos_conv.0.bias"),
        ("pos_conv_embed", "pos_conv"),
        (".attention.", ".self_attn."),
        (".feed_forward.intermediate_dense.", ".fc1."),
        (".feed_forward.output_dense.", ".fc2."),
    ]
    fairseq: dict[str, torch.Tensor] = {"m_ssl.model.quantizer.vars": torch.zeros(1)}
    for name, tensor in target.items():
        if name.startswith("proj_fc."):
            fairseq[name] = tensor
            continue
        key = name
        for new, old in inverse:
            key = key.replace(new, old)
        key = key.removeprefix("encoder.")
        if "conv_layers" in key:
            key = key.replace(".conv.", ".0.").replace(".layer_norm.", ".2.1.")
        elif ".layers." in key:
            key = key.replace(".layer_norm.", ".self_attn_layer_norm.")
        fairseq[f"m_ssl.model.{key}"] = tensor

    converted = convert_antideepfake_state_dict(fairseq)
    assert converted.keys() == target.keys()
    model.load_state_dict(converted, strict=True)
    assert model(torch.randn(2, 4000)).shape == (2, 2)

    with pytest.raises(CheckpointLoadError, match="Unexpected"):
        convert_antideepfake_state_dict({"other.weight": torch.zeros(1)})


def test_registered_detector_reports_verified_provenance_and_label_order(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Fixed(torch.nn.Module):
        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            return torch.tensor([[3.0, -3.0]]).repeat(batch.shape[0], 1)

    monkeypatch.setattr(
        ssl_detector,
        "load_registered_checkpoint",
        lambda spec, local_files_only: (Fixed(), {0: "fake", 1: "real"}),
    )
    config = load_config("configs/antideepfake.yaml")
    assert config.model.ssl_model_source == NII_ANTIDEEPFAKE_MMS_300M.source
    detector = Wav2Vec2DeepfakeDetector(
        model_source=NII_ANTIDEEPFAKE_MMS_300M.source, preferred_device="cpu"
    )
    assert detector.predict(_tone(1.0, 440.0)).synthetic_score > 0.9
    assert detector.provenance.checkpoint_verified is True
    assert detector.provenance.upstream_commit == NII_ANTIDEEPFAKE_MMS_300M.revision
    assert detector.provenance.source_license_spdx == "CC-BY-NC-SA-4.0"
    assert "non-commercial" in caplog.text


def test_phone_channel_removes_out_of_band_energy_and_preserves_length() -> None:
    def rms(x: np.ndarray[Any, Any]) -> float:
        return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))

    in_band, out_of_band = _tone(1.0, 1000.0), _tone(1.0, 6000.0)
    assert simulate_channel(in_band, SR, "clean").tolist() == in_band.tolist()
    phone = simulate_channel(in_band, SR, "phone")
    assert phone.shape == in_band.shape and phone.dtype == np.float32
    assert rms(phone) > 0.9 * rms(in_band)
    assert rms(simulate_channel(out_of_band, SR, "phone")) < 0.05 * rms(out_of_band)
    assert rms(simulate_channel(in_band, SR, "phone_loss5", seed=1) - phone) > 0.0


def test_a_law_error_is_small_and_packet_loss_is_deterministic() -> None:
    x = np.linspace(-1.0, 1.0, 4001)
    assert np.max(np.abs(a_law_round_trip(x) - x)) < 0.03
    signal = np.ones(16000)
    lossy = drop_packets(signal, 0.2, seed=3)
    assert 0.1 < np.mean(lossy < 1.0) < 0.3
    assert np.array_equal(lossy, drop_packets(signal, 0.2, seed=3))
    with pytest.raises(ValueError, match="loss_rate"):
        drop_packets(signal, 1.0, seed=0)


class _LoudIsFake(BaseDetector):
    is_mock = False
    device = SimpleNamespace(type="cpu")

    def predict(
        self, audio: np.ndarray[Any, np.dtype[np.float32]] | torch.Tensor
    ) -> DetectorOutput:
        fake = float(np.asarray(audio)[0]) > 0.0
        return DetectorOutput.from_scores(
            raw_logits=(4.0, -4.0) if fake else (-4.0, 4.0),
            bonafide_score=-4.0 if fake else 4.0,
            synthetic_score=0.95 if fake else 0.05,
            is_synthetic_suspected=fake,
            input_samples=len(audio),
            device_used="cpu",
            model_id="hf/wav2vec2-deepfake",
            operating_threshold=0.65,
            operating_threshold_source="unvalidated_heuristic",
            score_is_calibrated=False,
            metadata={},
        )

    def predict_batch(self, batch: torch.Tensor) -> list[DetectorOutput]:
        return [self.predict(row) for row in batch]


def _record(directory: Path, name: str, label: str) -> ManifestRecord:
    audio = _speech_like(5.0)
    audio[:: SR // 2] = 0.5 if label == "spoof" else -0.5  # sample 0 of every window
    path = directory / f"{name}.wav"
    sf.write(path, audio, SR, subtype="PCM_16")
    spoof = label == "spoof"
    return ManifestRecord(
        sample_id=name,
        path=path.name,
        label="spoof" if spoof else "bonafide",
        speaker_id=name,
        source_dataset="unit",
        generator_family="unit-tts" if spoof else None,
        attack_type="TTS" if spoof else "none",
        language="hi",
        original_sample_rate=SR,
        duration=5.0,
        consent_licence_ref="procedural",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_benchmark_reports_false_alarms_and_detection_per_slice(tmp_path: Path) -> None:
    records = [_record(tmp_path, "real", "bonafide"), _record(tmp_path, "fake", "spoof")]
    config = load_config("configs/product.yaml")
    report = run_benchmark(records, _LoudIsFake(), config, base_dir=tmp_path, conditions=("clean",))
    clean = report["conditions"]["clean"]
    assert clean["false_alarm"]["rate"] == 0.0
    assert clean["detection"]["rate"] == 1.0
    assert clean["eer"] == pytest.approx(0.0, abs=1e-9)
    assert clean["slices"]["unit/hi/real"] == {"clips": 1, "decisions": {"low": 1}}
    assert clean["slices"]["unit/hi/fake:unit-tts"] == {"clips": 1, "decisions": {"high": 1}}

    (tmp_path / "real.wav").write_bytes((tmp_path / "fake.wav").read_bytes())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_benchmark(records, _LoudIsFake(), config, base_dir=tmp_path)


def test_benchmark_cli_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = [_record(tmp_path, "real", "bonafide"), _record(tmp_path, "fake", "spoof")]
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(r.model_dump_json() for r in records), encoding="utf-8")
    monkeypatch.setattr(
        "voiceshield.evaluation.robustness.create_detector", lambda config: _LoudIsFake()
    )
    output = tmp_path / "out" / "report.json"
    args = [
        "--config",
        "configs/product.yaml",
        "--manifest",
        str(manifest),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["conditions"]) == {"clean", "phone", "phone_loss5"}
    assert report["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
