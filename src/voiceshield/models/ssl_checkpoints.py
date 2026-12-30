"""Pinned registry, integrity verification, and loading for SSL detector checkpoints.

Registered checkpoints are fetched at an immutable Hub revision and their weights are
SHA-256 verified before deserialization, so an upstream push or a tampered cache cannot
silently change the detector. Weights are never redistributed with VoiceShield.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from voiceshield.models.registry import CheckpointIntegrityError, CheckpointLoadError

WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"


class SSLCheckpointSpec(BaseModel):
    """Immutable identity, integrity, and licence record for one SSL checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(description="Hugging Face Hub repository ID.")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$", description="Pinned Hub commit.")
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    weights_size_bytes: int = Field(gt=0)
    weights_format: Literal["hf_classifier", "antideepfake"]
    local_dir: Path = Field(description="Preferred repository-relative weights directory.")
    license_spdx: str
    commercial_use_permitted: bool
    rights_note: str


GARYSTAFFORD_WAV2VEC2 = SSLCheckpointSpec(
    source="garystafford/wav2vec2-deepfake-voice-detector",
    revision="c66306024a7ede0be291e9c4558b37634782dc4e",
    weights_sha256="905e330265c40a76955911ce86691fb4c8f2ed9c8085f4f046cac1383592a0ac",
    weights_size_bytes=1262859296,
    weights_format="hf_classifier",
    local_dir=Path("models/weights/garystafford-wav2vec2"),
    license_spdx="Apache-2.0",
    commercial_use_permitted=True,
    rights_note="Apache-2.0 checkpoint obtained from the pinned Hugging Face revision.",
)

NII_ANTIDEEPFAKE_MMS_300M = SSLCheckpointSpec(
    source="nii-yamagishilab/mms-300m-anti-deepfake",
    revision="7928e119e09f616b2ce698892e00ca22dbaa40bf",
    weights_sha256="9bd5d9785bf72f91dfca8508651354946c4b307921cb358505e1b94035102224",
    weights_size_bytes=1269622944,
    weights_format="antideepfake",
    local_dir=Path("models/weights/nii-antideepfake-mms-300m"),
    license_spdx="CC-BY-NC-SA-4.0",
    commercial_use_permitted=False,
    rights_note=(
        "CC BY-NC-SA 4.0: non-commercial research and evaluation only. Obtain a separate "
        "licence from the National Institute of Informatics before any product deployment. The "
        "base model, facebook/mms-300m, is CC BY-NC 4.0, so Meta's permission may also be needed."
    ),
)

SSL_CHECKPOINTS: MappingProxyType[str, SSLCheckpointSpec] = MappingProxyType(
    {spec.source: spec for spec in (GARYSTAFFORD_WAV2VEC2, NII_ANTIDEEPFAKE_MMS_300M)}
)


def verify_weights(path: Path, spec: SSLCheckpointSpec) -> str:
    """Return the weights SHA-256, raising if size or digest differs from the registry."""
    size = path.stat().st_size
    if size != spec.weights_size_bytes:
        raise CheckpointIntegrityError(
            f"{spec.source} weights are {size} bytes; expected {spec.weights_size_bytes}. "
            "The download may be incomplete."
        )
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != spec.weights_sha256:
        raise CheckpointIntegrityError(
            f"{spec.source} weights SHA-256 mismatch: expected {spec.weights_sha256}, got {digest}."
        )
    return digest


def resolve_checkpoint_dir(spec: SSLCheckpointSpec, *, local_files_only: bool = False) -> Path:
    """Locate a registered checkpoint locally, or download its pinned revision."""
    if (spec.local_dir / WEIGHTS_FILENAME).is_file():
        return spec.local_dir

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            spec.source,
            revision=spec.revision,
            allow_patterns=[CONFIG_FILENAME, WEIGHTS_FILENAME],
            local_files_only=local_files_only,
        )
    )


_FAIRSEQ_TO_HF = (
    (r"^layer_norm\.", "feature_projection.layer_norm."),
    (r"^post_extract_proj\.", "feature_projection.projection."),
    (r"^mask_emb$", "masked_spec_embed"),
    (r"(conv_layers\.\d+)\.0\.", r"\1.conv."),
    (r"(conv_layers\.\d+)\.2\.1\.", r"\1.layer_norm."),
    (r"pos_conv\.0\.bias$", "pos_conv_embed.conv.bias"),
    (r"pos_conv\.0\.weight_g$", "pos_conv_embed.conv.parametrizations.weight.original0"),
    (r"pos_conv\.0\.weight_v$", "pos_conv_embed.conv.parametrizations.weight.original1"),
    (r"\.self_attn_layer_norm\.", ".layer_norm."),
    (r"\.self_attn\.", ".attention."),
    (r"\.fc1\.", ".feed_forward.intermediate_dense."),
    (r"\.fc2\.", ".feed_forward.output_dense."),
)
_PRETRAINING_ONLY = ("final_proj.", "project_q.", "quantizer.")
_ANTIDEEPFAKE_PREFIX = "m_ssl.model."


def convert_antideepfake_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename AntiDeepfake (fairseq) tensors to `AntiDeepfakeClassifier` parameter names."""
    converted: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key.startswith("proj_fc."):
            converted[key] = tensor
            continue
        if not key.startswith(_ANTIDEEPFAKE_PREFIX):
            raise CheckpointLoadError(f"Unexpected AntiDeepfake tensor: {key}")
        name = key.removeprefix(_ANTIDEEPFAKE_PREFIX)
        if name.startswith(_PRETRAINING_ONLY):
            continue
        for pattern, replacement in _FAIRSEQ_TO_HF:
            name = re.sub(pattern, replacement, name)
        converted[f"encoder.{name}"] = tensor
    return converted


class AntiDeepfakeClassifier(torch.nn.Module):
    """Wav2Vec 2.0 encoder, mean pooling, and one linear layer (output 0=fake, 1=real)."""

    def __init__(self, encoder: torch.nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.proj_fc = torch.nn.Linear(hidden_size, 2)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(waveform).last_hidden_state
        logits: torch.Tensor = self.proj_fc(hidden.mean(dim=1))
        return logits


def _load_antideepfake(directory: Path) -> torch.nn.Module:
    from safetensors.torch import load_file
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    # MMS-300M / XLS-R-300M encoder topology.
    config = Wav2Vec2Config(
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        intermediate_size=4096,
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        conv_bias=True,
        apply_spec_augment=False,
    )
    model = AntiDeepfakeClassifier(Wav2Vec2Model(config), hidden_size=1024)
    state = convert_antideepfake_state_dict(load_file(directory / WEIGHTS_FILENAME))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise CheckpointLoadError(
            "AntiDeepfake weights do not match the expected encoder."
        ) from exc
    return model


def load_registered_checkpoint(
    spec: SSLCheckpointSpec, *, local_files_only: bool = False
) -> tuple[torch.nn.Module, dict[int, str] | None]:
    """Verify and load a registered checkpoint; return the model and its label map."""
    directory = resolve_checkpoint_dir(spec, local_files_only=local_files_only)
    verify_weights(directory / WEIGHTS_FILENAME, spec)
    if spec.weights_format == "antideepfake":
        return _load_antideepfake(directory), {0: "fake", 1: "real"}

    from transformers import AutoModelForAudioClassification

    model: Any = AutoModelForAudioClassification.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True
    )
    return model, getattr(model.config, "id2label", None)
