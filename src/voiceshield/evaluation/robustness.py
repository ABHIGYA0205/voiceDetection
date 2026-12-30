"""Benchmark a configured detector on real and synthetic speech, clean and over the phone.

Each clip runs through the production file pipeline once per channel condition. Results are
reported per source, because pooled accuracy hides failures on one language or generator.

    python -m voiceshield.evaluation.robustness --config configs/product.yaml \
        --manifest clips.jsonl --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voiceshield.config.loader import load_config
from voiceshield.config.schema import VoiceShieldConfig
from voiceshield.data.io import load_manifest
from voiceshield.data.schema import ManifestRecord
from voiceshield.dsp.preprocessor import load_audio
from voiceshield.evaluation.channel import CHANNEL_CONDITIONS, ChannelCondition, simulate_channel
from voiceshield.evaluation.field import wilson_ci_95
from voiceshield.evaluation.metrics import compute_eer_interpolated
from voiceshield.models import create_detector
from voiceshield.models.base import BaseDetector
from voiceshield.pipeline.file_evaluator import evaluate_audio

_SAMPLE_RATE = 16000


def _slice_name(record: ManifestRecord) -> str:
    kind = "real" if record.label == "bonafide" else f"fake:{record.generator_family}"
    return f"{record.source_dataset}/{record.language}/{kind}"


def _rate(successes: int, total: int) -> dict[str, Any]:
    return {"rate": successes / total if total else None, "ci_95": wilson_ci_95(successes, total)}


def _summarize(rows: list[tuple[ManifestRecord, str, float | None]]) -> dict[str, Any]:
    def alerts(label: str) -> dict[str, Any]:
        states = [state for record, state, _ in rows if record.label == label]
        return _rate(states.count("high"), len(states))

    scored = [(record.label == "spoof", score) for record, _, score in rows if score is not None]
    eer = None
    if scored:
        labels = np.array([int(spoof) for spoof, _ in scored])
        eer, _ = compute_eer_interpolated(labels, np.array([score for _, score in scored]))

    slices: dict[str, Counter[str]] = defaultdict(Counter)
    for record, state, _ in rows:
        slices[_slice_name(record)][state] += 1
    return {
        "clips": len(rows),
        "false_alarm": alerts("bonafide"),
        "detection": alerts("spoof"),
        "eer": eer,
        "unscored_clips": len(rows) - len(scored),
        "slices": {
            name: {"clips": counts.total(), "decisions": dict(sorted(counts.items()))}
            for name, counts in sorted(slices.items())
        },
    }


def run_benchmark(
    records: list[ManifestRecord],
    detector: BaseDetector,
    config: VoiceShieldConfig,
    *,
    base_dir: Path,
    conditions: tuple[ChannelCondition, ...] = CHANNEL_CONDITIONS,
    hop_seconds: float | None = None,
) -> dict[str, Any]:
    """Evaluate every record under every channel condition with the production pipeline."""
    rows: dict[str, list[tuple[ManifestRecord, str, float | None]]] = {c: [] for c in conditions}
    for index, record in enumerate(records):
        raw = (base_dir / record.path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record.sha256:
            raise ValueError(f"SHA-256 mismatch for sample {record.sample_id}")
        waveform = load_audio(raw, target_sr=_SAMPLE_RATE).waveform
        for condition in conditions:
            buffer = io.BytesIO()
            sf.write(
                buffer,
                simulate_channel(waveform, _SAMPLE_RATE, condition, seed=index),
                _SAMPLE_RATE,
                format="WAV",
                subtype="PCM_16",
            )
            result = evaluate_audio(
                buffer.getvalue(), detector=detector, config=config, hop_seconds=hop_seconds
            )
            if result.status == "error":
                raise ValueError(f"Evaluation failed for {record.sample_id}: {result.error_code}")
            rows[condition].append(
                (record, result.final_decision_state, result.mean_synthetic_score)
            )

    provenance = detector.provenance.model_dump() if hasattr(detector, "provenance") else None
    return {
        "scope": "Small-sample engineering benchmark; not a certified accuracy claim.",
        "alert_definition": "A clip counts as flagged only when the temporal policy reaches HIGH.",
        "model": provenance,
        "config_hash": config.compute_hash(),
        "hop_seconds": hop_seconds or config.windowing.hop_seconds,
        "conditions": {condition: _summarize(rows[condition]) for condition in conditions},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=None,
        help="Faster exploratory override. Larger hops understate detection on short clips.",
    )
    parser.add_argument(
        "--conditions", nargs="+", choices=CHANNEL_CONDITIONS, default=list(CHANNEL_CONDITIONS)
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    report = run_benchmark(
        load_manifest(args.manifest),
        create_detector(config),
        config,
        base_dir=args.manifest.parent,
        conditions=tuple(args.conditions),
        hop_seconds=args.hop_seconds,
    )
    report["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, summary in report["conditions"].items():
        eer = summary["eer"]
        print(
            f"{name:12} false alarms {summary['false_alarm']['rate']}  "
            f"detection {summary['detection']['rate']}  EER {eer}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
