# Controlled Field Evaluation Protocol

`voiceshield.evaluation.field` replays a labeled field manifest through both the offline file evaluator and the 20 ms streaming core (`StreamingSession` with synchronous per-window inference) using shared pre-inference integrity checks and deterministic reporting.

## Usage

Run on a clean git working tree:

```bash
uv run python -m voiceshield.evaluation.field \
  --manifest path/to/manifest.jsonl \
  --target-fpr 0.01 \
  --output reports/field_report.json \
  --trials-output reports/field_trials.jsonl
```

### CLI Options

- `--manifest <path>` (required): CSV or JSONL manifest conforming to `ManifestRecord`. Must contain both `bonafide` and `spoof` trials in `dev` and `test`, explicit splits (`train`/`dev`/`test`), non-empty `consent_licence_ref`, and zero speaker/utterance/checksum leakage across splits.
- `--config <path>` (optional): VoiceShield YAML configuration.
- `--target-fpr <float>` (default `0.01`): Maximum candidate bona fide clip FPR cap on `dev`.
- `--output <path>` (optional): Atomically write deterministic JSON report (temp file in destination parent, `flush`, `fsync`, `os.replace`) and print `Report SHA-256: <sha256>` to stdout. When omitted, the JSON report is printed to stdout and `Report SHA-256: <sha256>` is written to stderr. Do not embed a self-referential report hash inside the JSON payload.
- `--trials-output <path>` (optional): Atomically write deterministic per-trial JSONL diagnostics (`_write_trials_ledger`).
- `--allow-dirty`: Override the fail-closed dirty-worktree check for exploratory runs. Marks `"non_final": true` and records a deterministic `"working_tree_patch_sha256"` covering tracked diffs against `HEAD` and sorted untracked files. Without `--allow-dirty`, a dirty working tree exits non-zero before evaluation.

## Pre-Inference Integrity Checks

Before running model inference on any clip, `_verify_trial_audio` enforces fail-closed integrity and stops evaluation cleanly (identifying `sample_id` without exposing filesystem paths):

1. Audio file exists and is readable.
2. Exact SHA-256 match with `record.sha256`.
3. Valid WAV/FLAC decoding (`load_audio`) with positive finite duration.
4. Decoded native sample rate equals `record.original_sample_rate`.
5. Decoded duration matches `record.duration` within a conservative ±20 ms (`0.020` s) tolerance.
6. When optional `record.original_channels` is set, decoded channel count equals `record.original_channels`. When omitted (`None`), mono and multi-channel manifests remain backward compatible and decoded `channels` is recorded.

## Privacy and Score-Calibration Boundaries

- **Redaction guarantees**: Neither the aggregate JSON report nor `--trials-output` JSONL records audio bytes, `record.path`, absolute host filesystem paths, raw `speaker_id`, or raw `source_utterance_id`. Runtime error messages likewise avoid leaking filesystem paths.
- **No fabricated certainty on abstentions**: Abstained or non-eligible windows retain `null` scores across both `file_result` and `stream_result`.
- **Uncalibrated scores**: Every raw score entry in the ledger explicitly declares `"score_is_calibrated": false`. Outputs represent advisory uncalibrated acoustic anomaly scores rather than empirically calibrated probabilities or forensic proof.

## Metrics, Uncertainty Intervals, and Minimum-Evidence Warnings

All labeled clips in the group (including abstained clips) remain in denominators:

- **Confusion counts**: Every policy summary and slice reports `tp`, `fp`, `tn`, `fn`, `detected_spoof`, `missed_spoof`, `genuine_false_positive`, `genuine_non_alert`, `covered`, `abstentions`, and explicit `denominators`.
- **95% Wilson score intervals (`wilson_ci_95`)**: Reported for `spoof_recall`, `bonafide_clip_fpr`, and `abstention_rate` when denominator `> 0`, avoiding zero-width interval collapse at `0` and `n`.
- **95% Poisson rate interval (`poisson_rate_ci_95`)**: Exact two-sided Garwood interval (`scipy.stats.chi2.ppf`) for `false_alerts_per_bonafide_hour`, reporting event numerator (`events`), `exposure_hours`, `rate`, and `[lower, upper]`.
- **Evidence sufficiency (`evidence_sufficiency`)**: Mechanically reports `dev` and `test` class counts, bona fide audio hours, minimum resolvable empirical FPR (`1 / bonafide_trials`), `max_allowed_dev_false_positives` (`floor(dev_bonafide * target_fpr)`), and a mechanical status:
  - `exploratory`: any split/class count `< 30`
  - `limited`: any split/class count `< 100`, genuine audio hours `< 1.0`, or `target_fpr` finer than `1 / dev_bonafide`
  - `sufficient`: all minimum-evidence thresholds satisfied (still advisory and dataset-specific).

## Evaluated Slices

Every policy reports `test_slices` across:

- `generator`, `codec`, `language`, `duration`, `source_dataset`, `replay_condition`
- `accent_locale` (`"unknown"` when null or blank)
- `reliability`: deterministic clip-level category (`reliable`, `limited`, or `insufficient`) derived from the path's evaluated window reliability counts
- `quality_status`: modal window `quality_status` (tie-broken toward higher-severity degradation; pre-normalization waveform quality fallback when 0 windows exist)

Small or single-class slices are never omitted; instead they carry `"limited_evidence": true` and `limited_evidence_reasons` whenever `trials < 30`, `spoof_trials < 10`, or `bonafide_trials < 10`.

## Governance and Interpretation Scope

- **Advisory & dataset-specific**: Field evaluation measurements characterize acoustic detector behavior on the supplied corpus under the recorded software/hardware provenance (`git`, `environment`, `checkpoint`, `config_hash`). They are not clinical, legal, identity, or production release claims.
- **Dev-only threshold fitting**: Candidate policy thresholds (`file_top_2`, `file_top_2_with_short_files`, `stream_unsmoothed_2_of_3`) are fitted strictly on `dev` bona fide clips. Keep `test` completely untouched until final confirmatory evaluation; do not iterate thresholds or hyperparameters against `test` results.
