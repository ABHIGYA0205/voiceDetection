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
- `--output <path>` (optional): Write deterministic JSON report via a staged commit-point protocol (`NamedTemporaryFile` in destination parent, `flush`, `os.fsync`, `os.replace`, parent-directory `fsync`) and print `Report SHA-256: <sha256>` to stdout. When omitted, the JSON report is printed to stdout and `Report SHA-256: <sha256>` is written to stderr. Do not embed a self-referential report hash inside the JSON payload.
- `--trials-output <path>` (optional): Write deterministic privacy-safe per-trial JSONL diagnostics alongside the report. Every ledger entry includes matching `manifest_sha256`, `config_hash`, `source_commit`, and `checkpoint_sha256`, and the aggregate report records `trials_ledger.sha256` and `trials_ledger.record_count`. Publication rejects any path alias (direct, symlink, or hard link) between `--output`, `--trials-output`, manifest, config, checkpoint, and evaluated audio files before evaluation/writing, stages both files, re-verifies git provenance immediately before commit, commits `--output` then `--trials-output` with backup/rollback if the second replace fails, fsyncs parent directories where supported, and verifies the final committed ledger SHA-256 on disk. Because POSIX `os.replace` operates per file path rather than as a cross-path multi-file kernel syscall, this is a staged commit-point protocol with rollback: any failure replacing `--output` leaves an existing `(report, trials)` pair untouched and cleans up unpublished staged temporary files.
- `--allow-dirty`: Override the fail-closed dirty-worktree check for exploratory runs. Marks `"non_final": true` and records separate deterministic hashes for staged diffs (`staged_diff_sha256`), unstaged diffs (`unstaged_diff_sha256`), sorted raw-byte untracked entries (`untracked_files` containing `path_sha256`, `kind`, and content/symlink-target `sha256`—never raw filenames, file contents, or absolute paths), and combined `working_tree_patch_sha256`. Non-UTF-8 byte filenames are processed losslessly from Git's NUL-delimited byte output (`-z`) without replacement decoding. Without `--allow-dirty`, a dirty working tree exits non-zero before evaluation.

## Snapshot Isolation & Pre-Inference Integrity Checks

- **Manifest & git binding**: Manifest bytes are read once, hashed (`manifest_sha256`), and parsed from a verified private snapshot rather than reopening mutable source bytes. Git provenance is captured at startup (ignoring declared untracked output destinations) and re-checked immediately before commit; any commit or working-tree change during evaluation aborts publication.
- **Per-trial audio snapshots**: Before running inference on any clip, `_snapshot_and_verify_audio` streams one trial at a time into a private temporary snapshot while computing SHA-256, verifies integrity, and runs decoding, file evaluation, short-file evaluation, and streaming replay strictly against that isolated snapshot:

1. Audio file exists and is readable.
2. Exact SHA-256 match with `record.sha256`.
3. Valid WAV/FLAC decoding (`load_audio`) with positive finite duration.
4. Decoded native sample rate equals `record.original_sample_rate`.
5. Decoded duration matches `record.duration` within a conservative ±20 ms (`0.020` s) tolerance.
6. When optional `record.original_channels` is set, decoded channel count equals `record.original_channels`. When omitted (`None`), mono and multi-channel manifests remain backward compatible and decoded `channels` is recorded.

## Privacy and Score-Calibration Boundaries

- **Redaction & opaque identifiers**: Neither the aggregate JSON report nor `--trials-output` JSONL records audio bytes, `record.path`, host filesystem paths, temporary snapshot paths, raw untracked filenames, raw `speaker_id`, raw `source_utterance_id`, or raw `sample_id`. Each trial uses a deterministic non-reversible `trial_ref` derived from `(manifest_sha256, sample_id, sha256)` (`derive_opaque_trial_ref`) so authorized manifest holders can join ledger rows locally without publishing raw identifiers. CLI error messages report stable `[ERR_*]` codes, safe counts/split-pair categories, and opaque `trial_ref` identifiers without leaking host paths or raw IDs.
- **No fabricated certainty on abstentions**: Abstained or non-eligible windows retain `null` scores across both `file_result` and `stream_result`.
- **Uncalibrated scores**: Every raw score entry in the ledger explicitly declares `"score_is_calibrated": false`. Outputs represent advisory uncalibrated acoustic anomaly scores rather than empirically calibrated probabilities or forensic proof.

## Metrics, Abstention Semantics, and Minimum-Evidence Warnings

Every policy summary and slice reports coverage separately per class (`coverage_by_class`: `overall`, `spoof`, `bonafide`) alongside two explicitly separated metric groups:

1. **`operational_alert_metrics` (all labeled trials — alert vs no alert)**:
   - Evaluated over all labeled clips (`spoof_trials`, `bonafide_trials`).
   - Abstained spoof trials count as missed operational alerts (`spoof_missed_alerts`, partitioned into `spoof_covered_no_alert` and `spoof_abstained_no_alert`).
   - Abstained bona fide trials produce no operational alert (`bonafide_abstained_no_alert_clips`), tracked separately from covered bona fide non-alert clips (`bonafide_covered_no_alert_clips`). Abstained bona fide trials are **never** labeled `tn`, authenticated, or correctly classified human speech.
   - Reports operational `spoof_recall`, `bonafide_clip_fpr`, `false_alerts`, `bonafide_audio_hours`, and `false_alerts_per_bonafide_hour`.

2. **`covered_origin_verdict_metrics` (covered origin verdicts only)**:
   - Restricted strictly to trials where `origin_verdict_allowed` was `true` and a `LOW` or `HIGH` origin decision was emitted.
   - `tp`, `fp`, `tn`, and `fn` are computed **only** over these covered trials, with explicit covered class denominators (`covered_spoof_trials`, `covered_bonafide_trials`), `covered_bonafide_audio_hours`, and selective rates (`selective_spoof_recall`, `selective_spoof_miss_rate`, `selective_bonafide_fpr`, `selective_bonafide_low_verdict_rate`). Abstained trials never enter `tn`.

- **95% Wilson score intervals (`wilson_ci_95`)**: Reported for proportions (`spoof_recall`, `bonafide_clip_fpr`, `coverage_rate`, `abstention_rate`, selective covered rates) when denominator `> 0`, avoiding zero-width collapse at `0` and `n` and returning `null` when denominator is `0`.
- **95% Poisson rate interval (`poisson_rate_ci_95`)**: Exact two-sided Garwood interval (`scipy.stats.chi2.ppf`) for `false_alerts_per_bonafide_hour` (reporting event numerator `events`, `exposure_hours`, `rate`, and `[lower, upper]`; returning `null` when exposure hours `<= 0`).
- **Evidence sufficiency (`evidence_sufficiency`)**: Mechanically reports `dev` and `test` class counts, bona fide audio hours, minimum resolvable empirical FPR (`1 / bonafide_trials`), `max_allowed_dev_false_positives` (`floor(dev_bonafide * target_fpr)`), explicit criteria (`criteria`), explicit `status_meaning` / `warnings`, and a mechanical status:
  - `exploratory`: any split/class count `< 30`
  - `limited`: any split/class count `< 100`, genuine audio hours `< 1.0`, or `target_fpr` finer than `1 / dev_bonafide`
  - `sufficient`: means **only** that the documented mechanical sample-support criteria were satisfied; it does **not** imply production validity, broad representativeness, calibrated accuracy, or universal real-world reliability.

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
