# Noise and Fuzzy-Recording Reliability Gate

## Purpose

VoiceShield must not turn obvious non-speech interference into a HIGH synthetic-speech advisory merely because an energy detector considers the signal active or the acoustic model emits a high raw score.

This stage adds a conservative pre-inference reliability gate for deterministic, obvious interference. It applies identically to uploaded files and live streams. Audio quality remains a separate reliability signal; noise, clipping, tones, or impulses are not evidence that audio is human or synthetic.

## What changed

The untouched canonical waveform now receives these additional diagnostics:

- normalized spectral entropy;
- spectral flatness;
- spectral centroid;
- zero-crossing rate;
- 20 ms frame-RMS variability;
- crest factor;
- noise-like, tonal-interference, and impulse-interference flags.

A window is marked `limited` and is not passed to the detector when conservative combinations identify:

- stationary high-entropy broadband or band-limited noise;
- stationary extreme low-frequency hum;
- stationary extreme high-frequency tonal interference; or
- impulse-dominated interference.

The model score and raw logits remain null for an abstained window. The temporal score history is not updated. A file containing any limited-reliability window cannot aggregate to LOW or HIGH; its primary result is `limited_reliability` / `uncertain`.

## Frozen heuristic thresholds

| Gate | Value |
| --- | ---: |
| Analysis frame | 20 ms |
| Noise spectral-entropy minimum | 0.84 |
| Noise frame-RMS variability maximum | 0.30 |
| Impulsive crest-factor minimum | 12.0 |
| Low-frequency zero-crossing maximum | 0.008 |
| Low-frequency entropy maximum | 0.60 |
| High-frequency zero-crossing minimum | 0.35 |
| High-frequency tonal entropy maximum | 0.40 |
| Minimum RMS for interference gates | 0.01 |

These values are deterministic conservative engineering thresholds, not empirically calibrated operating points. They must not be presented as universal speech/noise separators.

## Procedural audit set

`tests/test_noise_robustness.py` generates all signals mathematically with fixed random seeds:

- white noise;
- pink-shaped noise;
- telephone-band noise;
- a noise-dominated fuzzy tonal mixture;
- 50 Hz hum;
- 4 kHz buzz;
- an impulse train; and
- a legacy-compatible clean control.

An adversarial spy detector returns a raw synthetic score of 0.999 whenever invoked. The tests prove that every interference fixture is stopped before model inference, emits no score or logits, and cannot produce HIGH. They also prove file/live parity, deterministic serialization, mixed-file fail-closed aggregation, reason ordering, and strict invalid-metric handling.

Run the focused audit with:

```bash
make test-noise-robustness
```

## Boundaries and limitations

This hardening closes a specific known path: obvious energetic noise and interference passing the energy-only VAD and reaching the model. It does not establish accuracy on natural speech, every microphone defect, every codec, every language, every noise type, or every signal-to-noise ratio.

In particular:

- the energy VAD remains a replaceable heuristic rather than a validated speech recognizer;
- mixed speech and moderate non-stationary noise may remain eligible;
- these procedural tests do not estimate false-positive or false-negative rates;
- no external corpus, user recording, checkpoint, or model output was used to tune the thresholds;
- real-checkpoint and rights-approved corpus evaluation remain necessary before calibration or threshold freezing; and
- degraded audio must never be labelled human simply because the system abstains from a synthetic-origin verdict.

The change reduces a known false-HIGH failure mode without promising perfect classification or universal robustness.
