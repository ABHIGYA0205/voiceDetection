# Detector Comparison, December 2026

Both detectors were run through the production file pipeline on identical clips at product
settings (3.0 s window, 0.5 s hop, HIGH at 0.65 with 2-of-3 confirmation).

**Small engineering benchmark, not a certified accuracy claim.** Read the limitations.

## Result

| Detector | Channel | Real speech flagged HIGH | Fakes flagged HIGH | EER |
| --- | --- | ---: | ---: | ---: |
| garystafford Wav2Vec2 (`configs/product.yaml`) | clean | 35.4% (34/96) | 41.0% (71/173) | 45.9% |
| garystafford Wav2Vec2 | phone | 5.2% (5/96) | 5.2% (9/173) | 52.6% |
| NII AntiDeepfake MMS-300M (`configs/antideepfake.yaml`) | clean | **1.0%** (1/96) | **86.7%** (150/173) | **4.1%** |
| NII AntiDeepfake MMS-300M | phone | **0.0%** (0/96) | **71.1%** (123/173) | **6.3%** |

95% Wilson intervals and every slice are in [product.json](detector_comparison_2026-12/product.json)
and [antideepfake.json](detector_comparison_2026-12/antideepfake.json). Zero false alarms in 96
clips still allows a true rate of up to 3.8%.

## Where each detector fails (clips flagged HIGH)

| Slice | garystafford clean | garystafford phone | AntiDeepfake clean | AntiDeepfake phone |
| --- | ---: | ---: | ---: | ---: |
| Real Hindi (IndicTTS) | 26/32 | 3/32 | 1/32 | 0/32 |
| Real English (LibriSpeech) | 8/32 | 2/32 | 0/32 | 0/32 |
| Real English (garystafford set) | 0/32 | 0/32 | 0/32 | 0/32 |
| Cloned Hindi (XTTS v2) | 3/32 | 0/32 | 32/32 | 26/32 |
| Cloned Tamil (XTTS v2) | 11/32 | 0/32 | 31/32 | 27/32 |
| Cloned Bengali (XTTS v2) | 20/32 | 2/32 | 32/32 | 29/32 |
| Cloned Telugu (XTTS v2) | 8/32 | 1/32 | 32/32 | 31/32 |
| ElevenLabs English | 4/7 | 1/7 | 2/7 | 1/7 |
| Five other commercial/open TTS, English | 25/38 | 5/38 | 21/38 | 9/38 |

The garystafford model was fine-tuned on the garystafford set, so its results there are optimistic.
**AntiDeepfake is still weak on ElevenLabs-class English voices**, a likely choice for scammers.

## Other models

A window-level comparison (one 3 s window per clip, 350 clips per channel, no temporal policy) also covered:

| Detector | EER clean | EER phone |
| --- | ---: | ---: |
| NII AntiDeepfake MMS-300M | 4.9% | 7.4% |
| Gustking wav2vec2-large-xlsr | 36.6% | 40.8% |
| garystafford Wav2Vec2 | 45.1% | 46.3% |
| AASIST-L (`configs/default.yaml`) | 54.3% | 48.3% |

AASIST-L reproduces 0.99% EER on ASVspoof 2019 LA, yet flagged 82-100% of real clips in each
clean source here.

## Limitations

- **Possible training overlap.** AntiDeepfake was trained on LibriTTS, which derives from the same
  LibriVox recordings as LibriSpeech, and on MLAAD, a multilingual TTS corpus. Its English
  false-alarm and XTTS results may be optimistic. IndicTTS, IndicSynth, and the garystafford set
  are not in its published training list.
- **Few speakers.** Real Hindi speech is two studio speakers; LibriSpeech contributes ten.
- **Confounded domains.** Real and cloned Indian speech come from different corpora, so recording
  conditions may help or hurt separation.
- **Simulated phone channel.** 300-3400 Hz, 8 kHz, A-law. No AMR, EVS, handset, or real call audio.
- In-The-Wild was planned but could not be fetched, so it was not tested.

## Reproduce

Clips are not redistributed. Build a `ManifestRecord` JSONL with audio paths relative to it, then:

```bash
uv run python -m voiceshield.evaluation.robustness \
  --config configs/antideepfake.yaml --manifest clips.jsonl --output report.json
```

Sources: `openslr/librispeech_asr`, `SPRINGLab/IndicTTS-Hindi`, `vdivyasharma/IndicSynth`
(CC BY-NC 4.0), and `garystafford/deepfake-audio-detection`, sampled at random from Hugging Face
and used for evaluation only.
