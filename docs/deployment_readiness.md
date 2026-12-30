# Public Deployment Readiness

What VoiceShield still needs before it is offered to a government body, telecom operator, bank,
or the general public. Written December 2026; items marked *assumption* need confirmation.

## Verdict

VoiceShield is a well-engineered research prototype. It is suitable for a supervised technical
pilot, not for public release. The two blockers are detector accuracy and access to call audio.

## Blockers

| # | Gap | Why it blocks | Done when |
| --- | --- | --- | --- |
| 1 | No accurate detector with product rights | The Apache-2.0 default performs near chance on Indian speech; the accurate NII model is non-commercial, and so is the Meta model it is built on ([comparison](../reports/detector_comparison_2026-12.md), [rights](#model-rights)) | A self-trained model with usable rights meets the targets below |
| 2 | No access to real call audio | A browser hears only the local microphone. Google Play has barred third-party call recording through the Accessibility API since May 2022 | An operator, handset maker, or bank call centre provides an authorised audio path |
| 3 | No representative evaluation | The current benchmark has 269 clips, simulated phone audio, and two real Hindi speakers | Results on consented real calls, held out by speaker and generator |
| 4 | No authentication, TLS, or rate limiting per client | The API is open to anyone who can reach port 8000 | Gateway authentication, TLS, per-client quotas, and an external security audit |

## Model rights

Licences as listed on Hugging Face on 31 December 2026. This is not legal advice.

| Model | Its licence | Base model | Base licence |
| --- | --- | --- | --- |
| `nii-yamagishilab/mms-300m-anti-deepfake` (tested) | CC BY-NC-SA 4.0 | `facebook/mms-300m` | CC BY-NC 4.0 |
| `nii-yamagishilab/xls-r-1b-anti-deepfake` (untested) | CC BY-NC-SA 4.0 | `facebook/wav2vec2-xls-r-1b` | Apache-2.0 |
| `nii-yamagishilab/xls-r-2b-anti-deepfake` (untested) | CC BY-NC-SA 4.0 | `facebook/wav2vec2-xls-r-2b` | Apache-2.0 |

**Chosen route:** train VoiceShield's own detector on `facebook/wav2vec2-xls-r-300m` (Apache-2.0),
using only speech and voice generators whose licences allow product use. The NII model stays a
non-commercial comparison target.

Using an NII model in a product would need permission:

- **MMS-300M:** permission from NII alone may not be enough, because Meta's base model is also
  non-commercial.
- **XLS-R:** the base models allow commercial use, so NII's permission may be sufficient. These
  models are several times larger and may be too slow for live calls.

## Suggested acceptance targets

Set these with the pilot partner before testing, and report confidence intervals.

- False alarms: at most 1 in 1,000 genuine calls. Most calls are genuine, so even 1% would bury
  users in wrong warnings. Showing 0.1% with 95% confidence takes about 3,000 genuine calls with
  no false alarm.
- Detection: at least 90% at that false-alarm rate, over real phone channels.
- Report each language, gender, age group, handset, network codec, and generator separately, and
  fix the worst group rather than the average.

## Improving accuracy

1. **Measure on real calls first.** Collect consented genuine calls and matching cloned calls in
   at least Hindi, English, Tamil, Telugu, and Bengali.
2. **Train with phone channels.** Augment with AMR-NB, AMR-WB, EVS, Opus, G.711, packet loss,
   noise, and RawBoost. In ADD-C, codec compression alone raised average baseline EER by 5.30
   points, and codec and packet-loss augmentation removed almost all of the proposed model's loss.
3. **Favour diverse data over more of the same.** DOSS-Select beat plain dataset pooling while
   using 3% of the data. Prioritise new generators, especially ElevenLabs-class cloning.
4. **Keep a permanently held-out generator set** and re-test every quarter. Detectors decay as
   new generators appear.
5. **Use longer evidence.** Fine-tuned XLS-R-1B improved from 11.86% EER at 4 s to 9.27% at 13 s
   on Deepfake-Eval-2024. Warn early, then refine as the call continues.
6. **Calibrate per channel** once real data exists; do not reuse a threshold across domains.

## Do not rely on voice detection alone

Many scam calls use a real human voice, which this product cannot flag. Published guidance treats
deepfake detectors as triage tools within layered defences. Pair the score with:

- call-back on a known number and a family code word;
- number reputation and caller-ID signals from the operator;
- on-device detection of scam *content*, such as OTP requests or "digital arrest" threats;
- a direct path to report the call.

A LOW result must never be shown as "safe" or "human".

## Privacy and law (India, *assumption*)

- The DPDP Rules were notified in November 2025, with most duties phased in over 18 months.
  Obtain legal advice on consent, notice, and retention for voice data.
- Get advice on analysing the other caller's voice without their consent.
- Prefer on-device inference so audio never leaves the phone. The 315M-parameter model needs
  distillation or quantisation first.

## Realistic route to a government pilot

1. Train a detector from a permissively licensed base model ([model rights](#model-rights)).
2. Partner with one bank call centre or operator for a consented pilot of about 3,000 calls.
3. Have an academic lab repeat the evaluation. IIT Kharagpur is already funded by the IndiaAI
   Mission for a real-time voice deepfake detection system, so approach it as a partner.
4. Complete an independent security audit and a data-protection impact assessment.
5. Approach the IndiaAI Mission, the Department of Telecommunications, and I4C with the pilot
   evidence. Confirm each body's current submission process directly.

## Sources

- Ge et al., *Post-training for Deepfake Speech Detection*, [arXiv:2506.21090](https://arxiv.org/abs/2506.21090)
- *Benchmarking Audio Deepfake Detection Robustness in Real-world Communication Scenarios* (ADD-C), [arXiv:2504.12423](https://arxiv.org/abs/2504.12423)
- Huang et al., *A Data-Centric Approach to Generalizable Speech Deepfake Detection* (DOSS), [arXiv:2512.18210](https://arxiv.org/abs/2512.18210)
- Chandra et al., *Deepfake-Eval-2024*, [arXiv:2503.02857](https://arxiv.org/abs/2503.02857)
- *Why Speech Deepfake Detectors Won't Generalize*, [arXiv:2509.20405](https://arxiv.org/abs/2509.20405)
- *IndieFake Dataset*, [arXiv:2506.19014](https://arxiv.org/abs/2506.19014)
- [Google Play call-recording policy (The Register)](https://www.theregister.com/2022/04/22/google_banning_thirdparty_callrecording_apps/)
- [IndiaAI Safe and Trusted AI selections (PIB)](https://pib.gov.in/PressReleasePage.aspx?PRID=2175698)
- [DPDP Rules notification (YourStory)](https://yourstory.com/2025/11/digital-personal-data-protection-dpdp-rules-2025-rollout-over-18-months)
