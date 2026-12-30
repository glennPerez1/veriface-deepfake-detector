# Accuracy Notes

Generated automatically by `scripts/evaluate.py` from real saved evaluation outputs. No figures were typed manually or re-tuned on test data.

> **Repeated-Evaluation Disclosure:** The 108-image benchmark set (27 Celeb-DF real, 27 Celeb-DF face swaps, 27 OpenFakeTiny real, 27 OpenFakeTiny AI-generated) was evaluated more than once: (1) once on base buildborderless/CommunityForensics-DeepfakeDet-ViT, (2) once on the fine-tuned checkpoint for before-vs-after comparison using validation-only thresholds, and (3) once via the live private Hugging Face repo to record per-image three-verdict counts without re-tuning. No thresholds or hyperparameters were tuned on this set, but repeated evaluation increases optimism risk relative to a single untouched blind test.

## 1. Validation Split (Threshold Selection Only)

- Fine-tuned run: `train_count = 998`, `val_count = 262` (balanced real / face swap / AI-generated; grouped by video and identity).
- Validation-selected thresholds (`max_val_fpr_constraint = 0.05`): `binary_threshold = 0.86`, `REAL_MAX = 0.05`, `FAKE_MIN = 0.9`.

| Subset | ROC-AUC | Binary FPR | Binary Recall | Precision | F1 | TP / FP / TN / FN |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 0.9432 | 0.0469 | 0.8209 | 0.9483 | 0.8800 | 110 / 6 / 122 / 24 |
| Face Swaps | 0.9868 | 0.0000 | 0.9014 | 1.0000 | 0.9481 | 64 / 0 / 65 / 7 |
| AI Faces | 0.9080 | 0.0952 | 0.7302 | 0.8846 | 0.8000 | 46 / 6 / 57 / 17 |

## 2. Before vs After Fine-Tuning (108-Image Benchmark — Repeated Evaluation)

- Base model: `buildborderless/CommunityForensics-DeepfakeDet-ViT` (evaluated at threshold `0.50`).
- Fine-tuned default: `Glenn115/veriface-community-forensics-finetuned` (evaluated at validation-selected threshold `0.86`).
- Note: base ROC-AUCs are recomputed from 6-decimal saved `fake_prob_sigmoid` scores (`0.8318` overall, `0.7483` face swaps); full-precision unrounded scores during the original run recorded `0.8320` and `0.7490` (minor near-zero rounding ties).

| Subset | Metric | Base (@0.50) | Fine-Tuned (@0.86) |
| --- | --- | --- | --- |
| Overall (n=108) | ROC-AUC | 0.8318 | 0.9678 |
| Overall (n=108) | FPR | 0.0000 | 0.0185 |
| Overall (n=108) | Recall | 0.3148 | 0.7037 |
| Overall (n=108) | F1 | 0.4789 | 0.8172 |
| Overall (n=108) | TP/FP/TN/FN | 17/0/54/37 | 38/1/53/16 |
| Face Swaps (n=54) | ROC-AUC | 0.7483 | 0.9712 |
| Face Swaps (n=54) | FPR | 0.0000 | 0.0370 |
| Face Swaps (n=54) | Recall | 0.0000 | 0.6296 |
| Face Swaps (n=54) | F1 | 0.0000 | 0.7556 |
| Face Swaps (n=54) | TP/FP/TN/FN | 0/0/27/27 | 17/1/26/10 |
| AI Faces (n=54) | ROC-AUC | 0.9479 | 0.9808 |
| AI Faces (n=54) | FPR | 0.0000 | 0.0000 |
| AI Faces (n=54) | Recall | 0.6296 | 0.7778 |
| AI Faces (n=54) | F1 | 0.7727 | 0.8750 |
| AI Faces (n=54) | TP/FP/TN/FN | 17/0/27/10 | 21/0/27/6 |

## 3. Three-Verdict Counts (REAL_MAX=0.05, FAKE_MIN=0.90)

| Subset | Actual | Likely Real | Inconclusive | Likely AI-Manipulated | Strict Rate |
| --- | --- | --- | --- | --- | --- |
| Overall | Real (54) | 36 | 17 | 1 | Strict FPR: 0.0185 |
| Overall | Fake (54) | 1 | 17 | 36 | Strict Recall: 0.6667, FNR: 0.0185 |
| Face Swaps | Real (27) | 14 | 12 | 1 | Strict FPR: 0.0370 |
| Face Swaps | Fake (27) | 0 | 11 | 16 | Strict Recall: 0.5926, FNR: 0.0000 |
| AI Faces | Real (27) | 22 | 5 | 0 | Strict FPR: 0.0000 |
| AI Faces | Fake (27) | 1 | 6 | 20 | Strict Recall: 0.7407, FNR: 0.0370 |

## 4. Initial 4-Model Baseline Check (Historical Context)

- 120 eye-audited images (`60` tuning / `60` test once). Tuning winner: `dima806/deepfake_vs_real_image_detection` at margin `0.5` (tuning AUC `0.6333`, threshold `0.13`).
- One-time 60-image test result: AUC `0.5767` (Celeb-DF `0.5511`, OpenFakeTiny `0.6400`), FPR `0.5333`, Recall `0.7333`, F1 `0.6471`.

## 5. Video Scoring Comparisons (Full Frame vs Face Crop & Aggregation)

### Phase 5 Check

Phase 5 check on 2 untouched Celeb-DF validation face-swap crops (5 frames, 224x224) and 2 independent Intel IoT DevKit horizontal real clips (16 frames, 768x432).

| Mode | File | Truth | Tracked | Mean | Median | Top-K | Verdict (Median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | `celebdf_val_swap_0.mp4` | FAKE | 5 | 0.9976 | 0.9978 | 0.9989 | Likely AI-Manipulated |
| `full` | `celebdf_val_swap_1.mp4` | FAKE | 5 | 0.8688 | 0.9387 | 0.9844 | Likely AI-Manipulated |
| `full` | `intel_two_people_12s.mp4` | REAL | 16 | 0.1026 | 0.0470 | 0.2479 | Likely Real |
| `full` | `intel_female_12s.mp4` | REAL | 16 | 0.0185 | 0.0153 | 0.0342 | Likely Real |
| `crop_m0.25` | `celebdf_val_swap_0.mp4` | FAKE | 5 | 0.9961 | 0.9961 | 0.9982 | Likely AI-Manipulated |
| `crop_m0.25` | `celebdf_val_swap_1.mp4` | FAKE | 5 | 0.9046 | 0.9472 | 0.9878 | Likely AI-Manipulated |
| `crop_m0.25` | `intel_two_people_12s.mp4` | REAL | 16 | 0.7028 | 0.8364 | 0.9721 | Inconclusive |
| `crop_m0.25` | `intel_female_12s.mp4` | REAL | 16 | 0.6064 | 0.5977 | 0.9599 | Inconclusive |
| `crop_m0.50` | `celebdf_val_swap_0.mp4` | FAKE | 5 | 0.9976 | 0.9975 | 0.9990 | Likely AI-Manipulated |
| `crop_m0.50` | `celebdf_val_swap_1.mp4` | FAKE | 5 | 0.8780 | 0.9496 | 0.9844 | Likely AI-Manipulated |
| `crop_m0.50` | `intel_two_people_12s.mp4` | REAL | 16 | 0.3547 | 0.3574 | 0.6231 | Inconclusive |
| `crop_m0.50` | `intel_female_12s.mp4` | REAL | 16 | 0.3744 | 0.2674 | 0.7637 | Inconclusive |

### Phase 6 Full-Frame Smartphone Check (UniDataPro/deepfake-videos-dataset (public sample, license: cc-by-nc-nd-4.0))

Completely outside Celeb-DF and OpenFake training sets. Small sample (5 real + 5 smartphone face-swap videos). Pairs 3-5 have resolution and/or watermark confounds; Pairs 1-2 are same-resolution and watermark-matched.

| Mode | Aggregation | ROC-AUC | Mean Score (Real) | Mean Score (Fake) | Real Verdicts (R/I/M) | Fake Verdicts (R/I/M) |
| --- | --- | --- | --- | --- | --- | --- |
| `full` | `mean` | 0.9600 | 0.0256 | 0.3108 | 4/1/0 | 0/5/0 |
| `full` | `median` | 1.0000 | 0.0074 | 0.2810 | 5/0/0 | 0/5/0 |
| `full` | `top_k` | 0.9600 | 0.0739 | 0.5444 | 4/1/0 | 0/4/1 |
| `crop_m0.25` | `mean` | 1.0000 | 0.0201 | 0.4175 | 4/1/0 | 0/5/0 |
| `crop_m0.25` | `median` | 1.0000 | 0.0065 | 0.4016 | 5/0/0 | 0/5/0 |
| `crop_m0.25` | `top_k` | 1.0000 | 0.0558 | 0.7389 | 3/2/0 | 0/4/1 |
| `crop_m0.50` | `mean` | 1.0000 | 0.0213 | 0.4184 | 4/1/0 | 0/5/0 |
| `crop_m0.50` | `median` | 1.0000 | 0.0076 | 0.3689 | 5/0/0 | 0/5/0 |
| `crop_m0.50` | `top_k` | 1.0000 | 0.0593 | 0.7169 | 4/1/0 | 0/3/2 |

## 6. Limitations & Licensing Notes

- Small image benchmark (n=108: 54 real, 54 fake) drawn from the same two source datasets (Celeb-DF and OpenFakeTiny) used for fine-tuning, even though video IDs, identities, and image hashes were strictly excluded.
- The 108-image benchmark was evaluated more than once across base, fine-tuned comparison, and live-repo three-verdict passes; treat scores as directional screening evidence rather than a fresh blind test.
- Real-world generalization to your own smartphone photos, WhatsApp/social-media recompressed clips, heavy motion blur, extreme lighting, and newer unseen deepfake/AI generators has not been measured at scale.
- In the Phase 6 smartphone video check (UniDataPro, n=10 clips), all 5 smartphone face swaps were Inconclusive (median scores 0.070–0.804) rather than crossing FAKE_MIN=0.90, and Pairs 3–5 contain resolution and/or 'Magic Hour' watermark confounds.
- In a manual test, a real photo edited with Gemini (background, lighting, hairstyle) scored 0.4% and was missed (rated Likely Real). Generative photo edits that preserve natural facial texture can bypass the current classifier.
- High-sensitivity three-verdict bands (REAL_MAX=0.05, FAKE_MIN=0.90) reduce confident false positives and false negatives, but route 31.5% of the 108-image set (42.6% of face swaps) to Inconclusive.
- Full-frame video scoring (score_mode='full') feeds the entire RGB frame to the classifier, so in multi-person clips the score reflects all visible people rather than isolating only the tracked face crop.
- The fine-tuned default model (Glenn115/veriface-community-forensics-finetuned) is hosted privately because upstream training datasets carry non-commercial / restricted terms (OpenFake: CC-BY-NC-4.0; Celeb-DF: gated research terms). Do not redistribute weights publicly or deploy commercially.
- VeriFace is a screening aid only, not forensic proof. Always corroborate results with source metadata, reverse search, and human judgment.
