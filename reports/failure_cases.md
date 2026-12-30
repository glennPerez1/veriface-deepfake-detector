# Failure Cases

Generated automatically by `scripts/evaluate.py` from real saved scores on the 108-image benchmark.

> **Disclosure:** The 108-image benchmark set (27 Celeb-DF real, 27 Celeb-DF face swaps, 27 OpenFakeTiny real, 27 OpenFakeTiny AI-generated) was evaluated more than once: (1) once on base buildborderless/CommunityForensics-DeepfakeDet-ViT, (2) once on the fine-tuned checkpoint for before-vs-after comparison using validation-only thresholds, and (3) once via the live private Hugging Face repo to record per-image three-verdict counts without re-tuning. No thresholds or hyperparameters were tuned on this set, but repeated evaluation increases optimism risk relative to a single untouched blind test.

No benchmark face images are committed to the repository. Each row below cites real saved metadata, base vs fine-tuned model scores, and observed visual characteristics explaining the likely reason for the error or uncertainty.

Thresholds used (validation-only): `REAL_MAX = 0.05`, `FAKE_MIN = 0.90`, binary comparison threshold = `0.86`.

| ID | File | Truth | Subtype / Generator | Resolution | Base Score | Fine-Tuned Score | Verdict | Category |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | `new_cd_real_003.jpg` | Real | `celebdf_real` / `real_video` | 224x224 | 0.0003 | 0.9178 | Likely AI-Manipulated | Strict False Positive (real scored as Likely AI-Manipulated) |
| F2 | `new_of_aigen_028.jpg` | Fake | `openfake_aigen` / `sd-3.5` | 1024x1024 | 0.0023 | 0.0309 | Likely Real | Strict False Negative (AI-generated scored as Likely Real) |
| F3 | `new_of_real_033.jpg` | Real | `openfake_real` / `laion` | 1064x1800 | 0.0239 | 0.7956 | Inconclusive | High-Scoring Inconclusive Real (false alarm risk) |
| F4 | `new_cd_real_016.jpg` | Real | `celebdf_real` / `real_video` | 224x224 | 0.0027 | 0.7130 | Inconclusive | High-Scoring Inconclusive Real (false alarm risk) |
| F5 | `new_of_aigen_023.jpg` | Fake | `openfake_aigen` / `flux.2-klein-4b` | 1024x1024 | 0.0002 | 0.0932 | Inconclusive | Low-Scoring Inconclusive AI Face (missed confident flag) |
| F6 | `new_of_aigen_025.jpg` | Fake | `openfake_aigen` / `flux.1-schnell` | 1024x1024 | 0.0157 | 0.2490 | Inconclusive | Low-Scoring Inconclusive AI Face (missed confident flag) |
| F7 | `new_cd_swap_018.jpg` | Fake | `celebdf_faceswap` / `celebdf_face_swap` | 224x224 | 0.0003 | 0.6035 | Inconclusive | Low-Scoring Inconclusive Face Swap (still below FAKE_MIN) |
| F8 | `new_cd_swap_001.jpg` | Fake | `celebdf_faceswap` / `celebdf_face_swap` | 224x224 | 0.0003 | 0.6038 | Inconclusive | Low-Scoring Inconclusive Face Swap (still below FAKE_MIN) |

## Detailed Notes

### F1 — `new_cd_real_003.jpg` (Strict False Positive (real scored as Likely AI-Manipulated))
- **Source:** `thenewsupercell/with_id_celeb-df-image-dataset` (`00003.mp4`, generator: `real_video`)
- **Image / Detection:** `224x224`, MediaPipe detector confidence `0.9419`
- **Scores:** Base `0.0003` -> Fine-Tuned `0.9178` (**Likely AI-Manipulated**)
- **Likely reason:** Low-resolution 224x224 video frame with visible compression/interlacing striping, dim dark background, and harsh flash-like lighting on skin; these artifacts resemble face-swap blending seams after fine-tuning on Celeb-DF frames.

### F2 — `new_of_aigen_028.jpg` (Strict False Negative (AI-generated scored as Likely Real))
- **Source:** `ComplexDataLab/OpenFakeTiny` (`train:442`, generator: `sd-3.5`)
- **Image / Detection:** `1024x1024`, MediaPipe detector confidence `0.9269`
- **Scores:** Base `0.0023` -> Fine-Tuned `0.0309` (**Likely Real**)
- **Likely reason:** Photorealistic TV news broadcast frame (1024x1024, sd-3.5) with natural studio lighting and crisp overlay text, closely matching authentic broadcast/interview photos seen in real web datasets.

### F3 — `new_of_real_033.jpg` (High-Scoring Inconclusive Real (false alarm risk))
- **Source:** `ComplexDataLab/OpenFakeTiny` (`train:691`, generator: `laion`)
- **Image / Detection:** `1064x1800`, MediaPipe detector confidence `0.979`
- **Scores:** Base `0.0239` -> Fine-Tuned `0.7956` (**Inconclusive**)
- **Likely reason:** Full-body studio fashion portrait (1064x1800, laion) with heavily smoothed/airbrushed studio lighting and a small face; CommunityForensics applies shortest_edge=440 + center_crop=384 to the full image, focusing mainly on torso/dress rather than close-up facial detail.

### F4 — `new_cd_real_016.jpg` (High-Scoring Inconclusive Real (false alarm risk))
- **Source:** `thenewsupercell/with_id_celeb-df-image-dataset` (`00150.mp4`, generator: `real_video`)
- **Image / Detection:** `224x224`, MediaPipe detector confidence `0.901`
- **Scores:** Base `0.0027` -> Fine-Tuned `0.7130` (**Inconclusive**)
- **Likely reason:** Low-resolution 224x224 off-angle profile video frame with motion blur and soft jaw/cheek boundaries that mimic face-swap blending blur.

### F5 — `new_of_aigen_023.jpg` (Low-Scoring Inconclusive AI Face (missed confident flag))
- **Source:** `ComplexDataLab/OpenFakeTiny` (`train:409`, generator: `flux.2-klein-4b`)
- **Image / Detection:** `1024x1024`, MediaPipe detector confidence `0.9669`
- **Scores:** Base `0.0002` -> Fine-Tuned `0.0932` (**Inconclusive**)
- **Likely reason:** Photorealistic street portrait (1024x1024, flux.2-klein-4b) with natural bokeh, realistic skin pores, and crisp clothing patterns from a newer generator underrepresented in older training data.

### F6 — `new_of_aigen_025.jpg` (Low-Scoring Inconclusive AI Face (missed confident flag))
- **Source:** `ComplexDataLab/OpenFakeTiny` (`train:418`, generator: `flux.1-schnell`)
- **Image / Detection:** `1024x1024`, MediaPipe detector confidence `0.9472`
- **Scores:** Base `0.0157` -> Fine-Tuned `0.2490` (**Inconclusive**)
- **Likely reason:** Crowded outdoor photojournalism-style scene (1024x1024, flux.1-schnell) where the main face is small amidst flags, signs, and bystanders, diluting facial synthesis cues under full-image center cropping.

### F7 — `new_cd_swap_018.jpg` (Low-Scoring Inconclusive Face Swap (still below FAKE_MIN))
- **Source:** `thenewsupercell/with_id_celeb-df-image-dataset` (`00039_id00773_2j3lUETJ57I.mp4`, generator: `celebdf_face_swap`)
- **Image / Detection:** `224x224`, MediaPipe detector confidence `0.8823`
- **Scores:** Base `0.0003` -> Fine-Tuned `0.6035` (**Inconclusive**)
- **Likely reason:** Low-resolution 224x224 frame with horizontal background striping and slight motion blur obscuring swap boundaries. Improved substantially over the near-zero base score, yet remained below the 0.90 strict verdict cut-off.

### F8 — `new_cd_swap_001.jpg` (Low-Scoring Inconclusive Face Swap (still below FAKE_MIN))
- **Source:** `thenewsupercell/with_id_celeb-df-image-dataset` (`00044_id01528_SBAS9Kcb8QY.mp4`, generator: `celebdf_face_swap`)
- **Image / Detection:** `224x224`, MediaPipe detector confidence `0.9113`
- **Scores:** Base `0.0003` -> Fine-Tuned `0.6038` (**Inconclusive**)
- **Likely reason:** Dim, low-contrast 224x224 video frame with heavy side shadow across the nose and cheek, masking blending artifacts. Improved dramatically over the base model, yet remained in Inconclusive.
