# VeriFace — Deepfake Screening Tool

VeriFace is a forensic screening tool for face images and short videos. Upload a photo or short clip to detect the face, inspect the crop or tracked face timeline, and review a three-tier verdict (`Likely Real`, `Inconclusive`, `Likely AI-Manipulated`) alongside a downloadable JSON report (excluding raw pixels for privacy).

> **Screening aid, not proof.** VeriFace scores reflect machine learning model estimates only — never forensic proof of authenticity or manipulation. Always say **"the model scores this as likely manipulated"**, never **"this is fake"**.

> **Private, non-commercial model.** The default fine-tuned model (`Glenn115/veriface-community-forensics-finetuned`) is stored in a **private Hugging Face repository** for **non-commercial research and portfolio use only** because upstream training datasets carry non-commercial / gated research terms. Loading it remotely requires `HF_TOKEN` in Streamlit Secrets (`.streamlit/secrets.toml` locally, or **App settings → Secrets** on Streamlit Community Cloud).

---

## Pipeline Architecture

```text
Upload (JPG/PNG/WebP or MP4/MOV/AVI/MKV/WebM; <= 50 MB, video <= 30 s)
  └─ validate_upload()  (type, readability, size, duration)
       ├─ image ──────────────────────────────────┐
       └─ video → OpenCV sample N frames (BGR→RGB)
                    ↓
         MediaPipe Face Detector (blaze_face_short_range.tflite)
         + primary-person tracking across video frames
                    ↓
         Single-model classifier (max_entries=1 cache in RAM)
         • dynamic model.config.id2label mapping (Models A & B)
         • verified single-logit sigmoid mode (Model C & fine-tuned default)
                    ↓
         Video median aggregation (default score_mode="full", agg_method="median")
                    ↓
         Three-verdict bands (REAL_MAX=0.05, FAKE_MIN=0.90)
                    ↓
         Streamlit UI: verdict card, crop/timeline, top 5 suspicious frames, JSON report
         Temporary uploads deleted immediately in finally: block
```

ML logic lives strictly in `src/`; interface code lives in `ui/`, `app.py`, and `pages/`.

---

## Local Setup (Python 3.11)

```powershell
# 1. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install pinned runtime dependencies (CPU PyTorch)
pip install -r requirements.txt

# 3. Optional: install dev/evaluation dependencies (pytest + matplotlib)
pip install -r requirements-dev.txt

# 4. Configure private Hugging Face token (NEVER commit this file)
# Create .streamlit/secrets.toml containing:
# HF_TOKEN = "hf_your_read_only_token_here"

# 5. Run tests and launch the app
pytest -v
streamlit run app.py
```

On Linux / Streamlit Community Cloud, `packages.txt` installs `libgl1` and `libglib2.0-0` for OpenCV/MediaPipe. All 10 pinned packages in `requirements.txt` ship prebuilt Linux `x86_64` wheels compatible with Python 3.11 (`glibc >= 2.28`).

### Reproducing Evaluation Reports

```powershell
python scripts/evaluate.py
```

Reads real saved JSON outputs and writes `reports/metrics.json`, `reports/confusion_matrix.png`, `reports/failure_cases.md`, and `reports/accuracy_notes.md`.

---

## Real Evaluation Metrics

All metrics below come directly from `scripts/evaluate.py` ([metrics.json](reports/metrics.json), [accuracy_notes.md](reports/accuracy_notes.md), [failure_cases.md](reports/failure_cases.md)).

> **Repeated-Evaluation Disclosure:** The 108-image benchmark (27 Celeb-DF real, 27 Celeb-DF face swaps, 27 OpenFakeTiny real, 27 OpenFakeTiny AI-generated) was evaluated **more than once**: (1) once on base `buildborderless/CommunityForensics-DeepfakeDet-ViT`, (2) once on the fine-tuned checkpoint for before-vs-after comparison using validation-only thresholds, and (3) once via the live private Hugging Face repo to record per-image three-verdict counts without re-tuning.

### Validation Split (Threshold Selection Only — `train=998`, `val=262`)

Selected under `max_val_fpr_constraint = 0.05`: `binary_threshold = 0.86`, `REAL_MAX = 0.05`, `FAKE_MIN = 0.90`.

| Subset | ROC-AUC | Binary FPR (@0.86) | Binary Recall | Precision | F1 |
| --- | --- | --- | --- | --- | --- |
| Overall | 0.9432 | 0.0469 | 0.8209 | 0.9483 | 0.8800 |
| Face Swaps | 0.9868 | 0.0000 | 0.9014 | 1.0000 | 0.9481 |
| AI Faces | 0.9080 | 0.0952 | 0.7302 | 0.8846 | 0.8000 |

### Before vs After Fine-Tuning (108-Image Benchmark — Repeated Evaluation)

| Subset | Base AUC (@0.50) | Fine-Tuned AUC (@0.86) | Base FPR | Fine-Tuned FPR | Base Recall | Fine-Tuned Recall | Base F1 | Fine-Tuned F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Overall (`n=108`) | 0.8318\* | **0.9678** | 0.0000 | 0.0185 | 0.3148 | **0.7037** | 0.4789 | **0.8172** |
| Face Swaps (`n=54`) | 0.7483\* | **0.9712** | 0.0000 | 0.0370 | 0.0000 | **0.6296** | 0.0000 | **0.7556** |
| AI Faces (`n=54`) | 0.9479 | **0.9808** | 0.0000 | 0.0000 | 0.6296 | **0.7778** | 0.7727 | **0.8750** |

\*Recomputed from 6-decimal saved `fake_prob_sigmoid` values; the original unrounded run recorded `0.8320` overall and `0.7490` face swaps (near-zero rounding ties).

### Three-Verdict Counts (`REAL_MAX = 0.05`, `FAKE_MIN = 0.90`)

| Subset | Actual | Likely Real | Inconclusive | Likely AI-Manipulated | Strict Rate |
| --- | --- | --- | --- | --- | --- |
| Overall | Real (54) | 36 | 17 | 1 | Strict FPR: 0.0185 |
| Overall | Fake (54) | 1 | 17 | 36 | Strict Recall: 0.6667 / FNR: 0.0185 |
| Face Swaps | Real (27) | 14 | 12 | 1 | Strict FPR: 0.0370 |
| Face Swaps | Fake (27) | 0 | 11 | 16 | Strict Recall: 0.5926 / FNR: 0.0000 |
| AI Faces | Real (27) | 22 | 5 | 0 | Strict FPR: 0.0000 |
| AI Faces | Fake (27) | 1 | 6 | 20 | Strict Recall: 0.7407 / FNR: 0.0370 |

### Independent Video Check (`UniDataPro/deepfake-videos-dataset`, `n=10` clips)

| Mode | Aggregation | ROC-AUC | Mean Real | Mean Fake | Real (R/I/M) | Fake (R/I/M) |
| --- | --- | --- | --- | --- | --- | --- |
| `full` | `median` (default) | 1.0000 | 0.0074 | 0.2810 | 5/0/0 | **0/5/0** |
| `crop_m0.25` | `median` | 1.0000 | 0.0065 | 0.4016 | 5/0/0 | **0/5/0** |
| `crop_m0.50` | `median` | 1.0000 | 0.0076 | 0.3689 | 5/0/0 | **0/5/0** |

Full tables, Phase 5 video checks, initial 4-model baseline selection (`dima806` one-time 60-image test AUC `0.5767`), and 8 detailed failure cases are in `reports/` and on the **Model Report** page.

![VeriFace Confusion Matrices](reports/confusion_matrix.png)

---

## Memory Profile & Streamlit Community Cloud Note

Measured locally (Python 3.11, CPU PyTorch) with the default fine-tuned model (`ViT-Small`, 87 MB safetensors):

| Stage | RSS | Peak RSS |
| --- | --- | --- |
| ML imports (`torch`, `transformers`, `mediapipe`, `cv2`, etc.) | 536.7 MB | 536.7 MB |
| Default fine-tuned model loaded | 634.9 MB | 637.2 MB |
| After `1064×1800` image analysis | 675.1 MB | **701.0 MB** |
| After `768×432` 16-frame video | 732.2 MB | **848.7 MB** |
| After `1080×1920` 16-frame video | 785.3 MB | **1,122.0 MB** |
| After switching to `Model A` (`ViT-Base`) | 972.6 MB | **1,122.0 MB** |

Streamlit Community Cloud's documented free-tier memory range is roughly **690 MB to 2.7 GB**. Even with single-model caching (`st.cache_resource(max_entries=1)`), Full-HD video analysis and larger comparison models (`Model A` / `Model B`) carry real OOM risk if assigned a smaller container.

---

## Limitations

- **All 5 smartphone face swaps were `Inconclusive`.** In the independent UniDataPro smartphone video check (`n=10` clips, `median` aggregation), none of the 5 modern face-swap clips crossed `FAKE_MIN=0.90` (median scores `0.070–0.804`); Pairs 3–5 also contain resolution and/or `Magic Hour` watermark confounds.
- **In a manual test, a real photo edited with Gemini (background, lighting, hairstyle) scored `0.4%` and was missed** (rated `Likely Real`). Generative photo edits that preserve natural facial texture can bypass the current classifier.
- **Repeated benchmark evaluation:** The 108-image benchmark was evaluated more than once (see disclosure above) and draws from the same two source datasets (Celeb-DF and OpenFakeTiny) used for fine-tuning, though video IDs, identities, and image hashes were strictly excluded.
- **High `Inconclusive` rate under strict bands:** `REAL_MAX=0.05` / `FAKE_MIN=0.90` keep confident errors low, but route `31.5%` of the 108-image set (`42.6%` of face swaps) to `Inconclusive`.
- **Full-frame multi-person caveat:** `score_mode="full"` scores the whole RGB frame rather than isolating only the tracked face crop.
- **Unmeasured domains at scale:** Real-world generalization across diverse phone cameras, WhatsApp/social-media recompression, heavy motion blur, extreme lighting, and future generators remains limited.
- **Private, non-commercial model:** `Glenn115/veriface-community-forensics-finetuned` is private and strictly for non-commercial research/portfolio use.
- **Privacy:** No datasets, personal photos/videos, uploads, large classifier weights, or secrets are committed to this repository.

---

## Credits & Licences

- **Author:** Gagandeep Singh · **Mentor:** Priyanshi Patel · December 2026
- **Repository:** `https://github.com/glennPerez1/veriface-deepfake-detector` (`MIT License` for application code)
- **Default model:** `Glenn115/veriface-community-forensics-finetuned` (private repo — non-commercial research/portfolio only)
- **Base model:** [`buildborderless/CommunityForensics-DeepfakeDet-ViT`](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) (`MIT`; backbone `Apache-2.0`)
- **Comparison models:** [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection), [`prithivMLmods/Deepfake-Detect-Siglip2`](https://huggingface.co/prithivMLmods/Deepfake-Detect-Siglip2)
- **Face detection:** Google MediaPipe Face Detector (`blaze_face_short_range.tflite`, 229,746 bytes, `Apache-2.0`)
- **Evaluation / fine-tuning datasets (not committed):** `ComplexDataLab/OpenFake` & `OpenFakeTiny` (`CC-BY-NC-4.0`), `thenewsupercell/with_id_celeb-df-image-dataset` (no mirror licence listed; upstream Celeb-DF gated terms apply), `UniDataPro/deepfake-videos-dataset` (`CC-BY-NC-ND-4.0`)
