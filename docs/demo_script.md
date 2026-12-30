# VeriFace Demo Script (5-Minute Walkthrough)

Author: **Gagandeep Singh** · Mentor: **Priyanshi Patel**

Use this script for live portfolio demos or interviews. Always phrase verdicts as **"the model scores this as likely manipulated"** — never **"this is fake"** — and frame VeriFace as a **screening aid, not forensic proof**.

---

## Pre-Demo Checklist (2 Minutes Before)

1. Open the deployed Streamlit Community Cloud link **before** the call — free-tier apps sleep when idle.
2. Confirm `HF_TOKEN` is set in **App settings -> Secrets** so the private default model loads cleanly.
3. Have **one clean face photo** and **one short video clip (<= 30 s, <= 50 MB)** ready locally (do not commit personal media).
4. Optional backup: keep `reports/confusion_matrix.png` open locally in case internet is slow.

---

## 0:00 – 0:45 · Home Page (`app.py`)

- **Show:** Landing page, headline, three steps (`Upload`, `Detect face`, `Score`), experimental/limitations notice.
- **Say:** "VeriFace is a forensic screening tool for face images and short videos. Instead of forcing a risky yes or no, it uses three verdicts — `Likely Real`, `Inconclusive`, and `Likely AI-Manipulated` — and explains its real measured limitations openly."

## 0:45 – 2:00 · Analyze Image (`pages/1_Analyze.py`)

- **Show:**
  1. Upload a portrait photo (or trigger an error state like a non-face image if demonstrating robustness).
  2. Point out the 4-stage progress indicator (`Validating`, `Loading classifier`, `Detecting/scoring`, `Preparing report`).
  3. Point to the **face crop analyzed**, the **three-tier verdict card** (icon + score + threshold bar `5% / 90%`), and click **Download JSON Report**.
- **Say:** "The UI never touches PyTorch directly — it calls `analyze_image()` and receives an `AnalysisResult`. That keeps ML code in `src/` and UI in `pages/` and `ui/`. JSON exports exclude raw pixels for privacy."

## 2:00 – 3:15 · Analyze Video (`pages/1_Analyze.py`)

- **Show:**
  1. Upload a short video clip (explain `Video frames` slider: default `16`, range `8–32`).
  2. Show the **Manipulation Score Timeline** with shaded verdict bands (`< 5%`, `5%–90%`, `> 90%`) and hover tooltip.
  3. Scroll to **Top 5 Most Suspicious Frames** with timestamps and detector confidence.
- **Say:** "Videos are sampled with OpenCV, converted from BGR to RGB, and tracked so we stay on the same primary person across frames. We aggregate with the **median** so one blurry frame does not falsely spike a real clip. Full-frame scoring (`score_mode='full'`) avoids harsh crop false positives we observed on horizontal real clips — and temporary uploaded videos are deleted in a `finally:` block right after analysis."

## 3:15 – 4:15 · Model Report (`pages/2_Model_Report.py`)

- **Show:**
  1. **Repeated-Evaluation Disclosure** banner at the top.
  2. **Before vs After Fine-Tuning** table (`Base @0.50` vs `Fine-Tuned @0.86`) and interactive **Plotly confusion matrices** (binary + three-verdict).
  3. **Phase 6 smartphone video check** table and **Failure & Edge Cases (8 Real Examples)**.
  4. **Limitations & Licensing Notes**.
- **Say:** "Every number comes from `scripts/evaluate.py`, never typed by hand. Fine-tuning lifted our 108-image benchmark AUC from `0.8318` (unrounded `0.8320`) to `0.9678`, and face-swap AUC from `0.7483` (unrounded `0.7490`) to `0.9712`. Equally important, we disclose three honest weaknesses right here: the 108-image set was evaluated more than once without re-tuning; **all 5 smartphone face swaps in our independent UniDataPro check landed in `Inconclusive`**; and **in a manual test, a real photo edited with Gemini (background, lighting, hairstyle) scored `0.4%` and was missed**."

## 4:15 – 5:00 · How It Works & About (`pages/3_How_It_Works.py`, `pages/4_About.py`)

- **Show:** Briefly skim **How It Works** (non-technical pipeline walkthrough + why `Inconclusive` matters) and **About** (privacy model, private non-commercial HF repo notice, credits & licences, mentor Priyanshi Patel).
- **Close with:** "Because the fine-tuning datasets carry non-commercial and gated research terms, the model stays in a private Hugging Face repo loaded via Streamlit Secrets — strictly for non-commercial portfolio and research screening."

---

## Likely Q&A Talking Points

- **Why keep only one model loaded?** Streamlit Community Cloud enforces tight memory limits; single-entry caching (`st.cache_resource(max_entries=1)` + `_LOADED_CACHE` eviction with `gc.collect()`) prevents OOM crashes when switching models.
- **Why not hardcode class 0 or 1?** Model A (`Real=0, Fake=1`) and Model B (`Fake=0, Real=1`) use opposite label orders. `src/classifier.py` reads `model.config.id2label` dynamically (and verifies `num_labels=1` sigmoid mode explicitly for CommunityForensics).
- **What happens if `HF_TOKEN` is missing?** `src/classifier.py` catches private-repo auth failures and shows a clear setup error in the UI without ever logging the token.
