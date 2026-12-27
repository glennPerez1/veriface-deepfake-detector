# AGENTS.md — VeriFace Engineering Rules

These rules are locked from the VeriFace Build Blueprint and apply to every phase.

## Non-Negotiable Rules

1. **Follow the blueprint.** Do not change the stack or file structure without asking.
2. **One phase at a time.** Build one phase at a time and stop after each for review.
3. **Dynamic label mapping.** Read label order from `model.config.id2label`. Never hardcode class `0` or `1`.
4. **Colour space conversion.** Convert OpenCV BGR to RGB before detection and classification.
5. **Honest reporting only.** Never invent metrics, datasets, or test results. Every number in the app and `README.md` must come from `scripts/evaluate.py`.
6. **Reproducible dependencies.** Pin package versions and use the CPU build of PyTorch for deployment.
7. **Privacy by default.** Keep uploads temporary and delete them after analysis.
8. **Separation of concerns.** Keep ML code in `src/` and interface code in `ui/` and `pages/`. The UI only calls `analyze_image()` and `analyze_video()` and receives an `AnalysisResult`.
9. **Test and show real output.** Run tests after each phase and show the real output.

## Locked Stack & Constraints

- **Python:** 3.11 (target for Streamlit Community Cloud and MediaPipe/PyTorch compatibility)
- **UI:** Streamlit with custom dark theme and CSS
- **Face detection:** MediaPipe Face Detector (`blaze_face_short_range.tflite`), MTCNN fallback only if needed
- **Model A:** `dima806/deepfake_vs_real_image_detection` (ViT)
- **Model B:** `prithivMLmods/Deepfake-Detect-Siglip2` (SigLIP2)
- **Video:** OpenCV (`cv2`)
- **Charts:** Plotly
- **Hosting:** Streamlit Community Cloud (memory constraint: hold only one model at a time via `st.cache_resource(max_entries=1)`)
- **Default model:** Decided by Week 3 real evaluation results, not model card claims.

## Wording & Safety

- Three verdicts only: `Likely Real`, `Inconclusive`, `Likely AI-Manipulated`.
- Say **"the model scores this as likely manipulated"**, never **"this is fake"**.
- Always present VeriFace as a screening aid, not forensic proof.
- Never commit datasets, uploads, secrets, or large model weights.

## Build Phases

1. File structure, config, and schemas. No features yet.
2. Validation, frame sampling, and face cropping with tests and sample crops.
3. Classifier and image pipeline; print each model's `id2label` mapping and test on known samples.
4. Theme, components, and Analyze page (all error states).
5. Video analysis, aggregation, timeline, and suspicious frames.
6. Evaluation/comparison scripts and Model Report page from real output files.
7. Streamlit Community Cloud prep: memory, pinned dependencies, README, clean install.
