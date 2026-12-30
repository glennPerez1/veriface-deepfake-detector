# Architecture

End-to-end VeriFace pipeline, keeping ML code in `src/` and Streamlit interface code in `ui/` and `pages/`. The UI calls only `analyze_image()` and `analyze_video()` and receives an `AnalysisResult`.

```text
Upload -> validate (type, size, duration)
  ├─ image ──────────────────────┐
  └─ video -> sample N frames    ↓
               detect face -> crop with margin
               -> classify crops in batches
               -> aggregate (video) -> verdict bands
               -> UI: verdict, faces, timeline, JSON report
```

## Phase 3 Notes

- **Dynamic label mapping:** `src/classifier.py` reads `model.config.id2label` dynamically and never hardcodes class index `0` or `1`.
- **Single-model memory limit:** `src/classifier.py` keeps at most one loaded model in memory at a time (evicting the previous model and calling `gc.collect()` before loading a new one) to fit Streamlit Community Cloud memory limits.

## Phase 5 Design Note — Multi-Face Video Tracking & Defaults

- When multiple faces appear in a video, **track the same person across sampled frames** (matching detections across frames by bounding-box IoU / compatible-scale center proximity, seeded from the primary face) instead of independently picking the largest face on each frame. This prevents the timeline from silently jumping between two different people when head distance or camera framing changes.
- Locked video defaults: `score_mode="full"` (full RGB frame passed to the classifier) and `agg_method="median"` (more resistant to outlier single-frame spikes on real videos than `top_k` or `mean`).
