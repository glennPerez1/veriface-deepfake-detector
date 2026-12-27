# Architecture

Placeholder — document the end-to-end VeriFace pipeline, module boundaries (`src/` vs `ui/` and `pages/`), and Streamlit Community Cloud single-model memory constraint.

```text
Upload -> validate (type, size, duration)
  ├─ image ──────────────────────┐
  └─ video -> sample N frames    ↓
               detect face -> crop with margin
               -> classify crops in batches
               -> aggregate (video) -> verdict bands
               -> UI: verdict, faces, timeline, JSON report
```
