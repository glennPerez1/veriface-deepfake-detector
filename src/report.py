"""JSON analysis report serialization."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from src.schemas import AnalysisResult


def build_json_report(result: AnalysisResult) -> str:
    """Serialize an AnalysisResult into a structured, downloadable JSON report.

    Raw pixel arrays are excluded so reports remain lightweight and privacy-safe.
    """
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tool": "VeriFace (screening aid — not forensic proof)",
        "media_type": result.media_type,
        "verdict": result.verdict,
        "fake_score": None if result.fake_score is None else round(float(result.fake_score), 6),
        "model_id": result.model_id,
        "frames_sampled": result.frames_sampled,
        "faces_found": result.faces_found,
        "processing_time_s": round(float(result.processing_time_s), 4),
        "warnings": list(result.warnings),
        "frames": [
            {
                "frame_index": fr.face.frame_index,
                "timestamp_s": round(float(fr.face.timestamp_s), 4),
                "bbox_xyxy": list(fr.face.bbox),
                "det_confidence": round(float(fr.face.det_confidence), 4),
                "fake_score": round(float(fr.fake_score), 6),
                "real_score": round(float(fr.real_score), 6),
            }
            for fr in result.frames
        ],
        "disclaimer": (
            "VeriFace scores indicate model estimates only and do not prove "
            "authenticity or manipulation. Results are experimental and may degrade "
            "on compressed media, poor lighting, or unseen manipulation methods."
        ),
    }
    return json.dumps(payload, indent=2)
