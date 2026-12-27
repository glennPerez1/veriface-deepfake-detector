"""Pre-trained deepfake classifier loading and batched inference.

Key guarantees:
- Reads label order dynamically from model.config.id2label (never hardcodes 0 or 1).
- Holds at most ONE model in memory at a time for Streamlit Community Cloud limits.
- Expects RGB images (H, W, 3) uint8 arrays, FaceCrop objects, or PIL Images.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.config import BATCH_SIZE, DEFAULT_MODEL_ID, DEVICE
from src.schemas import FaceCrop

_FAKE_TOKENS: tuple[str, ...] = (
    "deepfake",
    "fake",
    "manipulated",
    "synthetic",
    "artificial",
    "spoof",
    "ai",
)
_REAL_TOKENS: tuple[str, ...] = (
    "bonafide",
    "authentic",
    "genuine",
    "original",
    "human",
    "real",
)


@dataclass
class LoadedClassifier:
    """Bundle holding a loaded classifier, its image processor, and dynamic label map."""

    model_id: str
    processor: Any
    model: Any
    id2label: dict[int, str]
    real_idx: int
    fake_idx: int
    device: str


# Single-entry cache (max_entries=1) so only one model sits in RAM at a time.
# In Phase 4, the Streamlit UI layer wraps access with st.cache_resource(max_entries=1)
# while keeping src/ free of direct Streamlit imports (AGENTS.md rule #8).
_LOADED_CACHE: dict[str, LoadedClassifier] = {}


def _normalize_id2label(raw_id2label: dict[Any, Any]) -> dict[int, str]:
    """Normalize Hugging Face id2label keys to ints and values to stripped strings."""
    if not raw_id2label:
        raise ValueError("Model config.id2label is empty or missing.")
    return {int(k): str(v).strip() for k, v in raw_id2label.items()}


def _label_matches(label_lower: str, tokens: tuple[str, ...]) -> bool:
    """Check whether a lowercased label contains any target class token."""
    cleaned = label_lower.replace("-", " ").replace("_", " ").split()
    return any(tok in cleaned or tok in label_lower for tok in tokens)


def resolve_label_indices(raw_id2label: dict[Any, Any]) -> tuple[dict[int, str], int, int]:
    """Resolve (normalized_id2label, real_idx, fake_idx) dynamically from id2label.

    Raises ValueError if real and fake classes cannot be identified unambiguously.
    """
    id2label = _normalize_id2label(raw_id2label)
    fake_indices: list[int] = []
    real_indices: list[int] = []

    for idx, label in sorted(id2label.items()):
        lower = label.lower()
        is_fake = _label_matches(lower, _FAKE_TOKENS)
        is_real = _label_matches(lower, _REAL_TOKENS)
        if is_fake and not is_real:
            fake_indices.append(idx)
        elif is_real and not is_fake:
            real_indices.append(idx)

    if len(fake_indices) != 1 or len(real_indices) != 1:
        raise ValueError(
            f"Could not unambiguously resolve real/fake classes from id2label={id2label} "
            f"(matched real={real_indices}, fake={fake_indices})."
        )
    if fake_indices[0] == real_indices[0]:
        raise ValueError(
            f"Real and fake resolved to the same index ({fake_indices[0]}) "
            f"for id2label={id2label}."
        )

    return id2label, real_indices[0], fake_indices[0]


def clear_classifier_cache() -> None:
    """Unload any cached model and release Python/GPU memory."""
    _LOADED_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_classifier(model_id: str = DEFAULT_MODEL_ID) -> LoadedClassifier:
    """Load and cache one classifier at a time (evicting any previously cached model)."""
    cached = _LOADED_CACHE.get(model_id)
    if cached is not None:
        return cached

    # Evict any other model before loading the new one to keep peak RAM bounded.
    if _LOADED_CACHE:
        clear_classifier_cache()

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    id2label, real_idx, fake_idx = resolve_label_indices(model.config.id2label)

    model.to(DEVICE)
    model.eval()

    bundle = LoadedClassifier(
        model_id=model_id,
        processor=processor,
        model=model,
        id2label=id2label,
        real_idx=real_idx,
        fake_idx=fake_idx,
        device=DEVICE,
    )
    _LOADED_CACHE[model_id] = bundle
    return bundle


def get_label_mapping(model_id: str = DEFAULT_MODEL_ID) -> dict[int, str]:
    """Return the normalized id2label mapping for the given model ID."""
    return dict(load_classifier(model_id).id2label)


def _to_pil_rgb(crop: FaceCrop | np.ndarray | Image.Image) -> Image.Image:
    """Convert a FaceCrop, RGB NumPy array, or PIL Image to an RGB PIL Image."""
    if isinstance(crop, FaceCrop):
        arr = crop.image
        return _to_pil_rgb(arr)
    if isinstance(crop, Image.Image):
        return crop.convert("RGB")
    if isinstance(crop, np.ndarray):
        if crop.size == 0 or crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError(
                f"Expected an RGB image array of shape (H, W, 3), got {crop.shape}."
            )
        return Image.fromarray(np.ascontiguousarray(crop, dtype=np.uint8), mode="RGB")
    raise TypeError(f"Unsupported crop type: {type(crop).__name__}")


def predict_batch(
    crops: Sequence[FaceCrop | np.ndarray | Image.Image],
    model_id: str = DEFAULT_MODEL_ID,
    *,
    batch_size: int = BATCH_SIZE,
) -> list[float]:
    """Score a sequence of RGB face crops and return the fake probability for each crop.

    Reads fake_idx dynamically from the model's config.id2label mapping.
    """
    if not crops:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    bundle = load_classifier(model_id)
    pil_images = [_to_pil_rgb(crop) for crop in crops]
    fake_scores: list[float] = []

    with torch.inference_mode():
        for start in range(0, len(pil_images), batch_size):
            batch_imgs = pil_images[start : start + batch_size]
            inputs = bundle.processor(images=batch_imgs, return_tensors="pt")
            inputs = {
                k: v.to(bundle.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            outputs = bundle.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            for row in probs:
                raw_score = float(row[bundle.fake_idx].item())
                fake_scores.append(max(0.0, min(1.0, raw_score)))

    return fake_scores
