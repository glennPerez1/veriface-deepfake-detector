"""Pre-trained deepfake classifier loading and batched inference.

Key guarantees:
- Reads label order dynamically from model.config.id2label for multi-class softmax
  checkpoints (never hardcodes class 0 or 1).
- Supports the explicitly registered single-logit sigmoid checkpoint
  `buildborderless/CommunityForensics-DeepfakeDet-ViT` with its own
  ViTImageProcessor preprocessing (shortest_edge=440, center_crop=384, CLIP norm)
  and July 2026 architecture assertions.
- Holds at most ONE model in memory at a time for Streamlit Community Cloud limits.
- Expects RGB images (H, W, 3) uint8 arrays, FaceCrop objects, or PIL Images.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    ViTForImageClassification,
    ViTImageProcessor,
)

from src.config import BATCH_SIZE, DEFAULT_MODEL_ID, DEVICE, FINE_TUNED_MODEL_ID, MODEL_C_ID
from src.schemas import FaceCrop

OutputMode = Literal["softmax", "sigmoid"]

# Single-logit sigmoid models explicitly verified against their official model card
# (output polarity: sigmoid(logit) == probability of Fake/AI-generated).
SIGMOID_FAKE_MODELS: frozenset[str] = frozenset({MODEL_C_ID, FINE_TUNED_MODEL_ID})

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
    """Bundle holding a loaded classifier, its image processor, and label/output metadata."""

    model_id: str
    processor: Any
    model: Any
    id2label: dict[int, str]
    real_idx: int
    fake_idx: int
    device: str
    output_mode: OutputMode = "softmax"


# Single-entry cache (max_entries=1) so only one model sits in RAM at a time.
# The Streamlit UI layer wraps access with st.cache_resource(max_entries=1)
# while keeping src/ free of direct Streamlit imports (AGENTS.md rule #8).
_LOADED_CACHE: dict[str, LoadedClassifier] = {}


def uses_full_image_preprocessing(model_id: str) -> bool:
    """Return True for models trained on full aspect-preserved frames rather than tight crops."""
    return model_id in SIGMOID_FAKE_MODELS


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


def _verify_community_forensics_config(cfg: Any) -> None:
    """Verify the fixed July 2026 CommunityForensics-DeepfakeDet-ViT checkpoint config."""
    if getattr(cfg, "num_labels", None) != 1:
        raise ValueError(
            f"Expected CommunityForensics num_labels=1, got {getattr(cfg, 'num_labels', None)}."
        )
    if getattr(cfg, "num_attention_heads", None) != 6:
        raise ValueError(
            "Expected CommunityForensics num_attention_heads=6 (July 2026 fix), "
            f"got {getattr(cfg, 'num_attention_heads', None)}."
        )
    if getattr(cfg, "intermediate_size", None) != 1536:
        raise ValueError(
            "Expected CommunityForensics intermediate_size=1536 (July 2026 fix), "
            f"got {getattr(cfg, 'intermediate_size', None)}."
        )


def _wrap_hf_load_error(model_id: str, exc: Exception, has_token: bool) -> Exception:
    """Turn Hugging Face auth/private-repo failures into a clear, token-safe error."""
    exc_name = type(exc).__name__
    msg = str(exc)
    msg_low = msg.lower()
    is_auth_or_missing_private = (
        exc_name in {"GatedRepoError", "RepositoryNotFoundError", "LocalEntryNotFoundError"}
        or "401" in msg
        or "403" in msg
        or "404" in msg
        or "unauthorized" in msg_low
        or "gated" in msg_low
        or "repository not found" in msg_low
        or "access" in msg_low and "token" in msg_low
    )
    if model_id == FINE_TUNED_MODEL_ID and is_auth_or_missing_private:
        if not has_token:
            return RuntimeError(
                f"Private model '{model_id}' could not be loaded because HF_TOKEN is missing. "
                "Add HF_TOKEN to .streamlit/secrets.toml (local) or Streamlit Community Cloud "
                "(App settings -> Secrets), then reboot the app."
            )
        return RuntimeError(
            f"Private model '{model_id}' failed authentication ({exc_name}). "
            "Verify that HF_TOKEN in Streamlit Secrets is valid and has read access to the "
            "private repository (token value is never logged)."
        )
    return exc


def load_classifier(model_id: str = DEFAULT_MODEL_ID) -> LoadedClassifier:
    """Load and cache one classifier at a time (evicting any previously cached model)."""
    cached = _LOADED_CACHE.get(model_id)
    if cached is not None:
        return cached

    # Evict any other model before loading the new one to keep peak RAM bounded.
    if _LOADED_CACHE:
        clear_classifier_cache()

    raw_token = os.environ.get("HF_TOKEN")
    hf_token = raw_token.strip() if raw_token and raw_token.strip() else None

    try:
        if model_id in SIGMOID_FAKE_MODELS:
            # Use CommunityForensics' own ViTImageProcessor (shortest_edge=440,
            # center_crop=384, CLIP normalization) and single-logit sigmoid output.
            processor = ViTImageProcessor.from_pretrained(model_id, token=hf_token)
            model = ViTForImageClassification.from_pretrained(model_id, token=hf_token)
            _verify_community_forensics_config(model.config)
            id2label = {0: "Fake (sigmoid logit > threshold)"}
            real_idx, fake_idx = -1, 0
            output_mode: OutputMode = "sigmoid"
        else:
            processor = AutoImageProcessor.from_pretrained(model_id, token=hf_token)
            model = AutoModelForImageClassification.from_pretrained(model_id, token=hf_token)
            id2label, real_idx, fake_idx = resolve_label_indices(model.config.id2label)
            output_mode = "softmax"
    except Exception as exc:
        wrapped = _wrap_hf_load_error(model_id, exc, has_token=hf_token is not None)
        if wrapped is not exc:
            raise wrapped from None
        raise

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
        output_mode=output_mode,
    )
    _LOADED_CACHE[model_id] = bundle
    return bundle


def get_label_mapping(model_id: str = DEFAULT_MODEL_ID) -> dict[int, str]:
    """Return the normalized id2label mapping for the given model ID."""
    return dict(load_classifier(model_id).id2label)


def _to_pil_rgb(crop: FaceCrop | np.ndarray | Image.Image) -> Image.Image:
    """Convert a FaceCrop, RGB NumPy array, or PIL Image to an RGB PIL Image."""
    if isinstance(crop, FaceCrop):
        return _to_pil_rgb(crop.image)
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
    """Score a sequence of RGB images/crops and return fake probabilities in [0, 1].

    Uses dynamic `fake_idx` softmax for multi-class `id2label` models, and
    `torch.sigmoid(logits)` for registered single-logit sigmoid checkpoints.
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

            if bundle.output_mode == "sigmoid":
                probs = torch.sigmoid(outputs.logits).squeeze(-1)
                if probs.ndim == 0:
                    vals = [float(probs.item())]
                else:
                    vals = [float(x) for x in probs.tolist()]
                for raw_score in vals:
                    fake_scores.append(max(0.0, min(1.0, raw_score)))
            else:
                probs = torch.softmax(outputs.logits, dim=-1)
                for row in probs:
                    raw_score = float(row[bundle.fake_idx].item())
                    fake_scores.append(max(0.0, min(1.0, raw_score)))

    return fake_scores
