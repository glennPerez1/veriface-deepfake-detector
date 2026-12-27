"""Tests for src.classifier, src.aggregator.to_verdict, and src.pipeline (Phase 3)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import classifier, pipeline
from src.aggregator import to_verdict
from src.classifier import (
    LoadedClassifier,
    clear_classifier_cache,
    load_classifier,
    predict_batch,
    resolve_label_indices,
)
from src.config import (
    DEFAULT_MODEL_ID,
    FAKE_MIN,
    FINE_TUNED_MODEL_ID,
    MODEL_A_ID,
    MODEL_C_ID,
    REAL_MAX,
    VERDICT_INCONCLUSIVE,
    VERDICT_MANIPULATED,
    VERDICT_REAL,
)
from src.pipeline import analyze_image, analyze_video
from src.report import build_json_report
from src.schemas import FaceCrop


def test_resolve_label_indices_handles_both_orders_and_string_keys() -> None:
    # Model A order: 0=Real, 1=Fake
    id2label_a, real_a, fake_a = resolve_label_indices({0: "Real", 1: "Fake"})
    assert id2label_a == {0: "Real", 1: "Fake"}
    assert (real_a, fake_a) == (0, 1)

    # Model B flipped order with string keys: "0"=Fake, "1"=Real
    id2label_b, real_b, fake_b = resolve_label_indices({"0": "Fake", "1": "Real"})
    assert id2label_b == {0: "Fake", 1: "Real"}
    assert (real_b, fake_b) == (1, 0)


def test_resolve_label_indices_rejects_ambiguous_or_empty() -> None:
    with pytest.raises(ValueError):
        resolve_label_indices({})

    with pytest.raises(ValueError):
        resolve_label_indices({0: "ClassA", 1: "ClassB"})

    with pytest.raises(ValueError):
        resolve_label_indices({0: "Fake", 1: "Synthetic"})


def test_predict_batch_uses_dynamic_fake_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same logits must yield opposite fake_scores when id2label order flips."""

    class _DummyProcessor:
        def __call__(self, images: list[object], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            assert return_tensors == "pt"
            return {"pixel_values": torch.zeros((len(images), 3, 8, 8))}

    class _DummyModel:
        def __call__(self, **_inputs: object) -> SimpleNamespace:
            # High logit at index 0, low logit at index 1
            logits = torch.tensor([[3.0, 0.0]], dtype=torch.float32)
            return SimpleNamespace(logits=logits)

    expected_high = float(torch.softmax(torch.tensor([3.0, 0.0]), dim=0)[0].item())
    expected_low = float(torch.softmax(torch.tensor([3.0, 0.0]), dim=0)[1].item())

    crop = FaceCrop(
        image=np.zeros((64, 64, 3), dtype=np.uint8),
        bbox=(0, 0, 64, 64),
        det_confidence=0.95,
    )

    bundle_real_first = LoadedClassifier(
        model_id="mock-a",
        processor=_DummyProcessor(),
        model=_DummyModel(),
        id2label={0: "Real", 1: "Fake"},
        real_idx=0,
        fake_idx=1,
        device="cpu",
    )
    monkeypatch.setattr(classifier, "load_classifier", lambda _mid: bundle_real_first)
    score_a = predict_batch([crop], model_id="mock-a")[0]
    assert score_a == pytest.approx(expected_low, abs=1e-5)

    bundle_fake_first = LoadedClassifier(
        model_id="mock-b",
        processor=_DummyProcessor(),
        model=_DummyModel(),
        id2label={0: "Fake", 1: "Real"},
        real_idx=1,
        fake_idx=0,
        device="cpu",
    )
    monkeypatch.setattr(classifier, "load_classifier", lambda _mid: bundle_fake_first)
    score_b = predict_batch([crop], model_id="mock-b")[0]
    assert score_b == pytest.approx(expected_high, abs=1e-5)


def test_single_model_cache_evicts_previous_model(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_classifier_cache()

    class _FakeModel:
        def __init__(self, label_map: dict[int, str]) -> None:
            self.config = SimpleNamespace(id2label=label_map)

        def to(self, _device: str) -> _FakeModel:
            return self

        def eval(self) -> _FakeModel:
            return self

    maps = {
        "m1": {0: "Real", 1: "Fake"},
        "m2": {0: "Fake", 1: "Real"},
    }
    monkeypatch.setattr(classifier.AutoImageProcessor, "from_pretrained", lambda mid, token=None: f"proc-{mid}")
    monkeypatch.setattr(classifier.AutoModelForImageClassification, "from_pretrained", lambda mid, token=None: _FakeModel(maps[mid]))

    b1 = load_classifier("m1")
    assert b1.fake_idx == 1
    assert list(classifier._LOADED_CACHE.keys()) == ["m1"]

    b2 = load_classifier("m2")
    assert b2.fake_idx == 0
    assert list(classifier._LOADED_CACHE.keys()) == ["m2"]
    clear_classifier_cache()


def test_to_verdict_bands() -> None:
    assert to_verdict(0.0) == VERDICT_REAL
    assert to_verdict(REAL_MAX - 0.01) == VERDICT_REAL
    assert to_verdict(REAL_MAX) == VERDICT_INCONCLUSIVE
    assert to_verdict(0.50) == VERDICT_INCONCLUSIVE
    assert to_verdict(FAKE_MIN) == VERDICT_INCONCLUSIVE
    assert to_verdict(FAKE_MIN + 0.01) == VERDICT_MANIPULATED
    assert to_verdict(1.0) == VERDICT_MANIPULATED
    assert to_verdict(None) == VERDICT_INCONCLUSIVE
    assert to_verdict(float("nan")) == VERDICT_INCONCLUSIVE


def test_analyze_image_happy_path_and_multi_face(monkeypatch: pytest.MonkeyPatch) -> None:
    small_face = FaceCrop(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bbox=(0, 0, 100, 100),
        det_confidence=0.90,
    )
    large_face = FaceCrop(
        image=np.zeros((200, 200, 3), dtype=np.uint8),
        bbox=(100, 100, 300, 300),
        det_confidence=0.95,
    )
    monkeypatch.setattr(pipeline, "detect_faces", lambda _img: [large_face, small_face])
    monkeypatch.setattr(pipeline, "predict_batch", lambda _crops, model_id="": [0.94])

    img = np.zeros((400, 400, 3), dtype=np.uint8)
    result = analyze_image(img, model_id="mock-model")

    assert result.media_type == "image"
    assert result.verdict == VERDICT_MANIPULATED
    assert result.fake_score == pytest.approx(0.94)
    assert result.faces_found == 2
    assert result.frames_sampled == 1
    assert len(result.frames) == 1
    assert result.frames[0].face is large_face
    assert result.frames[0].real_score == pytest.approx(0.06)
    assert any("2 faces" in w for w in result.warnings)


def test_analyze_image_no_face_and_corrupt_and_model_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # No face detected
    monkeypatch.setattr(pipeline, "detect_faces", lambda _img: [])
    res_no_face = analyze_image(np.zeros((200, 200, 3), dtype=np.uint8))
    assert res_no_face.verdict == VERDICT_INCONCLUSIVE
    assert res_no_face.fake_score is None
    assert res_no_face.faces_found == 0
    assert any("no face" in w.lower() for w in res_no_face.warnings)

    # Corrupt file
    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"definitely not a jpg")
    res_bad = analyze_image(bad_img)
    assert res_bad.verdict == VERDICT_INCONCLUSIVE
    assert res_bad.fake_score is None
    assert res_bad.warnings

    # Model load failure
    valid_face = FaceCrop(
        image=np.zeros((120, 120, 3), dtype=np.uint8),
        bbox=(0, 0, 120, 120),
        det_confidence=0.95,
    )
    monkeypatch.setattr(pipeline, "detect_faces", lambda _img: [valid_face])

    def _boom(*_args: object, **_kwargs: object) -> list[float]:
        raise RuntimeError("offline HF hub failure")

    monkeypatch.setattr(pipeline, "predict_batch", _boom)
    res_err = analyze_image(np.zeros((200, 200, 3), dtype=np.uint8), model_id="broken")
    assert res_err.verdict == VERDICT_INCONCLUSIVE
    assert res_err.fake_score is None
    assert res_err.faces_found == 1
    assert any("offline hf hub failure" in w.lower() for w in res_err.warnings)


def test_analyze_video_not_implemented_in_phase3() -> None:
    with pytest.raises(NotImplementedError):
        analyze_video("dummy.mp4")


def test_build_json_report_excludes_pixels_and_preserves_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    face = FaceCrop(
        image=np.zeros((120, 120, 3), dtype=np.uint8),
        bbox=(10, 20, 130, 140),
        det_confidence=0.94,
    )
    monkeypatch.setattr(pipeline, "detect_faces", lambda _img: [face])
    monkeypatch.setattr(pipeline, "predict_batch", lambda _crops, model_id="": [0.93])

    res = analyze_image(np.zeros((200, 200, 3), dtype=np.uint8), model_id="mock-model")
    raw_json = build_json_report(res)
    parsed = json.loads(raw_json)

    assert parsed["media_type"] == "image"
    assert parsed["verdict"] == VERDICT_MANIPULATED
    assert parsed["fake_score"] == pytest.approx(0.93)
    assert parsed["faces_found"] == 1
    assert parsed["frames"][0]["bbox_xyxy"] == [10, 20, 130, 140]
    assert "image" not in parsed["frames"][0]
    assert "disclaimer" in parsed


def test_default_model_is_community_forensics_sigmoid() -> None:
    assert DEFAULT_MODEL_ID == FINE_TUNED_MODEL_ID
    assert REAL_MAX == pytest.approx(0.05)
    assert FAKE_MIN == pytest.approx(0.90)
    assert classifier.uses_full_image_preprocessing(FINE_TUNED_MODEL_ID) is True
    assert classifier.uses_full_image_preprocessing(MODEL_C_ID) is True
    assert classifier.uses_full_image_preprocessing(MODEL_A_ID) is False


def test_predict_batch_sigmoid_mode_single_and_multi(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyProcessor:
        def __call__(self, images: list[object], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            assert return_tensors == "pt"
            return {"pixel_values": torch.zeros((len(images), 3, 16, 16))}

    class _DummySigmoidModel:
        def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            n = pixel_values.shape[0]
            logits = torch.tensor([[2.0], [-2.0], [0.0]], dtype=torch.float32)[:n]
            return SimpleNamespace(logits=logits)

    bundle = LoadedClassifier(
        model_id=MODEL_C_ID,
        processor=_DummyProcessor(),
        model=_DummySigmoidModel(),
        id2label={0: "Fake (sigmoid logit > 0.5)"},
        real_idx=-1,
        fake_idx=0,
        device="cpu",
        output_mode="sigmoid",
    )
    monkeypatch.setattr(classifier, "load_classifier", lambda _mid: bundle)

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    s1 = predict_batch([img], model_id=MODEL_C_ID)
    assert len(s1) == 1
    assert s1[0] == pytest.approx(float(torch.sigmoid(torch.tensor(2.0)).item()), abs=1e-5)

    s3 = predict_batch([img, img, img], model_id=MODEL_C_ID)
    assert len(s3) == 3
    assert s3[0] > 0.85 and s3[1] < 0.15 and s3[2] == pytest.approx(0.5, abs=1e-5)


def test_analyze_image_passes_full_image_for_community_forensics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    small_face = FaceCrop(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bbox=(0, 0, 100, 100),
        det_confidence=0.90,
    )
    large_face = FaceCrop(
        image=np.zeros((180, 180, 3), dtype=np.uint8),
        bbox=(50, 50, 230, 230),
        det_confidence=0.95,
    )
    seen_inputs: list[object] = []

    def _fake_predict(crops: list[object], model_id: str = "") -> list[float]:
        seen_inputs.extend(crops)
        return [0.91]

    monkeypatch.setattr(pipeline, "detect_faces", lambda _img: [large_face, small_face])
    monkeypatch.setattr(pipeline, "predict_batch", _fake_predict)

    full_img = np.full((320, 480, 3), 120, dtype=np.uint8)
    res = analyze_image(full_img, model_id=MODEL_C_ID)

    assert len(seen_inputs) == 1
    assert isinstance(seen_inputs[0], np.ndarray)
    assert seen_inputs[0].shape == (320, 480, 3)  # Full frame, not 180x180 crop
    assert res.frames[0].face is large_face  # Crop preview still shows primary face
    assert res.verdict == VERDICT_MANIPULATED
    assert any("full framed image" in w.lower() for w in res.warnings)
