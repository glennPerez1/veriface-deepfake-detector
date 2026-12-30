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
    MIN_VALID_FRAMES,
    MODEL_A_ID,
    MODEL_C_ID,
    REAL_MAX,
    VERDICT_INCONCLUSIVE,
    VERDICT_MANIPULATED,
    VERDICT_REAL,
)
from src.face_detector import bbox_iou, track_primary_person
from src.pipeline import analyze_image, analyze_video
from src.report import build_json_report
from src.schemas import FaceCrop, ValidationResult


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
    pass  # Replaced by Phase 5 video pipeline tests below.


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


def test_track_primary_person_stays_on_same_person_and_skips_absent() -> None:
    def _fc(bbox: tuple[int, int, int, int], f_idx: int) -> FaceCrop:
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return FaceCrop(
            image=np.zeros((h, w, 3), dtype=np.uint8),
            bbox=bbox,
            det_confidence=0.95,
            frame_index=f_idx,
            timestamp_s=float(f_idx) * 0.5,
        )

    # Frame 0: Person A (left, larger 120x120) and Person B (right, 100x100) -> seed on A
    f0 = [_fc((20, 50, 140, 170), 0), _fc((400, 50, 500, 150), 0)]
    # Frame 1: Person B moves closer (now larger 160x160!), Person A stays left (120x120) -> MUST stay on A!
    f1 = [_fc((360, 40, 520, 200), 1), _fc((25, 52, 145, 172), 1)]
    # Frame 2: Person A leaves; only Person B present -> MUST skip frame 2!
    f2 = [_fc((360, 40, 520, 200), 2)]
    # Frame 3: Person A returns at (22, 48, 142, 168) -> re-lock onto A!
    f3 = [_fc((360, 40, 520, 200), 3), _fc((22, 48, 142, 168), 3)]

    assert bbox_iou(f0[0].bbox, f1[1].bbox) > 0.8
    tracked, max_faces, warns = track_primary_person([f0, f1, f2, f3])
    assert max_faces == 2
    assert [fc.frame_index for fc in tracked] == [0, 1, 3]
    assert all(fc.bbox[0] < 100 for fc in tracked)  # Always Person A on the left
    assert any("tracked the same primary person" in w.lower() for w in warns)
    assert any("skipped 1 sampled frame" in w.lower() for w in warns)


def test_analyze_video_edge_cases_and_temp_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io

    dummy_vid = tmp_path / "clip.mp4"
    dummy_vid.write_bytes(b"fake-bytes")
    frame_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    monkeypatch.setattr(pipeline, "validate_upload", lambda _p: ValidationResult(is_valid=True, media_type="video"))
    monkeypatch.setattr(
        pipeline,
        "sample_frames",
        lambda _p, num_frames=16: [(i, i * 0.5, frame_rgb) for i in range(6)],
    )

    # 1. No face anywhere
    monkeypatch.setattr(pipeline, "detect_faces", lambda _img, **_kw: [])
    res_none = analyze_video(dummy_vid, model_id=MODEL_A_ID, num_frames=6, delete_after=False)
    assert res_none.media_type == "video"
    assert res_none.verdict == VERDICT_INCONCLUSIVE
    assert res_none.fake_score is None
    assert res_none.faces_found == 0
    assert any("no face" in w.lower() for w in res_none.warnings)

    # 2. Too few valid frames (< MIN_VALID_FRAMES)
    def _only_three(img: np.ndarray, frame_index: int = 0, timestamp_s: float = 0.0, **_kw: object) -> list[FaceCrop]:
        if frame_index < 3:
            return [FaceCrop(image=np.zeros((100, 100, 3), dtype=np.uint8), bbox=(10, 10, 110, 110), det_confidence=0.95, frame_index=frame_index, timestamp_s=timestamp_s)]
        return []

    monkeypatch.setattr(pipeline, "detect_faces", _only_three)
    monkeypatch.setattr(pipeline, "predict_batch", lambda crops, model_id="": [0.95] * len(crops))
    res_few = analyze_video(dummy_vid, model_id=MODEL_A_ID, num_frames=6)
    assert res_few.verdict == VERDICT_INCONCLUSIVE
    assert res_few.fake_score is None
    assert res_few.faces_found == 3
    assert len(res_few.frames) == 3
    assert any(f"minimum {MIN_VALID_FRAMES}" in w.lower() for w in res_few.warnings)

    # 3. Happy path + multi-face + delete_after=True removes file even on completion
    def _all_two(img: np.ndarray, frame_index: int = 0, timestamp_s: float = 0.0, **_kw: object) -> list[FaceCrop]:
        return [
            FaceCrop(image=np.zeros((120, 120, 3), dtype=np.uint8), bbox=(10, 20, 130, 140), det_confidence=0.95, frame_index=frame_index, timestamp_s=timestamp_s),
            FaceCrop(image=np.zeros((100, 100, 3), dtype=np.uint8), bbox=(190, 20, 290, 120), det_confidence=0.90, frame_index=frame_index, timestamp_s=timestamp_s),
        ]

    monkeypatch.setattr(pipeline, "detect_faces", _all_two)
    monkeypatch.setattr(pipeline, "predict_batch", lambda crops, model_id="": [0.92, 0.96, 0.10, 0.20, 0.15, 0.12][: len(crops)])
    res_ok = analyze_video(dummy_vid, model_id=MODEL_A_ID, num_frames=6, score_mode="crop", agg_method="top_k", delete_after=True)
    assert not dummy_vid.exists(), "delete_after=True must delete the video file after analysis"
    assert res_ok.verdict == VERDICT_MANIPULATED  # top-2 of [0.96, 0.92, ...] = 0.94 > 0.90
    assert res_ok.fake_score == pytest.approx(0.94)
    assert res_ok.faces_found == 6
    assert any("tracked the same primary person" in w.lower() for w in res_ok.warnings)

    # 4. File-like upload cleans up its temp file even if predict_batch crashes
    def _boom(*_a: object, **_kw: object) -> list[float]:
        raise RuntimeError("model crash")

    monkeypatch.setattr(pipeline, "predict_batch", _boom)
    upload = io.BytesIO(b"video-upload-bytes")
    upload.name = "test_upload.mp4"  # type: ignore[attr-defined]
    created_temps: list[Path] = []
    orig_mat = pipeline._materialize_temp_video

    def _spy_mat(v: object) -> tuple[Path, str]:
        p, nm = orig_mat(v)  # type: ignore[arg-type]
        created_temps.append(p)
        return p, nm

    monkeypatch.setattr(pipeline, "_materialize_temp_video", _spy_mat)
    res_err = analyze_video(upload, model_id=MODEL_A_ID, num_frames=6)
    assert res_err.verdict == VERDICT_INCONCLUSIVE
    assert res_err.fake_score is None
    assert created_temps and not created_temps[0].exists()


def test_analyze_video_defaults_are_full_and_median(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dummy_vid = tmp_path / "defaults.mp4"
    dummy_vid.write_bytes(b"bytes")
    frame_rgb = np.full((200, 300, 3), 100, dtype=np.uint8)
    seen_inputs: list[object] = []

    monkeypatch.setattr(pipeline, "validate_upload", lambda _p: ValidationResult(is_valid=True, media_type="video"))
    monkeypatch.setattr(pipeline, "sample_frames", lambda _p, num_frames=16: [(i, i * 0.5, frame_rgb) for i in range(6)])
    monkeypatch.setattr(
        pipeline,
        "detect_faces",
        lambda _img, frame_index=0, timestamp_s=0.0, **_kw: [
            FaceCrop(image=np.zeros((100, 100, 3), dtype=np.uint8), bbox=(10, 10, 110, 110), det_confidence=0.95, frame_index=frame_index, timestamp_s=timestamp_s)
        ],
    )

    def _capture(crops: list[object], model_id: str = "") -> list[float]:
        seen_inputs.extend(crops)
        # Outlier 0.99 should NOT push median above 0.05!
        return [0.01, 0.02, 0.03, 0.04, 0.05, 0.99]

    monkeypatch.setattr(pipeline, "predict_batch", _capture)
    res = analyze_video(dummy_vid, model_id=MODEL_A_ID, num_frames=6)

    assert len(seen_inputs) == 6
    assert all(isinstance(x, np.ndarray) and x.shape == (200, 300, 3) for x in seen_inputs)
    # median([0.01, 0.02, 0.03, 0.04, 0.05, 0.99]) = 0.035 < 0.05 -> Likely Real
    assert res.fake_score == pytest.approx(0.035)
    assert res.verdict == VERDICT_REAL


def test_private_model_missing_and_invalid_hf_token_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_classifier_cache()

    def _raise_401(*_a: object, **_kw: object) -> object:
        raise RuntimeError("401 Client Error: Unauthorized for url")

    monkeypatch.setattr(classifier.ViTImageProcessor, "from_pretrained", _raise_401)

    # 1. Missing HF_TOKEN gives a clear Streamlit Secrets instruction.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN is missing") as exc_missing:
        classifier.load_classifier(FINE_TUNED_MODEL_ID)
    assert "secrets.toml" in str(exc_missing.value)
    assert "Streamlit Community Cloud" in str(exc_missing.value)

    # 2. Invalid HF_TOKEN reports auth failure and never leaks the token value.
    fake_secret = "hf_TEST_NEVER_LEAK_TOKEN_987654"
    monkeypatch.setenv("HF_TOKEN", fake_secret)
    with pytest.raises(RuntimeError, match="failed authentication") as exc_invalid:
        classifier.load_classifier(FINE_TUNED_MODEL_ID)
    assert fake_secret not in str(exc_invalid.value)
    assert "never logged" in str(exc_invalid.value)
    clear_classifier_cache()
