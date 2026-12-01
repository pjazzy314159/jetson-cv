"""Runtime classifier descriptor binding (Phase 4.7G).

Reproducibility must be proven against the actual classifier object, not a
caller-supplied descriptor. Synthetic weights and fake torch/model doubles only;
no real checkpoint, camera or Jetson.
"""

import json
import os
import sys

import numpy as np
import pytest

from jetson_cv.runtime.events import (
    build_classifier_descriptor,
    compute_run_identity,
    validate_classifier_descriptor,
)
from jetson_cv.runtime.image_replay import (
    CLASSIFIER_ACTUAL,
    CLASSIFIER_TEST_DOUBLE,
    ImageSequenceError,
    MeanIntensityTestClassifier,
    bind_classifier_descriptor,
    derive_classifier_descriptor,
    run_image_replay,
)
from jetson_cv.runtime.roi import parse_roi_config
from jetson_cv.runtime.smallcnn import (
    SmallCNNClassifier,
    load_smallcnn_classifier,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(REPO_ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import image_replay  # noqa: E402

FRAME_W = 320
FRAME_H = 240
FAKE_SHA = "a" * 64
OTHER_SHA = "b" * 64


# ------------------------------------------------------------------ fixtures


def make_frame(a1=200, a2=0, background=30):
    image = np.full((FRAME_H, FRAME_W, 3), background, dtype=np.uint8)
    image[40:100, 40:100] = a1
    image[40:100, 180:240] = a2
    return image


def write_frame(directory, name="frame_000.png"):
    import cv2

    os.makedirs(str(directory), exist_ok=True)
    path = os.path.join(str(directory), name)
    cv2.imwrite(path, make_frame())
    return path


def roi_config():
    return parse_roi_config({
        "schema_version": 1,
        "camera_id": "synthetic-fixture",
        "reference_frame": {"width": FRAME_W, "height": FRAME_H},
        "coordinate_convention": "normalized_topleft_xy",
        "slots": [
            {"slot_id": "A1", "polygon": [[40 / 320.0, 40 / 240.0],
                                          [100 / 320.0, 40 / 240.0],
                                          [100 / 320.0, 100 / 240.0],
                                          [40 / 320.0, 100 / 240.0]]},
        ],
    })


class FakeTorch(object):
    """Minimal torch stand-in for the loader (no torch import)."""

    class _NoGrad(object):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _Cuda(object):
        @staticmethod
        def is_available():
            return True  # the fake "device" is always available

    cuda = _Cuda()

    def no_grad(self):
        return FakeTorch._NoGrad()

    def load(self, path, map_location=None):
        return {"w": 1}

    def from_numpy(self, array):
        raise AssertionError("inference is not exercised in binding tests")


class FakeModel(object):
    def __init__(self):
        self.moved_to = None
        self.loaded = None
        self.eval_called = False

    def load_state_dict(self, state, strict=True):
        self.loaded = (state, strict)

    def eval(self):
        self.eval_called = True
        return self

    def cuda(self):
        self.moved_to = "cuda"
        return self

    def __call__(self, tensor):  # pragma: no cover - not exercised here
        return tensor


def make_weight_file(tmp_path, content=b"SYNTHETIC_WEIGHTS"):
    import hashlib

    path = tmp_path / "weights.bin"
    path.write_bytes(content)
    return str(path), hashlib.sha256(content).hexdigest()


def load_fake_classifier(tmp_path, device="cpu"):
    path, sha = make_weight_file(tmp_path)
    classifier = load_smallcnn_classifier(
        path, sha, device=device,
        model_factory=lambda: FakeModel(), torch_module=FakeTorch(),
    )
    return classifier, sha


# ------------------------------------------------------------ test double


def test_supported_test_double_with_matching_descriptor_is_reproducible(tmp_path):
    path = write_frame(tmp_path / "f")
    classifier = MeanIntensityTestClassifier(threshold=127.5)
    report = run_image_replay([path], roi_config(), classifier)
    assert report["configuration"]["reproducible"] is True
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "threshold": 127.5}


def test_test_double_threshold_mismatch_is_rejected(tmp_path):
    path = write_frame(tmp_path / "f")
    with pytest.raises((ImageSequenceError, ValueError)):
        run_image_replay(
            [path], roi_config(), MeanIntensityTestClassifier(threshold=140.0),
            classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                                   "threshold": 127.5})


def test_lambda_without_metadata_stays_opaque(tmp_path):
    path = write_frame(tmp_path / "f")
    report = run_image_replay([path], roi_config(), lambda crop: 1)
    assert report["configuration"]["reproducible"] is False
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}


def test_custom_callable_with_fabricated_threshold_cannot_claim_reproducibility(
        tmp_path):
    class Sneaky(object):
        threshold = 127.5

        def __call__(self, crop):
            return 1

    path = write_frame(tmp_path / "f")
    # Auto-derivation must not trust a duck-typed attribute.
    report = run_image_replay([path], roi_config(), Sneaky())
    assert report["configuration"]["reproducible"] is False
    assert report["configuration"]["classifier_descriptor"]["opaque"] is True

    # An explicit reproducible claim for the same object is rejected.
    with pytest.raises(ImageSequenceError) as exc_info:
        run_image_replay(
            [path], roi_config(), Sneaky(),
            classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE,
                                   "threshold": 127.5})
    assert "MeanIntensityTestClassifier" in str(exc_info.value)


def test_explicit_opaque_descriptor_stays_non_reproducible(tmp_path):
    path = write_frame(tmp_path / "f")
    report = run_image_replay(
        [path], roi_config(), MeanIntensityTestClassifier(threshold=99.0),
        classifier_descriptor={"kind": CLASSIFIER_TEST_DOUBLE, "opaque": True})
    assert report["configuration"]["reproducible"] is False
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}


# ------------------------------------------------------------ smallcnn


def test_loader_retains_verified_sha_and_device(tmp_path):
    classifier, sha = load_fake_classifier(tmp_path, device="cpu")
    assert isinstance(classifier, SmallCNNClassifier)
    assert classifier.weight_sha256 == sha
    assert classifier.device == "cpu"


def test_loader_does_not_store_unverified_metadata(tmp_path):
    path, sha = make_weight_file(tmp_path)
    with pytest.raises(Exception):
        load_smallcnn_classifier(path, "0" * 64, device="cpu",
                                 model_factory=lambda: FakeModel(),
                                 torch_module=FakeTorch())
    # A mismatching expectation never produces a classifier at all.
    assert not os.path.exists(os.path.join(str(tmp_path), "nothing"))


def test_cuda_loaded_object_reports_cuda(tmp_path):
    classifier, sha = load_fake_classifier(tmp_path, device="cuda")
    assert classifier.device == "cuda"
    assert classifier.weight_sha256 == sha


def test_matching_cpu_descriptor_is_accepted(tmp_path):
    path = write_frame(tmp_path / "f")
    classifier, sha = load_fake_classifier(tmp_path, device="cpu")
    report = run_image_replay(
        [path], roi_config(), classifier,
        classifier_kind=CLASSIFIER_ACTUAL,
        classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                               "weight_sha256": sha, "device": "cpu"})
    assert report["configuration"]["reproducible"] is True
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_ACTUAL, "weight_sha256": sha, "device": "cpu"}


def test_matching_cuda_descriptor_is_accepted(tmp_path):
    path = write_frame(tmp_path / "f")
    classifier, sha = load_fake_classifier(tmp_path, device="cuda")
    report = run_image_replay(
        [path], roi_config(), classifier,
        classifier_kind=CLASSIFIER_ACTUAL,
        classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                               "weight_sha256": sha, "device": "cuda"})
    assert report["configuration"]["reproducible"] is True


def test_mismatching_sha_is_rejected(tmp_path):
    path = write_frame(tmp_path / "f")
    classifier, sha = load_fake_classifier(tmp_path)
    with pytest.raises(ImageSequenceError) as exc_info:
        run_image_replay(
            [path], roi_config(), classifier,
            classifier_kind=CLASSIFIER_ACTUAL,
            classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                                   "weight_sha256": OTHER_SHA,
                                   "device": "cpu"})
    assert "verified SHA" in str(exc_info.value)


def test_mismatching_device_is_rejected(tmp_path):
    path = write_frame(tmp_path / "f")
    classifier, sha = load_fake_classifier(tmp_path, device="cpu")
    with pytest.raises(ImageSequenceError) as exc_info:
        run_image_replay(
            [path], roi_config(), classifier,
            classifier_kind=CLASSIFIER_ACTUAL,
            classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                                   "weight_sha256": sha, "device": "cuda"})
    assert "does not match the classifier device" in str(exc_info.value)


def test_instance_without_verified_sha_is_never_reproducible(tmp_path):
    path = write_frame(tmp_path / "f")
    classifier = SmallCNNClassifier(FakeModel(), FakeTorch(), "cpu")
    assert classifier.weight_sha256 is None
    report = run_image_replay([path], roi_config(), classifier,
                              classifier_kind=CLASSIFIER_ACTUAL)
    assert report["configuration"]["reproducible"] is False
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_ACTUAL, "opaque": True}

    with pytest.raises(ImageSequenceError):
        run_image_replay(
            [path], roi_config(), classifier,
            classifier_kind=CLASSIFIER_ACTUAL,
            classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                                   "weight_sha256": FAKE_SHA,
                                   "device": "cpu"})


def test_arbitrary_callable_cannot_claim_actual_smallcnn(tmp_path):
    path = write_frame(tmp_path / "f")

    class Impostor(object):
        weight_sha256 = FAKE_SHA
        device = "cpu"

        def __call__(self, crop):
            return 1

    with pytest.raises(ImageSequenceError) as exc_info:
        run_image_replay(
            [path], roi_config(), Impostor(),
            classifier_kind=CLASSIFIER_ACTUAL,
            classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                                   "weight_sha256": FAKE_SHA,
                                   "device": "cpu"})
    assert "SmallCNNClassifier" in str(exc_info.value)

    # Auto-derivation is opaque for the same object.
    assert derive_classifier_descriptor(
        Impostor(), CLASSIFIER_ACTUAL) == {"kind": CLASSIFIER_ACTUAL,
                                           "opaque": True}


def test_lambda_cannot_claim_actual_smallcnn(tmp_path):
    path = write_frame(tmp_path / "f")
    with pytest.raises(ImageSequenceError):
        run_image_replay(
            [path], roi_config(), lambda crop: 0,
            classifier_kind=CLASSIFIER_ACTUAL,
            classifier_descriptor={"kind": CLASSIFIER_ACTUAL,
                                   "weight_sha256": FAKE_SHA,
                                   "device": "cpu"})


# ------------------------------------------------------- binding unit level


def test_bind_accepts_matching_objects():
    classifier = MeanIntensityTestClassifier(threshold=100.0)
    bound = bind_classifier_descriptor(
        classifier,
        {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 100.0},
        CLASSIFIER_TEST_DOUBLE)
    assert bound == {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 100.0}


def test_bind_rejects_type_substitution():
    class Subclass(MeanIntensityTestClassifier):
        pass

    classifier = Subclass(threshold=100.0)
    with pytest.raises(ImageSequenceError):
        bind_classifier_descriptor(
            classifier,
            {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 100.0},
            CLASSIFIER_TEST_DOUBLE)


def test_bind_passes_through_opaque_for_unknown_callable():
    bound = bind_classifier_descriptor(
        lambda crop: 0, {"kind": CLASSIFIER_TEST_DOUBLE, "opaque": True},
        CLASSIFIER_TEST_DOUBLE)
    assert bound == {"kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}


def test_schema_validation_alone_cannot_prove_behaviour():
    # events.validate_classifier_descriptor() is object-free: a structurally
    # valid actual_smallcnn descriptor passes even though no classifier exists.
    descriptor = validate_classifier_descriptor(
        {"kind": CLASSIFIER_ACTUAL, "weight_sha256": FAKE_SHA,
         "device": "cpu"}, CLASSIFIER_ACTUAL)
    assert descriptor["weight_sha256"] == FAKE_SHA
    # Only the runtime binding can reject an object that does not match.
    with pytest.raises(ImageSequenceError):
        bind_classifier_descriptor(
            lambda crop: 0, descriptor, CLASSIFIER_ACTUAL)


def test_identity_is_deterministic_for_identical_bound_descriptors():
    classifier = MeanIntensityTestClassifier(threshold=127.5)
    descriptor = derive_classifier_descriptor(classifier,
                                              CLASSIFIER_TEST_DOUBLE)
    first = compute_run_identity(["a" * 64], roi_config(), 1, 12.0, 8,
                                 classifier_descriptor=descriptor)
    second = compute_run_identity(["a" * 64], roi_config(), 1, 12.0, 8,
                                  classifier_descriptor=descriptor)
    assert first["run_fingerprint"] == second["run_fingerprint"]
    assert first["reproducible"] is True


# --------------------------------------------------------------------- CLI


def test_cli_default_path_is_reproducible(tmp_path):
    path = write_frame(tmp_path / "frames")
    manifest = os.path.join(str(tmp_path), "manifest.json")
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump(["frames/frame_000.png"], handle)
    roi = os.path.join(str(tmp_path), "roi.json")
    with open(roi, "w", encoding="utf-8") as handle:
        json.dump({"schema_version": 1, "camera_id": "c",
                   "reference_frame": {"width": FRAME_W, "height": FRAME_H},
                   "coordinate_convention": "normalized_topleft_xy",
                   "slots": [{"slot_id": "A1",
                              "polygon": [[40 / 320.0, 40 / 240.0],
                                          [100 / 320.0, 40 / 240.0],
                                          [100 / 320.0, 100 / 240.0],
                                          [40 / 320.0, 100 / 240.0]]}]}, handle)
    out = os.path.join(str(tmp_path), "report.json")
    code = image_replay.main(["--manifest", manifest, "--roi", roi,
                              "--out", out])
    assert code == 0
    with open(out, encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["configuration"]["reproducible"] is True
    assert report["configuration"]["classifier_descriptor"] == {
        "kind": CLASSIFIER_TEST_DOUBLE, "threshold": 127.5}
    assert path is not None  # fixture used


def test_cli_smallcnn_descriptor_uses_instance_metadata(tmp_path, monkeypatch):
    # The CLI must derive the descriptor from the loaded instance, not from the
    # --weights-sha256/--device arguments it was given.
    weight, sha = make_weight_file(tmp_path)
    loaded = load_smallcnn_classifier(
        weight, sha, device="cpu",
        model_factory=lambda: FakeModel(), torch_module=FakeTorch())

    import jetson_cv.runtime.smallcnn as smallcnn_module

    monkeypatch.setattr(smallcnn_module, "load_smallcnn_classifier",
                        lambda *a, **k: loaded)
    args = image_replay.build_parser().parse_args(
        ["--manifest", "m.json", "--roi", "r.json", "--weights", weight,
         "--weights-sha256", sha, "--device", "cpu"])
    classifier, kind, descriptor = image_replay.build_classifier(args)
    assert kind == CLASSIFIER_ACTUAL
    assert classifier is loaded
    assert descriptor == {"kind": CLASSIFIER_ACTUAL, "weight_sha256": sha,
                          "device": "cpu"}


def test_descriptor_construction_is_never_caller_asserted():
    # build_classifier_descriptor() remains a schema helper: it cannot inspect
    # objects, so callers must not rely on it for runtime claims.
    descriptor = build_classifier_descriptor(CLASSIFIER_TEST_DOUBLE,
                                             threshold=127.5)
    assert descriptor == {"kind": CLASSIFIER_TEST_DOUBLE, "threshold": 127.5}


# ---------------------------------------------------------------------------
# Phase 4.7H — Verified SmallCNN metadata construction guard
# ---------------------------------------------------------------------------


def test_public_constructor_rejects_caller_asserted_weight_sha256():
    with pytest.raises(TypeError):
        SmallCNNClassifier(FakeModel(), FakeTorch(), "cpu",
                           weight_sha256=FAKE_SHA)


def test_public_constructor_sets_weight_sha256_none_and_read_only():
    classifier = SmallCNNClassifier(FakeModel(), FakeTorch(), "cpu")
    assert classifier.weight_sha256 is None
    with pytest.raises(AttributeError):
        classifier.weight_sha256 = FAKE_SHA


def test_internal_verified_factory_requires_module_token():
    from jetson_cv.runtime.smallcnn import SmallCNNWeightError

    with pytest.raises(SmallCNNWeightError):
        SmallCNNClassifier._from_verified_weights(
            FakeModel(), FakeTorch(), "cpu", FAKE_SHA)
    with pytest.raises(SmallCNNWeightError):
        SmallCNNClassifier._from_verified_weights(
            FakeModel(), FakeTorch(), "cpu", FAKE_SHA, _token=object())


def test_loader_stores_digest_returned_by_verify_weight_file(
        tmp_path, monkeypatch):
    import jetson_cv.runtime.smallcnn as smallcnn_module

    weight, actual_sha = make_weight_file(tmp_path)
    returned_sha = "b" * 64
    calls = []

    def fake_verify(path, expected):
        calls.append((str(path), expected))
        return returned_sha

    monkeypatch.setattr(smallcnn_module, "verify_weight_file", fake_verify)
    classifier = smallcnn_module.load_smallcnn_classifier(
        weight, actual_sha, device="cpu",
        model_factory=lambda: FakeModel(), torch_module=FakeTorch())
    assert calls == [(weight, actual_sha)]
    assert classifier.weight_sha256 == returned_sha
    assert classifier.weight_sha256 != actual_sha


def test_loader_mismatching_sha_returns_no_classifier(tmp_path):
    from jetson_cv.runtime.smallcnn import SmallCNNWeightError

    weight, _ = make_weight_file(tmp_path)
    with pytest.raises(SmallCNNWeightError):
        load_smallcnn_classifier(
            weight, OTHER_SHA, device="cpu",
            model_factory=lambda: FakeModel(), torch_module=FakeTorch())


def test_loader_failed_model_load_returns_no_classifier(tmp_path):
    from jetson_cv.runtime.smallcnn import SmallCNNWeightError

    weight, sha = make_weight_file(tmp_path)

    class BrokenTorch(FakeTorch):
        def load(self, *args, **kwargs):
            raise RuntimeError("corrupt state dict")

    with pytest.raises(SmallCNNWeightError):
        load_smallcnn_classifier(
            weight, sha, device="cpu",
            model_factory=lambda: FakeModel(), torch_module=BrokenTorch())
