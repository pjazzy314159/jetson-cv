"""SmallCNN adapter unit tests (Windows, synthetic fixtures only).

No real weights, dataset crops, or accuracy metrics are used here. Loader tests
use a temporary hash-verified SYNTHETIC artifact plus an injected fake model
factory and fake torch module. Architecture tests use the real torch install
to verify the exact reference structure without loading any checkpoint.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jetson_cv.runtime import smallcnn
from jetson_cv.runtime.smallcnn import (
    NANO_WEIGHT_SHA256,
    SMALLCNN_INPUT_SIZE,
    SmallCNNClassifier,
    SmallCNNDeviceError,
    SmallCNNError,
    SmallCNNInputError,
    SmallCNNPredictionError,
    SmallCNNWeightError,
    create_smallcnn_model,
    is_valid_binary_prediction,
    load_smallcnn_classifier,
    preprocess_crop,
    verify_weight_file,
)


def synthetic_bgr(height=48, width=64, value=10):
    """SYNTHETIC_TEST_FIXTURE: uniform BGR crop."""
    return np.full((height, width, 3), value, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Fake torch / model doubles for loader tests (no real torch needed).
# ---------------------------------------------------------------------------

class FakeCuda(object):
    def __init__(self, available):
        self._available = available

    def is_available(self):
        return self._available


class FakeNoGrad(object):
    def __init__(self, record):
        self._record = record

    def __call__(self):
        return self

    def __enter__(self):
        self._record.append(True)
        return self

    def __exit__(self, *exc):
        return False


class FakeTensor(object):
    def __init__(self, prediction=None, fail_argmax=False):
        self._prediction = prediction
        self._fail_argmax = fail_argmax
        self.cuda_calls = 0

    def cuda(self):
        self.cuda_calls += 1
        return self

    def argmax(self, dim):
        assert dim == 1
        if self._fail_argmax:
            raise RuntimeError("no argmax")
        return FakeArgmax(self._prediction)


class FakeArgmax(object):
    def __init__(self, prediction):
        self._prediction = prediction

    def item(self):
        if callable(self._prediction):
            return self._prediction()
        return self._prediction


class FakeTorch(object):
    def __init__(self, cuda_available=True, prediction=1):
        self.cuda = FakeCuda(cuda_available)
        self._prediction = prediction
        self.no_grad_calls = []
        self.from_numpy_inputs = []
        self.loaded = {}

    def no_grad(self):
        return FakeNoGrad(self.no_grad_calls)

    def from_numpy(self, array):
        self.from_numpy_inputs.append(array)
        return FakeTensor(prediction=self._prediction)

    def load(self, path, map_location=None):
        self.loaded["path"] = path
        self.loaded["map_location"] = map_location
        return {"SYNTHETIC": True}


class FakeModel(object):
    def __init__(self, state=None, fail_load=False, prediction=1):
        self.state = state
        self.fail_load = fail_load
        self.prediction = prediction
        self.load_calls = []
        self.eval_calls = 0
        self.cuda_calls = 0

    def load_state_dict(self, state, strict=True):
        self.load_calls.append((state, strict))
        if self.fail_load:
            raise RuntimeError("strict load failed")
        if strict is not True:
            raise AssertionError("strict must be True")
        self.state = state

    def eval(self):
        self.eval_calls += 1

    def cuda(self):
        self.cuda_calls += 1
        return self

    def __call__(self, tensor):
        return FakeTensor(prediction=self.prediction)


def write_synthetic_weights(tmp_path, payload=b"SYNTHETIC_TEST_FIXTURE"):
    path = tmp_path / "synthetic_weights.pt"
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    return str(path), digest


# ---------------------------------------------------------------------------
# Import boundaries / lazy imports.
# ---------------------------------------------------------------------------

def test_import_does_not_pull_torch_or_cv2():
    """Genuinely isolated check: a fresh interpreter importing only the
    adapter must not have torch/cv2 in sys.modules."""
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root / "src") + (
        os.pathsep + existing if existing else ""
    )
    code = (
        "import sys\n"
        "import jetson_cv.runtime.smallcnn\n"
        "forbidden = [name for name in ('cv2', 'torch') "
        "if name in sys.modules]\n"
        "print(','.join(forbidden))\n"
        "sys.exit(1 if forbidden else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_adapter_source_has_no_top_level_ml_imports():
    from jetson_cv.runtime import smallcnn

    text = Path(smallcnn.__file__).read_text(encoding="utf-8")
    top_level = [
        line.strip()
        for line in text.splitlines()
        if line.startswith(("import ", "from "))
    ]
    assert not any(
        entry.startswith("import torch")
        or entry.startswith("import cv2")
        or entry.startswith("from torch")
        or entry.startswith("from cv2")
        for entry in top_level
    )


def test_runtime_py36_checker_covers_smallcnn():
    import sys
    from pathlib import Path

    repo_root = Path(smallcnn.__file__).resolve().parents[3]
    sys.path.insert(0, str(repo_root / "reports" / "consolidation"))
    import check_py36_syntax

    problems = check_py36_syntax.check_file(smallcnn.__file__)
    assert problems == []


# ---------------------------------------------------------------------------
# Weight integrity.
# ---------------------------------------------------------------------------

def test_verify_weight_file_match(tmp_path):
    path, digest = write_synthetic_weights(tmp_path)
    assert verify_weight_file(path, digest) == digest.lower()


def test_verify_weight_file_mismatch(tmp_path):
    path, _digest = write_synthetic_weights(tmp_path)
    with pytest.raises(SmallCNNWeightError):
        verify_weight_file(path, "0" * 64)


def test_verify_weight_file_missing():
    with pytest.raises(SmallCNNWeightError):
        verify_weight_file("definitely-absent.pt", "a" * 64)


def test_verify_weight_file_requires_expected_hash(tmp_path):
    path, _digest = write_synthetic_weights(tmp_path)
    with pytest.raises(SmallCNNWeightError):
        verify_weight_file(path, "")


def test_loader_requires_explicit_path_and_hash():
    with pytest.raises(SmallCNNWeightError):
        load_smallcnn_classifier(None, "a" * 64, device="cpu")
    with pytest.raises(SmallCNNWeightError):
        load_smallcnn_classifier("some.pt", "", device="cpu")


def test_loader_strict_eval_and_device_cpu(tmp_path):
    path, digest = write_synthetic_weights(tmp_path)
    holder = {}
    fake_torch = FakeTorch(cuda_available=False, prediction=1)

    def factory():
        model = FakeModel()
        holder["model"] = model
        return model

    classifier = load_smallcnn_classifier(
        path, digest, device="cpu", model_factory=factory,
        torch_module=fake_torch,
    )
    assert isinstance(classifier, SmallCNNClassifier)
    assert classifier.device == "cpu"
    model = holder["model"]
    assert model.load_calls and model.load_calls[0][1] is True
    assert model.eval_calls == 1
    assert model.cuda_calls == 0
    assert fake_torch.loaded["map_location"] == "cpu"


def test_loader_cuda_moves_model(tmp_path):
    path, digest = write_synthetic_weights(tmp_path)
    holder = {}
    fake_torch = FakeTorch(cuda_available=True, prediction=0)

    def factory():
        model = FakeModel()
        holder["model"] = model
        return model

    classifier = load_smallcnn_classifier(
        path, digest, device="cuda", model_factory=factory,
        torch_module=fake_torch,
    )
    assert classifier.device == "cuda"
    assert holder["model"].cuda_calls == 1


def test_loader_cuda_required_refuses_silent_cpu_fallback(tmp_path):
    path, digest = write_synthetic_weights(tmp_path)
    fake_torch = FakeTorch(cuda_available=False)
    with pytest.raises(SmallCNNDeviceError):
        load_smallcnn_classifier(
            path, digest, device="cuda", model_factory=FakeModel,
            torch_module=fake_torch,
        )


def test_loader_rejects_bad_device(tmp_path):
    path, digest = write_synthetic_weights(tmp_path)
    with pytest.raises(SmallCNNDeviceError):
        load_smallcnn_classifier(
            path, digest, device="tpu", model_factory=FakeModel,
            torch_module=FakeTorch(),
        )


def test_loader_strict_failure_surfaced(tmp_path):
    path, digest = write_synthetic_weights(tmp_path)

    def factory():
        return FakeModel(fail_load=True)

    with pytest.raises(SmallCNNWeightError):
        load_smallcnn_classifier(
            path, digest, device="cpu", model_factory=factory,
            torch_module=FakeTorch(cuda_available=False),
        )


# ---------------------------------------------------------------------------
# Architecture structure (real torch, no checkpoint).
# ---------------------------------------------------------------------------

def test_reference_architecture_structure_real_torch():
    torch = pytest.importorskip("torch")
    model = create_smallcnn_model(torch_module=torch)
    assert hasattr(model, "f") and hasattr(model, "c")
    f_layers = list(model.f)
    c_layers = list(model.c)
    assert len(f_layers) == 9
    assert len(c_layers) == 4
    # f: Conv-ReLU-Pool-Conv-ReLU-Pool-Conv-ReLU-AdaptivePool
    assert isinstance(f_layers[0], torch.nn.Conv2d)
    assert isinstance(f_layers[1], torch.nn.ReLU)
    assert isinstance(f_layers[2], torch.nn.MaxPool2d)
    assert isinstance(f_layers[3], torch.nn.Conv2d)
    assert isinstance(f_layers[5], torch.nn.MaxPool2d)
    assert isinstance(f_layers[6], torch.nn.Conv2d)
    assert isinstance(f_layers[8], torch.nn.AdaptiveAvgPool2d)
    assert (f_layers[0].in_channels, f_layers[0].out_channels) == (3, 16)
    assert tuple(f_layers[0].kernel_size) == (5, 5)
    assert tuple(f_layers[0].stride) == (2, 2)
    assert tuple(f_layers[0].padding) == (2, 2)
    assert (f_layers[3].in_channels, f_layers[3].out_channels) == (16, 32)
    assert tuple(f_layers[3].kernel_size) == (3, 3)
    assert (f_layers[6].in_channels, f_layers[6].out_channels) == (32, 64)
    assert isinstance(c_layers[0], torch.nn.Flatten)
    assert isinstance(c_layers[1], torch.nn.Linear)
    assert (c_layers[1].in_features, c_layers[1].out_features) == (64 * 16, 64)
    assert isinstance(c_layers[3], torch.nn.Linear)
    assert (c_layers[3].in_features, c_layers[3].out_features) == (64, 2)


def test_reference_state_dict_keys_real_torch():
    torch = pytest.importorskip("torch")
    model = create_smallcnn_model(torch_module=torch)
    keys = set(model.state_dict().keys())
    expected = {
        "f.0.weight", "f.0.bias",
        "f.3.weight", "f.3.bias",
        "f.6.weight", "f.6.bias",
        "c.1.weight", "c.1.bias",
        "c.3.weight", "c.3.bias",
    }
    assert keys == expected


def test_forward_output_shape_real_torch():
    torch = pytest.importorskip("torch")
    model = create_smallcnn_model(torch_module=torch)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 128, 128))
    assert tuple(out.shape) == (1, 2)


# ---------------------------------------------------------------------------
# Preprocessing exactness.
# ---------------------------------------------------------------------------

def test_preprocess_output_shape_dtype_and_scale():
    out = preprocess_crop(synthetic_bgr(value=200))
    assert out.shape == (1, 3, SMALLCNN_INPUT_SIZE, SMALLCNN_INPUT_SIZE)
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
    assert float(out.max()) == pytest.approx(200.0 / 255.0)


def test_preprocess_bgr_to_rgb_channel_order():
    import cv2

    # Pure blue in BGR -> blue channel max after conversion to RGB.
    crop = np.zeros((64, 64, 3), dtype=np.uint8)
    crop[:, :, 0] = 255
    out = preprocess_crop(crop)
    red = out[0, 0]
    green = out[0, 1]
    blue = out[0, 2]
    assert float(red.mean()) == pytest.approx(0.0)
    assert float(green.mean()) == pytest.approx(0.0)
    assert float(blue.mean()) == pytest.approx(1.0)
    # Cross-check channel swap against raw cv2 on one pixel.
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    assert int(rgb[0, 0, 0]) == 0
    assert int(rgb[0, 0, 2]) == 255


def test_preprocess_resize_exact_128_and_matches_default():
    import cv2

    crop = np.zeros((64, 96, 3), dtype=np.uint8)
    for y in range(64):
        for x in range(96):
            crop[y, x, :] = (x * 3 + y) % 256
    out = preprocess_crop(crop)
    assert out.shape == (1, 3, 128, 128)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    default = cv2.resize(rgb, (128, 128)).astype(np.float32) / 255.0
    np.testing.assert_allclose(
        out[0].transpose(1, 2, 0), default, rtol=0, atol=0
    )


def test_preprocess_does_not_mutate_input():
    crop = synthetic_bgr(value=77)
    before = crop.copy()
    preprocess_crop(crop)
    np.testing.assert_array_equal(crop, before)


def test_preprocess_rejects_invalid_crops():
    with pytest.raises(SmallCNNInputError):
        preprocess_crop(None)
    with pytest.raises(SmallCNNInputError):
        preprocess_crop(np.zeros((32, 32), dtype=np.uint8))


# ---------------------------------------------------------------------------
# Inference behavior with fakes (deterministic, no hardware).
# ---------------------------------------------------------------------------

def _cpu_classifier_with_fake(prediction=1, cuda_available=False):
    fake_torch = FakeTorch(
        cuda_available=cuda_available, prediction=prediction
    )
    model = FakeModel(prediction=prediction)
    classifier = SmallCNNClassifier(model, fake_torch, "cpu")
    return classifier, fake_torch


def test_classifier_returns_binary_int_and_uses_no_grad():
    classifier, fake_torch = _cpu_classifier_with_fake(prediction=1)
    result = classifier(synthetic_bgr())
    assert result == 1
    assert type(result) is int
    assert fake_torch.no_grad_calls == [True]
    assert fake_torch.from_numpy_inputs[0].shape == (1, 3, 128, 128)


def test_classifier_repeated_inference_deterministic():
    classifier, _fake = _cpu_classifier_with_fake(prediction=0)
    crop = synthetic_bgr(value=33)
    assert [classifier(crop) for _ in range(3)] == [0, 0, 0]


def test_classifier_input_unchanged_after_inference():
    classifier, _fake = _cpu_classifier_with_fake(prediction=1)
    crop = synthetic_bgr(value=44)
    before = crop.copy()
    classifier(crop)
    np.testing.assert_array_equal(crop, before)


def test_classifier_rejects_non_binary_model_output():
    for bad in (2, -1, 1.5, "1", None, [1], np.array([1])):
        fake_torch = FakeTorch(cuda_available=False, prediction=bad)
        classifier = SmallCNNClassifier(
            FakeModel(prediction=bad), fake_torch, "cpu"
        )
        with pytest.raises(SmallCNNPredictionError):
            classifier(synthetic_bgr())


def test_classifier_surfaces_argmax_failure():
    class FailModel(FakeModel):
        def __call__(self, tensor):
            return FakeTensor(fail_argmax=True)

    classifier = SmallCNNClassifier(
        FailModel(), FakeTorch(cuda_available=False), "cpu"
    )
    with pytest.raises(SmallCNNPredictionError):
        classifier(synthetic_bgr())


def test_is_valid_binary_prediction_helper():
    assert is_valid_binary_prediction(0) is True
    assert is_valid_binary_prediction(1) is True
    assert is_valid_binary_prediction(np.int64(1)) is True
    for bad in (None, 2, -1, True, 1.0, "1", [1], float("nan")):
        assert is_valid_binary_prediction(bad) is False


def test_nano_weight_hash_constant_matches_provenance():
    assert NANO_WEIGHT_SHA256 == (
        "427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc"
    )


def test_smallcnn_error_hierarchy():
    assert issubclass(SmallCNNWeightError, SmallCNNError)
    assert issubclass(SmallCNNInputError, ValueError)
