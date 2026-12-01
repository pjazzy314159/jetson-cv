"""SmallCNN occupancy-classifier adapter (Python 3.6 compatible).

Wraps the verified Nano ``SmallCNN`` (``reports/device_audit/raw/nano_replay.py``,
SHA-256 ``897edc49...e363303``) for use as the injected classifier of the Phase
4.2 B2 per-slot controller. No camera, ROI, training, or benchmark logic lives
here.

Reference preprocessing (exact)::

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_LINEAR)
    scaled = resized.astype(numpy.float32) / 255.0
    nchw = scaled.transpose(2, 0, 1)[numpy.newaxis, ...]  # batch 1
    tensor = torch.from_numpy(nchw)                        # CUDA when selected
    with torch.no_grad():
        prediction = int(model(tensor).argmax(1).item())   # 0 or 1

The interpolation argument is explicit and tested to match the OpenCV default
(``INTER_LINEAR``) used by the Nano reference. ``torch`` and ``cv2`` are
imported lazily inside functions so importing this module never requires them.
"""

import hashlib
import os

import numpy as np

from .b2 import B2ClassifierError, B2InputError
from .frame_source import validate_frame_image, FrameValidationError

SMALLCNN_INPUT_SIZE = 128
SMALLCNN_NUM_CLASSES = 2

NANO_WEIGHT_PATH = os.path.expanduser("~/cls_full.pt")
NANO_WEIGHT_SHA256 = (
    "427ddc08d7c32a553823758949a986892e6950da22589c37e971ed152abb31dc"
)
NANO_REFERENCE_SHA256 = (
    "897edc49034cd4a3fbd73ca8030d8ec5bf5478526e098394861ddf007e363303"
)

_CPU = "cpu"
_CUDA = "cuda"
_SUPPORTED_DEVICES = (_CPU, _CUDA)


class SmallCNNError(Exception):
    """Base class for SmallCNN adapter failures."""


class SmallCNNWeightError(SmallCNNError):
    """Raised when a weight file is missing, unreadable, or mismatched."""


class SmallCNNInputError(SmallCNNError, ValueError):
    """Raised for an invalid crop supplied to the adapter."""


class SmallCNNDeviceError(SmallCNNError):
    """Raised when the requested device is unavailable or unsupported."""


class SmallCNNPredictionError(SmallCNNError):
    """Raised when model output cannot be reduced to a binary class ID."""


def _import_cv2():
    import cv2

    return cv2


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise SmallCNNError(
            "PyTorch is required for SmallCNN inference: %s" % (exc,)
        )
    return torch


def _validated_crop(crop):
    if crop is None:
        raise SmallCNNInputError("crop is required")
    try:
        return validate_frame_image(crop)
    except FrameValidationError as exc:
        raise SmallCNNInputError("invalid BGR crop: %s" % (exc,))


def preprocess_crop(crop):
    """Preprocess a BGR crop to NCHW float32 in [0, 1].

    Returns an array of shape ``(1, 3, 128, 128)``. The input array is never
    mutated; a defensive copy is converted so read-only or shared buffers are
    safe.
    """
    validated = _validated_crop(crop)
    cv2 = _import_cv2()
    # Defensive copy: cvtColor must not see a buffer we later mutate, and the
    # caller's array must never be altered by preprocessing.
    source = np.array(validated, copy=True)
    rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        rgb,
        (SMALLCNN_INPUT_SIZE, SMALLCNN_INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )
    scaled = resized.astype(np.float32) / 255.0
    nchw = scaled.transpose(2, 0, 1)[np.newaxis, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def _assemble(torch_module):
    nn = torch_module.nn

    class SmallCNN(nn.Module):
        def __init__(self):
            super(SmallCNN, self).__init__()
            self.f = nn.Sequential(
                nn.Conv2d(3, 16, 5, 2, 2),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, 1, 1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, 1, 1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(4),
            )
            self.c = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 16, 64),
                nn.ReLU(),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            return self.c(self.f(x))

    return SmallCNN()


def create_smallcnn_model(torch_module=None):
    """Create an uninitialized SmallCNN with the exact reference structure."""
    if torch_module is None:
        torch_module = _import_torch()
    return _assemble(torch_module)


def verify_weight_file(path, expected_sha256):
    """Compute SHA-256 of ``path`` and compare to ``expected_sha256``.

    Returns the lowercase hex digest on success. Raises
    :class:`SmallCNNWeightError` for missing/unreadable files, an empty
    expected hash, or any mismatch.
    """
    if not expected_sha256 or not isinstance(expected_sha256, str):
        raise SmallCNNWeightError("an expected SHA-256 hex digest is required")
    expected = expected_sha256.strip().lower()
    if not expected:
        raise SmallCNNWeightError("an expected SHA-256 hex digest is required")
    try:
        handle = open(str(path), "rb")
    except (IOError, OSError) as exc:
        raise SmallCNNWeightError(
            "cannot read weight file %r: %s" % (str(path), exc)
        )
    digest = hashlib.sha256()
    try:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    finally:
        handle.close()
    actual = digest.hexdigest().lower()
    if actual != expected:
        raise SmallCNNWeightError(
            "weight SHA-256 mismatch for %r: expected %s, got %s"
            % (str(path), expected, actual)
        )
    return actual


def _resolve_device(torch_module, device):
    if device not in _SUPPORTED_DEVICES:
        raise SmallCNNDeviceError(
            "device must be one of %r, got %r"
            % (list(_SUPPORTED_DEVICES), device)
        )
    if device == _CUDA:
        cuda = getattr(torch_module, "cuda", None)
        is_available = getattr(cuda, "is_available", None) if cuda else None
        available = bool(is_available() if callable(is_available) else False)
        if not available:
            raise SmallCNNDeviceError(
                "device 'cuda' was explicitly requested but CUDA is not "
                "available; refusing silent CPU fallback"
            )
    return device


def _tensor_from_nchw(torch_module, nchw, device):
    tensor = torch_module.from_numpy(nchw)
    if device == _CUDA:
        tensor = tensor.cuda()
    return tensor


def _predict_tensor(model, tensor, torch_module):
    no_grad = getattr(torch_module, "no_grad", None)
    if no_grad is None:
        raise SmallCNNError("torch module has no no_grad context")
    with no_grad():
        output = model(tensor)
    argmax = getattr(output, "argmax", None)
    if argmax is None:
        raise SmallCNNPredictionError(
            "model output has no argmax: %r" % (output,)
        )
    try:
        values = argmax(1)
    except Exception as exc:
        raise SmallCNNPredictionError(
            "model argmax(1) failed: %s" % (exc,)
        )
    item = getattr(values, "item", None)
    if item is None:
        raise SmallCNNPredictionError(
            "model output is not reducible to a scalar: %r" % (values,)
        )
    try:
        prediction = item()
    except Exception as exc:
        raise SmallCNNPredictionError(
            "model output item() failed: %s" % (exc,)
        )
    if isinstance(prediction, bool):
        raise SmallCNNPredictionError(
            "model returned non-binary prediction %r" % (prediction,)
        )
    if isinstance(prediction, np.integer):
        prediction = int(prediction)
    if not isinstance(prediction, int):
        raise SmallCNNPredictionError(
            "model returned non-binary prediction %r" % (prediction,)
        )
    if prediction not in (0, 1):
        raise SmallCNNPredictionError(
            "model returned non-binary prediction %r" % (prediction,)
        )
    return prediction


_VERIFICATION_TOKEN = object()


class SmallCNNClassifier(object):
    """Callable BGR-crop classifier backed by a loaded SmallCNN.

    Each instance owns its model; no state is shared across instances unless
    the caller explicitly shares a model object. The input crop is never
    mutated.

    ``weight_sha256`` is read-only provenance: it is set **only** by
    :func:`load_smallcnn_classifier` from the digest that
    :func:`verify_weight_file` computed and matched. Direct public
    construction always produces an unverified instance with
    ``weight_sha256 is None``.
    """

    def __init__(self, model, torch_module, device):
        if model is None:
            raise SmallCNNError("a loaded model is required")
        if torch_module is None:
            raise SmallCNNError("a torch module is required")
        if device not in _SUPPORTED_DEVICES:
            raise SmallCNNDeviceError(
                "device must be one of %r, got %r"
                % (list(_SUPPORTED_DEVICES), device)
            )
        self._model = model
        self._torch = torch_module
        self._device = device
        self._weight_sha256 = None

    @classmethod
    def _from_verified_weights(
        cls, model, torch_module, device, verified_sha256, _token=None
    ):
        """Internal factory used solely by :func:`load_smallcnn_classifier`."""
        if _token is not _VERIFICATION_TOKEN:
            raise SmallCNNWeightError(
                "verified weight metadata can only be attached by "
                "load_smallcnn_classifier()"
            )
        if not isinstance(verified_sha256, str) or len(verified_sha256) != 64:
            raise SmallCNNWeightError(
                "verified weight SHA-256 must be a 64-character hex digest"
            )
        try:
            int(verified_sha256, 16)
        except ValueError:
            raise SmallCNNWeightError(
                "verified weight SHA-256 must be hexadecimal"
            )
        instance = cls(model, torch_module, device)
        instance._weight_sha256 = verified_sha256.lower()
        return instance

    @property
    def device(self):
        return self._device

    @property
    def weight_sha256(self):
        """The verified weight digest, or ``None`` when it was not verified."""
        return self._weight_sha256

    def __call__(self, crop):
        nchw = preprocess_crop(crop)
        tensor = _tensor_from_nchw(self._torch, nchw, self._device)
        try:
            return _predict_tensor(self._model, tensor, self._torch)
        except SmallCNNPredictionError:
            raise
        except B2ClassifierError:
            raise
        except Exception as exc:
            raise SmallCNNPredictionError(
                "SmallCNN inference failed: %s" % (exc,)
            )


def load_smallcnn_classifier(
    weight_path,
    expected_sha256,
    device=_CUDA,
    model_factory=None,
    torch_module=None,
):
    """Verify weights, load them strictly, and return a classifier.

    ``weight_path`` and ``expected_sha256`` are both required. ``device`` is
    explicit (``"cuda"`` or ``"cpu"``); ``"cuda"`` refuses to fall back to CPU.
    ``model_factory`` and ``torch_module`` are injection hooks for
    deterministic offline tests and are not part of the Nano runtime path.
    """
    if weight_path is None or (
        isinstance(weight_path, str) and not weight_path.strip()
    ):
        raise SmallCNNWeightError("an explicit weight path is required")
    verified_sha256 = verify_weight_file(weight_path, expected_sha256)
    torch_mod = torch_module if torch_module is not None else _import_torch()
    _resolve_device(torch_mod, device)
    if model_factory is not None:
        if not callable(model_factory):
            raise SmallCNNError("model_factory must be callable")
        model = model_factory()
    else:
        model = _assemble(torch_mod)
    load_state_dict = getattr(model, "load_state_dict", None)
    if load_state_dict is None:
        raise SmallCNNError("model has no load_state_dict")
    try:
        torch_load = torch_mod.load
    except AttributeError:
        raise SmallCNNError("torch module has no load")
    try:
        state = torch_load(str(weight_path), map_location="cpu")
    except Exception as exc:
        raise SmallCNNWeightError(
            "cannot load weight file %r: %s" % (str(weight_path), exc)
        )
    try:
        load_state_dict(state, strict=True)
    except TypeError:
        # Very old torch versions do not accept the strict keyword; the
        # default is strict, so call without it.
        load_state_dict(state)
    except Exception as exc:
        raise SmallCNNWeightError(
            "strict state-dict load failed for %r: %s"
            % (str(weight_path), exc)
        )
    eval_method = getattr(model, "eval", None)
    if eval_method is None:
        raise SmallCNNError("model has no eval()")
    eval_method()
    if device == _CUDA:
        cuda_method = getattr(model, "cuda", None)
        if cuda_method is None:
            raise SmallCNNDeviceError("model has no cuda()")
        model = cuda_method()
    classifier = SmallCNNClassifier._from_verified_weights(
        model,
        torch_mod,
        device,
        verified_sha256,
        _token=_VERIFICATION_TOKEN,
    )
    # Rebind the (possibly device-moved) model so CPU/CUDA paths stay exact.
    classifier._model = model
    return classifier


def is_valid_binary_prediction(value):
    """Return True iff ``value`` is an acceptable B2 binary prediction."""
    if isinstance(value, bool):
        return False
    if isinstance(value, np.integer):
        value = int(value)
    if not isinstance(value, int):
        return False
    return value in (0, 1)
