"""Integration: B2 per-slot controller driven by the SmallCNN adapter.

Uses injected fake torch/model doubles (synthetic only); no weights, camera,
or live inference.
"""

import numpy as np
import pytest

from jetson_cv.runtime.b2 import B2SlotController
from jetson_cv.runtime.smallcnn import SmallCNNClassifier


class FakeCuda(object):
    def is_available(self):
        return False


class FakeNoGrad(object):
    def __call__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeTensor(object):
    def __init__(self, prediction):
        self._prediction = prediction

    def argmax(self, dim):
        assert dim == 1
        parent = self

        class Argmax(object):
            def item(self):
                return parent._prediction

        return Argmax()


class FakeTorch(object):
    cuda = FakeCuda()

    def __init__(self, prediction=1):
        self._prediction = prediction
        self.no_grad_calls = 0

    def no_grad(self):
        outer = self

        class Ctx(object):
            def __enter__(self):
                outer.no_grad_calls += 1
                return self

            def __exit__(self, *exc):
                return False

        return Ctx()

    def from_numpy(self, array):
        return FakeTensor(self._prediction)


class FakeModel(object):
    def __init__(self, prediction=1):
        self._prediction = prediction

    def __call__(self, tensor):
        self._last_tensor = tensor
        return FakeTensor(self._prediction)


def test_b2_controller_with_smallcnn_adapter_shape():
    """SYNTHETIC: adapter output feeds B2 decisions end to end."""
    crop0 = np.full((64, 64, 3), 0, dtype=np.uint8)
    crop1 = np.full((64, 64, 3), 13, dtype=np.uint8)
    fake_torch = FakeTorch(prediction=1)
    adapter = SmallCNNClassifier(FakeModel(prediction=1), fake_torch, "cpu")
    controller = B2SlotController("SYNTHETIC_A", adapter)
    first = controller.observe(crop0)
    assert first.invoked is True
    assert first.prediction == 1
    second = controller.observe(crop1)
    assert second.invoked is True
    assert second.reason == "change"
    assert second.change_score == pytest.approx(13.0)
