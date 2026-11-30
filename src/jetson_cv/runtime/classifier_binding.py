"""Shared classifier descriptor derivation, validation, and runtime binding.

This module holds the classifier primitives that are shared between the
ordered image-sequence replay (``image_replay``) and the shared per-frame
core (``processor``):

- ``CLASSIFIER_ACTUAL`` / ``CLASSIFIER_TEST_DOUBLE`` kind constants,
- :class:`CountingClassifierWrapper`,
- :func:`derive_classifier_descriptor`,
- :func:`bind_classifier_descriptor`,
- :func:`validate_classifier_descriptor` (re-exported from ``events``).

``image_replay`` imports and re-exports these symbols so existing
``image_replay.<name>`` import paths keep working. ``processor`` imports them
from here instead of from the replay-named module, which removes the
core -> replay dependency.

Exception messages and error categories are unchanged from the original
``image_replay`` implementation. Imports of the concrete classifier types
(``MeanIntensityTestClassifier``, ``SmallCNNClassifier``) stay lazy inside
helper functions so importing this module never pulls in OpenCV, torch,
TensorRT, or camera code and never creates a circular import with
``image_replay``.
"""

from .errors import ImageSequenceError
from .events import validate_classifier_descriptor

CLASSIFIER_ACTUAL = "actual_smallcnn"
CLASSIFIER_TEST_DOUBLE = "injected_test_double"


class CountingClassifierWrapper(object):
    """Count *actual* classifier-callable entries and delegate.

    ``calls`` increments immediately before the wrapped callable runs, so a
    callable that raises after entry is still counted, while B2 signal or
    preprocessing failures (which never reach the callable) are not.
    """

    def __init__(self, classifier):
        if not callable(classifier):
            raise ValueError("classifier must be callable")
        self._classifier = classifier
        self.calls = 0

    def __call__(self, crop):
        self.calls += 1
        return self._classifier(crop)


def _smallcnn_classifier_type():
    """Return the concrete ``SmallCNNClassifier`` type (lazy import)."""
    from .smallcnn import SmallCNNClassifier

    return SmallCNNClassifier


def _mean_intensity_classifier_type():
    """Return the concrete ``MeanIntensityTestClassifier`` type (lazy import)."""
    from .image_replay import MeanIntensityTestClassifier

    return MeanIntensityTestClassifier


def derive_classifier_descriptor(classifier, classifier_kind):
    """Derive a descriptor strictly from the runtime classifier object.

    Only the explicitly supported implementations can yield a reproducible
    descriptor; anything else is opaque. Caller-supplied parameters are never
    used here, so metadata cannot be asserted by the caller.
    """
    if classifier_kind == CLASSIFIER_TEST_DOUBLE:
        if type(classifier) is _mean_intensity_classifier_type():
            return {
                "kind": CLASSIFIER_TEST_DOUBLE,
                "threshold": float(classifier.threshold),
            }
        return {"kind": CLASSIFIER_TEST_DOUBLE, "opaque": True}
    if classifier_kind == CLASSIFIER_ACTUAL:
        smallcnn_type = _smallcnn_classifier_type()
        if type(classifier) is smallcnn_type:
            verified_sha256 = getattr(classifier, "weight_sha256", None)
            device = getattr(classifier, "device", None)
            if verified_sha256 and device in ("cpu", "cuda"):
                return {
                    "kind": CLASSIFIER_ACTUAL,
                    "weight_sha256": verified_sha256,
                    "device": device,
                }
        return {"kind": CLASSIFIER_ACTUAL, "opaque": True}
    raise ImageSequenceError("unknown classifier kind %r" % (classifier_kind,))


def bind_classifier_descriptor(classifier, descriptor, classifier_kind):
    """Prove that ``descriptor`` describes the runtime ``classifier``.

    :func:`jetson_cv.runtime.events.validate_classifier_descriptor` validates a
    descriptor's *structure*; it cannot prove anything about a runtime object.
    This function performs the binding check and returns the descriptor that may
    be used for a reproducibility claim:

    - ``injected_test_double`` -- the object must be exactly
      ``MeanIntensityTestClassifier`` (an exact type check, not a duck-typed
      attribute probe) and its threshold must equal the descriptor's;
    - ``actual_smallcnn`` -- the object must be exactly
      ``SmallCNNClassifier`` with a verified ``weight_sha256`` and explicit
      ``device``; both must match the descriptor;
    - an opaque descriptor is accepted for any callable but yields an opaque,
      non-reproducible descriptor -- it is never upgraded.

    Unknown callables are allowed to run as test doubles **only** through the
    opaque path; a caller-supplied reproducible descriptor for an unknown
    callable raises :class:`ImageSequenceError` rather than being trusted.
    """
    if not isinstance(descriptor, dict):
        raise ImageSequenceError("classifier descriptor must be an object")
    opaque = bool(descriptor.get("opaque"))
    if opaque:
        return {"kind": classifier_kind, "opaque": True}

    if classifier_kind == CLASSIFIER_TEST_DOUBLE:
        if type(classifier) is not _mean_intensity_classifier_type():
            raise ImageSequenceError(
                "reproducible injected_test_double requires the supported "
                "MeanIntensityTestClassifier implementation; the supplied "
                "callable is %r (pass an opaque descriptor for test doubles)"
                % (type(classifier).__name__,)
            )
        if float(descriptor["threshold"]) != float(classifier.threshold):
            raise ImageSequenceError(
                "descriptor threshold %r does not match the classifier "
                "threshold %r"
                % (descriptor["threshold"], classifier.threshold)
            )
        return {"kind": CLASSIFIER_TEST_DOUBLE,
                "threshold": float(classifier.threshold)}

    if classifier_kind == CLASSIFIER_ACTUAL:
        smallcnn_type = _smallcnn_classifier_type()
        if type(classifier) is not smallcnn_type:
            raise ImageSequenceError(
                "reproducible actual_smallcnn requires a loaded "
                "SmallCNNClassifier; the supplied callable is %r"
                % (type(classifier).__name__,)
            )
        verified_sha256 = getattr(classifier, "weight_sha256", None)
        device = getattr(classifier, "device", None)
        if not verified_sha256:
            raise ImageSequenceError(
                "the SmallCNNClassifier instance carries no verified weight "
                "SHA-256; reproducible identity is not available"
            )
        if device not in ("cpu", "cuda"):
            raise ImageSequenceError(
                "the SmallCNNClassifier instance carries no supported device"
            )
        if descriptor["weight_sha256"] != verified_sha256:
            raise ImageSequenceError(
                "descriptor weight SHA-256 does not match the verified SHA of "
                "the loaded classifier"
            )
        if descriptor.get("device") != device:
            raise ImageSequenceError(
                "descriptor device %r does not match the classifier device %r"
                % (descriptor.get("device"), device)
            )
        return {"kind": CLASSIFIER_ACTUAL,
                "weight_sha256": verified_sha256, "device": device}

    raise ImageSequenceError("unknown classifier kind %r" % (classifier_kind,))
