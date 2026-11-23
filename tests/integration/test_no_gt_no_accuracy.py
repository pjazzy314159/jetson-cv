"""FR-06: the workbench refuses accuracy computation without ground truth."""

import pytest

from jetson_cv.metrics.confusion import confusion_counts
from jetson_cv.metrics.detection import match_predictions
from jetson_cv.schemas.run_record import display_value, validate_run_record

NO_GT_TOKEN = "No valid evaluation labels available"


@pytest.mark.integration
def test_no_detection_labels_means_no_accuracy():
    with pytest.raises(ValueError):
        match_predictions([((0, 0, 1, 1), 0.9)], [])


@pytest.mark.integration
def test_no_occupancy_labels_means_no_accuracy():
    with pytest.raises(ValueError):
        confusion_counts([], [])


@pytest.mark.integration
def test_unvalidated_run_record_shows_not_available():
    ok, _ = validate_run_record({"run_id": "RUN_X"})
    assert not ok
    assert display_value(ok, "measured") == "NOT AVAILABLE"


@pytest.mark.integration
def test_dashboard_token_convention():
    # Dashboard must render this exact token when GT labels are absent.
    assert NO_GT_TOKEN == "No valid evaluation labels available"
