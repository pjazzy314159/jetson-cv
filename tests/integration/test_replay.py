"""Integration: vendored change-triggered replay on synthetic fixtures.

Fixtures are explicitly SYNTHETIC (small generated crops, constant classifier)
and only assert harness properties: determinism, B0-always-invokes,
first-observation classify (R5), and audit-bounded staleness.
"""

import pytest

pytest.importorskip("PIL", reason="Pillow required for synthetic replay crops")

from PIL import Image

from jetson_cv.replay import run_policy, summarize

BLACK = Image.new("RGB", (64, 64), (0, 0, 0))
WHITE = Image.new("RGB", (64, 64), (255, 255, 255))


def _obs(pattern, label=0):
    return [(i, BLACK if v == 0 else WHITE, label) for i, v in enumerate(pattern)]


def _const_clf(_img):
    return 0


@pytest.mark.integration
@pytest.mark.synthetic
def test_b0_invokes_every_observation():
    obs = _obs([0, 0, 0, 0, 0])
    recs, summary = run_policy(obs, _const_clf, "B0", {})
    assert summary["invocations"] == 5
    assert all(r["invoked"] for r in recs)


@pytest.mark.integration
@pytest.mark.synthetic
def test_b1_periodic_invocation_pattern():
    obs = _obs([0] * 8)
    recs, summary = run_policy(obs, _const_clf, "B1", {"period": 4})
    assert [r["invoked"] for r in recs] == [True, False, False, False, True, False, False, False]
    assert summary["invocations"] == 2


@pytest.mark.integration
@pytest.mark.synthetic
def test_r5_first_observation_always_classified():
    for policy in ("B0", "B1", "B2", "P1"):
        recs, _ = run_policy(_obs([0, 0, 0]), _const_clf, policy, {})
        assert recs[0]["invoked"] is True, policy


@pytest.mark.integration
@pytest.mark.synthetic
def test_deterministic_replay():
    obs = _obs([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    cfg = {"thr": 12.0, "audit": 8}
    r1, s1 = run_policy(obs, _const_clf, "B2", dict(cfg))
    r2, s2 = run_policy(obs, _const_clf, "B2", dict(cfg))
    assert r1 == r2 and s1 == s2


@pytest.mark.integration
@pytest.mark.synthetic
def test_stable_scene_avoids_invocations_with_audit_bound():
    # 25 identical frames: B2 must skip most but the audit forces re-checks.
    obs = _obs([0] * 25)
    recs, summary = run_policy(obs, _const_clf, "B2", {"thr": 12.0, "audit": 8})
    assert 1 < summary["invocations"] < 25
    # every retained (non-invoked) state keeps the last verified value
    states = [r["state"] for r in recs]
    assert set(states) == {0}


@pytest.mark.integration
@pytest.mark.synthetic
def test_summarize_matches_hand_count():
    recs_a = [
        {"i": 0, "label": 0, "state": 0, "invoked": True},
        {"i": 1, "label": 0, "state": 0, "invoked": False},
        {"i": 2, "label": 1, "state": 0, "invoked": False},  # missed transition
        {"i": 3, "label": 1, "state": 1, "invoked": True},
    ]
    out = summarize([recs_a])
    assert out["n"] == 4
    assert out["invocations"] == 2
    assert out["avoided_frac"] == pytest.approx(0.5)
    assert out["missed_transitions"] == 1
    assert out["retained"] == 2 and out["retained_wrong"] == 1
    # tp=1 (i3), fp=0, fn=1 (i2): P=1 R=0.5 F1=2/3
    assert out["precision"] == pytest.approx(1.0)
    assert out["recall"] == pytest.approx(0.5)
    assert out["f1"] == pytest.approx(2 / 3)
