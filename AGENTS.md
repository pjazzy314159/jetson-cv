# AGENTS.md — repository conventions

## Environment boundaries

- Windows dev env: `.venv/` (Python 3.11). Install: `pip install -r requirements-dev.txt`.
- Jetson-only deps (torch aarch64 wheels, TensorRT, `nvarguscamerasrc`) MUST NOT
  enter `requirements-dev.txt` or be imported at module load in shared code.
- `app.py` (CSI camera streamer) is Jetson-only and opens the camera at import;
  do not import it in tests or the dashboard. Dashboard is `dashboard/app.py`.

## Layout

- Canonical documentation entry point: `docs/README.md`. The current
  device gate status and prototype limitations are in
  `docs/operations/jetson_prototype_acceptance.md`; research and evaluation
  material is consolidated under `docs/research/`.

- `src/jetson_cv/` — evaluation toolkit (metrics, replay, schemas). Pure Python.
- `dashboard/` — Flask UI reading `experiments/results/` + `experiments/manifests/`.
- `experiments/results/` — COPIED small result JSONs with provenance in
  `experiments/manifests/runs.json`. Never edit copied artifacts; update manifest.
- `D:\research-data`, `D:\credit_submission` — READ-ONLY source archives.
- Raw datasets / weights / engines / venvs / secrets are NEVER committed.

## Provenance, privacy, and device safety

- Preserve original source archives; do not modify or reorganize them. Record
  manifests, SHA-256 hashes, provenance, and license details where appropriate.
- Never publish identifiable camera footage, faces, plates, credentials,
  tokens, or machine-specific private information. Never print secrets into
  logs or reports.
- Do not modify the Jetson software/device configuration without explicit
  approval (no installs, upgrades, flashing, reboots, power/fan changes, or
  file deletion during audits; read-only inspection only).

## Tests

- `pytest.ini` config; markers: `synthetic`, `integration`, `jetson`, `infra`.
- `python -m pytest -q -m "not jetson and not infra"` — default gate.
- Jetson tests only with live SSH + explicit opt-in.
- Every metric needs a hand-computed golden test. Missing GT → ValueError,
  UI shows "No valid evaluation labels available". Synthetic fixtures are
  labelled `SYNTHETIC_TEST_FIXTURE` and excluded from headlines.

## Git safety

- Work on `research/*` feature branches; merge into `main` via fast-forward only after quality gates pass; never force-push or rewrite history.
- `git add` specific paths only (bracket filenames like `track0124[02].png`
  need literal-path handling). Review `git status` + diff before every commit.
- Canonical repository: `https://github.com/pjazzy314159/jetson-cv`. Local `origin` fetch/push URL verified 2026-11-23 (`git remote -v`); push the feature branch there, merge into `main` via fast-forward, never force-push or rewrite history.
