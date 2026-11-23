# Data, Device and Git Safety Policy

## Immutable source roots

Treat `D:\research-data` and `D:\credit_submission` as source archives. Copy approved assets; do not move, delete, rename, reorganize or edit original files. Any accidental write attempt must be stopped and reported.

## Large and sensitive files

- Do not commit raw images/video, dataset archives, model weights, TensorRT engines, wheels, virtual environments, compiled code, caches or build trees by default.
- Use manifests with relative path, SHA-256, size, provenance, license and acquisition instructions.
- Check file size and GitHub/Git LFS suitability before any binary tracking; require explicit approval for LFS changes.
- Never commit `.env`, credentials, tokens, private SSH keys, Wi-Fi credentials or machine-specific secrets.
- Redact private values from command output; never print whole SSH config or environment variables.
- Avoid publishing identifiable camera footage, faces or license plates.

## Jetson safety

Allowed during audit: SSH connectivity test, read-only system/package/hardware inspection, bounded log retrieval and safe non-destructive camera enumeration.

Not allowed without explicit approval: apt/pip installs, system upgrades, flashing, reboots, power-mode/fan changes, service changes, deleting files, model deployment that overwrites files, killing processes, or any command with uncertain side effects.

## Git safety

- Preserve current working tree and user changes.
- Never run `git reset --hard`, `git clean -fdx`, force push or push directly to `main`.
- Use a dedicated branch off the verified base.
- Inspect `.gitignore`, ignored files and staged files before commit.
- Confirm no prohibited binaries or secrets are staged.
- Push branch and open PR only after local quality gates.
- Do not merge the PR.
