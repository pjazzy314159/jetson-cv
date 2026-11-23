# Subagent Playbook

## Main agent rules

You are the integrator and sole owner of shared-tree modifications, Git operations, release decisions and final acceptance. Delegate analysis and bounded implementation tasks; avoid concurrent writes to shared files.

## Task assignment templates

### Source inventory agent

Read-only. Inventory `D:\research-data`, `D:\credit_submission`, and `E:\LAB\jetson-cv`. Do not open enormous binary files or send their content to context. Compute SHA-256 for relevant candidate artifacts, identify duplicates and classify provenance/license. Return: summary counts, top artifacts, candidate migration map, sensitive/large/unlicensed flags, and exact evidence paths. Do not move, rename or delete.

### Code audit agent

Read-only. Map entry points, modules, notebooks, scripts, requirements, model formats, data formats and broken imports. For each major file report purpose, dependencies, status, reuse recommendation and tests needed. Do not edit files.

### Jetson audit agent

Read-only SSH only. First inspect configured SSH aliases without revealing secrets. Use BatchMode and connection timeout; do not brute-force or prompt for passwords. If unavailable, report the precise blocker. If available, collect only bounded non-destructive hardware/software/package/runtime diagnostics and historical benchmark references. Never install, upgrade, reboot or modify device.

### Research agent

Use primary papers and official repositories. Verify exact definitions, official splits, baselines and caveats for MetaPKLot and comparable parking-management work. Return citations down to section/table/repository file, and mark direct/partial/context-only comparability. Do not invent values.

### Benchmark design agent

Design metrics and benchmark harness from known code/data schemas. Include hand-computable metric tests, latency methodology, device metadata and run schema. Explicitly list which metrics cannot be computed from current assets.

### UI agent

Inspect existing application and provide a short dashboard implementation proposal using the project’s Python-first stack. Avoid overengineering. Dashboard charts must consume persisted experiment records. No invented data.

## Handoff format

```text
AGENT: <role>
STATUS: COMPLETE | PARTIAL | BLOCKED
SUMMARY: <max 10 bullets>
EVIDENCE:
- <path or URL> — <what it proves>
FINDINGS:
- <finding> [confidence: high|medium|low]
BLOCKERS:
- <blocker or none>
RECOMMENDATIONS:
- <specific next step>
FILES MODIFIED: NONE (mandatory for read-only stage)
```

Main agent must reconcile conflicting evidence and document decisions before implementation.
