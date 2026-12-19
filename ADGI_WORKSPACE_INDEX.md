# ADGI Workspace Index

This file is the entry point for ongoing ADGI-1.0 engineering work. It points contributors to the canonical specifications, implementation evidence, release records, and current handoff. Keep this index concise; update the subject-specific documents rather than duplicating them here.

## Canonical direction and research

- [Research program](docs/ADGI_RESEARCH_PROGRAM.md) — research tracks, experiment protocol, and priorities.
- [Technical direction and non-goals](docs/ADGI_TECHNICAL_DIRECTION_AND_NON_GOALS.md) — architecture baseline, constraints, and explicitly excluded shortcuts.
- [System integration audit](docs/ADGI_SYSTEM_INTEGRATION_AUDIT_20261217.md) — implementation/callability/integration/qualification distinctions. Check its audited SHA before treating findings as current.

## Persistence and release evidence

- [Artifact persistence and release ledger](docs/ADGI_ARTIFACT_PERSISTENCE_AND_RELEASE_LEDGER.md) — durable artifact policy and release gates.
- [Alpha.89 release integration ledger](docs/ADGI_ALPHA89_RELEASE_INTEGRATION_LEDGER.md) — integration history and candidate evidence.
- [README](README.md) — user-facing product status.
- [CHANGELOG](CHANGELOG.md) — version history.

## Active collaboration

- [ChatGPT to Doubao handoff](handoffs/CHATGPT_TO_DOUBAO.md) — exact branch/commit references, current implementation changes, evidence status, and consolidated review requests.
- GitHub [Issue #1](https://github.com/hkm665/ADGI-1.0/issues/1) — shared coordination thread. Use one consolidated reply for related review questions rather than incremental messages.

## Evidence discipline

- Distinguish implemented, callable, integrated, tested, and qualified capabilities.
- Cite exact commit SHAs and workflow run IDs. A green test suite does not establish general language understanding or trained-model readiness.
- Keep synthetic mechanism results explicitly labeled as synthetic; do not present them as natural-language generalization.
- Preserve failed experiments and their original acceptance thresholds.
- Do not merge, tag, publish, or deploy without the required owner authorization.
