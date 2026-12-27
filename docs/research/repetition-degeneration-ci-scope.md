# Repetition Research CI Scope

This file records the cloud regression scope for the isolated repetition-degeneration research branch.

- Native Transformer regression suite: `tests.test_native_transformer`
- Artifact audit helper suite: `tests.test_repetition_artifact_audit`
- Syntax compilation: native model, native tests, and artifact-audit script/tests
- Workflow: `.github/workflows/repetition-degeneration-research.yml`

The suite is intended to validate the sliding-window generation boundary, generation inference mode, and deterministic artifact-audit helpers. Passing these tests does not establish language-generation quality or resolve the training-time repetition mechanism.
