#!/usr/bin/env python3
"""Build a curated inference-only distribution from an explicit module allowlist."""
from __future__ import annotations
import ast
import argparse
import shutil
from pathlib import Path

RUNTIME_MODULES = (
    "causal_memory", "cmr_lcsi_adapter", "cognitive_context", "context_budget",
    "dialogue_state", "foundation_retrieval", "language_provider",
    "language_understanding", "native_evidence", "native_evidence_answerer",
    "native_inference_checkpoint", "native_language_provider", "native_rag",
    "native_retrieval", "native_semantic_prompt", "native_semantic_retrieval",
    "native_moe", "native_tokenizer", "native_transformer", "nlp_system",
)
FORBIDDEN_MODULES = (
    "native_training", "native_pretrain", "native_checkpoint_store",
    "checkpoint_store", "native_evidence_sft_data", "native_sft_data",
    "long_context_benchmark", "native_execution_profile",
)

def local_imports(source: str) -> set[str]:
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            if node.level != 1:
                raise ValueError("runtime modules may only use direct relative imports")
            if node.module:
                found.add(node.module.split(".")[0])
    return found

def build(repo_root: Path, output: Path) -> list[str]:
    source_package = repo_root / "adgi"
    package = output / "adgi_runtime"
    if output.exists():
        shutil.rmtree(output)
    package.mkdir(parents=True)
    allowed = set(RUNTIME_MODULES)
    for name in RUNTIME_MODULES:
        source = source_package / f"{name}.py"
        if not source.is_file():
            raise FileNotFoundError(f"runtime allowlist module missing: {source}")
        text = source.read_text(encoding="utf-8")
        unresolved = sorted(local_imports(text) - allowed - {"_version"})
        if unresolved:
            raise ValueError(f"{name} imports modules outside runtime allowlist: {unresolved}")
        (package / source.name).write_text(text, encoding="utf-8")
    shutil.copyfile(source_package / "_version.py", package / "_version.py")
    (package / "__init__.py").write_text(
        '"""ADGI inference-only runtime; internal training and research are excluded."""\n'
        'from ._version import __version__\n'
        'from .native_language_provider import NativeTransformerLanguageProvider\n'
        '__all__ = ["__version__", "NativeTransformerLanguageProvider"]\n',
        encoding="utf-8",
    )
    for forbidden in FORBIDDEN_MODULES:
        if (package / f"{forbidden}.py").exists():
            raise AssertionError(f"forbidden module leaked into runtime package: {forbidden}")
    (output / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=68", "wheel"]\n'
        'build-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "adgi-runtime"\ndynamic = ["version"]\n'
        'description = "ADGI inference-only runtime"\nreadme = "README.md"\n'
        'requires-python = ">=3.10"\nlicense = {text = "Proprietary"}\n'
        'dependencies = ["torch>=2.2"]\n\n'
        '[tool.setuptools]\npackages = ["adgi_runtime"]\n\n'
        '[tool.setuptools.dynamic]\nversion = {attr = "adgi_runtime._version.__version__"}\n',
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        "# ADGI inference runtime\n\n"
        "Curated inference-facing package only. Pretraining, fine-tuning, optimizers, "
        "checkpoint stores, corpus review, benchmark and research utilities are excluded. "
        "Model weights are separate. This reduces exposed source surface but is not "
        "cryptographic IP protection. Internal release candidate only; not customer-approved.\n",
        encoding="utf-8",
    )
    return [f"{name}.py" for name in RUNTIME_MODULES] + ["_version.py", "__init__.py"]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    included = build(args.repo_root.resolve(), args.output.resolve())
    print(f"runtime package modules: {len(included)}")
    print("\n".join(included))

if __name__ == "__main__":
    main()
