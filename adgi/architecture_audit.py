"""Static package architecture audit based on Python AST imports.

This reports import reachability from public execution roots. It does not
confuse test references with production reachability, and does not execute
modules while inspecting them.
"""
from __future__ import annotations

import ast
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


def _module_name(path: Path, package_root: Path) -> str:
    rel = path.relative_to(package_root.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports(path: Path, module: str, package_root: Path, known: set[str]) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    found: set[str] = set()
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in known:
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = package.split(".") if package else []
                trim = max(0, node.level - 1)
                base_parts = base_parts[:len(base_parts) - trim]
                if node.module:
                    base_parts.extend(node.module.split("."))
                base = ".".join(base_parts)
            else:
                base = node.module or ""
            if base in known:
                found.add(base)
            for alias in node.names:
                candidate = f"{base}.{alias.name}" if base else alias.name
                if candidate in known:
                    found.add(candidate)
    return found


def audit_architecture(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    package = root / "adgi"
    if not package.is_dir():
        raise ValueError("project_root must contain adgi/")
    files = sorted(package.glob("*.py"))
    module_paths = {_module_name(p, package): p for p in files}
    known = set(module_paths)
    graph = {name: _imports(path, name, package, known) for name, path in module_paths.items()}

    roots = [name for name in ("adgi", "adgi.__main__", "adgi.cli", "adgi.runtime", "adgi.native_pretrain", "adgi.native_sft_data") if name in known]
    reachable: set[str] = set()
    queue = deque(roots)
    while queue:
        current = queue.popleft()
        if current in reachable:
            continue
        reachable.add(current)
        queue.extend(sorted(graph.get(current, set()) - reachable))

    # Modules imported only by the release test harness are reported separately.
    test_modules: set[str] = set()
    tests = root / "tests"
    if tests.is_dir():
        for path in tests.glob("test_*.py"):
            test_modules |= _imports(path, "tests." + path.stem, package, known)
    runtime_only = sorted(reachable - set(roots))
    legacy_entrypoints = [name for name in ("adgi.cognition_cli", "adgi.demo", "adgi.induce", "adgi.language_world_state") if name in known]
    low_level_library_modules = [name for name in ("adgi.kernel", "adgi.native_semantic_evaluation") if name in known]
    standalone_research_modules = [name for name in (
        "adgi.knowledge_assimilation", "adgi.native_data",
        "adgi.native_evidence", "adgi.native_semantic_retrieval",
        "adgi.foundation_retrieval", "adgi.native_retrieval",
        "adgi.native_evidence_sft_data",
        "adgi.retrieval_evaluation",
        "adgi.evidence_use_evaluation", "adgi.native_parameter_efficient",
        "adgi.native_moe", "adgi.causal_memory_runtime",
        "adgi.context_intake", "adgi.context_retrieval",
        "adgi.full_context_compute", "adgi.inter_chunk_exchange",
        "adgi.long_context_benchmark", "adgi.long_context_causal",
        "adgi.checkpoint_roundtrip_worker", "adgi.native_checkpoint_import",
        "adgi.native_dialogue_sft_data",
    ) if name in known]
    unreachable = sorted(known - reachable)
    classified_unreachable = set(legacy_entrypoints) | set(low_level_library_modules) | set(standalone_research_modules)
    mains = []
    for name, path in module_paths.items():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        if any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
            mains.append(name)
    reverse = defaultdict(list)
    for source, targets in graph.items():
        for target in targets:
            reverse[target].append(source)
    return {
        "schema_version": 1,
        "method": "static_ast_import_graph_from_package_execution_roots",
        "module_count": len(known),
        "execution_roots": roots,
        "runtime_reachable_count": len(reachable),
        "runtime_reachable_modules": sorted(reachable),
        "unreachable_count": len(unreachable),
        "unreachable_non_entrypoint_count": len(set(unreachable) - classified_unreachable),
        "unreachable_unclassified_modules": sorted(set(unreachable) - classified_unreachable),
        "legacy_entrypoint_modules": legacy_entrypoints,
        "legacy_entrypoint_notes": {
            "adgi.cognition_cli": "独立认知账本维护 CLI；runtime 工作流已使用同一 CognitiveStateStore API。",
            "adgi.demo": "历史 demo 兼容入口；委托统一 CLI。",
            "adgi.induce": "历史常量增量归纳 CLI；归纳能力已注册为 constant_delta_operator_induction。",
            "adgi.language_world_state": "历史手写正则事件框架基线；已从默认 CLI/runtime 和包级导出中隔离，仅供回归对照。"
        },
        "standalone_research_modules": standalone_research_modules,
        "integrated_public_api_modules": [
            name for name in ("adgi.native_rag", "adgi.native_evidence_answerer", "adgi.long_context_runtime") if name in reachable
        ],
        "integrated_public_api_module_notes": {
            "adgi.native_rag": "Public retrieval-to-Native-answer composition API; loads the Native answer checkpoint, requires one identical host ACL callback at both stages, and returns unverified candidates without external dispatch.",
            "adgi.native_evidence_answerer": "Checkpoint-backed evidence-conditioned Native generation used by NativeEvidenceRAGPipeline; output still requires independent claim verification.",
            "adgi.long_context_runtime": "Public bounded-window source-processing runtime consumed by NativeEvidenceRAGPipeline.answer_from_long_source through an exact source-ID and SHA-256 bound retriever; this is long-source RAG, not dense global attention.",
        },
        "standalone_research_module_notes": {
            "adgi.knowledge_assimilation": "Reviewed-data classification and routing library; training authorization remains a separate explicit gate.",
            "adgi.native_data": "Guarded native training dataset construction used by training workflows, not a Runtime capability handler.",
            "adgi.native_evidence": "Evidence normalization and context adapter used by native retrieval/generation workflows.",
            "adgi.native_semantic_retrieval": "Trainable dense retrieval provider supplied to NativeEvidenceRAGPipeline by the trusted host; not automatically instantiated by the default Runtime handler.",
            "adgi.foundation_retrieval": "Validated lexical corpus provider supplied to NativeEvidenceRAGPipeline by the trusted host; every read still requires the host ACL callback.",
            "adgi.native_retrieval": "Native retrieval planning, evidence retrieval orchestration and SFT utilities used by explicit research workflows.",
            "adgi.native_evidence_sft_data": "Reviewed evidence-conditioned answer SFT dataset and context-prefix encoding used by explicit Native training workflows.",
            "adgi.retrieval_evaluation": "Sealed-label ranking evaluator used by retrieval research workflows, not a Runtime capability handler.",
            "adgi.evidence_use_evaluation": "Sealed-label answer/evidence evaluator used by model research workflows, not a Runtime capability handler.",
            "adgi.native_parameter_efficient": "Opt-in Native LoRA adapter injection and artifact lifecycle research primitive; not a default Runtime handler.",
            "adgi.native_moe": "Opt-in sparse MoE feed-forward selected by NativeTransformerConfig.ffn_type='moe'; dense SwiGLU remains the default, and MoE is not a default Runtime handler.",
            "adgi.causal_memory_runtime": "Differentiable request-local causal memory primitive used by the long-context causal trainer; state is explicit and not persisted across requests.",
            "adgi.context_intake": "Lossless request-local UTF-8 manifest and byte-offset integrity library used by explicit long-context workflows.",
            "adgi.context_retrieval": "Exact source-span retrieval adapter for request-local context manifests; not a default Runtime capability.",
            "adgi.full_context_compute": "Opt-in full-token chunked Transformer computation and latent fusion path for long-context research.",
            "adgi.inter_chunk_exchange": "Request-local latent exchange primitive used by the opt-in periodic full-context path.",
            "adgi.long_context_benchmark": "Explicit long-context training/benchmark CLI and evaluation harness; not imported by the default runtime.",
            "adgi.long_context_causal": "Causal long-context trainer and checkpoint lifecycle for explicit model-training workflows.",
            "adgi.checkpoint_roundtrip_worker": "Fresh-process checkpoint restoration worker invoked by the benchmark; not a runtime entrypoint.",
            "adgi.native_checkpoint_import": "Explicit byte-preserving legacy checkpoint migration CLI/library; it is an opt-in maintenance path, not a default Runtime handler.",
            "adgi.native_dialogue_sft_data": "Conversation-tree parsing, privacy filtering and assistant-only SFT dataset construction used by explicit training workflows; not a default Runtime capability.",
        },
        "low_level_library_modules": low_level_library_modules,
        "low_level_library_module_notes": {
            "adgi.kernel": "底层认知原语库；由上层组件组合调用。",
            "adgi.native_semantic_evaluation": "原生语义帧离线评估与 holdout 泄漏审计库；由训练/评测脚本直接调用，不属于 Runtime capability handler。",
        },
        "unreachable_modules": unreachable,
        "unreachable_but_test_referenced": sorted(set(unreachable) & test_modules),
        "unreachable_and_not_test_referenced": sorted(set(unreachable) - test_modules),
        "modules_defining_top_level_main": sorted(mains),
        "main_count": len(mains),
        "edges": [{"from": source, "to": target} for source in sorted(graph) for target in sorted(graph[source])],
        "limitations": [
            "Static imports do not capture dynamic imports, reflection, runtime callbacks or all data-flow dependencies.",
            "Import reachability means technically importable from an execution root, not that every function is exposed as a workflow task.",
            "A module with no inbound imports may still be intentionally used through its CLI, tests, or external Python API.",
            "This audit does not determine whether module responsibilities are duplicated or semantically coherent."
        ]
    }
