"""ADGI public package surface.

The package exports the unified runtime API; implementation modules remain
available for focused research and testing.
"""
from ._version import __version__

from .runtime import RuntimeErrorADGI, run_workflow
from .capability_registry import describe_capabilities
from .architecture_audit import audit_architecture
from .kernel import distinguish, construct, transform
from .cognitive_controller import ControllerError, start_controller, resume_controller, controller_status
from .chinese_nl import ChineseUnderstandingError, formulate_chinese_problem
from .operator_programming import OperatorProgram, OperatorProgrammingError
from .personal_income_tax import compile_tax_chinese, calculate_annual_iit, run_chinese_tax_case
from .language_core import LanguageCoreError, train_language_core, interpret_language, evaluate_language_core
from .nlp_task_pipeline import NLPTaskPipelineError, run_nlp_task_pipeline
from .task_model import TaskModelCandidateError, prepare_task_model_candidate
from .capability_binding import CapabilityBindingError, prepare_capability_binding_candidate
from .architecture_reasoning import (ArchitectureHypothesis, infer_transformer_architecture, estimate_native_transformer_parameters, propose_architecture_candidates)
from .expert_routing import ExpertRoutingError, propose_expert_routes
from .expert_orchestration import (ExpertOrchestrationError, prepare_expert_orchestration,
                                   reconcile_expert_results)
from .expert_worker_runtime import (ExpertDescriptor, ExpertInvocationRequest, ExpertInvocationResponse,
                                   ExpertWorkerContractError, DeterministicFakeExpertProvider,
                                   invoke_expert_candidate)
from .expert_worker_runtime import (OpenAICompatibleExpertProvider,
                                   build_configured_expert_providers)
from .expert_execution_runtime import (ExpertExecutionError, InMemoryAttemptLedger, SQLiteAttemptLedger,
                                       validate_orchestration_plan, create_plan_bound_request,
                                       adapt_worker_result_to_reconciliation, execute_expert_plan)
from .expert_evidence_runtime import (ExpertEvidenceResolutionError, EvidenceResolution,
                                       CognitiveEvidenceResolver)
from .nlp_system import (NLPSystem, NLPConfig, InMemoryConversationStore,
                        SQLiteConversationStore, ConversationConflict)

__all__ = ["__version__", "RuntimeErrorADGI", "run_workflow", "describe_capabilities", "audit_architecture", "distinguish", "construct", "transform", "ControllerError", "start_controller", "resume_controller", "controller_status", "ChineseUnderstandingError", "formulate_chinese_problem", "OperatorProgram", "OperatorProgrammingError", "compile_tax_chinese", "calculate_annual_iit", "run_chinese_tax_case", "LanguageCoreError", "train_language_core", "interpret_language", "evaluate_language_core", "ChineseLearningError", "train_raw_chinese", "segment_raw_chinese", "distributional_neighbors", "evaluate_segmentation", "train_induced_language_model", "interpret_with_induced_model", "annotation_learning_curve", "ActionInductionError", "train_action_models", "predict_action", "NestedStructureError", "validate_tree_example", "train_nested_structure_model", "parse_nested_structure", "AnnotationAuditError", "audit_annotation_dataset", "StructuralGrammarError", "induce_repair_grammar", "parse_with_induced_grammar", "evaluate_structural_generalization", "AbstractPatternError", "induce_abstract_patterns", "parse_with_abstract_patterns", "evaluate_abstract_patterns", "NLPSystem", "NLPConfig", "InMemoryConversationStore", "SQLiteConversationStore", "ConversationConflict", "NLPTaskPipelineError", "run_nlp_task_pipeline", "CapabilityBindingError", "prepare_capability_binding_candidate", "ArchitectureHypothesis", "infer_transformer_architecture", "estimate_native_transformer_parameters", "propose_architecture_candidates", "ExpertRoutingError", "propose_expert_routes", "ExpertOrchestrationError", "prepare_expert_orchestration", "reconcile_expert_results", "ExpertDescriptor", "ExpertInvocationRequest", "ExpertInvocationResponse", "ExpertWorkerContractError", "DeterministicFakeExpertProvider", "invoke_expert_candidate", "OpenAICompatibleExpertProvider", "build_configured_expert_providers", "ExpertExecutionError", "InMemoryAttemptLedger", "SQLiteAttemptLedger", "validate_orchestration_plan", "create_plan_bound_request", "adapt_worker_result_to_reconciliation", "execute_expert_plan", "ExpertEvidenceResolutionError", "EvidenceResolution", "CognitiveEvidenceResolver"]

from .unsupervised_chinese import ChineseLearningError, train_raw_chinese, segment_raw_chinese, distributional_neighbors, evaluate_segmentation


from .induced_language_grounding import train_induced_language_model, interpret_with_induced_model, annotation_learning_curve

from .induced_action_models import ActionInductionError, train_action_models, predict_action

from .nested_structure import NestedStructureError, validate_tree_example, train_nested_structure_model, parse_nested_structure

from .annotation_audit import AnnotationAuditError, audit_annotation_dataset

from .structural_grammar import StructuralGrammarError, induce_repair_grammar, parse_with_induced_grammar, evaluate_structural_generalization

from .abstract_patterns import AbstractPatternError, induce_abstract_patterns, parse_with_abstract_patterns, evaluate_abstract_patterns

from .independent_review_runtime import (
    IndependentReviewError, build_expert_provider_map,
    prepare_independent_review_round, execute_independent_review_round,
    validate_review_rebuttals, SQLiteReviewLedger,
)
__all__.extend([
    "IndependentReviewError", "build_expert_provider_map",
    "prepare_independent_review_round", "execute_independent_review_round",
    "validate_review_rebuttals", "SQLiteReviewLedger",
])


from .causal_memory import (CausalMemoryError, CausalMemoryRuntime, MemoryRecord,
                            MemoryHandle, RetrievalResult)
__all__.extend(["CausalMemoryError", "CausalMemoryRuntime", "MemoryRecord",
                "MemoryHandle", "RetrievalResult"])


from .memory_training import MemoryTrainingSplitError, split_approved_memory_records
__all__.extend(["MemoryTrainingSplitError", "split_approved_memory_records"])


# Version identity, immutable training packages and governed promotion surface.
from .native_fingerprints import (
    canonical_sha256, build_base_fingerprint_manifest,
    validate_base_fingerprint_manifest,
)
from .forgetting_monitor import (
    build_forgetting_protocol, evaluate_forgetting_sentinels,
    validate_forgetting_protocol,
)
from .native_tokenizer_artifact import (
    tokenizer_to_artifact_metadata, save_tokenizer_artifact,
    load_tokenizer_artifact, load_tokenizer_artifact_bytes,
)
from .native_version_package import build_version_package, verify_version_package
from .native_version_registry import (
    abort_pending_promotion, register_version_package, promote_version,
    rollback_version, get_active_version, verify_version_registry,
)
__all__.extend([
    "canonical_sha256", "build_base_fingerprint_manifest",
    "validate_base_fingerprint_manifest", "build_forgetting_protocol",
    "evaluate_forgetting_sentinels", "validate_forgetting_protocol",
    "tokenizer_to_artifact_metadata", "save_tokenizer_artifact",
    "load_tokenizer_artifact", "load_tokenizer_artifact_bytes",
    "build_version_package", "verify_version_package",
    "abort_pending_promotion", "register_version_package", "promote_version",
    "rollback_version", "get_active_version", "verify_version_registry",
])


# Bounded long-context runtime and explicit multi-round knowledge extraction.
from .long_context_runtime import (
    LongContextRuntime, ContextSource, EvidenceSpan, RuntimeContextError,
)
from .multi_round_extraction import (
    ExtractionRound, ExtractionLedgerEntry, RoundMetrics, RoundPolicy,
    recommend_next_round, round_cache_key, build_round_conditioning_context,
    ledger_digest,
)
__all__.extend([
    "LongContextRuntime", "ContextSource", "EvidenceSpan", "RuntimeContextError",
    "ExtractionRound", "ExtractionLedgerEntry", "RoundMetrics", "RoundPolicy",
    "recommend_next_round", "round_cache_key", "build_round_conditioning_context",
    "ledger_digest",
])


# Explicitly compose validated retrieval with Native evidence-conditioned generation.
from .native_rag import NativeEvidenceRAGError, NativeEvidenceRAGPipeline
__all__.extend(["NativeEvidenceRAGError", "NativeEvidenceRAGPipeline"])


from .resource_planner import (
    HardwareBudget,
    ResourcePlan,
    ResourcePlannerError,
    WorkloadMemoryEstimate,
    plan_resource_usage,
)
__all__.extend([
    "HardwareBudget", "ResourcePlan", "ResourcePlannerError",
    "WorkloadMemoryEstimate", "plan_resource_usage",
])
