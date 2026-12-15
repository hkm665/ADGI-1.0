"""Train a reviewed Native semantic retrieval projection and save it separately."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_training import load_native_checkpoint
from adgi.native_semantic_retrieval import (
    NativeSemanticRetrievalHead,
    build_semantic_retrieval_dataloaders,
    retrieval_recall_at_k,
    train_semantic_retrieval_epoch,
)


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            rows.append(value)
    return rows


def evaluate_recall(head, loader, *, device):
    head.eval()
    queries, documents = [], []
    with torch.no_grad():
        for batch in loader:
            query = head.encode(
                batch["query_input_ids"].to(device),
                attention_mask=batch["query_attention_mask"].to(device),
            )
            positive = head.encode(
                batch["positive_input_ids"].to(device),
                attention_mask=batch["positive_attention_mask"].to(device),
            )
            queries.append(query.cpu())
            documents.append(positive.cpu())
    if not queries:
        raise ValueError("sealed evaluation split is empty")
    query_vectors = torch.cat(queries, dim=0)
    document_vectors = torch.cat(documents, dim=0)
    indices = list(range(len(query_vectors)))
    return {
        "query_count": len(indices),
        "recall_at_1": retrieval_recall_at_k(query_vectors, document_vectors, indices, k=1),
        "recall_at_5": retrieval_recall_at_k(
            query_vectors, document_vectors, indices, k=min(5, len(indices))
        ),
    }


def atomic_save(payload, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="reviewed query-positive JSONL")
    parser.add_argument("--pretrained", required=True, help="base Native Transformer checkpoint")
    parser.add_argument("--output", required=True, help="separate retrieval-head checkpoint")
    parser.add_argument("--report", required=True, help="training and sealed-test report JSON")
    parser.add_argument("--authorize-reviewed-data", action="store_true")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if not args.authorize_reviewed_data:
        raise PermissionError("--authorize-reviewed-data is required")
    if args.epochs <= 0 or args.learning_rate <= 0 or not 0 < args.temperature <= 1:
        raise ValueError("invalid training hyperparameters")
    data_path, base_path = Path(args.data), Path(args.pretrained)
    output_path, report_path = Path(args.output), Path(args.report)
    if not data_path.is_file() or not base_path.is_file():
        raise FileNotFoundError("both --data and --pretrained must exist")
    protected = {data_path.resolve(), base_path.resolve()}
    if output_path.resolve() in protected or report_path.resolve() in protected:
        raise ValueError("output/report must not overwrite source dataset or base checkpoint")
    if output_path.resolve() == report_path.resolve():
        raise ValueError("checkpoint and report paths must be different")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    payload = torch.load(base_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("invalid Native Transformer base checkpoint")
    config = NativeTransformerConfig(**payload["model_config"])
    config.validate()
    if args.max_seq_len > config.max_seq_len:
        raise ValueError("--max-seq-len cannot exceed the base checkpoint context window")
    backbone = build_model(config)
    base_metadata = load_native_checkpoint(base_path, backbone, map_location="cpu")
    tokenizer_metadata = base_metadata.get("tokenizer_metadata", {})
    if tokenizer_metadata.get("kind") not in {"byte-utf8-v1", "byte"}:
        raise ValueError("this first dense retrieval trainer requires the base ByteTokenizer")
    tokenizer = ByteTokenizer()

    examples = read_jsonl(data_path)
    train, validation, sealed, manifest = build_semantic_retrieval_dataloaders(
        examples, tokenizer=tokenizer, batch_size=args.batch_size,
        max_seq_len=args.max_seq_len, seed=args.seed, authorize_training=True,
    )
    head = NativeSemanticRetrievalHead(backbone, args.projection_dim, freeze_backbone=True).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in head.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    history = []
    for epoch in range(args.epochs):
        report = train_semantic_retrieval_epoch(
            head, optimizer,
            ({key: value.to(device) for key, value in batch.items()} for batch in train),
            temperature=args.temperature,
        )
        history.append({"epoch": epoch + 1, **report})
    validation_metrics = evaluate_recall(head, validation, device=device)
    sealed_metrics = evaluate_recall(head, sealed, device=device)

    base_sha = hashlib.sha256(base_path.read_bytes()).hexdigest()
    artifact = {
        "schema": "adgi-native-semantic-retrieval-checkpoint-v1",
        "base_checkpoint_sha256": base_sha,
        "model_config": config.to_dict(),
        "tokenizer_metadata": tokenizer_metadata,
        "projection_dim": args.projection_dim,
        "projection_state_dict": {key: value.detach().cpu() for key, value in head.projection.state_dict().items()},
        "corpus_fingerprint": manifest["corpus_fingerprint"],
        "split_manifest": manifest,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "temperature": args.temperature,
            "seed": args.seed,
            "backbone_frozen": True,
            "history": history,
        },
        "validation_metrics": validation_metrics,
        "sealed_test_metrics": sealed_metrics,
    }
    atomic_save(artifact, output_path)
    report = {
        "schema": "adgi-native-semantic-retrieval-report-v1",
        "checkpoint": str(output_path),
        "base_checkpoint_sha256": base_sha,
        "corpus_fingerprint": manifest["corpus_fingerprint"],
        "split_manifest": manifest,
        "training": artifact["training"],
        "validation_metrics": validation_metrics,
        "sealed_test_metrics": sealed_metrics,
        "capability_status": "trained_retrieval_projection_sealed_metrics_reported_not_generalized",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(output_path),
        "base_checkpoint_sha256": base_sha,
        "sealed_test_metrics": sealed_metrics,
        "capability_status": report["capability_status"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
