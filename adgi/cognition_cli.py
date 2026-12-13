from __future__ import annotations
import argparse
import json
from .cognition import CognitiveStateStore, CognitiveStateError


def main():
    parser = argparse.ArgumentParser(description="ADGI persistent cognitive state and evidence ledger")
    parser.add_argument("--store", default="artifacts/cognition.json", help="cognitive state JSON path")
    sub = parser.add_subparsers(dest="command", required=True)

    evidence = sub.add_parser("add-evidence")
    evidence.add_argument("evidence_id")
    evidence.add_argument("--content", required=True)
    evidence.add_argument("--source", required=True)
    evidence.add_argument("--group", required=True, help="independence group; same group means not independent by default")

    claim = sub.add_parser("add-claim")
    claim.add_argument("claim_id")
    claim.add_argument("--content", required=True)
    claim.add_argument("--evidence", default="", help="comma-separated evidence IDs")
    claim.add_argument("--depends", default="", help="comma-separated claim IDs")

    status = sub.add_parser("set-status")
    status.add_argument("claim_id")
    status.add_argument("status", choices=["candidate", "validated", "conditional", "rejected", "unknown"])
    status.add_argument("--reason", required=True)

    revise = sub.add_parser("revise-evidence")
    revise.add_argument("evidence_id")
    revise.add_argument("--content", required=True)
    revise.add_argument("--source")
    revise.add_argument("--group")

    report = sub.add_parser("independence")
    report.add_argument("claim_id")
    sub.add_parser("show")
    args = parser.parse_args()

    try:
        store = CognitiveStateStore(args.store)
        if args.command == "add-evidence":
            store.add_evidence(args.evidence_id, args.content, args.source, args.group)
        elif args.command == "add-claim":
            store.add_claim(args.claim_id, args.content, [x for x in args.evidence.split(",") if x],
                            [x for x in args.depends.split(",") if x])
        elif args.command == "set-status":
            store.set_claim_status(args.claim_id, args.status, args.reason)
        elif args.command == "revise-evidence":
            invalidated = store.revise_evidence(args.evidence_id, args.content, args.source, args.group)
            print("因证据修订而需要重新审查的认知项：" + (", ".join(invalidated) if invalidated else "无"))
        elif args.command == "independence":
            print(json.dumps(store.independence_report(args.claim_id), ensure_ascii=False, indent=2))
        elif args.command == "show":
            print(json.dumps(store.snapshot(), ensure_ascii=False, indent=2))
        print(json.dumps(store.summary(), ensure_ascii=False, indent=2))
    except (CognitiveStateError, OSError) as exc:
        print(f"认知状态操作失败：{exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
