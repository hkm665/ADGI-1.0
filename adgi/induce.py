from __future__ import annotations
import argparse
import json
from pathlib import Path
from .induction import InductionError, induce_constant_delta_operator


def main():
    parser = argparse.ArgumentParser(description="Induce a bounded constant-delta operator from observed transitions")
    parser.add_argument("dataset", help="JSON observation dataset")
    parser.add_argument("--output", help="write the candidate operator as a one-item JSON library")
    args = parser.parse_args()
    try:
        dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        result = induce_constant_delta_operator(dataset)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps([result["candidate"]], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"候选操作库已写入：{args.output}")
        raise SystemExit(0 if result["validation"]["passed"] else 2)
    except (OSError, json.JSONDecodeError, InductionError) as exc:
        print(f"归纳失败：{exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
