"""Collect unleased, obsolete native corpus generations.

Example:
    python -m experiments.adgi_model_output.collect_native_corpus_generations \
        --output-dir path/to/prepared-corpus --keep-last 2
"""
from __future__ import annotations

import argparse
import json

from adgi.generation_lifecycle import collect_old_generations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--keep-last", type=int, default=2)
    args = parser.parse_args(argv)
    result = collect_old_generations(args.output_dir, keep_last=args.keep_last)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
