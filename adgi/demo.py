"""Backward-compatible entry point; the problem itself lives in JSON DSL."""
from pathlib import Path
from .dsl import load_problem
from .cli import main

def build_jug_problem():
    return load_problem(Path(__file__).resolve().parent.parent / "examples" / "jug_3l5l.json")

if __name__ == "__main__":
    main()
