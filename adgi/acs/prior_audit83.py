"""Prior contamination audit: is the discoverer quietly reading the answers?

The failure mode this guards against is the cheapest false positive in the whole project: four
generators written by the same hand as the discoverer, sharing a structural prior, producing
"invariance" that is really the prior talking to itself. Three checks, of increasing strength:

1. **Static isolation.** Parse the discoverer's source, collect its imports and identifiers, and
   refuse to pass if it touches the generators module, the relation table, the answer column, or any
   name that would let it read the truth.
2. **Signature isolation.** The discoverer's entry point may accept rows, an arm, a budget and a
   seed -- nothing that carries an answer.
3. **Blind-regime isolation.** The seeds used to develop the discoverer and the seeds used for the
   final held-out mechanism must be disjoint, and the withheld mechanism must be reachable only from
   the evaluation side.

What this cannot establish: that the author of the discoverer did not tune it to these generators.
One agent wrote both. The package reports ``author_independence: False`` rather than claiming a
level it did not earn.
"""
from __future__ import annotations

import ast
import inspect

FORBIDDEN_MODULES = ("generators83", "generators")
FORBIDDEN_NAMES = {"truth", "RELATIONS", "answer", "y_true", "generator", "mechanism", "label_fn"}
ALLOWED_PARAMS = {"train", "validation", "arm", "budget", "max_depth", "seed"}


def _module_ast(module) -> ast.Module:
    return ast.parse(inspect.getsource(module))


def static_isolation() -> dict:
    from . import discovery83

    tree = _module_ast(discovery83)
    imports, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    bad_imports = sorted(i for i in imports if any(f in i for f in FORBIDDEN_MODULES))
    bad_names = sorted(names & FORBIDDEN_NAMES)
    return {"passed": not bad_imports and not bad_names,
            "imports": sorted(imports), "forbidden_imports": bad_imports,
            "forbidden_names": bad_names}


def signature_isolation() -> dict:
    from . import discovery83

    params = list(inspect.signature(discovery83.discover).parameters)
    extra = [p for p in params if p not in ALLOWED_PARAMS]
    return {"passed": not extra, "parameters": params, "unexpected": extra}


def runtime_isolation() -> dict:
    """The discoverer module must not hold a live reference to any generator object."""
    from . import discovery83, generators83

    leaked = []
    for value in vars(discovery83).values():
        if inspect.ismodule(value) and value.__name__.endswith("generators83"):
            leaked.append(value.__name__)
        if callable(value) and getattr(value, "__module__", "").endswith("generators83"):
            leaked.append(getattr(value, "__name__", repr(value)))
    return {"passed": not leaked, "leaked": leaked,
            "generators_module_present_in_discoverer": bool(leaked)}


def seed_disjoint(development: tuple, blind: tuple) -> dict:
    overlap = sorted(set(development) & set(blind))
    return {"passed": not overlap, "development": sorted(development), "blind": sorted(blind),
            "overlap": overlap}


def run(development_seeds, blind_seeds) -> dict:
    static = static_isolation()
    signature = signature_isolation()
    runtime = runtime_isolation()
    seeds = seed_disjoint(development_seeds, blind_seeds)
    passed = all(part["passed"] for part in (static, signature, runtime, seeds))
    return {"passed": passed, "static": static, "signature": signature, "runtime": runtime,
            "seeds": seeds,
            "author_independence": False,
            "author_note": ("one author wrote the generators and the discoverer; a shared structural "
                            "prior cannot be excluded by construction, so this is mechanism "
                            "independence, not institutional independence")}