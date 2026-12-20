"""Run all correctness checks for the isolated ADGI output-head experiments."""
from test_adgi_tied_factorized import run as run_tied
from test_adgi_hierarchical_head import run as run_hierarchical
from test_adgi_factorized_hierarchical_head import run as run_factorized_hierarchical


def main():
    results = {
        "tied_factorized": run_tied(),
        "hierarchical": run_hierarchical(),
        "factorized_hierarchical": run_factorized_hierarchical(),
    }
    for name, result in results.items():
        print(f"[{name}]")
        for key, value in result.items():
            print(f"{key}: {value}")
    return results


if __name__ == "__main__":
    main()
