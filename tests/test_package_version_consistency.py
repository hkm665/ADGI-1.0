from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

import adgi


ROOT = Path(__file__).resolve().parents[1]


class PackageVersionConsistencyTests(unittest.TestCase):
    def test_version_file_and_runtime_export_are_identical(self) -> None:
        canonical = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(canonical, "1.0a89")
        self.assertEqual(adgi.__version__, canonical)

    def test_pep517_metadata_uses_the_canonical_version_module(self) -> None:
        with (ROOT / "pyproject.toml").open("rb") as stream:
            config = tomllib.load(stream)
        self.assertEqual(config["project"]["name"], "adgi")
        self.assertEqual(config["project"]["dynamic"], ["version"])
        self.assertEqual(
            config["tool"]["setuptools"]["dynamic"]["version"]["attr"],
            "adgi._version.__version__",
        )
        self.assertFalse("version" in config["project"])

    def test_version_module_is_the_single_runtime_source(self) -> None:
        from adgi._version import __version__

        self.assertEqual(__version__, (ROOT / "VERSION").read_text(encoding="utf-8").strip())
        self.assertIs(adgi.__version__, __version__)


if __name__ == "__main__":
    unittest.main()
