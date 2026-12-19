from pathlib import Path
import configparser
import tomllib
from packaging.version import Version
import unittest

from adgi import __version__
from adgi._version import __version__ as canonical_version


ROOT = Path(__file__).resolve().parents[1]


class VersionConsistencyTests(unittest.TestCase):
    def test_public_version_surfaces_match_alpha89(self):
        version_file = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(canonical_version, "1.0-alpha.89")
        self.assertEqual(__version__, canonical_version)
        self.assertEqual(version_file, canonical_version)

    def test_pep440_normalized_distribution_version_matches_source_version(self):
        # Wheel metadata normalizes 1.0-alpha.89 to 1.0a89; raw string equality
        # would incorrectly report a mismatch.
        self.assertEqual(Version("1.0a89"), Version(canonical_version))

    def test_build_metadata_uses_canonical_version_module(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(metadata["project"]["name"], "adgi")
        self.assertEqual(metadata["project"]["dynamic"], ["version"])
        self.assertEqual(
            metadata["tool"]["setuptools"]["dynamic"]["version"]["attr"],
            "adgi._version.__version__",
        )


if __name__ == "__main__":
    unittest.main()
