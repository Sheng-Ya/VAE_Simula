"""Tests verifying project structure invariants.

Ensures that scratch/prototype files have been removed and that the
expected package layout is in place.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).parent.parent


class TestScratchFilesRemoved:
    def test_test_model_py_does_not_exist(self) -> None:
        """test_model.py is a prototype script and must not exist at root."""
        assert not (_ROOT / "test_model.py").exists(), (
            "test_model.py still exists at project root — delete it."
        )


class TestScriptLocations:
    def test_validate_vae_in_scripts(self) -> None:
        """validate_vae.py must live in scripts/, not the project root."""
        assert (_ROOT / "scripts" / "validate_vae.py").exists()
        assert not (_ROOT / "validate_vae.py").exists(), (
            "validate_vae.py should be in scripts/, not the project root."
        )
