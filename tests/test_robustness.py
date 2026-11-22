import pytest

from code_watermarking.robustness.variable_renaming import rename_identifiers


def test_renaming_reports_pending_implementation():
    with pytest.raises(NotImplementedError):
        rename_identifiers("x = 1", seed=42)
