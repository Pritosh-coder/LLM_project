import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from code_watermarking.models.model_loader import load_model


@pytest.mark.parametrize(
    ("model_id", "revision", "trusted"),
    [
        ("infly/OpenCoder-1.5B-Instruct", "6d857a7e2ea67aa49af9deb80bad1eb460246b9d", True),
        ("infly/OpenCoder-1.5B-Instruct", "a" * 40, False),
        ("other/model", "6d857a7e2ea67aa49af9deb80bad1eb460246b9d", False),
    ],
)
def test_only_pinned_opencoder_can_load_custom_tokenizer(monkeypatch, model_id, revision, trusted):
    tokenizer = Mock()
    model = Mock()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=tokenizer, AutoModelForCausalLM=model),
    )
    load_model(model_id, revision=revision)
    tokenizer.from_pretrained.assert_called_once_with(
        model_id, revision=revision, trust_remote_code=trusted
    )
    model.from_pretrained.assert_called_once_with(
        model_id, revision=revision, trust_remote_code=False, use_safetensors=True, torch_dtype="auto"
    )
