"""Load experiment configuration from YAML."""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Read a YAML mapping from disk."""
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    return config
