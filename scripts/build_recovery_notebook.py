"""Build the three executable Kaggle cells from the checked recovery guide."""
from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def build():
    guide = (ROOT / "KAGGLE_RECOVERY.md").read_text(encoding="utf-8")
    cells = re.findall(r"~~~python\n(.*?)\n~~~", guide, flags=re.S)
    if len(cells) != 3:
        raise ValueError(f"Expected three recovery cells, found {len(cells)}")
    notebook = {
        "cells": [{"cell_type": "code", "id": f"recovery-cell-{index}",
                   "execution_count": None, "metadata": {},
                   "outputs": [], "source": [line + "\n" for line in cell.splitlines()]}
                  for index, cell in enumerate(cells, start=1)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    target = ROOT / "Kaggle_Final_Recovery.ipynb"
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    return target


if __name__ == "__main__":
    print(build())
