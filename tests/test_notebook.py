"""The GPU notebook's plain-Python cells must not stop "Run all" (G1)."""

import json
import sys
import types
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "gpu_session.ipynb"


def _cell(containing: str) -> str:
    cells = [c["source"] for c in json.loads(NOTEBOOK.read_text())["cells"] if containing in c["source"]]
    assert len(cells) == 1
    return cells[0]


class TimeoutException(Exception):
    pass


def _fake_colab(monkeypatch, get):
    userdata = types.ModuleType("google.colab.userdata")
    userdata.SecretNotFoundError = type("SecretNotFoundError", (Exception,), {})
    userdata.NotebookAccessError = type("NotebookAccessError", (Exception,), {})
    userdata.TimeoutException = TimeoutException
    userdata.get = get
    colab = types.ModuleType("google.colab")
    colab.userdata = userdata
    google = types.ModuleType("google")
    google.colab = colab
    for name, mod in [("google", google), ("google.colab", colab), ("google.colab.userdata", userdata)]:
        monkeypatch.setitem(sys.modules, name, mod)
    return userdata


@pytest.mark.parametrize("error", ["SecretNotFoundError", "NotebookAccessError", "TimeoutException"])
def test_key_cell_survives_any_secret_error(monkeypatch, error):
    # TimeoutException: Colab only serves secrets to cells run from its UI (seen 2026-12-03 when an
    # assistant ran the notebook); it used to escape the cell and stop "Run all".
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    holder = {}

    def get(key):
        raise getattr(holder["userdata"], error)(key)

    holder["userdata"] = _fake_colab(monkeypatch, get)
    exec(_cell("userdata.get('ANTHROPIC_API_KEY')"), {})
    assert "ANTHROPIC_API_KEY" not in __import__("os").environ


def test_key_cell_loads_the_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _fake_colab(monkeypatch, lambda key: "sk-test")
    exec(_cell("userdata.get('ANTHROPIC_API_KEY')"), {})
    assert __import__("os").environ.pop("ANTHROPIC_API_KEY") == "sk-test"
