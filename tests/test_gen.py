"""Split mode for `kassay gen`: check kernels written elsewhere, no API key or SDK needed."""

import json
import sys

import pytest

from kassay.cli import main
from kassay.gen import check_candidates, prompt

PROBLEM = "problems/rmsnorm.py"

CORRECT = """
import torch

def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
"""

# Planted bug: eps dropped. Wrong wherever mean(x^2) is not much larger than eps (tiny rows; NaN on an all-zero row).
NO_EPS = """
import torch

def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True)) * w.float()).to(x.dtype)
"""


@pytest.fixture
def no_sdk(monkeypatch):
    """Split mode must work without the Anthropic SDK installed."""
    monkeypatch.setitem(sys.modules, "anthropic", None)


def test_candidates_correct_passes_planted_bug_fails(tmp_path, no_sdk):
    cands = tmp_path / "cands"
    cands.mkdir()
    (cands / "a_correct.py").write_text(CORRECT)
    (cands / "b_no_eps.py").write_text(NO_EPS)

    result = check_candidates(PROBLEM, str(cands), out_dir=str(tmp_path / "out"), device="cpu")

    by_source = {e["source"]: e for e in result["rounds"]}
    assert by_source["a_correct.py"]["passed"]
    assert not by_source["b_no_eps.py"]["passed"]
    assert result["best"]["source"] == "a_correct.py"
    saved = json.loads((tmp_path / "out" / "result.json").read_text())
    assert saved["best"]["source"] == "a_correct.py"


def test_candidates_reads_code_from_a_pasted_chat_reply(tmp_path, no_sdk):
    cands = tmp_path / "cands"
    cands.mkdir()
    (cands / "reply.md").write_text(f"Here is a faster RMSNorm.\n\n```python\n{CORRECT}```\n\nIt fuses the passes.")
    (cands / "no_code.md").write_text("Sorry, I can't write Triton without a GPU.")
    (cands / "notes.json").write_text("{}")  # not a candidate: ignored

    result = check_candidates(PROBLEM, str(cands), out_dir=str(tmp_path / "out"), device="cpu")

    by_source = {e["source"]: e for e in result["rounds"]}
    assert set(by_source) == {"reply.md", "no_code.md"}
    assert by_source["reply.md"]["passed"]
    assert (tmp_path / "out" / "reply_md.py").exists()
    assert not by_source["no_code.md"]["passed"]
    assert "no ```python code block" in by_source["no_code.md"]["summary"]


def test_candidates_empty_dir_is_an_error(tmp_path, no_sdk):
    with pytest.raises(SystemExit, match="no candidates"):
        check_candidates(PROBLEM, str(tmp_path), out_dir=str(tmp_path / "out"), device="cpu")


def test_cli_candidates_exit_code_and_model_label(tmp_path, no_sdk, capsys):
    cands = tmp_path / "cands"
    cands.mkdir()
    (cands / "bug.py").write_text(NO_EPS)
    out = tmp_path / "out"

    assert main(["gen", PROBLEM, "--candidates", str(cands), "--out", str(out), "--device", "cpu"]) == 1
    (cands / "ok.py").write_text(CORRECT)
    assert main(["gen", PROBLEM, "--candidates", str(cands), "--out", str(out), "--device", "cpu", "--model", "chat-model-x"]) == 0
    assert json.loads((out / "result.json").read_text())["model"] == "chat-model-x"


def test_print_prompt_matches_what_the_api_loop_sends(no_sdk, capsys):
    assert main(["gen", PROBLEM, "--print-prompt", "--backend", "torch"]) == 0
    printed = capsys.readouterr().out
    assert printed.strip() == prompt(PROBLEM, "torch").strip()
    assert "def reference(x, w, eps=1e-6)" in printed
    assert "PyTorch operations only" in printed


def test_api_loop_still_checks_each_round_with_a_fake_client(tmp_path, monkeypatch):
    """The API loop shares the checking code with split mode; run it without network."""
    import types

    replies = iter([f"```python\n{NO_EPS}```", f"```python\n{CORRECT}```"])
    sent = []

    class Stream:
        def __init__(self, **params):
            sent.append({**params, "messages": list(params["messages"])})  # the loop keeps appending to its list

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            text = next(replies)
            return types.SimpleNamespace(stop_reason="end_turn", content=[types.SimpleNamespace(type="text", text=text)])

    class Client:
        messages = types.SimpleNamespace(stream=Stream)

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Client))
    from kassay.gen import generate

    result = generate(PROBLEM, backend="torch", rounds=2, model="fake-model", out_dir=str(tmp_path), device="cpu")

    assert [r["passed"] for r in result["rounds"]] == [False, True]
    assert result["best"]["round"] == 2
    assert sent[0]["messages"][0]["content"] in prompt(PROBLEM, "torch")
    assert "FAILED verification" in sent[1]["messages"][-1]["content"]
