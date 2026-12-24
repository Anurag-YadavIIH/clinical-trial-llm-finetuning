"""The Ollama files, without Ollama."""

import re
import sys
from pathlib import Path

import pytest

from pico_extract.baselines.prompts import SYSTEM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_ollama import check_tokens, find, output_row, request, summary  # noqa: E402

MODELFILE = (ROOT / "serving/Modelfile").read_text(encoding="utf-8")


def answer(seconds=2, reason="stop"):
    ns = int(seconds * 1e9)
    return {
        "message": {"role": "assistant", "content": "{}"},
        "done_reason": reason,
        "prompt_eval_count": 700,
        "eval_count": 40,
        "prompt_eval_duration": 0,
        "eval_duration": ns,
        "load_duration": 5 * 10**9,
        "total_duration": ns + 5 * 10**9,
    }


def test_modelfile_has_the_instructions_of_the_prompt():
    assert re.search(r'^SYSTEM """(.*?)"""', MODELFILE, re.S | re.M).group(1) == SYSTEM


def test_thinking_is_off_in_every_request():
    assert request("m", [])["think"] is False


def test_modelfile_is_greedy_without_repeat_penalty():
    for line in ("temperature 0", "repeat_penalty 1.0", "num_predict 1024"):
        assert f"PARAMETER {line}\n" in MODELFILE


def test_row_and_summary():
    rows = [output_row("1", answer()), output_row("2", answer(6, "length"))]
    assert rows[0]["output"] == "{}" and rows[0]["prompt_tokens"] == 700
    report = summary(rows)
    assert report["documents"] == 2 and report["hit_token_limit"] == 1
    assert report["seconds_per_document_median"] == 4 and report["output_tokens_per_second"] == 10


def test_other_prompt_tokens_stop_the_run():
    row = output_row("1", answer())
    check_tokens(row, {"1": 700})
    for expected in ({"1": 701}, {}):
        with pytest.raises(SystemExit, match="tokens"):
            check_tokens(row, expected)


def test_model_must_exist():
    assert find([{"name": "pico-extract:latest", "digest": "a"}], "pico-extract")["digest"] == "a"
    with pytest.raises(SystemExit, match="no model"):
        find([], "pico-extract")
