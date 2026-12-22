import email.message
import http.client
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

from pico_extract.baselines.prompts import (
    SYSTEM,
    build_messages,
    choose_examples,
    labels_follow_instructions,
    prompt_hash,
    render_target,
)
from pico_extract.data.splits import read_pmids
from pico_extract.evaluation.schema import SCHEMA, parse_output

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_copying import origin  # noqa: E402
from generate_hf import check_same_run, drop_partial_line, read_jsonl  # noqa: E402
from run_groq import DailyLimit, api_key, ask, output_row  # noqa: E402


def rec(pmid="1", control=(), text="We gave drug X to 65 older patients with asthma.", size=65, **target):
    base = {
        "population": ["65 older patients"],
        "intervention": ["drug X"],
        "control": list(control),
        "outcomes": ["asthma"],
        "sample_size": size,
    }
    return {"pmid": pmid, "text": text, "labels": "crowd", "target": base | target}


# ---- prompts ----------------------------------------------------------------------------


def test_rendered_target_is_a_valid_answer_and_keeps_characters():
    target = rec(outcomes=["≥ 5 µg", 'the "pain" score'])["target"]
    raw = render_target(target)
    assert parse_output(raw) == target
    assert "≥ 5 µg" in raw


def test_instructions_name_every_key_and_the_labelling_convention():
    assert all(f'"{key}"' in SYSTEM for key in SCHEMA["required"])
    assert "word for word" in SYSTEM and "every distinct mention" in SYSTEM


def test_examples_come_first_and_the_abstract_last_without_its_labels():
    messages = build_messages("Final abstract.\n\n", [rec()])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert parse_output(messages[2]["content"]) == rec()["target"]
    assert messages[-1]["content"] == "Abstract:\nFinal abstract."
    assert len(build_messages("Final abstract.")) == 2
    assert prompt_hash() != prompt_hash([rec()])


@pytest.mark.parametrize(
    ("record", "ok"),
    [
        (rec(), True),
        (rec(text="Drug X or placebo for 65 patients."), False),  # placebo in the text, no control label
        (rec(text="Drug X or placebo for 65 patients.", control=["placebo"]), True),
        (rec(control=["water"]), False),
        (rec(text="We rated 65 client sessions."), False),  # the number does not count people
        (rec(size=5), False),  # '5 older patients' only inside '65 older patients'
        (rec(outcomes=["pain (VAS"]), False),
        (rec(outcomes=["word " * 21]), False),
    ],
)
def test_labels_follow_instructions(record, ok):
    assert labels_follow_instructions(record) is ok


def test_choose_examples_is_fixed_by_rule():
    plain = "We gave drug X to 65 older patients. " + "x" * 1000
    placebo = "We gave drug X or placebo to 65 older patients. " + "x" * 1000
    train = [rec(str(i), text=plain) for i in range(20)]
    train += [rec(str(i), text=placebo, control=["placebo"]) for i in range(20, 40)]
    train += [rec("short"), rec("nosize", text=plain, size=None)]
    chosen = choose_examples(train)
    assert [bool(r["target"]["control"]) for r in chosen] == [False, True, False]
    assert choose_examples(train[::-1]) == chosen
    second = choose_examples(train, 2)
    assert [bool(r["target"]["control"]) for r in second] == [False, True, False]
    assert not {r["pmid"] for r in chosen} & {r["pmid"] for r in second}
    with pytest.raises(ValueError):
        choose_examples(train[:20])


def test_committed_examples_are_training_documents():
    examples = read_pmids(ROOT / "splits/fewshot_pmids.txt")
    examples += read_pmids(ROOT / "splits/fewshot_set2_pmids.txt")
    assert len(set(examples)) == 6
    assert set(examples) <= set(read_pmids(ROOT / "splits/train_pmids.txt"))


# ---- run files --------------------------------------------------------------------------


def test_partial_last_line_is_dropped_so_the_document_runs_again(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_bytes(b'{"pmid": "1", "output": "a\\u2028b"}\n{"pmid": "2", "outp')
    drop_partial_line(path)
    assert [r["pmid"] for r in read_jsonl(path)] == ["1"]
    path.write_bytes(b'{"pmid"')
    drop_partial_line(path)
    assert path.read_bytes() == b""


def test_a_file_never_mixes_two_settings(tmp_path):
    meta = tmp_path / "out.meta.json"
    check_same_run(meta, {"model": "a"})
    check_same_run(meta, {"model": "a"})
    with pytest.raises(SystemExit, match="other settings"):
        check_same_run(meta, {"model": "b"})


# ---- hosted model -----------------------------------------------------------------------


def http_error(code, **headers):
    msg = email.message.Message()
    for k, v in headers.items():
        msg[k.replace("_", "-")] = v
    return urllib.error.HTTPError("https://example.org", code, "error", msg, io.BytesIO(b"detail"))


def scripted(*steps):
    """A fake server that raises or returns each step in turn, and a log of the waits."""
    queue, waits = list(steps), []

    def send(body, key):
        step = queue.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    return send, waits


def test_short_limits_and_server_errors_are_waited_out():
    send, waits = scripted(http_error(429, retry_after="7"), http_error(503), TimeoutError(), {"ok": 1})
    assert ask({}, "k", send, waits.append) == {"ok": 1}
    assert waits == [8, 11, 21]  # 7 + 1, then 5 * 2 + 1 and 5 * 4 + 1


def test_dropped_connections_are_retried():
    dropped = (http.client.RemoteDisconnected(), http.client.IncompleteRead(b""), ConnectionResetError())
    send, waits = scripted(*dropped, {"ok": 1})
    assert ask({}, "k", send, waits.append) == {"ok": 1}
    assert waits == [6, 11, 21]


def test_daily_limit_and_other_errors_stop_the_run():
    send, waits = scripted(http_error(429, retry_after="7200"))
    with pytest.raises(DailyLimit, match="2.0 hours"):
        ask({}, "k", send, waits.append)
    send, waits = scripted(http_error(401))
    with pytest.raises(SystemExit, match="401"):
        ask({}, "k", send, waits.append)
    assert waits == []


def test_saved_line_keeps_the_answer_and_when_it_was_given():
    res = {"model": "m-1", "created": 1_800_000_000, "choices": [{"message": {"content": None}}]}
    row = output_row("7", res)
    assert (row["pmid"], row["output"], row["served_model"]) == ("7", "", "m-1")
    assert row["created_utc"] == "2027-01-15T08:00:00+00:00"
    assert output_row("7", res | {"created": None})["created_utc"].endswith("+00:00")


def test_key_is_read_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env = tmp_path / ".env"
    with pytest.raises(SystemExit):
        api_key(env)
    env.write_text('OTHER=1\nGROQ_API_KEY="abc"\n')
    assert api_key(env) == "abc"


def test_committed_env_example_holds_no_key():
    assert json.dumps((ROOT / ".env.example").read_text().strip()) == '"GROQ_API_KEY="'


def test_origin_of_a_value():
    abstract, examples = "Adults with asthma got drug X.", ["Children with colic got drug Y."]
    assert origin("drug X", abstract, examples) == "found"
    assert origin("Children with colic", abstract, examples) == "copied"
    assert origin("asthma adults", abstract, examples) == "reworded"
    assert origin("older adults", abstract, examples) == "other"
