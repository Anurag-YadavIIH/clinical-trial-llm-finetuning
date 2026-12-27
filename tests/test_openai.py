import email.message
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_openai  # noqa: E402
from run_openai import Budget, SpendingLimit, cost, highest_cost  # noqa: E402

PRICES = (1.0, 10.0)
BODY = {"messages": [{"role": "user", "content": "é" * 10}], "max_completion_tokens": 100}
VAL = (ROOT / "splits" / "val_pmids.txt").read_text(encoding="utf-8").split()
TEST = (ROOT / "splits" / "test_pmids.txt").read_text(encoding="utf-8").split()


def http_error(code, text=b"detail"):
    return urllib.error.HTTPError(
        "https://example.org", code, "error", email.message.Message(), io.BytesIO(text)
    )


def reply(tokens_in=100, tokens_out=20):
    return {
        "model": "m-2026",
        "created": 1_800_000_000,
        "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "completion_tokens_details": {"reasoning_tokens": 7},
        },
    }


def test_cost_and_its_upper_bound():
    assert cost(1_000_000, 100_000, PRICES) == pytest.approx(2.0)
    assert highest_cost(BODY, PRICES) == pytest.approx((70 * 1 + 100 * 10) / 1e6)


def test_no_request_is_sent_that_could_pass_the_limit(tmp_path):
    sent = []
    budget = Budget(0.002, PRICES, tmp_path / "lost.jsonl", lambda b, k: sent.append(1) or reply())
    budget(BODY, "k")
    budget.spent = 0.001
    with pytest.raises(SpendingLimit):
        budget(BODY, "k")
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("error", "counted"), [(TimeoutError(), True), (http_error(500), True), (http_error(429), False)]
)
def test_requests_without_an_answer_are_counted_if_they_may_have_been_charged(tmp_path, error, counted):
    def send(body, key):
        raise error

    lost = tmp_path / "lost.jsonl"
    budget = Budget(1, PRICES, lost, send)
    with pytest.raises(type(error)):
        budget(BODY, "k")
    assert budget.spent == pytest.approx(highest_cost(BODY, PRICES) if counted else 0)
    assert lost.exists() == counted


def test_an_empty_account_stops_at_once(tmp_path):
    def send(body, key):
        raise http_error(429, b'{"error": {"code": "insufficient_quota"}}')

    with pytest.raises(SystemExit, match="no credit"):
        Budget(1, PRICES, tmp_path / "lost.jsonl", send)(BODY, "k")


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the whole script against a fake server; returns the bodies that were sent."""
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setattr("time.sleep", lambda s: None)
    out = tmp_path / "out.jsonl"

    def go(*extra, pmids=VAL[:4], max_usd="1", server=None):
        prompts, sent = tmp_path / "prompts.jsonl", []
        rows = [{"pmid": p, "messages": [{"role": "user", "content": "text"}]} for p in pmids]
        prompts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

        def fake(body, key, url):
            assert url == "https://api.openai.com/v1/chat/completions"
            sent.append(body)
            return server() if server else reply()

        monkeypatch.setattr(run_openai, "post", fake)
        argv = ["x", "--model", "m", "--input-price", "1", "--output-price", "10", "--max-usd", max_usd]
        monkeypatch.setattr(sys, "argv", [*argv, "--prompts", str(prompts), "--out", str(out), *extra])
        run_openai.main()
        return sent

    go.out = out
    return go


def saved(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_limit_then_resume_asks_every_document_once(run):
    assert len(run("--limit", "1")) == 1
    assert len(run()) == 3
    rows = saved(run.out)
    assert [r["pmid"] for r in rows] == VAL[:4]
    assert (rows[0]["prompt_tokens"], rows[0]["output_tokens"], rows[0]["served_model"]) == (
        100,
        20,
        "m-2026",
    )


def test_reasoning_tokens_are_saved(run):
    run("--limit", "1")
    row = saved(run.out)[0]
    assert (row["reasoning_tokens"], row["cached_tokens"]) == (7, None)


def test_money_already_spent_counts_after_a_restart(run):
    run("--limit", "3")  # 3 answers of 0.0003 dollars; the next one could cost up to 0.0301 dollars
    with pytest.raises(SystemExit, match="could pass"):
        run(max_usd="0.0309")
    assert len(saved(run.out)) == 3
    assert len(run(max_usd="0.0311")) == 1


def test_lost_requests_count_after_a_restart(run):
    def broken():
        raise TimeoutError

    with pytest.raises(SystemExit, match="could pass"):
        run(max_usd="0.05", server=broken)  # one lost request of 0.0301, no room for a second
    assert len(saved(run.out.with_suffix(".lost.jsonl"))) == 1
    with pytest.raises(SystemExit, match="could pass"):
        run(max_usd="0.05")


def test_test_documents_are_refused(run):
    with pytest.raises(SystemExit, match="validation only"):
        run(pmids=[VAL[0], TEST[0]])
    assert not run.out.exists()


def test_model_settings(run):
    assert run("--limit", "1")[0]["temperature"] == 0
    with pytest.raises(SystemExit, match="other settings"):
        run("--no-temperature")
    run.out.with_suffix(".meta.json").unlink()
    body = run("--no-temperature", "--reasoning-effort", "low")[0]
    assert "temperature" not in body
    assert body["reasoning_effort"] == "low"
