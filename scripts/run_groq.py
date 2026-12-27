"""Run a hosted model on Groq over a prompts file. Standard library only.

    python scripts/run_groq.py --prompts outputs/phase3/prompts/val_few_shot.jsonl \
        --out outputs/phase3/hosted_val_few_shot.jsonl --limit 5

The key is read from the GROQ_API_KEY environment variable or a local .env file and is never printed.
Every answer is saved at once. When the daily limit is reached the script stops; run the same command
again the next day and it continues.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from generate_hf import check_same_run, drop_partial_line, read_jsonl

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
MAX_WAIT = 120  # seconds; a longer retry-after means that a daily limit was reached


class DailyLimit(RuntimeError):
    pass


def api_key(env_file: Path = Path(".env"), name: str = "GROQ_API_KEY") -> str:
    key = os.environ.get(name, "")
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            left, _, value = line.partition("=")
            if left.strip() == name:
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit(f"STOP: set {name} in .env (see .env.example).")
    return key


def post(body: dict, key: str, url: str = URL) -> dict:
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "python-client/1.0",  # the default Python agent is often blocked
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def ask(
    body: dict,
    key: str,
    send: Callable[[dict, str], dict] = post,
    sleep: Callable[[float], None] = time.sleep,
    tries: int = 6,
) -> dict:
    """One answer. Waits out short rate limits and server errors; any other error stops the run, so
    that a failed request is never scored as a bad answer of the model."""
    for attempt in range(tries):
        try:
            return send(body, key)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = float(e.headers.get("retry-after") or 30)
                if wait > MAX_WAIT:
                    raise DailyLimit(f"limit reached, retry in {wait / 3600:.1f} hours") from e
            elif e.code >= 500:
                wait = 5 * 2**attempt
            else:
                detail = e.read().decode("utf-8", "replace")[:300]
                raise SystemExit(f"STOP: HTTP {e.code}: {detail}") from e
        except (OSError, http.client.HTTPException, json.JSONDecodeError):  # dropped or cut-off reply
            wait = 5 * 2**attempt
        sleep(wait + 1)
    raise DailyLimit(f"no answer after {tries} tries")


def output_row(pmid: str, res: dict) -> dict:
    """One saved line. The server's own time is kept, because a hosted model can change without notice."""
    choice, usage = res["choices"][0], res.get("usage") or {}
    created = res.get("created")
    when = datetime.fromtimestamp(created, timezone.utc) if created else datetime.now(timezone.utc)
    return {
        "pmid": pmid,
        "output": choice["message"].get("content") or "",
        "finish": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "served_model": res.get("model"),
        "system_fingerprint": res.get("system_fingerprint"),
        "created_utc": when.isoformat(timespec="seconds"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-completion-tokens", type=int, default=3000, help="includes hidden reasoning")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--limit", type=int, help="only the first N documents, for a quick try")
    args = ap.parse_args()

    key = api_key()
    prompts = read_jsonl(args.prompts)[: args.limit]
    settings = {
        "provider": "groq",
        "model": args.model,
        "temperature": 0,
        "reasoning_effort": args.reasoning_effort,
        "max_completion_tokens": args.max_completion_tokens,
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    check_same_run(args.out.with_suffix(".meta.json"), settings)
    done: set[str] = set()
    if args.out.exists():
        drop_partial_line(args.out)
        done = {r["pmid"] for r in read_jsonl(args.out)}
    todo = [r for r in prompts if r["pmid"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go", flush=True)

    with args.out.open("a", encoding="utf-8", newline="\n") as f:
        for n, r in enumerate(todo, 1):
            body = {k: settings[k] for k in ("model", "temperature", "reasoning_effort")} | {
                "max_completion_tokens": args.max_completion_tokens,
                "include_reasoning": False,
                "messages": r["messages"],
            }
            try:
                res = ask(body, key)
            except DailyLimit as e:
                raise SystemExit(f"{e}. {n - 1} new answers saved; run the same command again later.") from e
            row = output_row(r["pmid"], res)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{n}/{len(todo)} finish={row['finish']}", flush=True)
            time.sleep(6)  # the free plan allows 10 requests a minute


if __name__ == "__main__":
    main()
