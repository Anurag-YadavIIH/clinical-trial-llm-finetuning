"""Run an OpenAI model over the validation prompts, with a hard spending limit. This costs money.

    python scripts/run_openai.py --model MODEL --input-price X --output-price Y --max-usd Z \
        --prompts outputs/phase3/prompts/val_few_shot.jsonl --out outputs/openai/val_few_shot.jsonl --limit 5

Plan: docs/openai_comparison.md. Prices are US dollars per million tokens. The key is read from the
OPENAI_API_KEY environment variable or a local .env file and is never printed. Every answer is saved at
once; run the same command again to continue.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import urllib.error
from collections.abc import Callable
from pathlib import Path

from generate_hf import check_same_run, drop_partial_line, read_jsonl
from run_groq import DailyLimit, api_key, ask, output_row, post

URL = "https://api.openai.com/v1/chat/completions"
TEST_PMIDS = Path(__file__).resolve().parents[1] / "splits" / "test_pmids.txt"


class SpendingLimit(RuntimeError):
    pass


def cost(input_tokens: int, output_tokens: int, prices: tuple[float, float]) -> float:
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1e6


def highest_cost(body: dict, prices: tuple[float, float]) -> float:
    """More than the request can cost: a token is at least one byte, plus room for the chat format."""
    text = sum(len(m["content"].encode("utf-8")) + 50 for m in body["messages"])
    return cost(text, body["max_completion_tokens"], prices)


def row_cost(row: dict, prices: tuple[float, float]) -> float:
    if "lost_usd" in row:
        return row["lost_usd"]
    if row["prompt_tokens"] is None or row["output_tokens"] is None:
        raise SystemExit(f"STOP: no token usage saved for {row['pmid']}, so the cost is unknown.")
    return cost(row["prompt_tokens"], row["output_tokens"], prices)


def usage_details(res: dict) -> dict:
    """Cached tokens are cheaper and hidden reasoning is part of the output, so both are kept."""
    usage = res.get("usage") or {}
    prompt = usage.get("prompt_tokens_details") or {}
    output = usage.get("completion_tokens_details") or {}
    return {
        "cached_tokens": prompt.get("cached_tokens"),
        "cache_write_tokens": prompt.get("cache_write_tokens"),
        "reasoning_tokens": output.get("reasoning_tokens"),
    }


class Budget:
    """Checks every single request, retries included, before it is sent."""

    def __init__(self, max_usd: float, prices: tuple[float, float], lost_file: Path, send: Callable = post):
        self.max_usd, self.prices, self.lost_file, self.send = max_usd, prices, lost_file, send
        self.spent = 0.0

    def __call__(self, body: dict, key: str) -> dict:
        reserve = highest_cost(body, self.prices)
        if self.spent + reserve > self.max_usd:
            raise SpendingLimit(
                f"${self.spent:.4f} counted, and the next request could pass ${self.max_usd:.2f}"
            )
        try:
            return self.send(body, key)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                detail = e.read().decode("utf-8", "replace")
                if "insufficient_quota" in detail:
                    raise SystemExit(
                        "STOP: the OpenAI account has no credit left (insufficient_quota)."
                    ) from e
            elif e.code >= 500:
                self.lose(reserve)
            raise
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            self.lose(reserve)  # no answer arrived, but it may have been charged
            raise

    def lose(self, usd: float) -> None:
        self.spent += usd
        with self.lost_file.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"lost_usd": usd}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--input-price", type=float, required=True, help="US dollars per million tokens")
    ap.add_argument("--output-price", type=float, required=True, help="US dollars per million tokens")
    ap.add_argument(
        "--max-usd", type=float, required=True, help="hard limit for this --out file, all runs together"
    )
    ap.add_argument("--max-completion-tokens", type=int, default=3000, help="includes hidden reasoning")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-temperature", action="store_true", help="for models that refuse this setting")
    ap.add_argument("--reasoning-effort", help="only for models that reason")
    ap.add_argument("--limit", type=int, help="only the first N documents, for a quick try")
    args = ap.parse_args()
    if min(args.input_price, args.output_price, args.max_usd) <= 0:
        raise SystemExit("STOP: the prices and the limit must be above 0.")
    prices = (args.input_price, args.output_price)

    prompts = read_jsonl(args.prompts)
    if {r["pmid"] for r in prompts} & set(TEST_PMIDS.read_text(encoding="utf-8").split()):
        raise SystemExit("STOP: these prompts contain test documents. This comparison uses validation only.")
    prompts = prompts[: args.limit]
    options = {"model": args.model, "max_completion_tokens": args.max_completion_tokens}
    if not args.no_temperature:
        options["temperature"] = args.temperature
    if args.reasoning_effort:
        options["reasoning_effort"] = args.reasoning_effort
    key = api_key(name="OPENAI_API_KEY")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prompts_hash = hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    check_same_run(
        args.out.with_suffix(".meta.json"),
        {"provider": "openai", "prompts_sha256": prompts_hash, "prices_usd_per_million": list(prices)}
        | options,
    )
    lost_file = args.out.with_suffix(".lost.jsonl")
    for path in (args.out, lost_file):
        if path.exists():
            drop_partial_line(path)
    rows = read_jsonl(args.out) if args.out.exists() else []
    lost = read_jsonl(lost_file) if lost_file.exists() else []
    budget = Budget(args.max_usd, prices, lost_file, lambda body, k: post(body, k, URL))
    budget.spent = sum(row_cost(r, prices) for r in rows + lost)

    done = {r["pmid"] for r in rows}
    todo = [r for r in prompts if r["pmid"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go, ${budget.spent:.4f} counted so far", flush=True)
    with args.out.open("a", encoding="utf-8", newline="\n") as f:
        for n, r in enumerate(todo, 1):
            try:
                res = ask(options | {"messages": r["messages"]}, key, budget)
            except (DailyLimit, SpendingLimit) as e:
                raise SystemExit(f"STOP: {e}. {n - 1} new answers saved.") from e
            row = output_row(r["pmid"], res) | usage_details(res)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            budget.spent += row_cost(row, prices)
            print(f"{n}/{len(todo)} finish={row['finish']} ${budget.spent:.4f}", flush=True)


if __name__ == "__main__":
    main()
