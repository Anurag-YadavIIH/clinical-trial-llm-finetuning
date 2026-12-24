"""Run the local model in Ollama over a prompts file. Standard library only.

    python scripts/run_ollama.py --prompts outputs/phase4/kaggle_upload/val_zero_shot.jsonl \
        --reference outputs/phase4/tuned_val_epoch2.jsonl --out outputs/phase6/local_val.jsonl

--reference is the answer file of the same prompts from Kaggle. The script stops at the first document whose
prompt has another number of tokens there, because the model would then not see what it was trained on.
Every answer is saved at once; run the same command again to continue. The settings are those of
serving/Modelfile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import urllib.request
from pathlib import Path

from generate_hf import check_same_run, drop_partial_line, read_jsonl

URL = "http://localhost:11434/api/"
MODEL = "pico-extract"
UNLOAD_EVERY = 10  # Ollama keeps past prompts in RAM, up to 8 GB; on the 8 GB laptop this crashed the model


def call(name: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(URL + name, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def full_name(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


def find(models: list[dict], model: str) -> dict:
    """The entry of one model in a list from Ollama."""
    for m in models:
        if m["name"] == full_name(model):
            return m
    raise SystemExit(f"STOP: Ollama has no model {model}. Create it with serving/Modelfile.")


def request(model: str, messages: list[dict]) -> dict:
    """Thinking must be off, as in training. Ollama turns it on for this model when nothing is said."""
    return {"model": model, "messages": messages, "stream": False, "think": False}


def output_row(pmid: str, res: dict) -> dict:
    """One saved line. Ollama reports times in nanoseconds. Loading the model is not part of the total."""
    total = res.get("total_duration", 0) - res.get("load_duration", 0)
    return {
        "pmid": pmid,
        "output": res["message"]["content"],
        "finish": res.get("done_reason"),
        "prompt_tokens": res.get("prompt_eval_count"),
        "output_tokens": res.get("eval_count"),
        "prompt_seconds": round(res.get("prompt_eval_duration", 0) / 1e9, 3),
        "output_seconds": round(res.get("eval_duration", 0) / 1e9, 3),
        "total_seconds": round(total / 1e9, 3),
    }


def check_tokens(row: dict, expected: dict[str, int]) -> None:
    want = expected.get(row["pmid"])
    if want != row["prompt_tokens"]:
        raise SystemExit(
            f"STOP: the prompt of {row['pmid']} has {row['prompt_tokens']} tokens here and {want} in the "
            "reference. The answer was not saved. Check the chat format."
        )


def summary(rows: list[dict]) -> dict:
    """Speed over all saved answers. Numbers only."""
    seconds = sorted(r["total_seconds"] for r in rows)
    return {
        "documents": len(rows),
        "hit_token_limit": sum(r["finish"] == "length" for r in rows),
        "seconds_per_document_median": round(statistics.median(seconds), 2),
        "seconds_per_document_p95": seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))],
        "output_tokens_per_second": round(
            sum(r["output_tokens"] for r in rows) / max(sum(r["output_seconds"] for r in rows), 1e-9), 1
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, help="only the first N documents, for a quick try")
    args = ap.parse_args()

    prompts = read_jsonl(args.prompts)[: args.limit]
    expected = {r["pmid"]: r["prompt_tokens"] for r in read_jsonl(args.reference)}
    settings = {
        "provider": "ollama",
        "ollama": call("version")["version"],
        "model": args.model,
        "digest": find(call("tags")["models"], args.model)["digest"],
        "thinking": False,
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
            if n % UNLOAD_EVERY == 0:
                call("generate", {"model": args.model, "keep_alive": 0})
            res = call("chat", request(args.model, r["messages"]))
            row = output_row(r["pmid"], res)
            check_tokens(row, expected)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{n}/{len(todo)} finish={row['finish']} {row['total_seconds']:.1f} s", flush=True)

    report = summary(read_jsonl(args.out))
    loaded = [m for m in call("ps")["models"] if m["name"] == full_name(args.model)]
    if loaded:
        report["memory_bytes"] = loaded[0]["size"]
        report["memory_on_gpu_bytes"] = loaded[0]["size_vram"]
    args.out.with_suffix(".speed.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
