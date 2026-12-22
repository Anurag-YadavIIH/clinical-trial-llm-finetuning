"""Run a Hugging Face chat model over a prompts file. Needs a GPU; made for a free Kaggle or Colab T4.

    python generate_hf.py --prompts val_zero_shot.jsonl --out base_val_zero_shot.jsonl

This file imports nothing from the repository, so it can be uploaded on its own next to the prompts.
Decoding is greedy and Qwen3's thinking mode is off. Each finished batch is saved at once; run the
same command again after a disconnect and it continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def read_jsonl(path: Path) -> list[dict]:
    # split("\n") and not splitlines(): abstracts may hold other line-break characters
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def drop_partial_line(path: Path) -> None:
    """A session killed in the middle of a write leaves half a line; remove it."""
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])


def check_same_run(meta_path: Path, settings: dict) -> None:
    """Never mix outputs of two different settings in one file."""
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))["settings"]
        if old != settings:
            raise SystemExit(f"STOP: {meta_path} was made with other settings; use a new --out file.")
    meta_path.write_text(json.dumps({"settings": settings}, indent=2) + "\n", encoding="utf-8")


def generate_batch(model, tokenizer, batch: list[dict], max_new_tokens: int) -> list[dict]:
    import torch

    texts = [
        tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for r in batch
    ]
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    rows = []
    for r, ids, mask in zip(batch, out[:, enc["input_ids"].shape[1] :].tolist(), enc["attention_mask"]):  # noqa: B905
        end = next((i for i, t in enumerate(ids) if t in eos), None)
        rows.append(
            {
                "pmid": r["pmid"],
                "output": tokenizer.decode(ids[:end], skip_special_tokens=True),
                "finish": "length" if end is None else "stop",
                "prompt_tokens": int(mask.sum()),
                "output_tokens": len(ids) if end is None else end,
                "batch_size": len(batch),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--dtype", default="float16", help="a T4 has no native bfloat16")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, help="only the first N documents, for a quick try")
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = read_jsonl(args.prompts)[: args.limit]
    settings = {
        "model": args.model,
        "revision": args.revision,
        "dtype": args.dtype,
        "decoding": "greedy, thinking off",
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "transformers": transformers.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    check_same_run(args.out.with_suffix(".meta.json"), settings)

    done: set[str] = set()
    if args.out.exists():
        drop_partial_line(args.out)
        done = {r["pmid"] for r in read_jsonl(args.out)}
    # Longest first: an out-of-memory error shows up at the start, and batches need little padding.
    todo = [r for r in prompts if r["pmid"] not in done]
    todo.sort(key=lambda r: -sum(len(m["content"]) for m in r["messages"]))
    print(f"{len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=getattr(torch, args.dtype)
    ).to(device)
    model.eval()
    # The model ships with sampling defaults; clear them so greedy decoding gives no warnings.
    model.generation_config.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    print(f"{args.model} on {device}", flush=True)

    size, i, start = args.batch_size, 0, time.time()
    with args.out.open("a", encoding="utf-8", newline="\n") as f:
        while i < len(todo):
            try:
                rows = generate_batch(model, tokenizer, todo[i : i + size], args.max_new_tokens)
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                rows = None
            if rows is None:  # outside the except block, so the failed batch is really freed
                torch.cuda.empty_cache()
                size = max(1, size // 2)
                print(f"out of memory, batch size is now {size}", flush=True)
                continue
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            f.flush()
            i += len(rows)
            print(f"{i}/{len(todo)} in {time.time() - start:.0f} s", flush=True)

    rows = read_jsonl(args.out)
    print(f"finished: {len(rows)} outputs, {sum(r['finish'] == 'length' for r in rows)} hit the token limit")


if __name__ == "__main__":
    main()
