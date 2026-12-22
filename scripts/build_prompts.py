"""Write ready-to-send prompts, so that a GPU notebook or an API script needs no labels.

    python scripts/build_prompts.py                              # validation
    python scripts/build_prompts.py --split test --allow-test    # final run only

Writes outputs/phase3/prompts/{split}_{zero_shot,few_shot}.jsonl, and val_few_shot_set2.jsonl for
validation only. One line per document: {"pmid", "messages"}. The abstract to be read never comes with
its own labels. The PMIDs of the worked examples are committed in splits/fewshot*_pmids.txt; the
prompts quote abstracts and are not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pico_extract.baselines.prompts import build_messages, choose_examples, prompt_hash
from pico_extract.data.splits import load_split, read_pmids

FEWSHOT = {1: Path("splits/fewshot_pmids.txt"), 2: Path("splits/fewshot_set2_pmids.txt")}


def fixed_examples(train: list[dict], set_number: int) -> list[dict]:
    """The examples of one set. The first call records their PMIDs; later calls must match them."""
    examples = choose_examples(train, set_number)
    pmids, path = [r["pmid"] for r in examples], FEWSHOT[set_number]
    if not path.exists():
        path.write_text("\n".join(pmids) + "\n", encoding="utf-8", newline="\n")
    elif read_pmids(path) != pmids:
        raise SystemExit(f"STOP: the examples differ from {path}; nothing was written.")
    return examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/phase3/prompts"))
    args = ap.parse_args()

    train = load_split("train")
    shown_by_mode = {"zero_shot": [], "few_shot": fixed_examples(train, 1)}
    if args.split == "val":  # the second set only measures sensitivity and never meets the test set
        shown_by_mode["few_shot_set2"] = fixed_examples(train, 2)

    records = load_split(args.split, allow_test=args.allow_test)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode, shown in shown_by_mode.items():
        path = args.out_dir / f"{args.split}_{mode}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                row = {"pmid": r["pmid"], "messages": build_messages(r["text"], shown)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{path}: {len(records)} prompts, prompt hash {prompt_hash(shown)}")


if __name__ == "__main__":
    main()
