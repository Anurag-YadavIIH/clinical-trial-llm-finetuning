"""Write ready-to-send prompts, so that a GPU notebook or an API script needs no labels.

    python scripts/build_prompts.py                              # validation
    python scripts/build_prompts.py --split test --allow-test    # final run only

Writes outputs/phase3/prompts/{split}_{zero_shot,few_shot}.jsonl, one line per document:
{"pmid", "messages"}. The abstract to be read never comes with its own labels. The PMIDs of the
worked examples are committed in splits/fewshot_pmids.txt; the prompts quote abstracts and are not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pico_extract.baselines.prompts import MODES, build_messages, choose_examples, prompt_hash
from pico_extract.data.splits import load_split, read_pmids

FEWSHOT = Path("splits/fewshot_pmids.txt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/phase3/prompts"))
    args = ap.parse_args()

    examples = choose_examples(load_split("train"))
    pmids = [r["pmid"] for r in examples]
    if FEWSHOT.exists():
        if read_pmids(FEWSHOT) != pmids:
            raise SystemExit(f"STOP: the examples differ from {FEWSHOT}; nothing was written.")
    else:
        FEWSHOT.write_text("\n".join(pmids) + "\n", encoding="utf-8")

    records = load_split(args.split, allow_test=args.allow_test)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        shown = examples if mode == "few_shot" else []
        path = args.out_dir / f"{args.split}_{mode}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                row = {"pmid": r["pmid"], "messages": build_messages(r["text"], shown)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{path}: {len(records)} prompts, prompt hash {prompt_hash(shown)}")


if __name__ == "__main__":
    main()
