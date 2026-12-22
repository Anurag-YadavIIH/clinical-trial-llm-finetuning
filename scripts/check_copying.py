"""Where do hallucinated values come from? Splits the values not found in the abstract on validation.

    python scripts/check_copying.py outputs/phase3/qwen_val_few_shot.jsonl --examples splits/fewshot_pmids.txt

* copied: the value stands in the abstract of a worked example
* reworded: every word stands in the document's own abstract, but not as one phrase
* other: anything else
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from evaluate import read_outputs
from pico_extract.data.splits import load_split, read_pmids
from pico_extract.evaluation.schema import TEXT_FIELDS, InvalidOutput, parse_output
from pico_extract.evaluation.scoring import in_abstract, tokenize, unique_values


def origin(value: str, abstract: str, example_texts: list[str]) -> str:
    if in_abstract(value, abstract):
        return "found"
    if any(in_abstract(value, t) for t in example_texts):
        return "copied"
    return "reworded" if set(tokenize(value)) <= set(tokenize(abstract)) else "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", type=Path)
    ap.add_argument("--examples", type=Path, help="PMID list of the worked examples in the prompt")
    args = ap.parse_args()

    pmids = set(read_pmids(args.examples)) if args.examples else set()
    texts = [r["text"] for r in load_split("train") if r["pmid"] in pmids]
    outputs, counts, docs = read_outputs(args.outputs), Counter(), set()
    for r in load_split("val"):
        try:
            pred = parse_output(outputs[r["pmid"]])
        except InvalidOutput:
            continue
        for f in TEXT_FIELDS:
            for v in unique_values(pred[f]):
                kind = origin(v, r["text"], texts)
                counts[kind] += 1
                if kind == "copied":
                    docs.add(r["pmid"])
    print(f"{args.outputs.name}: {dict(counts)}, documents with a copied value: {len(docs)}")


if __name__ == "__main__":
    main()
