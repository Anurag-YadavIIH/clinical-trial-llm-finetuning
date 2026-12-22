"""Write the crowd labels of the test documents as if a system had produced them (docs/evaluation.md).

    python scripts/crowd_reference.py --allow-test
    python scripts/evaluate.py outputs/phase3/crowd_test.jsonl --split test --allow-test

Final run only: it is a reference row for the test table, and no setting may change because of it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_dataset import record
from pico_extract.baselines.prompts import render_target
from pico_extract.data.splits import read_pmids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/ebm_nlp/ebm_nlp_2_00"))
    ap.add_argument("--out", type=Path, default=Path("outputs/phase3/crowd_test.jsonl"))
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if not args.allow_test:
        raise SystemExit("STOP: this reads test documents; pass --allow-test only for the final evaluation.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pmids = read_pmids(Path("splits/test_pmids.txt"))
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for pmid in pmids:
            output = render_target(record(args.root, pmid, "crowd")["target"])
            f.write(json.dumps({"pmid": pmid, "output": output}, ensure_ascii=False) + "\n")
    print(f"{args.out}: {len(pmids)} documents")


if __name__ == "__main__":
    main()
