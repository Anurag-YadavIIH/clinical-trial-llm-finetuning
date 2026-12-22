"""Score one system's outputs, or compare two systems on the same documents.

    python scripts/evaluate.py outputs/base_val.jsonl
    python scripts/evaluate.py outputs/tuned_val.jsonl --compare outputs/base_val.jsonl --out report.json

An outputs file has one line per document: {"pmid": "123", "output": "<raw model text>"}.
Validation is the default. Scoring on the test set needs --split test --allow-test, for the
final runs only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pico_extract.data.splits import load_split
from pico_extract.evaluation.bootstrap import N_BOOT, SEED, compare, evaluate, total
from pico_extract.evaluation.scoring import score_all


def read_outputs(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if row["pmid"] in out:
                raise ValueError(f"{path}: two outputs for document {row['pmid']}")
            out[row["pmid"]] = row["output"]
    return out


def show(title: str, results: dict[str, dict], signed: bool = False) -> None:
    fmt = "{:+.3f}" if signed else "{:.3f}"
    print(f"\n{title}")
    for name, r in results.items():
        if r["value"] is not None:
            lo, hi = (fmt.format(x) for x in r["ci"])
            print(f"  {name:32s} {fmt.format(r['value'])}  [{lo}, {hi}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", type=Path)
    ap.add_argument("--compare", type=Path, help="second system; differences are first minus second")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, help="write the full report (numbers only) as JSON")
    args = ap.parse_args()

    records = load_split(args.split, allow_test=args.allow_test)
    report: dict = {
        "split": args.split,
        "n_docs": len(records),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "systems": {},
    }
    scored = []
    for path in [args.outputs, *([args.compare] if args.compare else [])]:
        rows, reasons = score_all(records, read_outputs(path))
        scored.append(rows)
        results = evaluate(rows, args.n_boot, args.seed)
        report["systems"][str(path)] = {
            "metrics": results,
            "invalid_reasons": dict(reasons),
            "counts": dict(total(rows)),
        }
        show(f"{path} ({args.split}, {len(records)} docs), invalid: {dict(reasons)}", results)
    if args.compare:
        report["difference"] = compare(*scored, args.n_boot, args.seed)
        show(f"{args.outputs} minus {args.compare}, paired", report["difference"], signed=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
