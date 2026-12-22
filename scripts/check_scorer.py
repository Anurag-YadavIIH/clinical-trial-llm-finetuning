"""Check the scorer on validation data with made-up predictions whose scores are known or
predictable. No model is involved and the test set is not read.

    python scripts/check_scorer.py

Writes docs/scorer_check.json (scores only, no abstract text).
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pico_extract.data.splits import load_split
from pico_extract.evaluation.bootstrap import N_BOOT, SEED, compare, evaluate
from pico_extract.evaluation.schema import TEXT_FIELDS
from pico_extract.evaluation.scoring import score_all, tokenize, unique_values

EMPTY = {f: [] for f in TEXT_FIELDS} | {"sample_size": None}


def longest_first(values: list[str]) -> list[str]:
    return sorted(unique_values(values), key=lambda v: len(tokenize(v)), reverse=True)


def without_overlaps(values: list[str]) -> list[str]:
    """Drop a value when a longer kept value already contains all its words."""
    kept: list[str] = []
    for v in longest_first(values):
        if not any(set(tokenize(v)) <= set(tokenize(k)) for k in kept):
            kept.append(v)
    return kept


def fake_systems(records: list[dict]) -> dict[str, dict[str, str]]:
    order = list(range(len(records)))
    random.Random(SEED).shuffle(order)
    # Each document gets the target of the next one in a shuffled circle, so never its own.
    donor = {order[i]: order[i - 1] for i in range(len(order))}

    def outputs(make) -> dict[str, str]:
        return {r["pmid"]: make(i, r) for i, r in enumerate(records)}

    def concise(keep: Callable[[list[str]], list[str]]) -> dict[str, str]:
        """The target with fewer mentions: every value is correct, only the style differs."""
        return outputs(lambda i, r: json.dumps(r["target"] | {f: keep(r["target"][f]) for f in TEXT_FIELDS}))

    return {
        "perfect": outputs(lambda i, r: json.dumps(r["target"])),
        "no_overlaps": concise(without_overlaps),
        "longest_3": concise(lambda v: longest_first(v)[:3]),
        "longest_1": concise(lambda v: longest_first(v)[:1]),
        "always_empty": outputs(lambda i, r: json.dumps(EMPTY)),
        "shuffled": outputs(lambda i, r: json.dumps(records[donor[i]]["target"])),
        "copy_abstract": outputs(
            lambda i, r: json.dumps({f: [r["text"]] for f in TEXT_FIELDS} | {"sample_size": None})
        ),
        "half_invalid": outputs(lambda i, r: json.dumps(r["target"])[: None if i % 2 else -1]),
    }


def main() -> None:
    records = load_split("val")
    report: dict = {"split": "val", "n_docs": len(records), "n_boot": N_BOOT, "seed": SEED, "systems": {}}
    scored = {name: score_all(records, outputs) for name, outputs in fake_systems(records).items()}
    # Every bootstrap has its own fixed seed, so running them side by side changes no number.
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        difference = pool.submit(compare, scored["perfect"][0], scored["half_invalid"][0])
        results = {name: pool.submit(evaluate, rows) for name, (rows, _) in scored.items()}
        for name, (_, reasons) in scored.items():
            report["systems"][name] = {"metrics": results[name].result(), "invalid_reasons": dict(reasons)}
        report["perfect_minus_half_invalid"] = difference.result()

    names = list(report["systems"])
    print(f"{'metric':32s}" + "".join(f"{n:>15s}" for n in names))
    for metric in report["systems"]["perfect"]["metrics"]:
        vals = [report["systems"][n]["metrics"][metric]["value"] for n in names]
        print(f"{metric:32s}" + "".join(f"{'n/a' if v is None else f'{v:.3f}':>15s}" for v in vals))

    perfect = {k: v["value"] for k, v in report["systems"]["perfect"]["metrics"].items()}
    for k, v in perfect.items():
        good = 0.0 if k.endswith(("invented", "missed", "hallucinated", "not_found")) else 1.0
        if v is not None and v != good:
            raise SystemExit(f"FAILED: perfect predictions score {v} on {k}, expected {good}")
    path = Path("docs/scorer_check.json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nperfect predictions score exactly as required; wrote {path}")


if __name__ == "__main__":
    main()
