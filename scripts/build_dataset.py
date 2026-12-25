"""Build the train / val / test files from EBM-NLP 2.0 and lock the test set.

    python scripts/build_dataset.py --archive data/raw/ebm_nlp/ebm_nlp_2_00.tar.gz

Writes (not committed: the abstracts are copyrighted and EBM-NLP states no licence)
    data/processed/{train,val,test}.jsonl
and (committed: PMIDs, counts and hashes only)
    splits/{train,val,test}_pmids.txt, splits/test_lock.json, docs/dataset_stats.json

If splits/test_lock.json exists, the rebuilt test set must match it exactly, or the script
stops without writing anything. Changing the test set means deleting the lock by hand and
saying so in the commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from pico_extract.data.ebm_nlp import P_SAMPLE_SIZE, available_pmids, extract_fields, load_labels, read_doc
from pico_extract.data.splits import (
    assert_disjoint,
    canonical_jsonl,
    check_lock,
    make_lock,
    make_splits,
)

RULES_VERSION = "1"  # bump when extract_fields or the split rules change
FIELDS = ("population", "intervention", "control", "outcomes", "sample_size")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(root: Path, pmid: str, source: str) -> dict:
    doc = read_doc(root, pmid)
    starting, hier = load_labels(root, pmid, source)
    hp = hier["participants"]
    return {
        "pmid": pmid,
        "text": doc.text,
        "labels": "expert" if source == "gold" else "crowd",
        "target": extract_fields(doc, starting, hier),
        # Crowd docs often lack sample-size labels even when the abstract states a headcount,
        # so a null sample_size is trustworthy only where these flags say the doc was annotated.
        "meta": {"participants_types_annotated": any(hp), "sample_size_span": P_SAMPLE_SIZE in hp},
    }


def field_stats(records: list[dict]) -> dict:
    n = len(records)
    out = {"n": n}
    for f in FIELDS:
        vals = [r["target"][f] for r in records]
        present = [v for v in vals if v not in (None, [])]
        out[f] = {"docs_with_value": len(present), "share": round(len(present) / n, 3) if n else None}
        if f != "sample_size":
            out[f]["mean_items"] = round(sum(len(v) for v in vals) / n, 2) if n else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=Path("data/raw/ebm_nlp/ebm_nlp_2_00.tar.gz"))
    ap.add_argument("--root", type=Path, default=Path("data/raw/ebm_nlp/ebm_nlp_2_00"))
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--stats", type=Path, default=Path("docs/dataset_stats.json"))
    args = ap.parse_args()
    if not args.archive.is_file() or not args.root.is_dir():
        missing = args.root if args.archive.is_file() else args.archive
        sys.exit(
            f"STOP: {missing} not found. The dataset is not part of this repository. "
            'Download and unpack it first, see "Rebuild" in docs/data.md.'
        )

    pool = available_pmids(args.root, "train")
    test = available_pmids(args.root, "gold")
    texts = {p: read_doc(args.root, p).text for p in sorted(set(pool) | set(test))}
    splits, leakage = make_splits(pool, test, texts)
    assert_disjoint(splits)

    records = {
        name: [record(args.root, p, "gold" if name == "test" else "train") for p in pmids]
        for name, pmids in splits.items()
    }
    blobs = {name: canonical_jsonl(recs) for name, recs in records.items()}
    lock = make_lock(splits["test"], blobs["test"], file_sha256(args.archive), RULES_VERSION)

    lock_path = args.splits / "test_lock.json"
    if lock_path.exists():
        old = json.loads(lock_path.read_text(encoding="utf-8"))
        try:
            check_lock(old, splits["test"], blobs["test"])
        except Exception as e:
            sys.exit(f"STOP: {e}. The test set is locked; nothing was written.")
        if old != lock:
            sys.exit("STOP: lock metadata changed (archive or rules version); nothing was written.")

    args.processed.mkdir(parents=True, exist_ok=True)
    args.splits.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        (args.processed / f"{name}.jsonl").write_bytes(blob)
        (args.splits / f"{name}_pmids.txt").write_text("\n".join(splits[name]) + "\n", encoding="utf-8")
    if not lock_path.exists():
        lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

    excluded = Counter()
    all_docs = {p.stem for p in (args.root / "documents").glob("*.txt")}
    excluded["no_complete_crowd_labels"] = len(
        all_docs - set(pool) - set(test) - set(available_pmids(args.root, "crowd"))
    )
    excluded["test_docs_without_complete_expert_labels"] = len(
        set(available_pmids(args.root, "crowd")) - set(test)
    )
    stats = {
        "rules_version": RULES_VERSION,
        "documents_in_archive": len(all_docs),
        "excluded": dict(excluded),
        "leakage": {k: v for k, v in leakage.items() if k != "near_duplicate_pairs"}
        | {"n_near_duplicate_pairs": len(leakage["near_duplicate_pairs"])},
        "splits": {name: field_stats(recs) for name, recs in records.items()},
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print("near-duplicate pairs:", leakage["near_duplicate_pairs"])


if __name__ == "__main__":
    main()
