"""Checks against the real, locally built dataset. Skipped when data/ is absent (as in CI)."""

import json
from pathlib import Path

import pytest

from pico_extract.data.splits import check_lock, load_split, read_pmids

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
PROCESSED = ROOT / "data" / "processed"


def test_committed_split_lists_are_disjoint_and_match_lock():
    lists = {n: read_pmids(SPLITS / f"{n}_pmids.txt") for n in ("train", "val", "test")}
    for a in lists:
        for b in lists:
            if a < b:
                assert not set(lists[a]) & set(lists[b])
    lock = json.loads((SPLITS / "test_lock.json").read_text(encoding="utf-8"))
    assert lock["n_test"] == len(lists["test"])
    check_lock(lock, lists["test"])


@pytest.mark.skipif(not (PROCESSED / "test.jsonl").exists(), reason="dataset not built locally")
def test_local_test_file_matches_lock():
    records = load_split("test", PROCESSED, SPLITS, allow_test=True)
    assert all(r["labels"] == "expert" for r in records)
    for name in ("train", "val"):
        assert all(r["labels"] == "crowd" for r in load_split(name, PROCESSED, SPLITS))
