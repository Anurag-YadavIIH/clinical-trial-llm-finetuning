import json
import random
from pathlib import Path

import pytest

from pico_extract.data.splits import (
    LockedTestSetError,
    assert_disjoint,
    canonical_jsonl,
    check_lock,
    components,
    hash_split,
    load_split,
    make_lock,
    make_splits,
    near_duplicate_pairs,
)


def text(seed: int, n: int = 60) -> str:
    """A random 'abstract' of n words from a 1,000-word vocabulary: unrelated texts share no 5-grams."""
    rng = random.Random(seed)
    return " ".join(f"w{rng.randrange(1000)}" for _ in range(n))


def test_hash_split_is_deterministic_and_roughly_ten_percent():
    keys = [str(i) for i in range(5000)]
    a = [hash_split(k) for k in keys]
    assert a == [hash_split(k) for k in keys]
    assert 0.08 < a.count("val") / len(a) < 0.12


def test_near_duplicates_found_and_distinct_texts_not():
    base = text(1)
    texts = {"a": base, "b": base.replace("alpha", "ALPHA", 1) + " extra", "c": text(2), "d": text(3)}
    pairs = near_duplicate_pairs(texts)
    assert [(x, y) for x, y, _ in pairs] == [("a", "b")]


def test_components_groups_transitively():
    rep = components(["a", "b", "c", "d"], [("b", "c", 1.0), ("a", "b", 1.0)])
    assert rep == {"a": "a", "b": "a", "c": "a", "d": "d"}


def test_make_splits_disjoint_and_drops_test_duplicates():
    pool = [f"p{i}" for i in range(200)]
    test = ["t0", "t1"]
    texts = {k: text(i + 10) for i, k in enumerate(pool + test)}
    texts["p5"] = texts["t0"] + " minor edit"  # near-copy of a test abstract
    texts["p7"] = texts["p6"]  # exact duplicate pair inside the pool
    splits, report = make_splits(pool, test, texts)
    assert_disjoint(splits)
    assert splits["test"] == ["t0", "t1"]
    assert "p5" not in splits["train"] + splits["val"]
    assert report["dropped_from_pool_as_test_duplicates"] == ["p5"]
    side = {k: s for s, ks in splits.items() for k in ks}
    assert side["p6"] == side["p7"]
    assert len(splits["train"]) + len(splits["val"]) == 199


def test_make_splits_removes_pmid_in_both_pool_and_test():
    texts = {"x": text(1), "y": text(2)}
    splits, report = make_splits(["x", "y"], ["x"], texts)
    assert report["pmid_overlap_pool_test"] == ["x"]
    assert "x" not in splits["train"] + splits["val"]


def test_assert_disjoint_raises():
    with pytest.raises(AssertionError):
        assert_disjoint({"train": ["1", "2"], "test": ["2"]})


def test_canonical_jsonl_order_independent():
    r = [{"pmid": "2", "b": 1, "a": [1]}, {"pmid": "1", "z": "é"}]
    assert canonical_jsonl(r) == canonical_jsonl(list(reversed(r)))
    assert canonical_jsonl(r).decode("utf-8").splitlines()[0] == '{"pmid": "1", "z": "é"}'


def write_split_files(root: Path, records: list[dict]) -> tuple[Path, Path]:
    processed, splits = root / "processed", root / "splits"
    processed.mkdir()
    splits.mkdir()
    blob = canonical_jsonl(records)
    (processed / "test.jsonl").write_bytes(blob)
    pmids = sorted(r["pmid"] for r in records)
    (splits / "test_pmids.txt").write_text("\n".join(pmids) + "\n", encoding="utf-8")
    (splits / "test_lock.json").write_text(json.dumps(make_lock(pmids, blob, "src", "1")), encoding="utf-8")
    return processed, splits


def test_load_split_guards_and_verifies_test(tmp_path):
    records = [{"pmid": "1", "target": {"sample_size": 10}}, {"pmid": "2", "target": {"sample_size": None}}]
    processed, splits = write_split_files(tmp_path, records)
    with pytest.raises(LockedTestSetError):
        load_split("test", processed, splits)
    assert len(load_split("test", processed, splits, allow_test=True)) == 2

    edited = [records[0], {"pmid": "2", "target": {"sample_size": 99}}]
    (processed / "test.jsonl").write_bytes(canonical_jsonl(edited))
    with pytest.raises(LockedTestSetError):
        load_split("test", processed, splits, allow_test=True)


def test_check_lock_rejects_changed_pmids():
    blob = canonical_jsonl([{"pmid": "1"}])
    lock = make_lock(["1"], blob, "src", "1")
    check_lock(lock, ["1"], blob)
    with pytest.raises(LockedTestSetError):
        check_lock(lock, ["1", "2"])
