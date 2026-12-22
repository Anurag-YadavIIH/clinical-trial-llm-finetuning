"""PMID-level splits, leakage checks and the test-set lock.

* test  = the EBM-NLP expert ("gold") documents, scored against expert labels
* train / val = the crowd-labelled documents, assigned by a hash of the PMID, so a document
  keeps its split however the pool changes
* near-duplicate abstracts (word 5-gram Jaccard >= threshold) are kept in one split, and a
  crowd document that near-duplicates a test document is dropped
* splits/test_lock.json records hashes of the test PMIDs and of the canonical test file;
  load_split("test") refuses to run without allow_test=True and checks the hashes
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

VAL_PERCENT = 10
SALT = "pico-extract-llm/v1"
SHINGLE = 5
NEAR_DUP_JACCARD = 0.5
RARE_SHINGLE_MAX_DF = 20  # shingles shared by more docs are boilerplate; they only seed candidates


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def shingles(text: str, n: int = SHINGLE) -> set[str]:
    words = normalise(text).split()
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def near_duplicate_pairs(
    texts: dict[str, str], threshold: float = NEAR_DUP_JACCARD
) -> list[tuple[str, str, float]]:
    """All pairs with word-shingle Jaccard >= threshold. Candidates come from shared rare
    shingles (an inverted index), then the exact Jaccard is computed on the full sets."""
    sh = {k: shingles(v) for k, v in texts.items()}
    index: dict[str, list[str]] = defaultdict(list)
    for k, s in sh.items():
        for g in s:
            index[g].append(k)
    candidates: set[tuple[str, str]] = set()
    for docs in index.values():
        if 1 < len(docs) <= RARE_SHINGLE_MAX_DF:
            for i, a in enumerate(docs):
                for b in docs[i + 1 :]:
                    candidates.add((a, b) if a < b else (b, a))
    out = [(a, b, jaccard(sh[a], sh[b])) for a, b in sorted(candidates)]
    return [(a, b, j) for a, b, j in out if j >= threshold]


def components(nodes: Iterable[str], pairs: Iterable[tuple[str, str, float]]) -> dict[str, str]:
    """Union-find: node -> representative (smallest PMID in its group)."""
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {n: find(n) for n in parent}


def hash_split(key: str, val_percent: int = VAL_PERCENT) -> str:
    h = int(hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest(), 16)
    return "val" if h % 100 < val_percent else "train"


def make_splits(pool: list[str], test: list[str], texts: dict[str, str]) -> tuple[dict[str, list[str]], dict]:
    """pool: crowd-labelled PMIDs; test: expert-labelled PMIDs. Returns splits and a leakage report."""
    pool_set, test_set = set(pool), set(test)
    overlap = sorted(pool_set & test_set)
    pool_set -= test_set  # a test document is never trained on

    # exact duplicates of normalised text
    by_text: dict[str, list[str]] = defaultdict(list)
    for k in sorted(pool_set | test_set):
        by_text[hashlib.sha256(normalise(texts[k]).encode()).hexdigest()].append(k)
    exact = [g for g in by_text.values() if len(g) > 1]

    pairs = near_duplicate_pairs({k: texts[k] for k in pool_set | test_set})
    pairs += [(g[0], other, 1.0) for g in exact for other in g[1:]]
    rep = components(pool_set | test_set, pairs)

    groups: dict[str, set[str]] = defaultdict(set)
    for k, r in rep.items():
        groups[r].add(k)
    dropped = sorted(k for g in groups.values() if g & test_set for k in g - test_set)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": sorted(test_set)}
    for k in sorted(pool_set - set(dropped)):
        splits[hash_split(rep[k])].append(k)  # the whole group follows its representative

    cross = [(a, b, j) for a, b, j in pairs if (a in test_set) != (b in test_set)]
    report = {
        "pmid_overlap_pool_test": overlap,
        "exact_duplicate_groups": exact,
        "near_duplicate_pairs": [[a, b, round(j, 3)] for a, b, j in pairs],
        "near_duplicate_pairs_crossing_test": len(cross),
        "dropped_from_pool_as_test_duplicates": dropped,
        "near_dup_threshold": NEAR_DUP_JACCARD,
        "shingle_words": SHINGLE,
    }
    return splits, report


def assert_disjoint(splits: dict[str, list[str]]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = set(splits[a]) & set(splits[b])
            if common:
                raise AssertionError(f"{a} and {b} share {len(common)} PMIDs, e.g. {sorted(common)[:3]}")


# ---- canonical files and the lock -------------------------------------------------------


def canonical_jsonl(records: list[dict]) -> bytes:
    """One JSON object per line, sorted by PMID, sorted keys: identical bytes for identical data."""
    lines = [
        json.dumps(r, sort_keys=True, ensure_ascii=False) for r in sorted(records, key=lambda r: r["pmid"])
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pmid_list_hash(pmids: Iterable[str]) -> str:
    return sha256_bytes(("\n".join(sorted(pmids)) + "\n").encode())


def make_lock(test_pmids: list[str], test_jsonl: bytes, source_sha256: str, rules_version: str) -> dict:
    return {
        "n_test": len(test_pmids),
        "test_pmids_sha256": pmid_list_hash(test_pmids),
        "test_jsonl_sha256": sha256_bytes(test_jsonl),
        "source_archive_sha256": source_sha256,
        "rules_version": rules_version,
    }


class LockedTestSetError(RuntimeError):
    pass


def check_lock(lock: dict, test_pmids: list[str], test_jsonl: bytes | None = None) -> None:
    if pmid_list_hash(test_pmids) != lock["test_pmids_sha256"]:
        raise LockedTestSetError("test PMIDs differ from splits/test_lock.json")
    if test_jsonl is not None and sha256_bytes(test_jsonl) != lock["test_jsonl_sha256"]:
        raise LockedTestSetError("test records differ from splits/test_lock.json")


def read_pmids(path: Path) -> list[str]:
    return [x for x in Path(path).read_text(encoding="utf-8").split() if x]


def load_split(
    name: str,
    processed: Path = Path("data/processed"),
    splits_dir: Path = Path("splits"),
    allow_test: bool = False,
) -> list[dict]:
    """Records of one split. The test split is read only with allow_test=True, and only if it
    still matches the lock: model selection must never look at it."""
    if name not in ("train", "val", "test"):
        raise ValueError(name)
    if name == "test" and not allow_test:
        raise LockedTestSetError("the test split is locked: pass allow_test=True only for final evaluation")
    raw = (Path(processed) / f"{name}.jsonl").read_bytes()
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    expected = read_pmids(Path(splits_dir) / f"{name}_pmids.txt")
    if sorted(r["pmid"] for r in records) != sorted(expected):
        raise ValueError(f"{name}.jsonl does not match splits/{name}_pmids.txt; rebuild the dataset")
    if name == "test":
        lock = json.loads((Path(splits_dir) / "test_lock.json").read_text(encoding="utf-8"))
        check_lock(lock, expected, raw)
    return records
