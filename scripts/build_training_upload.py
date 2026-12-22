"""Fill outputs/phase4/kaggle_upload/ with everything the training notebook needs.

    python scripts/build_training_upload.py

Reads the train and validation splits only. The files quote abstracts, so the Kaggle dataset made
from them must be private. manifest.json holds the hashes that the training script checks and logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from pico_extract.baselines.prompts import build_messages, prompt_hash
from pico_extract.data.splits import load_split, read_pmids
from pico_extract.training.examples import KINDS, sample_size_kind, training_row

SCRIPTS = ("train_qlora.py", "generate_hf.py")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_bytes(blob.encode("utf-8"))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/phase4/kaggle_upload"))
    args = ap.parse_args()

    train, val = load_split("train"), load_split("val")
    test_pmids = set(read_pmids(Path("splits/test_pmids.txt")))
    if test_pmids & {r["pmid"] for r in train + val}:
        raise SystemExit("STOP: a test document is in the training or validation split.")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", [training_row(r) for r in train])
    write_jsonl(out / "val.jsonl", [training_row(r) for r in val])
    prompts = [{"pmid": r["pmid"], "messages": build_messages(r["text"])} for r in val]
    write_jsonl(out / "val_zero_shot.jsonl", prompts)
    for name in SCRIPTS:
        # the same bytes on every system, so that the hashes do not depend on line endings
        (out / name).write_bytes((Path("scripts") / name).read_bytes().replace(b"\r\n", b"\n"))
    shutil.rmtree(out / "__pycache__", ignore_errors=True)

    counts = {name: Counter(map(sample_size_kind, rows)) for name, rows in (("train", train), ("val", val))}
    files = ("train.jsonl", "val.jsonl", "val_zero_shot.jsonl", *SCRIPTS)
    manifest = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_clean": git("status", "--porcelain") == "",
        "prompt_hash": prompt_hash(),
        "documents": {"train": len(train), "val": len(val)},
        "sample_size_kinds": {name: {k: c[k] for k in KINDS} for name, c in counts.items()},
        "sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
