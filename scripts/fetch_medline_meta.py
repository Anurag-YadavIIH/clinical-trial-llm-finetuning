"""Fetch MEDLINE publication types and year for every EBM-NLP PMID (NCBI E-utilities esummary).

Sends PMIDs only, identified by a tool name; at most 3 requests per second as NCBI asks.
Writes data/raw/medline_meta.json (not committed).

    python scripts/fetch_medline_meta.py
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/ebm_nlp/ebm_nlp_2_00"))
    ap.add_argument("--out", type=Path, default=Path("data/raw/medline_meta.json"))
    args = ap.parse_args()
    pmids = sorted(p.stem for p in (args.root / "documents").glob("*.txt"))
    meta: dict[str, dict] = json.loads(args.out.read_text()) if args.out.exists() else {}
    todo = [p for p in pmids if p not in meta]
    for i in range(0, len(todo), 200):
        batch = todo[i : i + 200]
        data = urllib.parse.urlencode(
            {"db": "pubmed", "id": ",".join(batch), "retmode": "json", "tool": "pico-extract-llm"}
        )
        with urllib.request.urlopen(urllib.request.Request(URL, data=data.encode()), timeout=60) as r:
            res = json.load(r)["result"]
        for p in batch:
            rec = res.get(p, {})
            meta[p] = {
                "pubtype": rec.get("pubtype", []),
                "year": (rec.get("pubdate") or "")[:4],
                "found": p in res,
            }
        time.sleep(0.4)
        print(f"{min(i + 200, len(todo))}/{len(todo)}", flush=True)
    args.out.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
