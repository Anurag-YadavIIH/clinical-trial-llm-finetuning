"""Crowd vs expert agreement per target field on the EBM-NLP test docs.

Keep rule, fixed before this script was first run: a field is kept only if
  (a) its EBM-NLP label means the same thing as the ExtractedStudy field, and
  (b) crowd vs expert token-level F1 >= 0.50 (micro-average over the doubly labelled docs).

Writes docs/reliability.json (counts and scores only, no abstract text).

    python scripts/field_reliability.py --root data/raw/ebm_nlp/ebm_nlp_2_00
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pico_extract.data.ebm_nlp import (
    I_CONTROL,
    P_SAMPLE_SIZE,
    available_pmids,
    headcount,
    label_path,
    parse_counts,
    read_doc,
    read_labels,
    runs,
    span_text,
)
from pico_extract.data.reliability import (
    bootstrap_ci,
    prf,
    span_counts,
    span_prf,
    summed,
    token_counts,
)

KEEP_F1 = 0.50


def labels(root: Path, kind: str, el: str, pmid: str, source: str) -> list[int] | None:
    p = label_path(root, kind, el, pmid, source)
    return read_labels(p) if p.exists() else None


def comparator_spans(start: list[int], hier: list[int]) -> list[tuple[int, int]]:
    """Intervention spans with more than half their tokens labelled Control."""
    return [(s, e) for s, e in runs(start) if 2 * sum(hier[k] == I_CONTROL for k in range(s, e)) > e - s]


def size_value(doc, hier_p: list[int], rule: str) -> int | None:
    counts = [c for sp in runs(hier_p, P_SAMPLE_SIZE) for c in parse_counts(span_text(doc, sp))]
    if not counts:
        return None
    if rule == "first":
        return counts[0]
    return headcount(counts)  # the rule used for the targets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw/ebm_nlp/ebm_nlp_2_00"))
    ap.add_argument("--out", type=Path, default=Path("docs/reliability.json"))
    args = ap.parse_args()
    root = args.root

    pmids = sorted(set(available_pmids(root, "gold")) & set(available_pmids(root, "crowd")))
    # field -> list of per-doc count tuples
    tok: dict[str, list[tuple]] = {}
    spn: dict[str, dict[str, list[tuple]]] = {}
    size_rows: dict[str, list[tuple[int | None, int | None]]] = {"first": [], "headcount": []}
    missing_hier = {"participants": 0, "interventions": 0}

    def add(field: str, crowd_tokens, gold_tokens, crowd_spans, gold_spans):
        tok.setdefault(field, []).append(token_counts(crowd_tokens, gold_tokens))
        d = spn.setdefault(field, {"exact": [], "overlap": []})
        d["exact"].append(span_counts(crowd_spans, gold_spans, exact=True))
        d["overlap"].append(span_counts(crowd_spans, gold_spans, exact=False))

    for pmid in pmids:
        doc = read_doc(root, pmid)
        st = {
            s: {
                el: labels(root, "starting_spans", el, pmid, s)
                for el in ("participants", "interventions", "outcomes")
            }
            for s in ("crowd", "gold")
        }
        hi = {
            s: {
                el: labels(root, "hierarchical_labels", el, pmid, s)
                for el in ("participants", "interventions")
            }
            for s in ("crowd", "gold")
        }
        for el, field in (
            ("participants", "population"),
            ("interventions", "intervention_any"),
            ("outcomes", "outcomes"),
        ):
            c, g = st["crowd"][el], st["gold"][el]
            add(field, [x != 0 for x in c], [x != 0 for x in g], runs(c), runs(g))

        for el in missing_hier:
            if hi["gold"][el] is None or hi["crowd"][el] is None:
                missing_hier[el] += 1
        if hi["gold"]["interventions"] is not None and hi["crowd"]["interventions"] is not None:
            ci, gi = hi["crowd"]["interventions"], hi["gold"]["interventions"]
            cs, gs = st["crowd"]["interventions"], st["gold"]["interventions"]
            add(
                "control",
                [x == I_CONTROL for x in ci],
                [x == I_CONTROL for x in gi],
                comparator_spans(cs, ci),
                comparator_spans(gs, gi),
            )
            c_int = [sp for sp in runs(cs) if sp not in comparator_spans(cs, ci)]
            g_int = [sp for sp in runs(gs) if sp not in comparator_spans(gs, gi)]
            add(
                "intervention",
                [x != 0 and y != I_CONTROL for x, y in zip(cs, ci, strict=True)],
                [x != 0 and y != I_CONTROL for x, y in zip(gs, gi, strict=True)],
                c_int,
                g_int,
            )
        if hi["gold"]["participants"] is not None and hi["crowd"]["participants"] is not None:
            cp, gp = hi["crowd"]["participants"], hi["gold"]["participants"]
            add(
                "sample_size_tokens",
                [x == P_SAMPLE_SIZE for x in cp],
                [x == P_SAMPLE_SIZE for x in gp],
                runs(cp, P_SAMPLE_SIZE),
                runs(gp, P_SAMPLE_SIZE),
            )
            for rule in size_rows:
                size_rows[rule].append((size_value(doc, cp, rule), size_value(doc, gp, rule)))

    report: dict = {
        "n_docs": len(pmids),
        "missing_hierarchical": missing_hier,
        "keep_rule_f1": KEEP_F1,
        "fields": {},
    }
    for field, rows in tok.items():
        point = prf(*[sum(c) for c in zip(*rows, strict=True)])
        lo, hi_ = bootstrap_ci(rows, lambda r: summed(r, prf))
        entry = {"n_docs": len(rows), "token": point | {"f1_ci": [lo, hi_]}}
        for mode, srows in spn[field].items():
            entry[f"span_{mode}"] = span_prf(*[sum(c) for c in zip(*srows, strict=True)])
        entry["gold_spans_per_doc"] = sum(r[3] for r in spn[field]["overlap"]) / len(rows)
        entry["docs_with_gold_label"] = sum(1 for r in rows if r[2] > 0)
        report["fields"][field] = entry

    sizes = {}
    for rule, rows in size_rows.items():
        both = [(c, g) for c, g in rows if g is not None]
        sizes[rule] = {
            "gold_has_value": len(both),
            "crowd_has_value": sum(1 for c, _ in rows if c is not None),
            "exact_agreement_when_gold_has_value": sum(c == g for c, g in both) / len(both) if both else None,
            "both_none": sum(1 for c, g in rows if c is None and g is None),
        }
    report["sample_size_value"] = sizes

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{len(pmids)} docs with crowd and gold labels; missing hierarchical files: {missing_hier}")
    head = [
        "field",
        "tokP",
        "tokR",
        "tokF1",
        "95% CI",
        "spanF1 ex",
        "spanF1 ov",
        "gold/doc",
        "docs",
        "keep(b)",
    ]
    print(" | ".join(head))
    for field, e in report["fields"].items():
        t = e["token"]
        cells = [
            field,
            f"{t['precision']:.2f}",
            f"{t['recall']:.2f}",
            f"{t['f1']:.2f}",
            f"[{t['f1_ci'][0]:.2f}, {t['f1_ci'][1]:.2f}]",
            f"{e['span_exact']['f1']:.2f}",
            f"{e['span_overlap']['f1']:.2f}",
            f"{e['gold_spans_per_doc']:.2f}",
            str(e["docs_with_gold_label"]),
            "yes" if t["f1"] >= KEEP_F1 else "NO",
        ]
        print(" | ".join(cells))
    for rule, s in sizes.items():
        print(f"sample_size rule={rule:6s}: {s}")


if __name__ == "__main__":
    main()
