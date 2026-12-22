"""Score raw model outputs against the target records. Definitions: docs/evaluation.md.

Each document becomes one row of counts. Every metric is computed from the sums of those
counts, so the point estimate and each bootstrap resample go through the same code.
"""

from __future__ import annotations

import re
from collections import Counter

from pico_extract.data.ebm_nlp import parse_counts
from pico_extract.evaluation.schema import TEXT_FIELDS, InvalidOutput, parse_output

_TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> tuple[str, ...]:
    """Lower-cased runs of letters and digits. Punctuation only separates tokens."""
    return tuple(_TOKEN.findall(text.lower()))


def unique_values(values: list[str]) -> list[str]:
    """Drop values whose tokens repeat an earlier value ('EE' and 'EE.'), keeping the first."""
    first: dict[tuple[str, ...], str] = {}
    for v in values:
        first.setdefault(tokenize(v), v)
    return list(first.values())


def token_bag(values: list[str]) -> Counter[str]:
    """All tokens of a field, with multiplicity, over its unique values."""
    return Counter(t for v in unique_values(values) for t in tokenize(v))


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def in_abstract(value: str, abstract: str) -> bool:
    """Is the value in the abstract, ignoring case and whitespace differences? A match may not
    start or end inside a word: 'pain' is not found in 'Spain'."""
    v = normalise(value)
    left = r"(?<!\w)" if re.match(r"\w", v) else ""
    right = r"(?!\w)" if re.search(r"\w$", v) else ""
    return re.search(left + re.escape(v) + right, normalise(abstract)) is not None


def score_document(record: dict, raw: str) -> tuple[Counter[str], str | None]:
    """(counts, reason the output is invalid or None) for one document."""
    c: Counter[str] = Counter(docs=1)
    try:
        pred = parse_output(raw)
        reason = None
        c["valid"] = 1
    except InvalidOutput as e:
        pred, reason = None, e.reason

    target = record["target"]
    for f in TEXT_FIELDS:
        ref_values = target[f]
        ref = token_bag(ref_values)
        c[f"{f}.ref"] = ref.total()
        c[f"{f}.unique_ref"] = len(ref)
        c[f"{f}.ref_empty" if not ref_values else f"{f}.ref_filled"] = 1
        if pred is None:
            # Nothing usable was returned: every target token is missed, a filled field is
            # missed, and an empty field does not count as correctly left empty.
            c[f"{f}.missed"] = int(bool(ref_values))
            continue
        values = unique_values(pred[f])
        bag = token_bag(values)
        c[f"{f}.pred"] = bag.total()
        c[f"{f}.tp"] = (bag & ref).total()
        c[f"{f}.unique_pred"] = len(bag)
        c[f"{f}.unique_tp"] = len(bag & ref)
        if ref_values:
            c[f"{f}.missed"] = int(not values)
        else:
            c[f"{f}.left_empty"] = int(not values)
            c[f"{f}.invented"] = int(bool(values))
        c[f"{f}.values"] = len(values)
        c[f"{f}.not_found"] = sum(not in_abstract(v, record["text"]) for v in values)
        c[f"{f}.repeats"] = len(pred[f]) - len(values)

    size = pred["sample_size"] if pred else None
    if target["sample_size"] is not None:
        c["size.labelled"] = 1
        c["size.correct"] = int(size == target["sample_size"])
    elif record["labels"] == "expert":
        c["size.expert_null"] = 1
        c["size.expert_null_kept"] = int(pred is not None and size is None)
    else:
        # A null crowd label is often a missing label, so nothing here is right or wrong.
        c["size.crowd_null"] = 1
        c["size.crowd_null_number"] = int(size is not None)
    if size is not None:
        c["size.numbers"] = 1
        c["size.not_found"] = int(size not in parse_counts(record["text"]))
    return c, reason


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _mean(values: list[float | None]) -> float | None:
    return None if None in values else sum(values) / len(values)


def metrics(c: dict[str, int]) -> dict[str, float | None]:
    """Every metric, from summed counts. None means undefined (nothing to divide by)."""
    c = Counter(c)
    m: dict[str, float | None] = {"json_valid": _ratio(c["valid"], c["docs"])}
    for f in TEXT_FIELDS:
        m[f"{f}.precision"] = _ratio(c[f"{f}.tp"], c[f"{f}.pred"])
        m[f"{f}.recall"] = _ratio(c[f"{f}.tp"], c[f"{f}.ref"])
        m[f"{f}.f1"] = _ratio(2 * c[f"{f}.tp"], c[f"{f}.pred"] + c[f"{f}.ref"])
    m["mean_field_f1"] = _mean([m[f"{f}.f1"] for f in TEXT_FIELDS])
    # Secondary: each distinct token counts once per document and field, so listing every
    # overlapping mention earns nothing over stating the same words once.
    for f in TEXT_FIELDS:
        m[f"{f}.unique_f1"] = _ratio(2 * c[f"{f}.unique_tp"], c[f"{f}.unique_pred"] + c[f"{f}.unique_ref"])
    m["mean_unique_f1"] = _mean([m[f"{f}.unique_f1"] for f in TEXT_FIELDS])
    for f in TEXT_FIELDS:
        m[f"{f}.left_empty"] = _ratio(c[f"{f}.left_empty"], c[f"{f}.ref_empty"])
        m[f"{f}.invented"] = _ratio(c[f"{f}.invented"], c[f"{f}.ref_empty"])
        m[f"{f}.missed"] = _ratio(c[f"{f}.missed"], c[f"{f}.ref_filled"])
    m["sample_size.accuracy"] = _ratio(c["size.correct"], c["size.labelled"])
    m["sample_size.expert_null_kept"] = _ratio(c["size.expert_null_kept"], c["size.expert_null"])
    m["sample_size.not_found"] = _ratio(c["size.not_found"], c["size.numbers"])
    for f in TEXT_FIELDS:
        m[f"{f}.hallucinated"] = _ratio(c[f"{f}.not_found"], c[f"{f}.values"])
    m["hallucinated"] = _ratio(
        sum(c[f"{f}.not_found"] for f in TEXT_FIELDS), sum(c[f"{f}.values"] for f in TEXT_FIELDS)
    )
    return m


def score_all(records: list[dict], outputs: dict[str, str]) -> tuple[list[Counter[str]], Counter[str]]:
    """Per-document counts in the order of `records`, and how often each invalid reason occurred.

    A document without an output is an error, not a skipped document: an unfinished run must
    not get a score."""
    pmids = {r["pmid"] for r in records}
    if pmids != set(outputs):
        raise ValueError(
            f"outputs do not match the split: {len(pmids - set(outputs))} documents have no output, "
            f"{len(set(outputs) - pmids)} outputs are for other documents"
        )
    rows, reasons = [], Counter()
    for r in records:
        row, reason = score_document(r, outputs[r["pmid"]])
        rows.append(row)
        if reason:
            reasons[reason] += 1
    return rows, reasons
