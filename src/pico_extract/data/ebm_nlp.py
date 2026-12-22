"""Read EBM-NLP 2.0 and turn its token labels into extraction targets.

EBM-NLP (Nye et al., ACL 2018) labels each token of 4,993 RCT abstracts:
  * starting spans: is this token part of a Participants / Interventions / Outcomes span (0/1)
  * hierarchical labels: a finer type for tokens inside those spans, e.g.
    Participants 3 = "Sample size", Interventions 7 = "Control".
Training documents are labelled by crowd workers (aggregated by voting); the 191 test
documents are labelled both by the crowd and by medical professionals ("gold").

Archive layout (ebm_nlp_2_00/):
  documents/{pmid}.txt | .tokens | .pos
  annotations/aggregated/{starting_spans|hierarchical_labels}/{participants|interventions|outcomes}/
      train/{pmid}.AGGREGATED.ann
      test/{gold|crowd}/{pmid}.AGGREGATED.ann
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ELEMENTS = ("participants", "interventions", "outcomes")
P_SAMPLE_SIZE = 3  # hierarchical label for Participants: "Sample size"
I_CONTROL = 7  # hierarchical label for Interventions: "Control" (placebo, usual care, no treatment)

Span = tuple[int, int]  # token indices, end exclusive


@dataclass
class Doc:
    pmid: str
    text: str
    tokens: list[str]
    offsets: list[tuple[int, int] | None] = field(default_factory=list)  # character span of each token


def label_path(root: Path, kind: str, element: str, pmid: str, source: str) -> Path:
    """source: 'train' (crowd), 'crowd' or 'gold' (both test-only)."""
    base = Path(root) / "annotations" / "aggregated" / kind / element
    sub = base / "train" if source == "train" else base / "test" / source
    return sub / f"{pmid}.AGGREGATED.ann"


def read_labels(path: Path) -> list[int]:
    return [int(x) for x in Path(path).read_text(encoding="utf-8").split()]


def align(text: str, tokens: list[str]) -> list[tuple[int, int] | None]:
    """Find each token in the raw text, in order. Tokens that cannot be found (the
    tokenizer sometimes rewrites quotes or brackets) get None, and the search continues."""
    offsets: list[tuple[int, int] | None] = []
    pos = 0
    for tok in tokens:
        i = text.find(tok, pos)
        # Accept only a nearby match, so a missing token cannot jump far ahead. Right after
        # an unaligned token, allow skipping the few characters it stood for (a quote, a bracket).
        skipped = text[pos:i].strip() if i != -1 else None
        after_miss = bool(offsets) and offsets[-1] is None
        if skipped is None or (skipped and not (after_miss and len(skipped) <= 3)):
            offsets.append(None)
            continue
        offsets.append((i, i + len(tok)))
        pos = i + len(tok)
    return offsets


def read_doc(root: Path, pmid: str) -> Doc:
    d = Path(root) / "documents"
    text = (d / f"{pmid}.txt").read_text(encoding="utf-8")
    tokens = (d / f"{pmid}.tokens").read_text(encoding="utf-8").split("\n")
    tokens = [t for t in tokens if t != ""]
    return Doc(pmid, text, tokens, align(text, tokens))


def runs(labels: list[int], value: int | None = None) -> list[Span]:
    """Contiguous runs of tokens with a non-zero label (or with exactly `value`)."""
    out: list[Span] = []
    start = None
    for i, lab in enumerate([*labels, 0]):
        on = lab != 0 if value is None else lab == value
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append((start, i))
            start = None
    return out


def span_text(doc: Doc, span: Span) -> str:
    """Verbatim text of a token span, taken from the abstract itself where possible,
    so that every target value is a substring of the input."""
    s, e = span
    offs = [o for o in doc.offsets[s:e] if o is not None]
    if offs and doc.offsets[s] is not None and doc.offsets[e - 1] is not None:
        return doc.text[offs[0][0] : offs[-1][1]]
    return " ".join(doc.tokens[s:e])


def dedupe(values: list[str]) -> list[str]:
    seen, out = set(), []
    for v in values:
        k = re.sub(r"\s+", " ", v.strip().lower())
        if k and k not in seen:
            seen.add(k)
            out.append(v.strip())
    return out


_WORD_NUMBERS = {
    w: n
    for n, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
} | {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


_SCALES = {"hundred": 100, "thousand": 1000}
_COUNT_TOKEN = re.compile(
    r"(?P<num>(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\d.]|\s*%|,\d))|(?P<word>[A-Za-z]+(?:-[A-Za-z]+)*)"
)


def parse_counts(text: str) -> list[int]:
    """Whole-number headcounts in a sample-size span, in order of appearance.

    Reads digits ('1,234'; percentages and decimals are skipped) and number words
    ('Two hundred and eighty-four', 'Three hundred sixty-five', 'One-hundred and twenty')."""
    out: list[int] = []
    total = current = 0
    in_words = False
    last_was_and = False

    def flush() -> None:
        nonlocal total, current, in_words
        if in_words:
            out.append(total + current)
        total = current = 0
        in_words = False

    for m in _COUNT_TOKEN.finditer(text):
        if m.group("num"):
            flush()
            out.append(int(m.group("num").replace(",", "")))
            last_was_and = False
            continue
        parts = m.group("word").lower().split("-")
        if parts == ["and"] and in_words:
            last_was_and = True
            continue
        if not all(p in _WORD_NUMBERS or p in _SCALES for p in parts):
            flush()
            last_was_and = False
            continue
        for p in parts:
            if p in _SCALES:
                if p == "thousand":
                    total += max(current, 1) * 1000
                    current = 0
                else:
                    current = max(current, 1) * 100
            else:
                w = _WORD_NUMBERS[p]
                low = current % 100
                # A word continues the number after a scale ('two hundred [and] five') or adds a
                # unit to a tens word ('twenty five'). Anything else starts a new number
                # ('five and six', 'ten seven').
                continues = in_words and (
                    low == 0 or (low >= 20 and low % 10 == 0 and w < 10 and not last_was_and)
                )
                if in_words and not continues:
                    flush()
                current += w
            in_words = True
            last_was_and = False
    flush()
    return out


def headcount(counts: list[int]) -> int | None:
    """The total headcount from the counts in a doc's sample-size spans.

    Abstracts usually state the total first and then break it down ('142 patients (76 men,
    66 women)'). If a later count is larger than the first, the first is probably an arm size
    and the total is not stated as one number, so the value is ambiguous: None."""
    if not counts:
        return None
    return counts[0] if all(c <= counts[0] for c in counts[1:]) else None


def extract_fields(doc: Doc, starting: dict[str, list[int]], hier: dict[str, list[int]]) -> dict:
    """Target record for one abstract. Every string is a verbatim substring of the abstract.

    population   : Participants spans
    intervention : Interventions spans that are NOT mostly 'Control'. An active comparator
                   (drug A vs drug B) is labelled like any intervention in EBM-NLP, so it lands here.
    control      : Interventions spans that are mostly 'Control' (placebo, usual care, no
                   treatment). Narrower than ExtractedStudy.comparator, which also covers
                   active comparators; see docs/data.md.
    outcomes     : Outcomes spans
    sample_size  : total headcount from the Participants 'Sample size' spans (see headcount),
                   None if not labelled or ambiguous
    """
    n = len(doc.tokens)
    for name, labs in [*starting.items(), *hier.items()]:
        if len(labs) != n:
            raise ValueError(f"{doc.pmid}: {name} has {len(labs)} labels for {n} tokens")

    i_hier = hier["interventions"]
    interventions, controls = [], []
    for s, e in runs(starting["interventions"]):
        n_control = sum(1 for k in range(s, e) if i_hier[k] == I_CONTROL)
        (controls if n_control * 2 > (e - s) else interventions).append(span_text(doc, (s, e)))

    counts = [c for sp in runs(hier["participants"], P_SAMPLE_SIZE) for c in parse_counts(span_text(doc, sp))]
    return {
        "population": dedupe([span_text(doc, sp) for sp in runs(starting["participants"])]),
        "intervention": dedupe(interventions),
        "control": dedupe(controls),
        "outcomes": dedupe([span_text(doc, sp) for sp in runs(starting["outcomes"])]),
        "sample_size": headcount(counts),
    }


HIER_NEEDED = ("participants", "interventions")  # sample size and control come from these


def available_pmids(root: Path, source: str) -> list[str]:
    """PMIDs with starting-span labels for all three elements and hierarchical labels for
    participants and interventions from this source. A doc without a hierarchical file would
    otherwise look like 'no control arm, no sample size', which is a label error."""

    def stems(kind: str, el: str) -> set[str]:
        folder = label_path(root, kind, el, "X", source).parent
        return {p.name.split(".")[0] for p in folder.glob("*.AGGREGATED.ann")}

    sets = [stems("starting_spans", el) for el in ELEMENTS] + [
        stems("hierarchical_labels", el) for el in HIER_NEEDED
    ]
    return sorted(set.intersection(*sets))


def load_labels(root: Path, pmid: str, source: str) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    starting = {el: read_labels(label_path(root, "starting_spans", el, pmid, source)) for el in ELEMENTS}
    hier = {el: read_labels(label_path(root, "hierarchical_labels", el, pmid, source)) for el in HIER_NEEDED}
    return starting, hier
