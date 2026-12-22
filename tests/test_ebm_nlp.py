from pathlib import Path

import pytest

from pico_extract.data.ebm_nlp import (
    I_CONTROL,
    P_SAMPLE_SIZE,
    Doc,
    align,
    available_pmids,
    dedupe,
    extract_fields,
    headcount,
    label_path,
    load_labels,
    parse_counts,
    read_doc,
    runs,
    span_text,
)


def make_doc(text: str) -> Doc:
    tokens = text.replace("(", " ( ").replace(")", " ) ").replace(",", " , ").replace(".", " . ").split()
    return Doc("1", text, tokens, align(text, tokens))


def test_runs_all_and_value():
    labs = [0, 1, 1, 0, 3, 3, 1, 0]
    assert runs(labs) == [(1, 3), (4, 7)]
    assert runs(labs, 3) == [(4, 6)]
    assert runs([1, 1]) == [(0, 2)]
    assert runs([]) == []


def test_align_and_span_text_are_verbatim():
    text = "We enrolled  42 adults (aged 18-65)."
    doc = make_doc(text)
    assert all(o is not None for o in doc.offsets)
    i = doc.tokens.index("42")
    assert span_text(doc, (i, i + 2)) == "42 adults"
    # the double space in the source is kept, because the value is sliced from the text
    j = doc.tokens.index("enrolled")
    assert span_text(doc, (j, j + 2)) == "enrolled  42"


def test_align_skips_rewritten_tokens_without_jumping():
    text = 'He said "yes" then left'
    tokens = ["He", "said", "``", "yes", "''", "then", "left"]
    offs = align(text, tokens)
    assert offs[2] is None and offs[4] is None
    assert offs[3] == (9, 12) and offs[6] == (19, 23)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Two hundred and eighty-four out-patients (243 randomized)", [284, 243]),
        ("Three hundred sixty-five patients", [365]),
        ("One-hundred and twenty slabs", [120]),
        ("two thousand three hundred and one", [2301]),
        ("ten normotensive and seven hypertensive", [10, 7]),
        ("five and six", [5, 6]),
        ("twenty five", [25]),
        ("1,234 adults, 45% women, mean 3.5 years", [1234]),
        ("no numbers", []),
    ],
)
def test_parse_counts(text, expected):
    assert parse_counts(text) == expected


def test_headcount_takes_total_first_else_ambiguous():
    assert headcount([142, 76, 66]) == 142
    assert headcount([21, 40]) is None
    assert headcount([]) is None
    assert headcount([13, 13]) == 13  # known limit: two equal arms read as one arm


def test_dedupe_case_and_space_insensitive():
    assert dedupe(["Placebo", "placebo ", " Aspirin", "aspirin  "]) == ["Placebo", "Aspirin"]


def test_extract_fields_splits_control_from_intervention():
    text = "Sixty adults with asthma received drug X or placebo . Outcome was FEV1 ."
    doc = Doc("1", text, text.split(), align(text, text.split()))
    n = len(doc.tokens)
    tok = doc.tokens.index
    st = {el: [0] * n for el in ("participants", "interventions", "outcomes")}
    hi = {el: [0] * n for el in ("participants", "interventions")}
    for k in range(0, 4):
        st["participants"][k] = 1
    hi["participants"][0] = P_SAMPLE_SIZE
    for k in (tok("drug"), tok("X"), tok("placebo")):
        st["interventions"][k] = 1
    st["interventions"][tok("or")] = 0
    hi["interventions"][tok("placebo")] = I_CONTROL
    st["outcomes"][tok("FEV1")] = 1

    f = extract_fields(doc, st, hi)
    assert f == {
        "population": ["Sixty adults with asthma"],
        "intervention": ["drug X"],
        "control": ["placebo"],
        "outcomes": ["FEV1"],
        "sample_size": 60,
    }


def test_extract_fields_rejects_misaligned_labels():
    doc = Doc("1", "a b", ["a", "b"], align("a b", ["a", "b"]))
    st = {el: [0, 0] for el in ("participants", "interventions", "outcomes")}
    hi = {"participants": [0], "interventions": [0, 0]}
    with pytest.raises(ValueError):
        extract_fields(doc, st, hi)


def write_corpus(root: Path) -> None:
    """Two train docs (one missing a hierarchical file) and one gold test doc."""
    docs = root / "documents"
    docs.mkdir(parents=True)
    for pmid in ("1", "2", "9"):
        (docs / f"{pmid}.txt").write_text("Ten adults got aspirin .", encoding="utf-8")
        (docs / f"{pmid}.tokens").write_text(
            "\n".join(["Ten", "adults", "got", "aspirin", "."]) + "\n", encoding="utf-8"
        )
    for kind in ("starting_spans", "hierarchical_labels"):
        for el in ("participants", "interventions", "outcomes"):
            for pmid, source in (("1", "train"), ("2", "train"), ("9", "gold")):
                if kind == "hierarchical_labels" and pmid == "2" and el == "participants":
                    continue
                p = label_path(root, kind, el, pmid, source)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("1\n1\n0\n0\n0\n", encoding="utf-8")


def test_available_pmids_requires_hierarchical_labels(tmp_path):
    write_corpus(tmp_path)
    assert available_pmids(tmp_path, "train") == ["1"]
    assert available_pmids(tmp_path, "gold") == ["9"]
    doc = read_doc(tmp_path, "1")
    st, hi = load_labels(tmp_path, "1", "train")
    assert len(doc.tokens) == len(st["participants"]) == len(hi["interventions"]) == 5
