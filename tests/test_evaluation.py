"""Hand-computed cases for the scorer. The arithmetic is written next to each assertion."""

import json
from pathlib import Path

import pytest

from pico_extract.data.splits import load_split
from pico_extract.evaluation.bootstrap import compare, evaluate, total
from pico_extract.evaluation.schema import TEXT_FIELDS, InvalidOutput, parse_output
from pico_extract.evaluation.scoring import (
    in_abstract,
    metrics,
    score_all,
    score_document,
    token_bag,
    tokenize,
    unique_values,
)

ROOT = Path(__file__).resolve().parents[1]
EMPTY = {"population": [], "intervention": [], "control": [], "outcomes": [], "sample_size": None}
TEXT = "Sixty adults with asthma in  Spain got drug X or placebo. Abdominal pain, chronic pain and FEV1 fell."


def rec(pmid="1", labels="crowd", text=TEXT, **target):
    return {"pmid": pmid, "text": text, "labels": labels, "target": EMPTY | target}


def out(**fields):
    return json.dumps(EMPTY | fields)


def score(record, raw):
    return metrics(score_document(record, raw)[0])


# ---- schema -----------------------------------------------------------------------------


def test_valid_output_parses():
    good = out(population=["adults"], sample_size=60)
    assert parse_output(f"\n{good}\n") == EMPTY | {"population": ["adults"], "sample_size": 60}
    assert parse_output(out()) == EMPTY


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("", "not_json"),
        ("Here is the JSON: " + out(), "not_json"),
        (out()[:-1], "not_json"),  # cut off by a token limit
        (out(sample_size=float("nan")), "not_json"),
        (out()[:-1] + ', "control": ["placebo"]}', "not_json"),  # key given twice
        ("[" * 100_000, "not_json"),
        (json.dumps([EMPTY]), "schema"),
        (json.dumps({k: v for k, v in EMPTY.items() if k != "control"}), "schema"),
        (out(study_design="RCT"), "schema"),
        (out(control="placebo"), "schema"),
        (out(control=None), "schema"),
        (out(outcomes=["pain", 3]), "schema"),
        (out(outcomes=[" "]), "schema"),
        (out(sample_size="60"), "schema"),
        (out(sample_size=60.5), "schema"),
        (out(sample_size=0), "schema"),
        (out(sample_size=True), "schema"),
        ("```json\n" + out() + "\n```", "fenced"),
        ("```json\n" + out(control=None) + "\n```", "not_json"),
    ],
)
def test_invalid_output_has_a_reason(raw, reason):
    with pytest.raises(InvalidOutput) as e:
        parse_output(raw)
    assert e.value.reason == reason


# ---- tokens -----------------------------------------------------------------------------


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("LNG/EE, 3.5 mg (Follow-up_A)") == ("lng", "ee", "3", "5", "mg", "follow", "up", "a")
    assert tokenize("+/-") == ()


def test_repeated_values_count_once_but_repeated_words_count_each_time():
    assert unique_values(["EE", "drug X", "EE.", "ee"]) == ["EE", "drug X"]
    assert token_bag(["pain", "Pain.", "chronic pain"]) == {"pain": 2, "chronic": 1}


def test_token_overlap_partial_match():
    # target: sixty adults with asthma (4); predicted: adults with severe asthma (4); shared: 3
    m = score(rec(population=["Sixty adults with asthma"]), out(population=["adults with severe asthma"]))
    assert m["population.precision"] == m["population.recall"] == m["population.f1"] == 3 / 4


def test_token_overlap_with_repeats():
    # target bag: pain x2, chronic (3). predicted bag after dropping the exact repeat:
    # pain x2, abdominal, fev1 (4). shared: pain x2. P = 2/4, R = 2/3, F1 = 4/7
    r = rec(outcomes=["pain", "chronic pain"])
    c, _ = score_document(r, out(outcomes=["pain", "Pain.", "abdominal pain", "FEV1"]))
    m = metrics(c)
    assert c["outcomes.repeats"] == 1
    assert m["outcomes.precision"] == 2 / 4
    assert m["outcomes.recall"] == 2 / 3
    assert m["outcomes.f1"] == pytest.approx(4 / 7)


def test_word_said_more_often_than_in_target_is_only_matched_that_often():
    # target: pain x1. predicted: abdominal pain, chronic pain (4 tokens). shared: 1
    m = score(rec(outcomes=["pain"]), out(outcomes=["abdominal pain", "chronic pain"]))
    assert (m["outcomes.precision"], m["outcomes.recall"]) == (1 / 4, 1)


def test_unique_token_f1_counts_each_word_once():
    # target: drug x, drug x or placebo -> 6 tokens, 4 distinct. predicted: the long value only (4, 4)
    # headline: shared 4, F1 = 8/10. unique: shared 4, F1 = 8/8
    r = rec(intervention=["drug X", "drug X or placebo"])
    m = score(r, out(intervention=["drug X or placebo"]))
    assert m["intervention.f1"] == pytest.approx(8 / 10)
    assert m["intervention.unique_f1"] == 1

    # predicted: drug x, drug y -> distinct drug, x, y (3). shared: drug, x. unique F1 = 4/7
    m = score(r, out(intervention=["drug X", "drug Y"]))
    assert m["intervention.unique_f1"] == pytest.approx(4 / 7)
    # headline: predicted 4 tokens, shared drug x2 and x x1 = 3, F1 = 6/10
    assert m["intervention.f1"] == pytest.approx(6 / 10)


def test_unique_token_f1_counts_once_per_document_and_treats_invalid_as_failure():
    # 'pain' counts once in each document. distinct target tokens 1 + 2, predicted 1 + 0, shared 1
    records = [rec("1", outcomes=["pain"]), rec("2", outcomes=["pain", "chronic pain"])]
    m = metrics(total(score_all(records, {"1": out(outcomes=["pain"]), "2": "broken"})[0]))
    assert m["outcomes.unique_f1"] == 2 / 4
    assert m["mean_unique_f1"] is None

    counts = {}
    for f, tp in zip(TEXT_FIELDS, (4, 2, 0, 1), strict=True):  # F1 = 1, 0.5, 0, 0.25
        counts |= {f"{f}.unique_tp": tp, f"{f}.unique_pred": 4, f"{f}.unique_ref": 4}
    assert metrics(counts)["mean_unique_f1"] == pytest.approx(1.75 / 4)


def test_paired_comparison_separates_style_from_content():
    # A lists every mention, B only the long one: A wins the headline, unique-token F1 is equal
    target = {f: ["drug X", "drug X or placebo"] for f in TEXT_FIELDS}
    records = [rec(str(i), **target) for i in range(10)]
    a, _ = score_all(records, {r["pmid"]: json.dumps(r["target"]) for r in records})
    concise = out(**{f: ["drug X or placebo"] for f in TEXT_FIELDS})
    b, _ = score_all(records, {r["pmid"]: concise for r in records})
    d = compare(a, b, n_boot=50)
    assert d["mean_field_f1"]["value"] == pytest.approx(0.2)
    assert d["mean_unique_f1"] == {"value": 0, "ci": [0, 0]}


def test_fields_are_scored_separately():
    m = score(rec(intervention=["drug X"], control=["placebo"]), out(intervention=["placebo"]))
    assert m["intervention.f1"] == 0 and m["control.f1"] == 0


def test_micro_average_and_mean_field_f1():
    records = [rec("1", outcomes=["pain", "FEV1"]), rec("2", outcomes=["chronic pain"])]
    outputs = {"1": out(outcomes=["pain"]), "2": out(outcomes=["placebo"])}
    m = metrics(total(score_all(records, outputs)[0]))
    # shared 1 + 0, predicted 1 + 1, target 2 + 2: P = 1/2, R = 1/4, F1 = 2/6
    assert (m["outcomes.precision"], m["outcomes.recall"]) == (1 / 2, 1 / 4)
    assert m["outcomes.f1"] == pytest.approx(1 / 3)
    assert m["mean_field_f1"] is None  # the other fields have nothing to score

    counts = {}
    for f, tp in zip(TEXT_FIELDS, (4, 2, 0, 1), strict=True):  # F1 = 1, 0.5, 0, 0.25
        counts |= {f"{f}.tp": tp, f"{f}.pred": 4, f"{f}.ref": 4}
    assert metrics(counts)["mean_field_f1"] == pytest.approx(1.75 / 4)


# ---- invalid output, empty fields -------------------------------------------------------


def test_invalid_output_is_a_failure_not_a_skip():
    records = [rec("1", outcomes=["pain"], sample_size=60), rec("2", outcomes=["FEV1"], sample_size=60)]
    outputs = {"1": out(outcomes=["pain"], sample_size=60), "2": "sorry"}
    rows, reasons = score_all(records, outputs)
    m = metrics(total(rows))
    assert reasons == {"not_json": 1}
    assert m["json_valid"] == 1 / 2
    assert m["outcomes.recall"] == 1 / 2 and m["outcomes.f1"] == pytest.approx(2 / 3)
    assert m["outcomes.missed"] == 1 / 2
    assert m["sample_size.accuracy"] == 1 / 2
    assert m["control.left_empty"] == 1 / 2 and m["control.invented"] == 0


def test_empty_control_is_reported_separately_and_does_not_add_to_f1():
    records = [rec(str(i)) for i in range(4)] + [rec("4", control=["placebo"]), rec("5", control=["placebo"])]
    outputs = {
        "0": out(),
        "1": out(),
        "2": out(control=["none"]),  # saying "none" is a value, not an empty field
        "3": "broken",
        "4": out(control=["placebo"]),
        "5": out(),
    }
    m = metrics(total(score_all(records, outputs)[0]))
    assert m["control.left_empty"] == 2 / 4
    assert m["control.invented"] == 1 / 4
    assert m["control.missed"] == 1 / 2
    # tokens: shared 1, predicted 2 (none, placebo), target 2
    assert (m["control.precision"], m["control.recall"], m["control.f1"]) == (1 / 2, 1 / 2, 1 / 2)


def test_missing_or_extra_documents_are_an_error():
    with pytest.raises(ValueError, match="1 documents have no output"):
        score_all([rec("1"), rec("2")], {"1": out()})
    with pytest.raises(ValueError, match="1 outputs are for other"):
        score_all([rec("1")], {"1": out(), "9": out()})


# ---- sample size ------------------------------------------------------------------------


def test_sample_size_accuracy_uses_labelled_docs_only():
    records = [
        rec("1", sample_size=60),
        rec("2", sample_size=60),
        rec("3", sample_size=60),
        rec("4"),
        rec("5"),
    ]
    outputs = {
        "1": out(sample_size=60),
        "2": out(sample_size=61),
        "3": out(),  # null where a label exists is wrong
        "4": out(sample_size=60),  # crowd label is null: neither right nor wrong
        "5": "broken",
    }
    c = total(score_all(records, outputs)[0])
    m = metrics(c)
    assert m["sample_size.accuracy"] == 1 / 3
    assert m["sample_size.expert_null_kept"] is None
    assert (c["size.crowd_null"], c["size.crowd_null_number"]) == (2, 1)
    # numbers given: 60, 61, 60. 'Sixty' supports 60, nothing supports 61
    assert m["sample_size.not_found"] == 1 / 3


def test_expert_null_sample_size_is_scored_on_its_own():
    records = [rec(str(i), labels="expert") for i in range(4)]
    outputs = {"0": out(), "1": out(), "2": out(sample_size=60), "3": "broken"}
    m = metrics(total(score_all(records, outputs)[0]))
    assert m["sample_size.expert_null_kept"] == 2 / 4
    assert m["sample_size.accuracy"] is None


# ---- hallucinated values ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "found"),
    [
        ("ADULTS with\nasthma in Spain", True),
        ("pain and FEV1 fell.", True),
        ("X or placebo", True),
        ("adults with severe asthma", False),
        ("ain", False),  # only inside another word
        ("asthma, Spain", False),
    ],
)
def test_in_abstract(value, found):
    assert in_abstract(value, TEXT) is found


def test_hallucinated_rate_is_over_unique_values():
    raw = out(population=["adults", "children", "Children"], outcomes=["pain", "FEV1"])
    m = score(rec(), raw)
    assert m["population.hallucinated"] == 1 / 2
    assert m["outcomes.hallucinated"] == 0
    assert m["hallucinated"] == 1 / 4
    assert score(rec(), out())["hallucinated"] is None  # no values, nothing to rate


# ---- bootstrap --------------------------------------------------------------------------


def test_interval_matches_theory_and_is_seeded():
    rows, _ = score_all(
        [rec(str(i)) for i in range(100)], {str(i): out() if i % 2 else "x" for i in range(100)}
    )
    r = evaluate(rows)["json_valid"]
    # share 0.5 of 100 docs: 0.5 +/- 1.96 * sqrt(0.25 / 100) = [0.402, 0.598]
    assert r["value"] == 0.5
    assert r["ci"] == pytest.approx([0.402, 0.598], abs=0.02)
    assert evaluate(rows)["json_valid"] == r
    assert evaluate(rows, n_boot=50)["control.f1"] == {"value": None, "ci": None}


def test_undefined_resamples_are_counted():
    # one labelled doc out of two: a resample misses it with probability 1/4
    rows, _ = score_all([rec("1", sample_size=60), rec("2")], {"1": out(sample_size=60), "2": out()})
    r = evaluate(rows, n_boot=1000)["sample_size.accuracy"]
    assert r["value"] == 1 and r["ci"] == [1, 1]
    assert 200 < r["undefined_resamples"] < 300


def test_paired_comparison():
    n = 60
    records = [rec(str(i), sample_size=60) for i in range(n)]
    # B is right on the first 30 docs, A on the same 30 and on 6 more
    a, _ = score_all(records, {str(i): out(sample_size=60 if i < 36 else 1) for i in range(n)})
    b, _ = score_all(records, {str(i): out(sample_size=60 if i < 30 else 1) for i in range(n)})
    d = compare(a, b)["sample_size.accuracy"]
    assert d["value"] == pytest.approx(0.1)
    # per-doc difference is 1 for 6 of 60 docs: 0.1 +/- 1.96 * sqrt(0.09 / 60) = [0.024, 0.176]
    assert d["ci"] == pytest.approx([0.024, 0.176], abs=0.02)
    # separate intervals overlap, so only the paired view shows the difference
    acc_a, acc_b = (evaluate(rows)["sample_size.accuracy"]["ci"] for rows in (a, b))
    assert acc_a[0] < acc_b[1]
    assert compare(a, a, n_boot=50)["sample_size.accuracy"] == {"value": 0, "ci": [0, 0]}
    with pytest.raises(ValueError):
        compare(a, b[:-1])


# ---- real validation labels (skipped where the dataset is not built, as in CI) ----------


@pytest.mark.skipif(not (ROOT / "data/processed/val.jsonl").exists(), reason="dataset not built locally")
def test_validation_targets_score_perfectly_against_themselves():
    records = load_split("val", ROOT / "data/processed", ROOT / "splits")
    rows, reasons = score_all(records, {r["pmid"]: json.dumps(r["target"]) for r in records})
    m = metrics(total(rows))
    assert not reasons
    assert m["json_valid"] == m["sample_size.accuracy"] == m["control.left_empty"] == 1
    assert m["mean_field_f1"] == m["mean_unique_f1"] == 1
    assert m["hallucinated"] == m["control.invented"] == m["control.missed"] == 0
