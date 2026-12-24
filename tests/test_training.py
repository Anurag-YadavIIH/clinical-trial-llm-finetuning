"""Training data and run-folder rules. No torch needed, so these also run in CI."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pico_extract.baselines.prompts import build_messages, render_target
from pico_extract.data.splits import load_split
from pico_extract.training.examples import sample_size_kind, training_row

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_qlora import (  # noqa: E402
    DONE,
    IGNORE,
    RECIPE,
    check_settings,
    complete_checkpoints,
    encode,
    encode_all,
    recipe_with,
    restore,
    run_length,
    sample_size_chars,
    take_share,
    verified_manifest,
)

TEXT = "We gave drug X to 65 older patients with asthma."


def rec(size=65, text=TEXT, types=True, span=True, pmid="1"):
    target = {"population": ["65 older patients"], "intervention": ["drug X"], "control": []}
    target |= {"outcomes": ["asthma"], "sample_size": size}
    meta = {"participants_types_annotated": types, "sample_size_span": span}
    return {"pmid": pmid, "text": text, "labels": "crowd", "target": target, "meta": meta}


class WordTokenizer:
    """Splits into words, spaces and single signs. Enough to follow each token back to its text."""

    eos_token_id = 0

    def __init__(self):
        self.words = ["<end>"]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
        assert not add_special_tokens
        spans = [m.span() for m in re.finditer(r"\s?\w+|\s|[^\w\s]", text)]
        for s, e in spans:
            if text[s:e] not in self.words:
                self.words.append(text[s:e])
        ids = [self.words.index(text[s:e]) for s, e in spans]
        return {"input_ids": ids} | ({"offset_mapping": spans} if return_offsets_mapping else {})

    def text(self, ids):
        return "".join(self.words[i] for i in ids)


# ---- which sample sizes are trained -----------------------------------------------------


@pytest.mark.parametrize(
    ("record", "kind"),
    [
        (rec(65), "number"),
        (rec(None, span=True), "masked_unclear_label"),
        (rec(None, span=False), "masked_no_label"),  # 65 is in the text, but nobody labelled it
        (rec(None, "Older patients got drug X.", span=False), "trusted_null"),
        (rec(None, "Older patients got drug X at 2 centres.", span=False), "trusted_null"),
        (rec(None, "Sixty patients got drug X.", span=False), "masked_no_label"),
        (rec(None, "Older patients got drug X.", types=False, span=False), "masked_no_label"),
    ],
)
def test_sample_size_kind(record, kind):
    assert sample_size_kind(record) == kind
    assert training_row(record)["train_sample_size"] is (kind in ("number", "trusted_null"))


def test_training_row_is_the_zero_shot_prompt_and_the_target():
    row = training_row(rec())
    assert row["messages"] == build_messages(TEXT)
    assert json.loads(row["answer"]) == rec()["target"]


# ---- loss mask --------------------------------------------------------------------------


def trained_text(record):
    """The text whose tokens get a loss, with the masked part of the answer shown as '_'."""
    tok, row = WordTokenizer(), training_row(record)
    enc = encode(tok, row)
    ids, labels = enc["input_ids"], enc["labels"]
    assert len(ids) == len(labels)
    assert all(label in (IGNORE, i) for i, label in zip(ids, labels, strict=True))
    prompt = tok.apply_chat_template(row["messages"], False, True, False)
    n = next(k for k in range(len(ids)) if tok.text(ids[:k]) == prompt)
    assert set(labels[:n]) == {IGNORE}  # nothing of the instructions or the abstract is trained
    return "".join("_" if lab == IGNORE else tok.words[lab] for lab in labels[n:])


def test_labelled_number_is_trained():
    assert trained_text(rec(65)) == render_target(rec(65)["target"]) + "<end>"


def test_trusted_null_is_trained():
    record = rec(None, "Older patients got drug X.", span=False)
    assert trained_text(record) == render_target(record["target"]) + "<end>"
    assert trained_text(record).endswith('"sample_size": null}<end>')


@pytest.mark.parametrize("span", [True, False])
def test_untrusted_null_is_masked_and_nothing_else(span):
    record = rec(None, span=span)
    whole = render_target(record["target"]) + "<end>"
    assert trained_text(record) == whole.replace(" null}", "_}")


def test_sample_size_is_found_at_the_end_only():
    answer = render_target(rec(None)["target"] | {"outcomes": ['the text "sample_size": 7 in a value']})
    s, e = sample_size_chars(answer)
    assert answer[s:e] == "null" and e == len(answer) - 1
    with pytest.raises(ValueError):
        sample_size_chars('{"sample_size": 7, "control": []}')


def test_a_token_across_the_edge_of_the_value_is_refused():
    class Coarse(WordTokenizer):
        def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
            enc = super().__call__(text, add_special_tokens, return_offsets_mapping)
            if return_offsets_mapping:  # the last two tokens become one: ' null}'
                enc["offset_mapping"][-2:] = [(enc["offset_mapping"][-2][0], enc["offset_mapping"][-1][1])]
                enc["input_ids"].pop()
            return enc

    with pytest.raises(ValueError, match="surroundings"):
        encode(Coarse(), training_row(rec(None)))


def test_long_documents_are_left_out_and_not_cut():
    rows = [training_row(rec(pmid="short")), training_row(rec(text=TEXT * 50, pmid="long"))]
    kept, too_long = encode_all(WordTokenizer(), rows, 500)
    assert len(kept) == 1 and too_long == ["long"]
    assert kept[0]["input_ids"][-1] == 0


# ---- run folder -------------------------------------------------------------------------


def checkpoint(run: Path, step: int, complete=True):
    folder = run / f"checkpoint-{step}"
    folder.mkdir(parents=True)
    (folder / "weights").write_text(str(step))
    if complete:
        (folder / DONE).write_text("{}")


def test_only_complete_checkpoints_count_and_in_number_order(tmp_path):
    for step in (62, 124, 1000):
        checkpoint(tmp_path, step)
    checkpoint(tmp_path, 1062, complete=False)
    assert [p.name for p in complete_checkpoints(tmp_path)] == [
        "checkpoint-62",
        "checkpoint-124",
        "checkpoint-1000",
    ]


def test_settings_must_not_change(tmp_path):
    check_settings(tmp_path / "run", {"rank": 16, "seed": 0})
    check_settings(tmp_path / "run", {"rank": 16, "seed": 0})
    with pytest.raises(SystemExit, match="rank"):
        check_settings(tmp_path / "run", {"rank": 8, "seed": 0})


def test_restore_takes_the_furthest_run_with_the_same_settings(tmp_path):
    previous, run = tmp_path / "input", tmp_path / "run"
    for name, rank, steps in (("a", 16, (62,)), ("b", 16, (62, 124)), ("c", 8, (62, 124, 186))):
        check_settings(previous / name / "run", {"rank": rank})
        for step in steps:
            checkpoint(previous / name / "run", step)
        (previous / name / "run" / "mlflow_run_id.txt").write_text(name)
    checkpoint(previous / "b" / "run", 186, complete=False)
    restore(previous, run, {"rank": 16})
    assert [p.name for p in complete_checkpoints(run)] == ["checkpoint-62", "checkpoint-124"]
    assert (run / "mlflow_run_id.txt").read_text() == "b"

    checkpoint(run, 186)  # this session went further; the older copy must not replace it
    (run / "mlflow_run_id.txt").write_text("newer")
    restore(previous, run, {"rank": 16})
    assert (run / "mlflow_run_id.txt").read_text() == "newer"


def test_restore_never_starts_again_in_silence(tmp_path):
    with pytest.raises(SystemExit, match="no complete checkpoint"):
        restore(tmp_path, tmp_path / "run", {})
    check_settings(tmp_path / "old", {"rank": 8})
    checkpoint(tmp_path / "old", 62)
    with pytest.raises(SystemExit, match="other settings"):
        restore(tmp_path, tmp_path / "run", {"rank": 16})


def test_length_of_the_full_run():
    for batch, accumulation in ((8, 2), (4, 4)):
        settings = RECIPE | {"batch_size": batch, "accumulation": accumulation}
        # 3,966 documents: 496 batches of 8, 248 steps, a save every 62
        assert run_length(3966, settings) == {"per_epoch": 248, "total": 744, "save_every": 62}
    with pytest.raises(SystemExit):
        run_length(100, RECIPE | {"batch_size": 8, "accumulation": 2})  # 7 steps, not a multiple of 4


def options(**given):
    none = {"rank": None, "saves_per_epoch": None, "stop_after_epoch": None, "train_share": 1}
    return SimpleNamespace(**none | given)


def test_without_options_the_recipe_is_the_one_of_phase_4():
    assert recipe_with(options()) == RECIPE
    assert "train_share" not in RECIPE and "stop_after_epoch" not in RECIPE


def test_options_change_only_what_they_name():
    for rank, alpha in ((8, 16), (32, 64)):  # alpha / rank stays 2
        assert recipe_with(options(rank=rank)) == RECIPE | {"rank": rank, "alpha": alpha}
    assert recipe_with(options(train_share=0.5)) == RECIPE | {"train_share": 0.5}
    assert recipe_with(options(stop_after_epoch=2)) == RECIPE | {"stop_after_epoch": 2}
    for wrong in ({"train_share": 0}, {"train_share": 1.5}, {"stop_after_epoch": 3}, {"stop_after_epoch": 0}):
        with pytest.raises(SystemExit):
            recipe_with(options(**wrong))


def test_smaller_training_sets_are_fixed_and_nested():
    rows = [{"pmid": str(i)} for i in range(3966)]
    quarter, half = take_share(rows, 0.25, 0), take_share(rows, 0.5, 0)
    assert (len(quarter), len(half), len(take_share(rows, 1, 0))) == (992, 1983, 3966)
    assert {r["pmid"] for r in quarter} < {r["pmid"] for r in half}
    assert half == [r for r in rows if r in half]  # old order
    shuffled = take_share(rows[::-1], 0.25, 0)
    assert {r["pmid"] for r in shuffled} == {r["pmid"] for r in quarter}
    assert take_share(rows, 0.25, 1) != quarter
    # whole steps between saves, with the options of docs/experiments.md
    sizes = {"batch_size": 8, "accumulation": 2}
    assert run_length(1983, RECIPE | sizes) == {"per_epoch": 124, "total": 372, "save_every": 31}
    two = run_length(992, RECIPE | sizes | {"saves_per_epoch": 2})
    assert two == {"per_epoch": 62, "total": 186, "save_every": 31}


def test_changed_data_is_refused(tmp_path):
    for name in ("train.jsonl", "val.jsonl"):
        (tmp_path / name).write_text("{}\n")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"sha256": {"train.jsonl": "0" * 64, "val.jsonl": "0" * 64}})
    )
    with pytest.raises(SystemExit, match="does not match"):
        verified_manifest(tmp_path)


# ---- real training labels (skipped where the dataset is not built, as in CI) ------------


@pytest.mark.skipif(not (ROOT / "data/processed/train.jsonl").exists(), reason="dataset not built locally")
def test_counts_in_the_plan():
    kinds = [sample_size_kind(r) for r in load_split("train", ROOT / "data/processed", ROOT / "splits")]
    counts = {k: kinds.count(k) for k in set(kinds)}
    assert counts == {
        "number": 2167,
        "trusted_null": 252,
        "masked_unclear_label": 178,
        "masked_no_label": 1369,
    }
