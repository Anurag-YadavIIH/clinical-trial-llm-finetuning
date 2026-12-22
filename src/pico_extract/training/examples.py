"""Training examples for the fine-tuned model: the zero-shot prompt, the answer, and whether the sample
size in the answer can be trusted. The rule is explained in docs/training.md."""

from __future__ import annotations

from pico_extract.baselines.prompts import build_messages, render_target
from pico_extract.data.ebm_nlp import parse_counts

SMALLEST_HEADCOUNT = 5  # an abstract without any whole number this large states no sample size

KINDS = ("number", "trusted_null", "masked_unclear_label", "masked_no_label")


def sample_size_kind(record: dict) -> str:
    """number               : a sample size is labelled
    trusted_null         : participant types are labelled, none is a sample size, and the abstract has no
                           whole number that could be one
    masked_unclear_label : a sample size is labelled, but it gives no clear total
    masked_no_label      : every other null; the number may be in the text without a label"""
    if record["target"]["sample_size"] is not None:
        return "number"
    if record["meta"]["sample_size_span"]:
        return "masked_unclear_label"
    states_a_number = any(n >= SMALLEST_HEADCOUNT for n in parse_counts(record["text"]))
    if record["meta"]["participants_types_annotated"] and not states_a_number:
        return "trusted_null"
    return "masked_no_label"


def training_row(record: dict) -> dict:
    return {
        "pmid": record["pmid"],
        "messages": build_messages(record["text"]),
        "answer": render_target(record["target"]),
        "train_sample_size": not sample_size_kind(record).startswith("masked"),
    }
