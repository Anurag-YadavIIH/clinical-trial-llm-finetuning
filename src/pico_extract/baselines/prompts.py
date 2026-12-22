"""The one prompt used by every system, with and without worked examples.

The instructions state the labelling convention of the targets, so that a prompted model is not
marked down for a rule it was never told. The fine-tuned model of phase 4 is trained and tested on the
zero-shot version, so prompted and fine-tuned models read the same words.
"""

from __future__ import annotations

import hashlib
import json
import re

from pico_extract.evaluation.schema import TEXT_FIELDS

FIELDS = (*TEXT_FIELDS, "sample_size")
FEWSHOT_SALT = "pico-extract-llm/fewshot/v1"

SYSTEM = """You extract facts from abstracts of clinical trials. Reply with one JSON object and nothing \
else: no explanation and no Markdown code fence.

The object has exactly these five keys:
- "population": list of phrases that say who took part, including their number, age, sex and condition.
- "intervention": list of phrases that name what was tested. If a treatment is compared with another active \
treatment, both belong here.
- "control": list of phrases that name a comparison without active treatment, such as placebo, usual care or \
no treatment. Use [] if there is none.
- "outcomes": list of phrases that name what was measured.
- "sample_size": the total number of participants as a whole number, or null if the abstract does not \
state it.

Rules for the four lists:
- Copy each phrase from the abstract word for word. Do not reword, shorten or join phrases.
- List every distinct mention, also when a later mention is a shorter or longer form of an earlier one.
- If exactly the same phrase appears again, list it once.
- Use [] when the abstract has nothing for a list."""


def render_target(target: dict) -> str:
    """The answer a model should give, as compact JSON with the keys in a fixed order."""
    return json.dumps({f: target[f] for f in FIELDS}, ensure_ascii=False)


def user_turn(text: str) -> str:
    return f"Abstract:\n{text.strip()}"


def build_messages(text: str, examples: list[dict] = ()) -> list[dict[str, str]]:
    """Chat messages for one abstract. `examples` are training records shown as earlier turns."""
    messages = [{"role": "system", "content": SYSTEM}]
    for ex in examples:
        messages.append({"role": "user", "content": user_turn(ex["text"])})
        messages.append({"role": "assistant", "content": render_target(ex["target"])})
    messages.append({"role": "user", "content": user_turn(text)})
    return messages


def prompt_hash(examples: list[dict] = ()) -> str:
    """Identifies the exact prompt around the abstract; stored with every run."""
    blob = json.dumps(build_messages("{abstract}", examples), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


_CONTROL_WORDS = re.compile(r"placebo|usual care|standard care|no treatment|untreated|control", re.IGNORECASE)
_PEOPLE = (
    r"(?:patients|participants|subjects|children|infants|women|men|adults|volunteers|individuals|people)"
)
MAX_VALUE_WORDS = 20


def labels_follow_instructions(r: dict) -> bool:
    """Do the crowd labels of this document agree with SYSTEM, as far as a simple rule can tell?

    * control words appear in the abstract exactly when a control is labelled
    * the sample size is written directly before a word for people ("65 children", "49 older patients")
    * no phrase is longer than 20 words or cut inside a bracket"""
    t = r["target"]
    values = [v for f in TEXT_FIELDS for v in t[f]]
    people = rf"\b{t['sample_size']}\s+(?:[\w-]+\s+){{0,2}}{_PEOPLE}\b"
    return (
        bool(_CONTROL_WORDS.search(r["text"])) == bool(t["control"])
        and re.search(people, r["text"], re.IGNORECASE) is not None
        and all(len(v.split()) <= MAX_VALUE_WORDS and v.count("(") == v.count(")") for v in values)
    )


def choose_examples(train: list[dict], set_number: int = 1) -> list[dict]:
    """Three training documents, chosen by rule and not by hand. Set 1 is the baseline; set 2 is the next
    three by the same rule, used on validation to see how much the score depends on the examples.

    Eligible: a labelled sample size, at least one population, intervention and outcome phrase, 1,000
    to 1,800 characters, and labels that follow the instructions. Eligible documents are ordered by a
    salted hash of the PMID; the first two without a control and the first one with a control are taken,
    close to the share in the data (75% without). The control example goes in the middle, so the last
    example does not suggest one."""

    def eligible(r: dict) -> bool:
        t = r["target"]
        filled = t["population"] and t["intervention"] and t["outcomes"]
        return (
            bool(filled)
            and t["sample_size"] is not None
            and 1000 <= len(r["text"]) <= 1800
            and labels_follow_instructions(r)
        )

    def key(r: dict) -> str:
        return hashlib.sha256(f"{FEWSHOT_SALT}:{r['pmid']}".encode()).hexdigest()

    pool = sorted(filter(eligible, train), key=key)
    n = set_number - 1
    without = [r for r in pool if not r["target"]["control"]][2 * n : 2 * n + 2]
    with_control = [r for r in pool if r["target"]["control"]][n : n + 1]
    if len(without) < 2 or not with_control:
        raise ValueError("not enough eligible training documents for the examples")
    return [without[0], with_control[0], without[1]]
