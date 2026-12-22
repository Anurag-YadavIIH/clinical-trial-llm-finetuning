"""The output format every system must produce, and the strict parser for it."""

from __future__ import annotations

import json
import re

from jsonschema import Draft202012Validator

TEXT_FIELDS = ("population", "intervention", "control", "outcomes")

_VALUES = {"type": "array", "items": {"type": "string", "pattern": r"\S"}}

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ExtractedStudyFields",
    "type": "object",
    "properties": {
        **{f: _VALUES for f in TEXT_FIELDS},
        "sample_size": {"type": ["integer", "null"], "minimum": 1},
    },
    "required": [*TEXT_FIELDS, "sample_size"],
    "additionalProperties": False,
}

_validator = Draft202012Validator(SCHEMA)
_FENCED = re.compile(r"\s*```(?:json)?\s*\n(.*?)\n\s*```\s*", re.DOTALL | re.IGNORECASE)


class InvalidOutput(ValueError):
    """reason: 'not_json', 'schema', or 'fenced' (valid except for a Markdown code fence)."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _no_constants(name: str) -> None:
    raise ValueError(f"{name} is not JSON")


def _parse(raw: str) -> dict:
    try:
        # Python's parser accepts NaN and lets a repeated key overwrite the first; reject both.
        obj = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_no_constants)
    except (ValueError, RecursionError) as e:
        raise InvalidOutput("not_json", str(e)) from e
    error = next(_validator.iter_errors(obj), None)
    if error is not None:
        raise InvalidOutput("schema", error.message)
    return obj


def parse_output(raw: str) -> dict:
    """The record in a raw model output, or InvalidOutput. Nothing is repaired: text around the
    JSON, a code fence, a missing or extra key, or a wrong type all make the output invalid.

    A fenced output is still invalid but gets its own reason, so that a format habit can be
    told apart from a model that cannot produce the structure at all."""
    try:
        return _parse(raw)
    except InvalidOutput:
        fenced = _FENCED.fullmatch(raw)
        if fenced:
            try:
                _parse(fenced.group(1))
            except InvalidOutput:
                pass
            else:
                raise InvalidOutput("fenced", "valid JSON inside a Markdown code fence") from None
        raise
