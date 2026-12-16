"""Extract one JSON object from model prose without weakening schema validation."""
import json
import re


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Nonfinite JSON number")


def extract_json_object(raw):
    """Allow fences/prose, but reject arrays, ambiguous objects and duplicate keys.

    Never skip a malformed first candidate to salvage a nested/later object.
    Nested objects within the single decoded object remain subject to the caller's
    schema and the same duplicate-key check.
    """
    if not isinstance(raw, str):
        raise ValueError("JSON response must be text")
    match = re.search(r"[\[{]", raw)
    if match is None or match.group() != "{":
        raise ValueError("Expected one JSON object")
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    value, end = decoder.raw_decode(raw, match.start())
    if not isinstance(value, dict) or re.search(r"[\[{}\]]", raw[end:]):
        raise ValueError("Expected exactly one JSON object")
    return value
