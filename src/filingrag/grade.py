"""Automatic grading for questions whose reference answer is a single number."""

import re

from .answer import numbers

SINGLE = re.compile(
    r"^\s*-?\(?\$?\s?-?\d[\d,]*(?:\.\d+)?\)?\s*"
    r"(%|percent|million|billion|thousand|usd( millions?)?|x|times)?\.?\s*$",
    re.IGNORECASE)
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def is_numeric(reference: str) -> bool:
    return bool(SINGLE.match(reference))


def value(text: str) -> tuple[float, float | None] | None:
    """The number in an answer and the scale word next to it, if any. None when there is not exactly one."""
    text = re.sub(r"\b(FY\s?)?(19|20)\d\d\b(?!\.\d)", " ", text) if len(numbers(text)) > 1 else text
    found = numbers(text)
    if len(found) != 1:
        return None
    word = re.search(r"\b(thousand|million|billion)s?\b", text, re.IGNORECASE)
    return found[0], SCALE[word[1].lower()] if word else None


def correct(answer: str, reference: str, question: str) -> bool:
    """Equal to the reference at its own precision: half a unit of its last significant decimal.

    "$3215.00" is a whole number with two zeros added, so 3,215.4 matches it. A percentage tolerance
    would pass last year's figure when it is close to this year's. Units are compared when either side
    or the question names them."""
    got, want = value(answer), value(reference)
    if got is None or want is None:
        return False
    written = re.search(r"\d+(?:\.(\d*))?", reference.replace(",", ""))[1] or ""
    decimals = len(written.rstrip("0"))
    half_unit = 0.5 * 10**-decimals
    asked = re.search(r"in (?:USD )?(thousands|millions|billions)", question, re.IGNORECASE)
    default = SCALE[asked[1].lower().rstrip("s")] if asked else None
    scale_got, scale_want = got[1] or default, want[1] or default
    a, b = got[0], want[0]
    if scale_got and scale_want:
        a, b, half_unit = a * scale_got, b * scale_want, half_unit * scale_want
    return abs(a - b) <= half_unit * (1 + 1e-9)
