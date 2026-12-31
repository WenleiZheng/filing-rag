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


def correct(answer: str, reference: str, question: str, tolerance: float = 0.01) -> bool:
    """Within 1% of the reference. Units are compared when either side or the question names them."""
    got, want = value(answer), value(reference)
    if got is None or want is None:
        return False
    asked = re.search(r"in (?:USD )?(thousands|millions|billions)", question, re.IGNORECASE)
    default = SCALE[asked[1].lower().rstrip("s")] if asked else None
    scale_got, scale_want = got[1] or default, want[1] or default
    a, b = got[0], want[0]
    if scale_got and scale_want:
        a, b = a * scale_got, b * scale_want
    return abs(a - b) <= tolerance * abs(b) if b else a == 0
