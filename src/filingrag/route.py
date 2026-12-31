"""Which filings can answer a question: match the company, then the fiscal period, from the question text."""

import re

DOC_NAME = re.compile(r"^(?P<company>.+?)_(?P<year>\d{4})(?P<quarter>Q\d)?[_-](?P<type>.+)$")
# Names people use that differ from the file name.
ALIASES = {"AMERICANEXPRESS": ["amex"], "JOHNSON_JOHNSON": ["j&j", "jnj"], "PEPSICO": ["pepsi"],
           "AMCOR": ["amcor"], "CVSHEALTH": ["cvs"], "MGMRESORTS": ["mgm"], "ADOBE": ["adobe"],
           "ACTIVISIONBLIZZARD": ["activision"], "FOOTLOCKER": ["foot locker"], "BOEING": ["boeing"],
           "ULTABEAUTY": ["ulta"], "KRAFTHEINZ": ["kraft"], "AMD": ["amd"], "COCACOLA": ["coca cola"]}


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse(doc: str) -> tuple[str, int, str | None]:
    m = DOC_NAME.match(doc)
    if not m:
        return doc, 0, None
    return m["company"], int(m["year"]), m["quarter"]


def years_in(question: str) -> set[int]:
    full = {int(y) for y in re.findall(r"(?<!\d)(20[12]\d)(?!\d)", question)}
    short = {2000 + int(y) for y in re.findall(r"\bFY ?(\d\d)(?!\d)", question)}
    return full | short


def candidates(question: str, docs: list[str]) -> list[str]:
    """Filings of the named company for the named period. Falls back to a wider set rather than to nothing."""
    q_squashed, q_lower = squash(question), question.lower()
    companies = {parse(d)[0] for d in docs}
    named = {
        c for c in companies
        if squash(c) in q_squashed or any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", q_lower)
                                          for a in ALIASES.get(c.upper(), []))
    }
    pool = [d for d in docs if not named or parse(d)[0] in named]
    years = years_in(question)
    if not years:
        return pool
    latest = max(years)
    quarter = re.search(r"\b(Q[1-4])\b", question)
    exact = [d for d in pool if parse(d)[1] == latest and (not quarter or parse(d)[2] in (quarter[1], None))]
    # A later annual report restates earlier years, so it can also answer.
    return exact or [d for d in pool if parse(d)[1] >= latest] or pool
