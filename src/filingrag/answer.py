"""Answer from retrieved pages with citations, and check in code that the numbers used are on those pages."""

import re
from dataclasses import dataclass

from .data import Page

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
PAGE_CHARS = 5000

SYSTEM = """You answer questions about company filings.
Use only the pages you are given. If they do not contain what is needed, write ANSWER: NOT FOUND.
Reply in exactly this form:
REASONING: at most four short sentences, showing any arithmetic
INPUTS: the figures you copied from the pages, separated by semicolons, without words
PAGES: the page tags you used, for example [1] [3]
ANSWER: the final answer only; one number with its unit if a number is asked for"""

CLOSED_BOOK = """You answer questions about company filings from memory.
If you do not know, write ANSWER: NOT FOUND.
Reply in exactly this form:
REASONING: at most four short sentences
ANSWER: the final answer only; one number with its unit if a number is asked for"""

NUMBER = re.compile(r"\(?-?\$?\s?\d[\d,]*(?:\.\d+)?\)?")


@dataclass(frozen=True)
class Reply:
    answer: str
    inputs: list
    pages: list  # indices into the pages that were given, zero-based
    raw: str


def prompt(question: str, pages: list[Page]) -> str:
    blocks = [f"[{i}] {p.doc.replace('_', ' ')}, page {p.page + 1}\n{p.text[:PAGE_CHARS]}"
              for i, p in enumerate(pages, 1)]
    return "\n\n".join(blocks + [f"Question: {question}"])


def field(raw: str, name: str) -> str:
    m = re.search(rf"^\W*{name}\W*:\**(.*)$", raw, re.MULTILINE | re.IGNORECASE)
    return m[1].strip() if m else ""


def parse_reply(raw: str, n_pages: int) -> Reply:
    inputs = [x.strip() for x in field(raw, "INPUTS").split(";") if NUMBER.search(x)]
    cited = [int(x) - 1 for x in re.findall(r"\[(\d+)\]", field(raw, "PAGES"))]
    return Reply(field(raw, "ANSWER"), inputs, [i for i in cited if 0 <= i < n_pages], raw)


def numbers(text: str) -> list[float]:
    """Magnitudes of the numbers in a text. Signs are dropped: filings write negatives in parentheses."""
    return [float(re.sub(r"[^\d.]", "", m).rstrip(".")) for m in NUMBER.findall(text)]


def unsupported_inputs(reply: Reply, pages: list[Page]) -> list[str]:
    """Inputs the model says it copied that appear on none of the given pages."""
    present = {n for p in pages for n in numbers(p.text[:PAGE_CHARS])}
    return [x for x in reply.inputs if not any(n in present for n in numbers(x))]


class LocalModel:
    def __init__(self, name: str = MODEL):
        from mlx_lm import load

        self.model, self.tokenizer = load(name)

    def complete(self, system: str, user: str) -> str:
        from mlx_lm import generate

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return generate(self.model, self.tokenizer, prompt=text, max_tokens=350, verbose=False)
