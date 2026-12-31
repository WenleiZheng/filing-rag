"""Draw the README figure from the committed results: python scripts/make_figures.py (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY, INK, MUTED = "#257de0", "#c4c4c4", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK})


def bars(ax, labels, values, highlight, texts, title, limit):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=[BLUE if h else GREY for h in highlight], height=0.62)
    for yi, value, text in zip(y, values, texts, strict=True):
        ax.text(value + limit * 0.015, yi, text, va="center", fontsize=10)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, limit)
    ax.set_xticks([])
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(length=0)


def main():
    test = json.loads((ROOT / "results" / "retrieval.json").read_text())["splits"]["test"]
    methods = ["bm25", "hybrid", "dense", "hybrid + routing", "hybrid + routing + rerank",
               "dense + routing + rerank", "dense + routing"]
    methods = sorted((m for m in methods if m in test), key=lambda m: test[m]["recall@5"])
    answers = [json.loads(line)
               for line in (ROOT / "results" / "answers.jsonl").read_text().splitlines()]
    settings = [("closed-book", "no pages"), ("retrieved", "retrieved pages"),
                ("labelled-pages", "the labelled pages")]
    found = {r["setting"] for r in answers}
    if found != {s for s, _ in settings}:
        raise SystemExit(f"unexpected settings: {sorted(found)}")
    counts = [(sum(r["correct"] for r in answers if r["setting"] == s),
               sum(r["setting"] == s for r in answers)) for s, _ in settings]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9),
                                      gridspec_kw={"width_ratios": [1.25, 1]})
    recall = [test[m]["recall@5"] for m in methods]
    bars(left, methods, recall, [m == "dense + routing" for m in methods],
         [f"{v:.2f}" for v in recall], "Retrieval: recall@5 on test", 0.68)
    bars(right, [name for _, name in settings], [c / n for c, n in counts],
         [s == "retrieved" for s, _ in settings], [f"{c}/{n}" for c, n in counts],
         "Numeric answers correct", 0.72)
    fig.tight_layout(w_pad=3)
    out = ROOT / "docs" / "results.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
