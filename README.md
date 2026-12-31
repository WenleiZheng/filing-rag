# filing-rag: question answering over SEC filings, with each stage measured

![ci](https://github.com/WenleiZheng/filing-rag/actions/workflows/ci.yml/badge.svg)

Retrieval-augmented generation over 84 annual and quarterly reports (46,477 chunks), answering with page
citations. The point of the project is to find out **which stage fails**, using
[FinanceBench](https://github.com/patronus-ai/financebench): 150 questions whose answers and evidence pages were
labelled by people.

![Recall at 5 by retrieval method, and numeric answers correct with no pages, retrieved pages and labelled pages](docs/results.png)

## In 30 seconds

| | |
|---|---|
| **Problem** | A RAG system gives a wrong number. Was it the search or the model? |
| **Approach** | Measure each stage separately against pages and answers labelled by people (FinanceBench, 84 filings). |
| **Finding** | Picking the right filing first lifts recall@5 from 0.40 to 0.56. Even with the right pages the model gets only 16 of 35. |
| **Limit** | 35 numeric test questions, one local model, one run. |

## Results

**Retrieval**, share of labelled evidence pages found in the top 5 pages:

| method | dev (58 q) | test (92 q) |
|---|---|---|
| BM25 | 0.21 | 0.14 |
| dense (bge-small) | 0.49 | 0.40 |
| hybrid (rank fusion) | 0.35 | 0.30 |
| BM25 + routing | 0.35 | 0.24 |
| **dense + routing** | **0.55** | **0.56** |
| hybrid + routing | 0.44 | 0.44 |
| hybrid + routing + cross-encoder rerank | 0.47 | 0.49 |
| dense + routing + cross-encoder rerank | 0.50 | 0.53 |

**Answering**, the 35 test questions whose reference answer is a single number, with a local 7B model
(Qwen2.5, 4-bit):

| what the model is given | correct | said "not found" |
|---|---|---|
| no pages | 1/35 | 23 |
| top 5 retrieved pages | 14/35 | 6 |
| the labelled evidence pages | 16/35 | 0 |

What this says:

- **Choosing the filing matters most.** Reading the company and fiscal period from the question and searching only
  that filing raises dense recall@5 from 0.40 to 0.56.
- **Hybrid search and reranking did not help here.** BM25 is weak on these questions, which are long instructions
  ("assume you are an analyst... using the balance sheet") that share few words with the statements, and fusing it
  with dense results pulls them down. Reranking on top of dense shows no gain (95% interval of the difference in
  recall@5: -0.10 to +0.04).
- **Generation is as large a bottleneck as retrieval.** Even with the right pages the model gets only 16 of 35, on
  line selection and arithmetic. With retrieved pages it gets 12 of 19 when all evidence was found and 2 of 16 when
  it was not.

## How it works

```mermaid
flowchart LR
    Q[question] --> R[route: company and period] --> S[search chunks of those filings] --> P[top 5 pages]
    P --> M[model: inputs, pages, answer] --> C[code: are the inputs on the pages?]
    G[labelled evidence pages] -.-> E[recall@k, MRR]
    P -.-> E
```

- **Pages are the unit.** Text is split into 180-word chunks inside a page, each prefixed with company and year
  (table pages often omit both). A page scores as its best chunk, and citations point to PDF pages.
- **Routing** is string and date matching with a short alias list, so it is easy to test. It keeps an evidence
  filing for 99% of test questions.
- **Input check.** The model lists the figures it copied; code looks for each on the pages it was given. Answers
  that passed were right 13 times out of 24, flagged ones 1 out of 5: passing says the figures exist, not that the
  right line was chosen.

## Run

```bash
./scripts/download.sh                 # questions, labels and 84 PDFs (about 170 MB) from FinanceBench
pip install -e ".[models]"            # the answering model needs Apple Silicon (MLX)
filing-rag eval-retrieval             # first run builds the index, about 10 minutes on an M3
filing-rag eval-answers --split test  # resumes if interrupted
filing-rag ask "What is the FY2018 capital expenditure amount (in USD millions) for 3M?"
```

```
1,577
  cited: 3M_2018_10K, PDF page 39
```

Tests need no models or data: `pip install -e . pytest ruff && ruff check . && pytest -q`.

## Evaluation protocol

Dev and test share no company. The retrieval method used for answering was the one with the best dev recall@5,
and the answering run on test was made once. The "dense + routing + rerank" row was added after the first
retrieval run had shown test numbers. Every model reply is committed in [results/](results/).

## Limitations

- Small: 35 numeric test questions, one run, one model. The other 57 test questions have free-text answers and are
  not graded.
- Routing rules and aliases were written knowing the 84 file names, so they are specific to this collection.
- Grading requires the reference's value at its own precision and ignores the sign of a number. It was tightened
  after the run: an earlier 1% tolerance counted wrong answers as right, including last year's figure.
- Pages are cut at 5,000 characters in the prompt, which includes a few labelled pages.
- The input check flags correct figures that the model rescaled (thousands to dollars) and computed constants.
- Text extraction loses table layout, which likely explains some of the wrong-line answers; this was not tested.
- Some replies loop until the length limit and are counted as wrong.

## Data

FinanceBench (Islam et al., 2023) is downloaded from its own repository and not redistributed here.
