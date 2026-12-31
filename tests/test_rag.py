from filingrag import answer, grade
from filingrag.data import Page, Question, split
from filingrag.evaluate import score
from filingrag.index import BM25, Retriever, chunk_pages, fuse
from filingrag.route import candidates

DOCS = ["3M_2018_10K", "3M_2022_10K", "AMERICANEXPRESS_2022_10K", "BESTBUY_2024Q2_10Q", "BESTBUY_2023_10K"]


def test_routing_narrows_to_company_and_year():
    assert candidates("What was 3M capital expenditure in FY2018?", DOCS) == ["3M_2018_10K"]
    assert candidates("Is AMEX liquid in FY22?", DOCS) == ["AMERICANEXPRESS_2022_10K"]
    assert candidates("Best Buy store count in Q2 of FY2024?", DOCS) == ["BESTBUY_2024Q2_10Q"]


def test_routing_falls_back_instead_of_returning_nothing():
    assert candidates("3M revenue in FY2020?", DOCS) == ["3M_2022_10K"]  # restated in a later report
    assert candidates("Which industry has the highest margin?", DOCS) == DOCS


def test_chunks_carry_company_and_year_and_cover_the_page():
    chunks = chunk_pages([Page("3M_2018_10K", 4, " ".join(f"w{i}" for i in range(400)))])
    assert all(c.text.startswith("3M 2018 filing. ") for c in chunks)
    assert "w0 " in chunks[0].text and chunks[-1].text.endswith("w399")


def test_bm25_prefers_the_page_with_the_rare_term():
    scores = BM25(["revenue revenue cash", "capital expenditure cash", "cash"]).scores("capital expenditure")
    assert scores.argmax() == 1


def test_rank_fusion_rewards_agreement():
    assert fuse([[1, 2, 3], [2, 3, 1]])[0] == 2


def test_lexical_search_returns_pages_without_models():
    retriever = Retriever([Page("3M_2018_10K", 0, "letter to shareholders"),
                           Page("3M_2018_10K", 1, "purchases of property plant and equipment (1,577)")],
                          use_models=False)
    assert retriever.search("3M FY2018 purchases of equipment", method="bm25")[0] == ("3M_2018_10K", 1)


def test_recall_counts_every_evidence_page():
    result = score([("a", 1), ("a", 2), ("a", 3)], frozenset({("a", 2), ("a", 9)}))
    assert result["recall@1"] == 0 and result["recall@3"] == 0.5 and result["mrr@10"] == 0.5


def test_split_shares_no_company():
    questions = [Question(str(i), c, "d", "q", "1", "k", frozenset()) for i, c in enumerate("aabcddef")]
    dev, test = split(questions)
    assert dev and test and not {q.company for q in dev} & {q.company for q in test}


def test_grading_handles_units_signs_and_tolerance():
    question = "What is capex (in USD millions)?"
    assert grade.correct("$1,577 million", "$1577.00", question)
    assert grade.correct("1.577 billion", "$1577.00", question)
    assert grade.correct("(1,577)", "$1577.00", question)
    assert not grade.correct("$1,749", "$1577.00", question)
    assert not grade.correct("NOT FOUND", "$1577.00", question)
    # close is not correct: last year's figure, or an arithmetic slip
    assert not grade.correct("12,672", "$12645.00", question)
    assert not grade.correct("101.1%", "101.5%", "ratio?")
    assert not grade.correct("1.74", "1.73", "ratio?")
    assert grade.correct("1.731", "1.73", "ratio?")
    assert grade.correct("3,215.4", "$3215.00", "amount?") and grade.correct("8.738", "$8.70", "ratio?")
    assert not grade.correct("between 3 and 5", "4", "ratio?")
    assert grade.correct("In FY2022 it was 0.4%", "0.4%", "CAGR?")
    assert grade.is_numeric("1.33") and not grade.is_numeric("Yes, by 1.1%")


def test_inputs_not_on_the_pages_are_reported():
    page = Page("d", 0, "Total current assets 9,315 Total current liabilities (3,497)")
    reply = answer.parse_reply(
        "REASONING: x\nINPUTS: 9,315; 3497; 1,234\nPAGES: [1] [7]\nANSWER: 5818", n_pages=1)
    assert reply.answer == "5818" and reply.pages == [0]
    assert answer.unsupported_inputs(reply, [page]) == ["1,234"]
