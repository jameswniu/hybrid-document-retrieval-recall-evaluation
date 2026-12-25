import math
import subprocess
import sys
from pathlib import Path

import pytest

from src.solution import (
    bm25_scores, chunk_documents, recall_at_k, retrieve, rrf_merge, tokenize,
)


def test_tokenize_lowercases_and_splits_on_everything_else():
    assert tokenize("Login fails? Re-try") == ["login", "fails", "re", "try"]
    assert tokenize("?! ...") == []


def test_chunks_keep_doc_id_and_global_order():
    docs = [("d1", "a b  c d e"), ("d2", ""), ("d3", "f")]
    assert chunk_documents(docs, 2) == [
        ("d1", "a b"), ("d1", "c d"), ("d1", "e"), ("d3", "f"),
    ]


def test_bm25_matches_hand_calculation():
    # 2 chunks of 2 and 4 words, so avgdl = 3. "a" is in 1 of them.
    # idf = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln 2
    # denominator = 1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 3) = 1 + 1.5 * 0.75 = 2.125
    # score = ln 2 * 1 * 2.5 / 2.125
    scores = bm25_scores(["a"], [["a", "b"], ["c", "c", "c", "c"]])
    assert scores[0] == pytest.approx(math.log(2) * 2.5 / 2.125)


def test_bm25_counts_a_repeated_query_word_twice():
    chunks = [["a", "b"], ["c"]]
    once = bm25_scores(["a"], chunks)[0]
    assert bm25_scores(["a", "a"], chunks)[0] == pytest.approx(2 * once)


def test_bm25_scores_zero_without_a_query_word():
    assert bm25_scores(["a"], [["a"], ["b"]])[1] == 0.0
    assert bm25_scores(["a"], [[], []]) == [0.0, 0.0]
    assert bm25_scores(["a"], []) == []


def search(query, docs, top_k, chunk_size=10):
    chunks = chunk_documents(docs, chunk_size)
    return retrieve(query, chunks, [tokenize(text) for _, text in chunks], top_k)


def test_fusion_adds_reciprocal_ranks():
    # 2 is second and first, 0 is first and third, 1 is third and second
    assert rrf_merge([[0, 2, 1], [2, 1, 0]]) == [2, 0, 1]


def test_fusion_ties_go_to_the_lower_chunk_index():
    assert rrf_merge([[1, 0], [0, 1]]) == [0, 1]


def test_fusion_ties_hold_when_the_ranks_differ():
    # 1/72 + 1/88 and 1/66 + 1/99 are both 5/198, but differ in the last digit as floats
    first = list(range(2, 41))
    second = list(first)
    first.insert(5, 1)    # chunk 1 is rank 6 here and rank 39 in the second list
    first.insert(11, 0)   # chunk 0 is rank 12 here and rank 28 in the second list
    second.insert(27, 0)
    second.insert(38, 1)
    assert (first.index(0), second.index(0), first.index(1), second.index(1)) == (11, 27, 5, 38)
    merged = rrf_merge([first, second])
    assert merged.index(0) < merged.index(1)


def test_equal_chunks_are_returned_in_input_order():
    assert search("a", [("d2", "a b"), ("d1", "a b")], 2) == ["d2", "d1"]


def test_a_document_never_appears_twice_and_may_give_fewer_than_k():
    assert search("a", [("d1", "a a a a"), ("d2", "a b")], 5, chunk_size=2) == ["d1", "d2"]


def test_chunks_without_a_query_word_are_skipped():
    assert search("a", [("d1", "x y"), ("d2", "a")], 5) == ["d2"]
    assert search("zzz", [("d1", "x y")], 5) == []


def test_top_k_limits_the_result():
    assert search("a", [("d1", "a"), ("d2", "a")], 1) == ["d1"]


def test_recall_counts_relevant_ids_in_the_first_k():
    assert recall_at_k(["d1", "d2"], ["d2", "d3"], 2) == 0.5
    assert recall_at_k(["d1", "d2"], ["d2"], 1) == 0.0
    assert recall_at_k([], ["d1"], 3) == 0.0


ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "case", sorted((ROOT / "tests" / "cases").glob("*.in")), ids=lambda path: path.stem
)
def test_program_output_matches_case(case):
    result = subprocess.run(
        [sys.executable, "src/solution.py"],
        cwd=ROOT, input=case.read_bytes(), capture_output=True, check=True,
    )
    assert result.stdout == case.with_suffix(".out").read_bytes()
