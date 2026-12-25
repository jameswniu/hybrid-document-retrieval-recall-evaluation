import math

import pytest

from src.solution import bm25_scores, chunk_documents, tokenize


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
