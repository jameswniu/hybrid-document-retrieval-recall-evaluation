from src.solution import chunk_documents, tokenize


def test_tokenize_lowercases_and_splits_on_everything_else():
    assert tokenize("Login fails? Re-try") == ["login", "fails", "re", "try"]
    assert tokenize("?! ...") == []


def test_chunks_keep_doc_id_and_global_order():
    docs = [("d1", "a b  c d e"), ("d2", ""), ("d3", "f")]
    assert chunk_documents(docs, 2) == [
        ("d1", "a b"), ("d1", "c d"), ("d1", "e"), ("d3", "f"),
    ]
