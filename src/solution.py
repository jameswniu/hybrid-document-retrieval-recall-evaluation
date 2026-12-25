import sys
from typing import List, Tuple, Optional


def tokenize(text: str) -> List[str]:
    # TODO: lowercase and split on non-alphanumerics
    raise NotImplementedError


def chunk_documents(docs: List[Tuple[str, str]], chunk_size: int) -> List[Tuple[str, str]]:
    # TODO: split each doc into word windows of chunk_size; keep doc_id per chunk
    raise NotImplementedError


def bm25_scores(query_tokens: List[str], chunk_tokens: List[List[str]]) -> List[float]:
    # TODO: implement BM25 (k1=1.5, b=0.75)
    raise NotImplementedError


def cosine_scores(query_tokens: List[str], chunk_tokens: List[List[str]]) -> List[float]:
    # DONE: term-frequency cosine similarity
    from collections import Counter
    import math
    qv = Counter(query_tokens)
    qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    out = []
    for toks in chunk_tokens:
        cv = Counter(toks)
        cnorm = math.sqrt(sum(v * v for v in cv.values())) or 1.0
        dot = sum(qv[t] * cv[t] for t in qv if t in cv)
        out.append(dot / (qnorm * cnorm))
    return out


def rrf_merge(rank_lists: List[List[int]], k: int = 60) -> List[int]:
    # TODO: reciprocal rank fusion over index lists
    raise NotImplementedError


def retrieve(query: str, chunks, chunk_tokens, top_k: int) -> List[str]:
    # TODO: combine bm25 + cosine via rrf_merge, return top_k doc_ids (deduplicated order kept)
    raise NotImplementedError


def recall_at_k(ranked_doc_ids: List[str], relevant: List[str], k: int) -> float:
    # TODO: fraction of relevant docs found in top-k
    raise NotImplementedError


def main() -> None:
    # TODO: parse stdin: N docs ("id|text"), chunk size, Q queries ("query|k|rel1,rel2")
    # Print recall@k with 4 decimals per query, or ranked ids if no relevant list given
    raise NotImplementedError


if __name__ == "__main__":
    main()
