import sys
from typing import List, Tuple


def tokenize(text: str) -> List[str]:
    # TODO: lowercase, then return every maximal run of [a-z0-9]
    raise NotImplementedError


def chunk_documents(docs: List[Tuple[str, str]], chunk_size: int) -> List[Tuple[str, str]]:
    # TODO: split each doc's text on whitespace; cut consecutive, non-overlapping
    # windows of chunk_size words (last window may be shorter).
    # Return (doc_id, chunk_text) in global order: docs in input order, windows in order.
    # The position in the returned list is the "chunk index".
    raise NotImplementedError


def bm25_scores(query_tokens: List[str], chunk_tokens: List[List[str]]) -> List[float]:
    # TODO: BM25 with k1=1.5, b=0.75, one score per chunk.
    # idf(t) = ln(1 + (C - df + 0.5) / (df + 0.5)); C = number of chunks,
    # df = chunks containing t; dl and avgdl are counted in tokens over all chunks.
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
    # TODO: reciprocal rank fusion. Each list holds chunk indexes, best first.
    # fused score = sum over lists of 1 / (k + rank), rank starting at 1.
    # Return chunk indexes by fused score descending; ties -> lower chunk index first.
    raise NotImplementedError


def retrieve(query: str, chunks, chunk_tokens, top_k: int) -> List[str]:
    # TODO: rank all chunks by BM25 and by cosine (ties -> lower chunk index first),
    # fuse with rrf_merge, skip chunks that contain no query token,
    # return up to top_k UNIQUE doc ids in fused order.
    raise NotImplementedError


def recall_at_k(ranked_doc_ids: List[str], relevant: List[str], k: int) -> float:
    # TODO: (relevant ids found in the result) / (number of relevant ids)
    raise NotImplementedError


def main() -> None:
    # TODO: parse stdin: N, N lines "id|text", chunk size, Q,
    # Q lines "query|k" or "query|k|rel1,rel2".
    # Chunk size <= 0 -> print "ERROR: invalid chunk size" and stop.
    # Per query, one line: "ERROR: k must be positive" if k <= 0;
    # recall@k with 4 decimals if relevant ids are given;
    # otherwise the ranked doc ids joined by "," or NONE if there are none.
    raise NotImplementedError


if __name__ == "__main__":
    main()

# CUSTOMER NOTE
# (Write 5 to 8 sentences here, in comment lines, for a non-technical customer. Question: why did d1
# come before d3 for the query "password reset" in the example input with chunk size 5?
# Use what your program actually does. Plain words, no unexplained jargon. End with one thing this
# search cannot do well.)
