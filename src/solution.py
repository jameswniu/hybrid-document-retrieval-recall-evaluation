import math
import re
import sys
from collections import Counter
from typing import List, Tuple

# BM25 settings: K1 limits how much a repeated word adds, B sets how much chunk length matters
K1 = 1.5
B = 0.75


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_documents(docs: List[Tuple[str, str]], chunk_size: int) -> List[Tuple[str, str]]:
    # pieces of chunk_size words in input order, each with its document id
    chunks = []
    for doc_id, text in docs:
        words = text.split()
        for start in range(0, len(words), chunk_size):
            chunks.append((doc_id, " ".join(words[start:start + chunk_size])))
    return chunks


def bm25_scores(query_tokens: List[str], chunk_tokens: List[List[str]]) -> List[float]:
    # keyword score per chunk: rare query words count more, long chunks count less
    if not chunk_tokens:
        return []
    total = len(chunk_tokens)
    avgdl = sum(len(toks) for toks in chunk_tokens) / total
    # set() makes a chunk count once per word, however often the word repeats in it
    df = Counter(t for toks in chunk_tokens for t in set(toks))
    scores = []
    for toks in chunk_tokens:
        counts = Counter(toks)
        score = 0.0
        for t in query_tokens:
            f = counts[t]
            # skipping absent words also avoids dividing by avgdl when no chunk has any token
            if f:
                idf = math.log(1 + (total - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * len(toks) / avgdl))
        scores.append(score)
    return scores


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


def order_by_score(indexes, scores) -> List[int]:
    # best score first, ties go to the lower chunk index
    # rounding to 12 decimals keeps two equal scores equal when their last digit differs
    return sorted(indexes, key=lambda i: (-round(scores[i], 12), i))


def rrf_merge(rank_lists: List[List[int]], k: int = 60) -> List[int]:
    # each ranking gives a chunk 1 / (k + its place), and the sums decide the order
    fused = {}
    for ranking in rank_lists:
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1 / (k + rank)
    return order_by_score(fused.keys(), fused)


def retrieve(query: str, chunks, chunk_tokens, top_k: int) -> List[str]:
    # up to top_k document ids, best first
    query_tokens = tokenize(query)
    bm25 = bm25_scores(query_tokens, chunk_tokens)
    cosine = cosine_scores(query_tokens, chunk_tokens)
    all_chunks = range(len(chunks))
    fused = rrf_merge([order_by_score(all_chunks, bm25), order_by_score(all_chunks, cosine)])
    doc_ids = []
    for index in fused:
        if len(doc_ids) >= top_k:
            break
        doc_id = chunks[index][0]
        # a BM25 score of 0 means the chunk has none of the query words
        if bm25[index] > 0 and doc_id not in doc_ids:
            doc_ids.append(doc_id)
    return doc_ids


def recall_at_k(ranked_doc_ids: List[str], relevant: List[str], k: int) -> float:
    # share of the relevant ids found in the first k results
    top = ranked_doc_ids[:k]
    return sum(1 for doc_id in relevant if doc_id in top) / len(relevant)


def main() -> None:
    lines = iter(sys.stdin.read().split("\n"))
    docs = []
    for _ in range(int(next(lines))):
        doc_id, text = next(lines).split("|", 1)
        docs.append((doc_id.strip(), text.strip()))
    chunk_size = int(next(lines))
    if chunk_size <= 0:
        print("ERROR: invalid chunk size")
        return
    chunks = chunk_documents(docs, chunk_size)
    chunk_tokens = [tokenize(text) for _, text in chunks]
    for _ in range(int(next(lines))):
        fields = next(lines).split("|")
        query, k = fields[0], int(fields[1])
        if k <= 0:
            print("ERROR: k must be positive")
            continue
        third = fields[2] if len(fields) > 2 else ""
        relevant = [r.strip() for r in third.split(",") if r.strip()]
        ranked = retrieve(query, chunks, chunk_tokens, k)
        if relevant:
            print(f"{recall_at_k(ranked, relevant, k):.4f}")
        else:
            print(",".join(ranked) or "NONE")


if __name__ == "__main__":
    main()

# CUSTOMER NOTE
# d1 came first because one part of it contains both of your words, "password" and "reset", while
# d3 contains only "password".
# The program cuts each document into pieces of five words and scores every piece against your search.
# The best piece of d1 is "Reset your password from the", and the best piece of d3 is "Login fails?
# Check the password".
# The first score gives credit for each of your words found in a piece, with more credit for words
# that are rare across all the pieces, and here d1 got 2.05 and d3 got 1.03.
# The second score measures how much a piece overlaps with your search, from 0 for nothing in common
# to 1 for the same words, and here d1 got 0.63 and d3 got 0.32.
# The program then combines the two rankings, and because d1 was ahead in both, it is listed first.
# One thing this search cannot do well is understand meaning, because it only looks for the exact
# words you type, so a search for "forgot my passcode" finds nothing here even though d1 has the answer.
