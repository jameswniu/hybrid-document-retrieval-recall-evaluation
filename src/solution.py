import math
import re
import sys
from collections import Counter
from fractions import Fraction
from typing import List, Tuple

K1 = 1.5
B = 0.75


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_documents(docs: List[Tuple[str, str]], chunk_size: int) -> List[Tuple[str, str]]:
    chunks = []
    for doc_id, text in docs:
        words = text.split()
        for start in range(0, len(words), chunk_size):
            chunks.append((doc_id, " ".join(words[start:start + chunk_size])))
    return chunks


def bm25_scores(query_tokens: List[str], chunk_tokens: List[List[str]]) -> List[float]:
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
    # the one place for the tie rule, equal scores go to the lower chunk index
    return sorted(indexes, key=lambda i: (-scores[i], i))


def rrf_merge(rank_lists: List[List[int]], k: int = 60) -> List[int]:
    # exact fractions, because floats can order two equal fused scores by rounding error
    fused = {}
    for ranking in rank_lists:
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0) + Fraction(1, k + rank)
    return order_by_score(fused, fused)


def retrieve(query: str, chunks, chunk_tokens, top_k: int) -> List[str]:
    query_tokens = tokenize(query)
    every = range(len(chunks))
    by_bm25 = order_by_score(every, bm25_scores(query_tokens, chunk_tokens))
    by_cosine = order_by_score(every, cosine_scores(query_tokens, chunk_tokens))
    wanted = set(query_tokens)
    doc_ids = []
    for index in rrf_merge([by_bm25, by_cosine]):
        if len(doc_ids) >= top_k:
            break
        doc_id = chunks[index][0]
        if not wanted.isdisjoint(chunk_tokens[index]) and doc_id not in doc_ids:
            doc_ids.append(doc_id)
    return doc_ids


def recall_at_k(ranked_doc_ids: List[str], relevant: List[str], k: int) -> float:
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
# (Write 5 to 8 sentences here, in comment lines, for a non-technical customer. Question: why did d1
# come before d3 for the query "password reset" in the example input with chunk size 5?
# Use what your program actually does. Plain words, no unexplained jargon. End with one thing this
# search cannot do well.)
