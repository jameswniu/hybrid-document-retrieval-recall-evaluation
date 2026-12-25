# Hybrid document retrieval with recall evaluation

A small search program that finds the documents matching a question, then measures how many of the right ones it found.

It reads documents and queries from standard input and prints one line per query. It needs Python 3 and nothing else.

## Run it

```bash
python3 src/solution.py < tests/cases/worked-example.in
```

The input is three short help articles and four queries. The output is one line for each query:

```
d1,d3
0.5000
NONE
ERROR: k must be positive
```

## How it works

1. Cut each document into pieces of a fixed number of words.
2. Give every piece two scores for the query. BM25 is a keyword score that counts rare words more. Cosine similarity measures how much the words of the piece and the query overlap.
3. Rank the pieces by each score, then merge the two rankings. This is reciprocal rank fusion, where a piece earns more points the higher it places in each ranking.
4. Walk down the merged list, skip pieces with none of the query's words, and keep each document once until there are k of them.
5. If the query came with the right answers, print recall at k, the share of them that were found.

## Choices worth knowing

- Equal scores go to the piece that comes first in the input. Scores are compared to 12 decimals, because two equal scores can differ in the last digit after rounding.
- Every query scans every piece. That keeps the code short and suits a small document set. A larger one would count the words once and reuse the counts.
- Only exact words match, so "passcode" does not find "password". Matching by meaning, for example with embeddings, would be the next step.

## Tests

```bash
pip install -r requirements.txt
pytest
```

`tests/cases` holds inputs with their exact expected output. `tests/test_solution.py` checks each function, including a BM25 score worked out by hand.

`reports/worked-example.txt` lists both scores for every piece of the example. Those are the numbers in the customer note at the end of `src/solution.py`.
