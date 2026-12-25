# Hybrid document retrieval with recall evaluation

![Python version](https://img.shields.io/badge/python-3.13-1d4ed8)
![Tests passing](https://img.shields.io/badge/tests-21%20passing-047857)
![Example files matching](https://img.shields.io/badge/example%20files-8%20of%208%20match-047857)
![Packages needed to run](https://img.shields.io/badge/packages%20needed-none-475569)

A small search program that finds the documents matching a question, then measures how many of the right ones it found.

![The search password reset. Each piece of text gets two scores, and document d1 comes first.](assets/worked-example.svg)

BM25 is a keyword score that counts rare words more. Cosine similarity measures how much a piece and the search overlap.

## Run it

```bash
python3 src/solution.py < tests/cases/worked-example.in
```

![The command and its four lines of output in a terminal](assets/demo.gif)

The input holds three short help articles and four searches, and each search prints one line:

- `d1,d3` are the documents found, best first.
- `0.5000` is recall, the share of the right documents that were found. This search came with the right answers.
- `NONE` means no document has any of the words.
- `ERROR` means the search asked for zero results.

## How it works

![The five steps are cut, score, rank, merge and answer](assets/five-steps.svg)

Merging matters when the two scores disagree. Here BM25 puts d2 first because "billing" is the rarest word. Cosine favors short pieces and puts d1 first.

![The search billing email reset. Document d1 wins because it places near the top on both scores.](assets/merged-rankings.svg)

Adding up places this way is called reciprocal rank fusion.

## Choices worth knowing

- Equal scores go to the piece that comes first in the input. Scores are compared to 12 decimals, because two equal scores can differ in the last digit after rounding.
- Every search scans every piece. That keeps the code short and suits a small document set. A larger one would count the words once and reuse the counts.
- Only exact words match, so "passcode" does not find "password". Matching by meaning would be the next step.

## Tests

```bash
pip install -r requirements.txt
pytest
```

`tests/cases` holds inputs with their exact expected output. `tests/test_solution.py` checks each function, including a BM25 score worked out by hand.

`reports/worked-example.txt` lists both scores for every piece of the example. Those are the numbers in the customer note at the end of `src/solution.py`.
