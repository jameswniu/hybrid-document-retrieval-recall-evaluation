<p align="center">
  <img src="assets/hero.svg" width="100%" alt="Which document answers the search? A search for password reset finds d1 first and d3 second.">
</p>

<h1 align="center">Hybrid document retrieval with recall evaluation</h1>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13-1d4ed8?labelColor=0f172a" alt="Python 3.13">
  <img src="https://img.shields.io/badge/tests-21%20passing-047857?labelColor=0f172a" alt="21 tests passing">
  <img src="https://img.shields.io/badge/example%20files-8%20of%208%20match-047857?labelColor=0f172a" alt="8 of 8 example files match">
  <img src="https://img.shields.io/badge/packages%20to%20run-none-475569?labelColor=0f172a" alt="No packages needed to run">
</p>

<p align="center">
  <b>A small search program that finds the documents matching a question,<br>then measures how many of the right ones it found.</b>
</p>

![One search worked out in five steps, which are cut, match, rank, merge and answer](assets/search.gif)

BM25 is a keyword score that counts rare words more, so it likes d2 for "billing". Cosine similarity measures how much a piece and the search overlap, so it likes short pieces, and the first of those is in d1. Adding up their places settles it.

## Quick start

```bash
python3 src/solution.py < tests/cases/worked-example.in
```

![The command and its four lines of output in a terminal](assets/terminal.gif)

The input holds three short help articles and four searches. Each search prints one line.

| Printed | What it means |
|---|---|
| `d1,d3` | The documents found, best first |
| `0.5000` | Recall, so half of the right documents were found |
| `NONE` | No document has any of the words |
| `ERROR` | The search asked for fewer than one result |

## Why two scores

![The search password reset, with a BM25 bar and a cosine bar for each piece](assets/two-scores.svg)

BM25 has no top value and cosine stops at 1, so adding the two scores would not be fair. The program ranks the pieces by each score and adds up the places. This is called reciprocal rank fusion.

## Choices and limits

- Equal scores go to the piece that comes first in the input. Scores are compared to 12 decimals, because two equal scores can differ in the last digit after rounding.
- Every search scans every piece. That keeps the code short and suits a small document set. A larger one would count the words once and reuse the counts.
- Only exact words match, so "passcode" does not find "password". Matching by meaning would be the next step.

## Check the results

```bash
pip install -r requirements.txt
pytest
```

`tests/cases` holds inputs with their exact expected output. `tests/test_solution.py` checks each function, including a BM25 score worked out by hand.

`reports/test-run.txt` is the last full test run. `reports/worked-example.txt` lists both scores behind the search "password reset", which are the numbers in the customer note at the end of `src/solution.py`.
