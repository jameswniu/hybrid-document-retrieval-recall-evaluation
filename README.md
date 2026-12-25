<p align="center">
  <img src="assets/hero.svg" width="100%" alt="Which document answers the search? A search for password reset finds d1 first and d3 second.">
</p>

<h1 align="center">Hybrid document retrieval with recall evaluation</h1>

<p align="center">
  <a href="https://github.com/jameswniu/hybrid-document-retrieval-recall-evaluation/actions/workflows/checks.yml"><img src="https://github.com/jameswniu/hybrid-document-retrieval-recall-evaluation/actions/workflows/checks.yml/badge.svg?branch=main" alt="The checks run on every push"></a>
  <img src="https://img.shields.io/badge/tests-22%20passing-047857?labelColor=0f172a" alt="22 tests passing">
  <img src="https://img.shields.io/badge/example%20files-8%20of%208%20match-047857?labelColor=0f172a" alt="8 of 8 example files match">
  <img src="https://img.shields.io/badge/rules%20protected-9%20of%209-047857?labelColor=0f172a" alt="9 of 9 rules are protected by a test">
  <img src="https://img.shields.io/badge/python-3.13-1d4ed8?labelColor=0f172a" alt="Python 3.13">
  <img src="https://img.shields.io/badge/packages%20to%20run-none-475569?labelColor=0f172a" alt="No packages needed to run">
  <img src="https://img.shields.io/badge/license-all%20rights%20reserved-475569?labelColor=0f172a" alt="All rights reserved">
</p>

<p align="center">
  <b>A small search program that finds the documents matching a question,<br>then measures how many of the right ones it found.</b>
</p>

<p align="center"><code>cut -> match -> rank -> merge -> answer</code></p>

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

## What the tests protect

![Nine rules, each with the number of tests that fail when it is taken out](assets/rules.svg)

A script takes one rule out of a copy of the program at a time and runs the tests again. Every missing rule is caught.

| What the program promises | Evidence | Without that rule |
|---|---|---|
| A search that matches nothing says so | [The example file](tests/cases/worked-example.in) prints `NONE` | "refund policy" lists all three documents |
| No document is listed twice | [The example file](tests/cases/worked-example.in) prints `d1,d3` | "password reset" prints `d1,d1` |
| Equal scores always come out in the same order | `test_rounding_error_does_not_break_a_tie` | A rounding error in the last digit picks the winner |
| The keyword score follows its formula | `test_bm25_matches_hand_calculation` | A score worked out by hand stops matching |

```bash
pip install -r requirements.txt
pytest
python3 tests/break_it.py
```

## How the code fits together

```mermaid
%%{init: {'theme': 'base', 'flowchart': {'curve': 'linear', 'padding': 16, 'nodeSpacing': 40, 'rankSpacing': 40, 'wrappingWidth': 280, 'subGraphTitleMargin': {'top': 0, 'bottom': 0}}, 'themeVariables': {'lineColor': '#475569', 'textColor': '#f8fafc', 'primaryColor': '#0f172a', 'primaryTextColor': '#f8fafc', 'primaryBorderColor': '#475569', 'clusterBkg': 'transparent', 'clusterBorder': 'transparent', 'fontSize': '16px'}}}%%
flowchart TB
    subgraph R1 [" "]
        direction LR
        A["main<br/>reads the input"] --> B["chunk_documents<br/>cuts the text"] --> C["tokenize<br/>keeps words and digits"]
    end
    subgraph R2 [" "]
        direction LR
        D["bm25_scores, cosine_scores<br/>score each piece twice"] --> E["order_by_score, rrf_merge<br/>rank, then merge"] --> F["retrieve, recall_at_k<br/>list and measure"]
    end
    R1 --> R2
    style R1 fill:none,stroke-width:0px
    style R2 fill:none,stroke-width:0px
    style A fill:#0f172a,color:#f8fafc,stroke:#475569,stroke-width:2px
    style B fill:#0f172a,color:#f8fafc,stroke:#475569,stroke-width:2px
    style C fill:#0f172a,color:#f8fafc,stroke:#475569,stroke-width:2px
    style D fill:#0f172a,color:#f8fafc,stroke:#1d4ed8,stroke-width:3px
    style E fill:#0f172a,color:#f8fafc,stroke:#1d4ed8,stroke-width:3px
    style F fill:#0f172a,color:#f8fafc,stroke:#047857,stroke-width:3px
```

| Open | To see |
|---|---|
| [`src/solution.py`](src/solution.py) | The whole program, with a note to a customer at the end |
| [`tests/cases`](tests/cases) | Eight inputs, each with the exact output it must print |
| [`tests/test_solution.py`](tests/test_solution.py) | Tests for every step, one with a score worked out by hand |
| [`tests/break_it.py`](tests/break_it.py) | The script that takes the rules out |
| [`reports`](reports) | The last test run, the rule check, and the scores behind "password reset" |

## Tradeoffs and limits

- Equal scores go to the piece that comes first in the input. Scores are compared to 12 decimals, because two equal scores can differ in the last digit after rounding.
- Every search scans every piece. That keeps the code short and suits a small document set. A larger one would count the words once and reuse the counts.
- Only exact words match, so "passcode" does not find "password". Matching by meaning would be the next step.

## License

The starter code and the exercise belong to their authors. The rest is all rights reserved, as [LICENSE](LICENSE) says.
