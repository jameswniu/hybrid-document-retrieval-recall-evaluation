"""Take one rule out of a copy of the program at a time and count the tests that notice.

Run from the repo folder with python3 tests/break_it.py. A rule that no test notices prints 0.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# the rule in plain words, the code that keeps it, and the code that breaks it
RULES = [
    ("Rare words count more", "idf = math.log(1 + (total - df[t] + 0.5) / (df[t] + 0.5))", "idf = 1.0"),
    ("Long pieces count less", "B = 0.75", "B = 0.0"),
    ("Places start at 1", "enumerate(ranking, start=1)", "enumerate(ranking, start=0)"),
    ("Ties go to the earlier piece", "(-round(scores[i], 12), i)", "(-round(scores[i], 12), -i)"),
    ("Tiny rounding errors are ignored", "-round(scores[i], 12)", "-scores[i]"),
    ("Pieces with no match are skipped", "if bm25[index] > 0 and doc_id", "if doc_id"),
    ("Each document is listed once", "if bm25[index] > 0 and doc_id not in doc_ids", "if bm25[index] > 0"),
    ("Recall stops at the first k", "top = ranked_doc_ids[:k]", "top = ranked_doc_ids"),
    ("Asking for less than 1 result is an error", "if k <= 0:", "if False:"),
]


def failures(source: str) -> tuple[int, int]:
    """Run the tests against this version of the program and return (failed, total)."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        skip = shutil.ignore_patterns("__pycache__")
        shutil.copytree(REPO / "src", copy / "src", ignore=skip)
        shutil.copytree(REPO / "tests", copy / "tests", ignore=skip)
        shutil.copy(REPO / "pytest.ini", copy)
        (copy / "src" / "solution.py").write_text(source)
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        # options such as -x or -k from the caller would cut a run short
        env = {**os.environ, "PYTEST_ADDOPTS": ""}
        output = subprocess.run(command, cwd=copy, env=env, capture_output=True, text=True, timeout=120).stdout
    counts = {word: int(number) for number, word in re.findall(r"(\d+) (passed|failed)", output)}
    if not counts or "error" in output.splitlines()[-1]:
        sys.exit("the tests did not run\n" + output)
    return counts.get("failed", 0), sum(counts.values())


def main() -> None:
    source = (REPO / "src" / "solution.py").read_text()
    failed, total = failures(source)
    if failed:
        sys.exit(f"{failed} of {total} tests fail before anything is broken")
    print(f"All {total} tests pass on the program as it is. Then one rule is taken out at a time.\n")
    print("Tests that fail  Rule taken out")
    caught = 0
    for rule, keeps, breaks in RULES:
        if source.count(keeps) != 1:
            sys.exit(f"the code for this rule was not found once: {rule}")
        failed, ran = failures(source.replace(keeps, breaks))
        if ran != total:
            sys.exit(f"only {ran} of {total} tests ran with this rule taken out: {rule}")
        caught += failed > 0
        print(f"{failed:>2} of {total}         {rule}")
    print(f"\n{caught} of {len(RULES)} rules are protected by at least one test.")
    if caught < len(RULES):
        sys.exit("a rule that shows 0 above has no test")


if __name__ == "__main__":
    main()
