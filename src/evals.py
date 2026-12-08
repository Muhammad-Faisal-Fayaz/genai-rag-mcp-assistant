"""Evals: measure answer quality against a question set.

Day 9. Runs ``evals/eval_set.json`` end to end through ``POST /ask``
(FastAPI TestClient) and scores three things per question:

* **top-1 accuracy** — the expected chunk comes first,
* **citation validity** — every ``[n]`` marker in the answer maps
  to a citation, and every citation is actually cited,
* **refusal behaviour** — questions the documents do not cover get
  the honest refusal with empty citations, not a quoted passage.

It also reports **keyword coverage**: how many of each case's
expected keywords appear in the answer.

By default the runner builds an in-memory index from ``data/`` —
the same 6 sample chunks the live server uses — so it never touches
``data/chroma_db/``. Pass ``--live`` to run against the persisted
index instead (build it first with ``python -m src.vector_store
data/``). Exit code is 0 when every case passes, 1 otherwise, so
the runner doubles as a CI gate.

Usage:
    python -m src.evals            # in-memory index
    python -m src.evals --live     # persisted index (data/chroma_db/)
    python -m src.evals --json     # machine-readable results
    python -m src.evals --eval-set evals/golden.json
"""

from __future__ import annotations

import argparse
import json
import re
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import NO_RESULTS_ANSWER, create_app
from src.chunk import chunk_text, deduplicate_chunks
from src.config import PROJECT_ROOT
from src.ingest import load_folder
from src.llm import ExtractiveProvider
from src.retrieval import Retriever
from src.vector_store import VectorStore

EVAL_SET_PATH = PROJECT_ROOT / "evals" / "eval_set.json"


def load_eval_set(path: str | Path = EVAL_SET_PATH) -> list[dict]:
    """Load the eval set and check every case is well formed.

    A normal case needs ``question``, ``expected_top_chunk_id``,
    ``expected_source`` and ``expected_keywords``. A refusal case
    (``"expects_refusal": true``) needs none of those — it must be
    refused, not answered — so its expectations are ``null`` / ``[]``.
    """
    cases = json.loads(Path(path).read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} must be a non-empty list of cases")
    questions = set()
    for case in cases:
        if "question" not in case or not case["question"].strip():
            raise ValueError(f"eval case without a question: {case!r}")
        if case["question"] in questions:
            raise ValueError(f"duplicate question in eval set: {case['question']!r}")
        questions.add(case["question"])
        if case.get("expects_refusal"):
            continue
        for field in ("expected_top_chunk_id", "expected_source", "expected_keywords"):
            if field not in case:
                raise ValueError(f"eval case {case['question']!r} is missing {field!r}")
    return cases


def check_citations(answer: str, citations: list[dict]) -> tuple[bool, list[str]]:
    """Is the citation set honest?

    Valid means: every ``[n]`` marker in the answer maps to exactly
    one citation, and every citation is actually cited in the
    answer — no dangling markers, no unused citations. An answer
    with no markers and no citations (a refusal) is valid too.
    """
    markers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    numbers = sorted(c["number"] for c in citations)
    problems = []
    for marker in markers:
        if marker not in numbers:
            problems.append(f"marker [{marker}] has no citation")
    for number in numbers:
        if number not in markers:
            problems.append(f"citation [{number}] is never cited in the answer")
    return (not problems, problems)


def check_refusal(body: dict) -> tuple[bool, list[str]]:
    """Was an irrelevant question refused honestly?

    The answer must be the API's refusal text and the citations
    must be empty — quoting even one weak passage would be a fail.
    """
    problems = []
    if body.get("answer") != NO_RESULTS_ANSWER:
        problems.append("answer is not the honest refusal")
    if body.get("citations"):
        problems.append(f"refusal carries {len(body['citations'])} citation(s)")
    return (not problems, problems)


def score_case(client: TestClient, case: dict) -> dict:
    """Run one eval case through ``POST /ask`` and score it.

    Returns the raw answer plus one boolean per check, so the
    summary and the per-question table share the same numbers.
    """
    response = client.post("/ask", json={"question": case["question"]})
    if response.status_code != 200:
        return {
            "question": case["question"],
            "passed": False,
            "error": f"POST /ask returned {response.status_code}",
            "top1_correct": False,
            "source_correct": False,
            "keywords_found": [],
            "keywords_missing": list(case.get("expected_keywords", [])),
            "keyword_coverage": 0.0,
            "citations_valid": False,
            "citation_problems": [f"POST /ask returned {response.status_code}"],
            "refused": False,
            "refusal_ok": None,
        }

    body = response.json()
    answer = body.get("answer", "")
    citations = body.get("citations", [])
    citations_valid, citation_problems = check_citations(answer, citations)

    result: dict = {
        "question": case["question"],
        "answer": answer,
        "top_chunk_id": citations[0]["chunk_id"] if citations else None,
        "top_score": citations[0]["score"] if citations else None,
        "citations_valid": citations_valid,
        "citation_problems": citation_problems,
    }

    if case.get("expects_refusal"):
        refusal_ok, refusal_problems = check_refusal(body)
        result.update(
            {
                "expects_refusal": True,
                "refused": refusal_ok,
                "refusal_ok": refusal_ok,
                "refusal_problems": refusal_problems,
                "top1_correct": None,
                "source_correct": None,
                "keywords_found": [],
                "keywords_missing": [],
                "keyword_coverage": None,
                "passed": refusal_ok and citations_valid,
            }
        )
        return result

    answer_lower = answer.lower()
    keywords = case.get("expected_keywords", [])
    found = [k for k in keywords if k.lower() in answer_lower]
    missing = [k for k in keywords if k.lower() not in answer_lower]
    top1 = bool(citations) and citations[0]["chunk_id"] == case["expected_top_chunk_id"]
    source_ok = bool(citations) and citations[0]["source"] == case["expected_source"]
    result.update(
        {
            "expects_refusal": False,
            "expected_top_chunk_id": case["expected_top_chunk_id"],
            "top1_correct": top1,
            "source_correct": source_ok,
            "keywords_found": found,
            "keywords_missing": missing,
            "keyword_coverage": (len(found) / len(keywords)) if keywords else 1.0,
            "refused": False,
            "refusal_ok": None,
            "passed": top1 and source_ok and citations_valid and not missing,
        }
    )
    return result


def run_eval(client: TestClient, cases: list[dict]) -> list[dict]:
    """Score every case; returns one result dict per question."""
    return [score_case(client, case) for case in cases]


def summarize(results: list[dict]) -> dict:
    """Aggregate the per-question results into headline numbers."""
    answered = [r for r in results if not r.get("expects_refusal")]
    refusals = [r for r in results if r.get("expects_refusal")]
    return {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "top1_accuracy": (
            sum(1 for r in answered if r["top1_correct"]) / len(answered) if answered else None
        ),
        "top1_correct": sum(1 for r in answered if r["top1_correct"]),
        "answered": len(answered),
        "citation_validity": (
            sum(1 for r in results if r["citations_valid"]) / len(results) if results else None
        ),
        "citations_valid": sum(1 for r in results if r["citations_valid"]),
        "keyword_coverage": (
            sum(r["keyword_coverage"] for r in answered) / len(answered) if answered else None
        ),
        "refusal_pass_rate": (
            sum(1 for r in refusals if r["refusal_ok"]) / len(refusals) if refusals else None
        ),
        "refusals_passed": sum(1 for r in refusals if r["refusal_ok"]),
        "refusals": len(refusals),
    }


def format_report(results: list[dict], summary: dict) -> str:
    """A short human-readable report: one line per question, then
    the headline numbers."""
    lines = ["Eval results", "============", ""]
    for r in results:
        if r.get("expects_refusal"):
            status = "PASS" if r["passed"] else "FAIL"
            detail = "refused honestly" if r["refusal_ok"] else "; ".join(r.get("refusal_problems", []))
            lines.append(f"[{status}] {r['question']} — {detail}")
            continue
        status = "PASS" if r["passed"] else "FAIL"
        top = r["top_chunk_id"] or "—"
        score = f"{r['top_score']:.3f}" if r["top_score"] is not None else "—"
        problems = []
        if not r["top1_correct"]:
            problems.append(f"top is {top}, expected {r['expected_top_chunk_id']}")
        if r["keywords_missing"]:
            problems.append(f"missing keywords: {', '.join(r['keywords_missing'])}")
        if not r["citations_valid"]:
            problems.extend(r["citation_problems"])
        detail = "; ".join(problems) if problems else f"top {top} ({score})"
        lines.append(f"[{status}] {r['question']} — {detail}")
    lines += [
        "",
        "Summary",
        "-------",
        f"Passed: {summary['passed']}/{summary['total']}",
        f"Top-1 accuracy: {summary['top1_correct']}/{summary['answered']} "
        f"({summary['top1_accuracy']:.0%})" if summary["top1_accuracy"] is not None else "Top-1 accuracy: n/a",
        f"Citation validity: {summary['citations_valid']}/{summary['total']} "
        f"({summary['citation_validity']:.0%})" if summary["citation_validity"] is not None else "Citation validity: n/a",
        f"Keyword coverage: {summary['keyword_coverage']:.0%}" if summary["keyword_coverage"] is not None else "Keyword coverage: n/a",
        f"Refusals: {summary['refusals_passed']}/{summary['refusals']} passed"
        if summary["refusals"] else "Refusals: none in this set",
    ]
    return "\n".join(lines)


def build_in_memory_client() -> TestClient:
    """A TestClient over an in-memory index built from ``data/`` —
    the same 6 sample chunks the live server uses, without touching
    ``data/chroma_db/``."""
    chunks = []
    for doc in load_folder("data/"):
        chunks.extend(chunk_text(doc["text"], doc["source"]))
    chunks = deduplicate_chunks(chunks)
    store = VectorStore(persist_dir=None, collection_name=f"eval-{uuid.uuid4().hex[:8]}")
    store.add_chunks(chunks)
    return TestClient(create_app(retriever=Retriever(store), provider=ExtractiveProvider()))


def build_live_client() -> TestClient:
    """A TestClient over the persisted index (``data/chroma_db/``).
    Build it first with ``python -m src.vector_store data/``."""
    return TestClient(create_app(provider=ExtractiveProvider()))


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m src.evals [--live] [--json]``.

    Returns 0 when every case passes, 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.evals",
        description="Run the eval set through POST /ask and score the answers.",
    )
    parser.add_argument("--eval-set", default=str(EVAL_SET_PATH), help="Eval set JSON file")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run against the persisted index (data/chroma_db/) instead of an in-memory one",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of the report")
    args = parser.parse_args(argv)

    cases = load_eval_set(args.eval_set)
    client = build_live_client() if args.live else build_in_memory_client()
    results = run_eval(client, cases)
    summary = summarize(results)
    if args.json:
        print(json.dumps({"summary": summary, "results": results}, indent=2))
    else:
        print(format_report(results, summary))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
