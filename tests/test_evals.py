"""Day 9 — tests for the eval runner's scoring logic.

These test the scoring functions in ``src.evals`` with small
hand-built fixtures — no embedding model, no index, no HTTP call.
End-to-end coverage (the runner over the real sample documents)
lives in the eval run itself; see ``docs/EVALS.md``.
"""

import pytest

from src.api import NO_RESULTS_ANSWER
from src.evals import (
    check_citations,
    check_refusal,
    load_eval_set,
    score_case,
    summarize,
)


class FakeResponse:
    """A minimal stand-in for a ``POST /ask`` response."""

    def __init__(self, status_code: int, body: dict | None = None):
        self.status_code = status_code
        self._body = body or {}

    def json(self) -> dict:
        return self._body


class FakeClient:
    """A TestClient stand-in that always returns the same body."""

    def __init__(self, body: dict, status_code: int = 200):
        self.body = body
        self.status_code = status_code
        self.last_json = None

    def post(self, path: str, json: dict | None = None) -> FakeResponse:
        assert path == "/ask"
        self.last_json = json
        return FakeResponse(self.status_code, self.body)


# --- check_citations -------------------------------------------------


def test_check_citations_valid_when_markers_match_citations():
    valid, problems = check_citations(
        "RAG grounds a model [1]. MCP connects tools [2].",
        [
            {"number": 1, "chunk_id": "a::chunk-0"},
            {"number": 2, "chunk_id": "a::chunk-1"},
        ],
    )
    assert valid
    assert problems == []


def test_check_citations_valid_for_refusal_with_no_markers_or_citations():
    valid, problems = check_citations(NO_RESULTS_ANSWER, [])
    assert valid
    assert problems == []


def test_check_citations_flags_marker_without_citation():
    valid, problems = check_citations(
        "Quoted [1] and invented [9].",
        [{"number": 1, "chunk_id": "a::chunk-0"}],
    )
    assert not valid
    assert problems == ["marker [9] has no citation"]


def test_check_citations_flags_citation_never_cited():
    valid, problems = check_citations(
        "Only the first passage is quoted [1].",
        [
            {"number": 1, "chunk_id": "a::chunk-0"},
            {"number": 2, "chunk_id": "a::chunk-1"},
        ],
    )
    assert not valid
    assert problems == ["citation [2] is never cited in the answer"]


def test_check_citations_flags_both_directions_at_once():
    valid, problems = check_citations(
        "Quoted [3].",
        [{"number": 1, "chunk_id": "a::chunk-0"}],
    )
    assert not valid
    assert "marker [3] has no citation" in problems
    assert "citation [1] is never cited in the answer" in problems


# --- check_refusal ---------------------------------------------------


def test_check_refusal_passes_for_honest_refusal():
    valid, problems = check_refusal({"answer": NO_RESULTS_ANSWER, "citations": []})
    assert valid
    assert problems == []


def test_check_refusal_fails_when_answer_is_not_the_refusal():
    valid, problems = check_refusal(
        {"answer": "Paris is the capital of France. [1]", "citations": []}
    )
    assert not valid
    assert problems == ["answer is not the honest refusal"]


def test_check_refusal_fails_when_citations_are_attached():
    valid, problems = check_refusal(
        {
            "answer": NO_RESULTS_ANSWER,
            "citations": [{"number": 1, "chunk_id": "a::chunk-0"}],
        }
    )
    assert not valid
    assert problems == ["refusal carries 1 citation(s)"]


# --- score_case ------------------------------------------------------


def _answered_body() -> dict:
    return {
        "question": "What is RAG?",
        "answer": "Retrieval-Augmented Generation grounds a model [1]. It retrieves passages [2].",
        "citations": [
            {"number": 1, "chunk_id": "sample.md::chunk-0", "source": "sample.md", "score": 0.74},
            {"number": 2, "chunk_id": "sample.md::chunk-1", "source": "sample.md", "score": 0.51},
        ],
        "provider": "extractive",
    }


def _case(**overrides) -> dict:
    case = {
        "question": "What is RAG?",
        "expected_top_chunk_id": "sample.md::chunk-0",
        "expected_source": "sample.md",
        "expected_keywords": ["retrieval-augmented generation", "grounds"],
    }
    case.update(overrides)
    return case


def test_score_case_passes_when_everything_matches():
    result = score_case(FakeClient(_answered_body()), _case())
    assert result["passed"]
    assert result["top1_correct"]
    assert result["source_correct"]
    assert result["keywords_found"] == ["retrieval-augmented generation", "grounds"]
    assert result["keywords_missing"] == []
    assert result["keyword_coverage"] == 1.0
    assert result["citations_valid"]
    assert result["refusal_ok"] is None


def test_score_case_fails_when_top_chunk_is_wrong():
    body = _answered_body()
    body["citations"][0]["chunk_id"] = "sample.md::chunk-2"
    result = score_case(FakeClient(body), _case())
    assert not result["passed"]
    assert not result["top1_correct"]
    assert result["source_correct"]  # source still right
    assert result["citations_valid"]


def test_score_case_fails_when_a_keyword_is_missing():
    result = score_case(
        FakeClient(_answered_body()),
        _case(expected_keywords=["retrieval-augmented generation", "chromadb"]),
    )
    assert not result["passed"]
    assert result["top1_correct"]
    assert result["keywords_missing"] == ["chromadb"]
    assert result["keyword_coverage"] == 0.5


def test_score_case_fails_when_citations_are_invalid():
    body = _answered_body()
    body["answer"] = "Retrieval-Augmented Generation grounds a model [1]. Also [9]."
    result = score_case(FakeClient(body), _case())
    assert not result["passed"]
    assert not result["citations_valid"]
    assert "marker [9] has no citation" in result["citation_problems"]


def test_score_case_refusal_case_passes_on_honest_refusal():
    client = FakeClient({"answer": NO_RESULTS_ANSWER, "citations": []})
    result = score_case(client, _case(expects_refusal=True))
    assert result["passed"]
    assert result["refused"]
    assert result["refusal_ok"]
    assert result["top1_correct"] is None  # no top-1 for a refusal


def test_score_case_refusal_case_fails_when_it_answers():
    result = score_case(FakeClient(_answered_body()), _case(expects_refusal=True))
    assert not result["passed"]
    assert not result["refusal_ok"]


def test_score_case_reports_http_errors_without_crashing():
    result = score_case(FakeClient({}, status_code=500), _case())
    assert not result["passed"]
    assert result["error"] == "POST /ask returned 500"


# --- summarize -------------------------------------------------------


def test_summarize_aggregates_headline_numbers():
    results = [
        {
            "passed": True,
            "expects_refusal": False,
            "top1_correct": True,
            "citations_valid": True,
            "keyword_coverage": 1.0,
            "refusal_ok": None,
        },
        {
            "passed": False,
            "expects_refusal": False,
            "top1_correct": False,
            "citations_valid": True,
            "keyword_coverage": 0.5,
            "refusal_ok": None,
        },
        {
            "passed": True,
            "expects_refusal": True,
            "top1_correct": None,
            "citations_valid": True,
            "keyword_coverage": None,
            "refusal_ok": True,
        },
    ]
    summary = summarize(results)
    assert summary["total"] == 3
    assert summary["passed"] == 2
    assert summary["top1_accuracy"] == 0.5
    assert summary["top1_correct"] == 1
    assert summary["answered"] == 2
    assert summary["citation_validity"] == 1.0
    assert summary["keyword_coverage"] == 0.75
    assert summary["refusal_pass_rate"] == 1.0
    assert summary["refusals"] == 1


def test_summarize_handles_a_set_with_no_refusals():
    summary = summarize(
        [
            {
                "passed": True,
                "expects_refusal": False,
                "top1_correct": True,
                "citations_valid": True,
                "keyword_coverage": 1.0,
                "refusal_ok": None,
            }
        ]
    )
    assert summary["refusal_pass_rate"] is None
    assert summary["refusals"] == 0


# --- load_eval_set ---------------------------------------------------


def test_load_eval_set_accepts_the_shipped_set(tmp_path):
    cases = load_eval_set()
    assert len(cases) == 12
    assert cases[-1]["expects_refusal"] is True


def test_load_eval_set_rejects_duplicate_questions(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        '[{"question": "Same?", "expected_top_chunk_id": "a", '
        '"expected_source": "a", "expected_keywords": []}, '
        '{"question": "Same?", "expected_top_chunk_id": "a", '
        '"expected_source": "a", "expected_keywords": []}]'
    )
    with pytest.raises(ValueError, match="duplicate question"):
        load_eval_set(path)


def test_load_eval_set_rejects_a_case_missing_its_expectations(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('[{"question": "What?", "expected_source": "a"}]')
    with pytest.raises(ValueError, match="missing 'expected_top_chunk_id'"):
        load_eval_set(path)


def test_load_eval_set_rejects_an_empty_list(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="non-empty list"):
        load_eval_set(path)
