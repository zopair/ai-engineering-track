"""Step 9 tests: the eval harness itself, including a deliberately failing case."""

import json

from aitrack.evals import CASES_PATH, run_evals


def test_every_case_passes_and_a_report_is_written(tmp_path):
    report = tmp_path / "report.json"
    code = run_evals(verbose=False, report_path=report)
    assert code == 0
    payload = json.loads(report.read_text())
    assert payload["summary"]["failed"] == 0
    assert payload["summary"]["total"] >= 40
    assert payload["environment"]["llm_mode"] == "offline"
    assert payload["environment"]["retriever"] == "bm25"


def test_the_suite_covers_every_category():
    cases = json.loads(CASES_PATH.read_text())
    assert len(cases["retrieval"]) >= 8
    assert len(cases["rag"]) >= 6
    assert len(cases["agent"]) >= 5
    assert len(cases["guardrails_input"]) >= 8
    assert len(cases["guardrails_output"]) >= 6
    assert len(cases["security"]) >= 2


def test_a_wrong_expectation_fails_the_run(tmp_path):
    cases = json.loads(CASES_PATH.read_text())
    cases["retrieval"] = [
        {"id": "deliberately-wrong", "query": "standard warranty period", "expect_doc": "99_nowhere", "k": 3}
    ]
    for key in ("rag", "agent", "guardrails_input", "guardrails_output", "security"):
        cases[key] = []
    broken = tmp_path / "cases.json"
    broken.write_text(json.dumps(cases))
    report = tmp_path / "report.json"
    code = run_evals(cases_path=broken, verbose=False, report_path=report)
    assert code == 1
    payload = json.loads(report.read_text())
    failed = [r for r in payload["results"] if not r["passed"]]
    assert any(r["id"] == "deliberately-wrong" for r in failed)
