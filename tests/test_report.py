from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from evalwatch import RunResult, Score, ScoreReport, TestCase, build_report
from evalwatch.cli import main
from evalwatch.runner import CaseResult
from evalwatch.scorers import CaseScores

EXAMPLES = Path(__file__).parent.parent / "examples"

CASES = (
    TestCase(id="a", input="How long to return?", expected="30 days", tags=("returns",)),
    TestCase(id="b", input="<script>alert(1)</script>", tags=("returns", "safety")),
)
RUN = RunResult(
    "ds",
    "2026-12-15T00:00:00+00:00",
    (
        CaseResult("a", output="30 days", latency_ms=120.0, retrieved_ids=("p1",)),
        CaseResult("b", output="<b>bold</b> & more", latency_ms=80.0),
    ),
)
CLAIMS = {
    "claims": [
        {"claim": "Returns take 30 days.", "label": "supported", "evidence": "30 days"},
        {"claim": "Shipping is free.", "label": "contradicted", "evidence": "costs $5"},
    ]
}
SCORES = ScoreReport(
    "ds",
    RUN.started_at,
    ("exact", "groundedness"),
    (
        CaseScores(
            "a",
            (Score("exact", 1.0, True, "matches"), Score("groundedness", None, None, "no ctx")),
        ),
        CaseScores(
            "b",
            (
                Score("exact", 0.0, False, "got 'x | y'"),
                Score("groundedness", 0.5, False, "1/2 claims supported", CLAIMS),
            ),
        ),
    ),
    metadata={"run": {"cases": 2, "errors": 0, "latency_p50_ms": 80.0, "latency_p95_ms": 120.0,
                      "cost_usd": 0.0123, "input_tokens": 10, "output_tokens": 5}},
)  # fmt: skip


def test_numbers_histogram_and_tags():
    report = build_report(SCORES, run=RUN, dataset=CASES)
    assert report.histogram("exact") == [1, 0, 0, 0, 1]
    assert report.histogram("groundedness") == [0, 0, 1, 0, 0]
    assert report.by_tag() == [
        ("returns", 2, {"exact": 0.5, "groundedness": 0.0}),
        ("safety", 1, {"exact": 0.0, "groundedness": 0.0}),
    ]
    assert [c.case_id for c in report.failures()] == ["b"]


def test_html_is_self_contained_and_escapes_everything():
    page = build_report(SCORES, run=RUN, dataset=CASES, title="My <run>").to_html()
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>My &lt;run&gt;</title>" in page
    assert "<script>" not in page  # the case input is shown escaped
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&lt;b&gt;bold&lt;/b&gt; &amp; more" in page
    assert "http" not in page.split("<body>")[0]  # no external CSS, fonts or scripts
    assert "latency p50 80 ms, p95 120 ms" in page
    assert "cost $0.0123" in page


def test_html_shows_claims_and_failing_cases_first():
    page = build_report(SCORES, run=RUN, dataset=CASES).to_html()
    assert "Failing cases (1)" in page
    assert page.index('id="case-b"') < page.index('id="case-a"')
    assert '<span class="tag fail">contradicted</span> Shipping is free.' in page
    assert "<q>costs $5</q>" in page


def test_html_without_run_or_dataset_still_works():
    page = build_report(SCORES).to_html()
    assert "Failing cases (1)" in page
    assert "By tag" not in page


def test_markdown_summary_tags_and_failures():
    md = build_report(SCORES, run=RUN, dataset=CASES).to_markdown()
    assert "- latency p50 80 ms, p95 120 ms" in md
    assert "| `exact` | 2 | 0 | 50% | 0.50 |" in md
    assert "| returns | 2 | 50% | 0% |" in md
    assert "| `b` | `exact` | got 'x \\| y' |" in md


def test_junit_has_a_suite_per_scorer_and_failures_and_skips():
    root = ET.fromstring(build_report(SCORES, run=RUN).to_junit())
    suites = {s.get("name"): s for s in root.iter("testsuite")}
    assert set(suites) == {"exact", "groundedness"}
    assert (suites["exact"].get("tests"), suites["exact"].get("failures")) == ("2", "1")
    assert suites["groundedness"].get("skipped") == "1"
    failing = suites["exact"].find("testcase[@name='b']")
    assert failing.find("failure").get("message") == "got 'x | y'"
    assert failing.get("time") == "0.080"


def test_cli_report_finds_the_run_file_and_writes_every_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = str(EXAMPLES / "datasets" / "support_faq.yaml")
    run_file = tmp_path / "base.json"
    main(["run", dataset, "--target", "examples.support_bot:answer", "--out", str(run_file)])
    main(["score", str(run_file), dataset, "-s", "recall@2"])
    scores = tmp_path / "base.scores.json"

    assert main(["report", str(scores), "--dataset", dataset]) == 0
    page = (tmp_path / "base.scores.html").read_text()
    assert "Items can be returned within 30 days" in page  # output read from the run file

    md, xml = tmp_path / "summary.md", tmp_path / "junit.xml"
    assert main(["report", str(scores), "--markdown", str(md), "--junit", str(xml)]) == 0
    assert "| `recall@2` |" in md.read_text()
    assert ET.parse(xml).getroot().tag == "testsuites"
    assert main(["report", str(tmp_path / "nope.scores.json")]) == 2
