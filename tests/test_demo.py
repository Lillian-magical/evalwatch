"""The demo's published numbers must be what the code produces today."""

from __future__ import annotations

import json
from pathlib import Path

from evalwatch import CallableTarget, compare, load_dataset, run, score
from evalwatch.scorers import Contains, RecallAtK, ReciprocalRank
from examples.demo import helpbot

DEMO = Path(__file__).parent.parent / "examples" / "demo"


def test_published_demo_results_are_reproducible():
    dataset = load_dataset(DEMO / "golden.yaml")
    scorers = [RecallAtK(3), ReciprocalRank(), Contains(mode="any")]
    reports = [
        score(run(dataset, CallableTarget(fn), concurrency=1), dataset, scorers)
        for fn in (helpbot.answer, helpbot.answer_pr)
    ]
    fresh = compare(*reports).as_dict()
    published = json.loads((DEMO / "results" / "comparison.json").read_text())
    keys = ("scorer", "paired", "baseline_pass_rate", "candidate_pass_rate", "p_value", "status")
    assert [{k: s[k] for k in keys} for s in fresh["scorers"]] == [
        {k: s[k] for k in keys} for s in published["scorers"]
    ]
    assert fresh["passed"] is published["passed"] is False
