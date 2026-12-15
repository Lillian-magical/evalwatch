from __future__ import annotations

from typing import Any

import pytest

from evalwatch import Groundedness, LexicalGroundedness, RunResult, TestCase, load_scores, score
from evalwatch.groundedness import (
    CLAIMS_SCHEMA,
    EXTRACT_SYSTEM,
    VERDICTS_SCHEMA,
    VERIFY_SYSTEM,
)
from evalwatch.llm import Completion, ModelError
from evalwatch.runner import CaseResult

POLICY = [
    "Items can be returned within 30 days of delivery for a full refund.",
    "Refunds are issued to the original payment method within 5 business days.",
]


class FakeModel:
    """Answers the extract call with ``claims`` and the verify call with ``verdicts``."""

    name = "fake:grounded"

    def __init__(self, claims: list[str], verdicts: list[dict[str, Any]] | None = None):
        self.claims = claims
        self.verdicts = verdicts or []
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str, schema: Any) -> Completion:
        self.calls.append((system, prompt))
        if system == EXTRACT_SYSTEM:
            assert schema == CLAIMS_SCHEMA
            return Completion({"claims": self.claims}, "m", 40, 10)
        assert system == VERIFY_SYSTEM and schema == VERDICTS_SCHEMA
        return Completion({"verdicts": self.verdicts}, "m", 120, 60)


def v(label: str, evidence: str = "", passage: int = 0) -> dict[str, Any]:
    return {"reasoning": "r", "label": label, "evidence": evidence, "passage": passage}


def case(**kw: Any) -> TestCase:
    return TestCase(**{"id": "c1", "input": "How do returns work?", **kw})


def result(output: str = "answer", context: tuple[str, ...] = tuple(POLICY)) -> CaseResult:
    return CaseResult(case_id="c1", output=output, retrieved_context=context)


def test_all_claims_supported_passes():
    model = FakeModel(
        ["Returns are accepted within 30 days.", "Refunds go to the original payment method."],
        [
            v("supported", "returned within 30 days of delivery", 1),
            v("supported", "issued to the original payment method", 2),
        ],
    )
    s = Groundedness(model)(case(), result())
    assert (s.value, s.passed) == (1.0, True)
    assert s.reason == "2/2 claims supported"
    assert s.details["supported"] == 2


def test_contradicted_and_missing_claims_are_named():
    model = FakeModel(
        ["Returns are accepted within 60 days.", "Shipping is free.", "Refunds go to the card."],
        [
            v("contradicted", "within 30 days of delivery", 1),
            v("not_mentioned"),
            v("supported", "original payment method", 2),
        ],
    )
    s = Groundedness(model)(case(), result())
    assert s.value == pytest.approx(1 / 3)
    assert s.passed is False
    assert "1/3 claims supported" in s.reason
    assert "contradicted: 'Returns are accepted within 60 days.'" in s.reason
    assert "not in context: 'Shipping is free.'" in s.reason
    assert (s.details["contradicted"], s.details["not_mentioned"]) == (1, 1)


def test_supported_without_a_real_quote_is_downgraded():
    model = FakeModel(
        ["Returns are free.", "The window is 30 days."],
        [
            v("supported", "returns are always free", 1),  # not in passage 1
            v("supported", "Returned  WITHIN 30 days", 1),  # case and spacing differ: fine
        ],
    )
    s = Groundedness(model)(case(), result())
    assert s.value == 0.5
    first, second = s.details["claims"]
    assert (first["label"], first["downgraded"]) == ("not_mentioned", True)
    assert (second["label"], second["downgraded"]) == ("supported", False)


def test_quote_must_be_in_the_cited_passage_when_one_is_cited():
    model = FakeModel(["x"], [v("supported", "original payment method", 1)])  # it's in 2
    assert Groundedness(model)(case(), result()).value == 0.0
    model = FakeModel(["x"], [v("supported", "original payment method", 0)])  # any passage
    assert Groundedness(model)(case(), result()).value == 1.0


def test_curly_quotes_in_evidence_still_match():
    context = ("The store\u2019s policy covers returns.",)
    model = FakeModel(["x"], [v("supported", "The store's policy", 1)])
    assert Groundedness(model)(case(), result(context=context)).value == 1.0


def test_quotes_shortened_with_an_ellipsis_count_when_the_pieces_are_in_order():
    context = ("We ship to Canada, the United Kingdom, Egypt and Saudi Arabia.",)
    for evidence, expected in [
        ("We ship to ... Egypt", 1.0),
        ("We ship to \u2026 Saudi Arabia", 1.0),
        ("Egypt ... We ship to", 0.0),  # wrong order
        ("We ship to ... Japan", 0.0),  # a piece that isn't there
    ]:
        model = FakeModel(["x"], [v("supported", evidence, 1)])
        assert Groundedness(model)(case(), result(context=context)).value == expected, evidence


def test_one_word_evidence_is_not_evidence():
    model = FakeModel(["x"], [v("supported", "days", 0)])
    assert Groundedness(model)(case(), result()).value == 0.0


def test_evidence_quoted_with_escapes_still_matches():
    context = ("Orders <$75 ship for $6 & arrive in 3-6 days.",)
    model = FakeModel(["x"], [v("supported", "Orders &lt;$75 ship for $6 &amp; arrive", 1)])
    assert Groundedness(model)(case(), result(context=context)).value == 1.0


def test_no_claims_is_skipped_not_perfect():
    s = Groundedness(FakeModel([]))(case(), result("Sorry, I can't help with that."))
    assert s.skipped
    assert s.reason == "answer makes no factual claims"


def test_no_context_and_empty_answer_are_skipped_without_model_calls():
    model = FakeModel(["x"])
    assert Groundedness(model)(case(), result(context=())).reason == (
        "no retrieved_context to check against"
    )
    assert Groundedness(model)(case(), result("  ")).reason == "empty answer"
    assert model.calls == []


def test_reference_source_uses_the_case_context():
    model = FakeModel(["x"], [v("supported", "gold passage", 1)])
    g = Groundedness(model, source="reference")
    s = g(case(context=("A gold passage.",)), result(context=()))
    assert s.value == 1.0
    assert "A gold passage." in model.calls[1][1]


def test_verifier_count_mismatch_is_a_judge_error():
    g = Groundedness(FakeModel(["a", "b"], [v("supported", "x", 1)]))
    s = g(case(), result())
    assert s.skipped
    assert "1 verdicts for 2 claims" in s.reason
    assert g.usage.errors == 1


def test_model_error_is_skipped():
    class Broken:
        name = "fake:broken"

        def complete(self, *a):
            raise ModelError("rate limited")

    s = Groundedness(Broken())(case(), result())
    assert s.skipped and "judge error: rate limited" in s.reason


def test_prompts_carry_question_answer_numbered_passages_and_claims():
    model = FakeModel(["Returns take 30 days."], [v("supported", "30 days", 1)])
    Groundedness(model)(case(), result("You have 30 days."))
    extract_prompt, verify_prompt = model.calls[0][1], model.calls[1][1]
    assert "<question>\nHow do returns work?\n</question>" in extract_prompt
    assert "<answer>\nYou have 30 days.\n</answer>" in extract_prompt
    assert f'<passage number="2">\n{POLICY[1]}\n</passage>' in verify_prompt
    assert "1. Returns take 30 days." in verify_prompt


def test_usage_counts_both_calls():
    g = Groundedness(FakeModel(["x"], [v("supported", "30 days", 1)]))
    g(case(), result())
    assert (g.usage.calls, g.usage.input_tokens, g.usage.output_tokens) == (2, 160, 70)


def test_details_survive_save_and_load(tmp_path):
    model = FakeModel(["x"], [v("supported", "30 days", 1)])
    run = RunResult("ds", "t0", (result(),))
    report = score(run, [case()], [Groundedness(model)])
    loaded = load_scores(report.save(tmp_path / "s.json"))
    assert loaded.cases[0]["groundedness"].details["claims"][0]["claim"] == "x"


def test_invalid_source():
    with pytest.raises(ValueError, match="source"):
        Groundedness(FakeModel([]), source="web")
    with pytest.raises(ValueError, match="source"):
        LexicalGroundedness(source="web")


# --- lexical baseline -----------------------------------------------------------------------


def test_lexical_full_overlap_passes():
    s = LexicalGroundedness()(case(), result("Items can be returned within 30 days."))
    assert s.value == 1.0 and s.passed


def test_lexical_flags_unsupported_sentence_and_numbers_must_match():
    s = LexicalGroundedness()(
        case(), result("Items can be returned within 30 days. Shipping to Mars costs 99 dollars.")
    )
    assert s.passed is False
    assert "weakest sentence" in s.reason and "Mars" in s.reason


def test_lexical_cannot_see_negation_which_is_documented():
    # The known blind spot: every content word is in the context.
    s = LexicalGroundedness()(case(), result("Items cannot be returned within 30 days."))
    assert s.value > 0.8


def test_lexical_skips_without_context_or_content():
    assert LexicalGroundedness()(case(), result(context=())).skipped
    assert LexicalGroundedness()(case(), result("Yes, it is.")).skipped


def test_lexical_variants_have_distinct_names():
    assert LexicalGroundedness().name == "lexical-groundedness"
    assert LexicalGroundedness(source="reference").name == "lexical-groundedness:reference"
