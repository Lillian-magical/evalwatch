from __future__ import annotations

import json
import threading
from types import SimpleNamespace as NS
from typing import Any

import pytest

from evalwatch.llm import AnthropicModel, CachedModel, Completion, ModelError, OpenAIModel

SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string"}},
    "required": ["verdict"],
    "additionalProperties": False,
}


class FakeAnthropic:
    def __init__(self, text: str = '{"verdict": "pass"}', stop_reason: str = "end_turn"):
        self.calls: list[dict[str, Any]] = []
        self.text = text
        self.stop_reason = stop_reason
        self.messages = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return NS(
            stop_reason=self.stop_reason,
            content=[NS(type="thinking", thinking=""), NS(type="text", text=self.text)],
            usage=NS(input_tokens=120, output_tokens=15),
        )


class FakeOpenAI:
    def __init__(self, content: str = '{"verdict": "fail"}', finish: str = "stop", refusal=None):
        self.calls: list[dict[str, Any]] = []
        self.content = content
        self.finish = finish
        self.refusal = refusal
        self.chat = NS(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        message = NS(content=self.content, refusal=self.refusal)
        return NS(
            model="gpt-test-2026",
            choices=[NS(message=message, finish_reason=self.finish)],
            usage=NS(prompt_tokens=90, completion_tokens=7),
        )


class CountingModel:
    name = "fake:counting"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, prompt: str, schema: Any) -> Completion:
        self.calls += 1
        return Completion({"verdict": "pass", "n": self.calls}, "fake", 10, 2)


# --- Anthropic ------------------------------------------------------------------------------


def test_anthropic_sends_structured_output_request_and_reads_text_blocks():
    client = FakeAnthropic()
    model = AnthropicModel("claude-test", effort="low", client=client)
    out = model.complete("be strict", "grade this", SCHEMA)

    assert out == Completion({"verdict": "pass"}, "claude-test", 120, 15)
    call = client.calls[0]
    assert call["model"] == "claude-test"
    assert call["system"] == "be strict"
    assert call["messages"] == [{"role": "user", "content": "grade this"}]
    assert call["output_config"] == {
        "format": {"type": "json_schema", "schema": SCHEMA},
        "effort": "low",
    }
    assert model.name == "anthropic:claude-test@low"


def test_anthropic_omits_effort_by_default():
    client = FakeAnthropic()
    AnthropicModel("claude-test", client=client).complete("s", "p", SCHEMA)
    assert "effort" not in client.calls[0]["output_config"]


@pytest.mark.parametrize(
    ("stop_reason", "message"), [("refusal", "declined"), ("max_tokens", "max_tokens")]
)
def test_anthropic_stop_reasons_raise(stop_reason, message):
    model = AnthropicModel("claude-test", client=FakeAnthropic(stop_reason=stop_reason))
    with pytest.raises(ModelError, match=message):
        model.complete("s", "p", SCHEMA)


def test_anthropic_invalid_json_raises():
    model = AnthropicModel("claude-test", client=FakeAnthropic(text="Sure! It passes."))
    with pytest.raises(ModelError, match="valid JSON"):
        model.complete("s", "p", SCHEMA)


def test_json_that_is_not_an_object_raises():
    model = AnthropicModel("claude-test", client=FakeAnthropic(text="[1, 2]"))
    with pytest.raises(ModelError, match="expected an object"):
        model.complete("s", "p", SCHEMA)


# --- OpenAI ---------------------------------------------------------------------------------


def test_openai_sends_strict_json_schema_and_reads_usage():
    client = FakeOpenAI()
    model = OpenAIModel("gpt-test", max_tokens=300, client=client)
    out = model.complete("be strict", "grade this", SCHEMA)

    assert out == Completion({"verdict": "fail"}, "gpt-test", 90, 7)
    call = client.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "be strict"}
    assert call["response_format"]["json_schema"]["strict"] is True
    assert call["response_format"]["json_schema"]["schema"] == SCHEMA
    assert call["max_completion_tokens"] == 300


def test_openai_name_includes_base_url_so_local_models_get_their_own_cache():
    model = OpenAIModel("llama", base_url="http://localhost:11434/v1", client=FakeOpenAI())
    assert model.name == "openai:llama@http://localhost:11434/v1"


def test_openai_refusal_and_truncation_raise():
    with pytest.raises(ModelError, match="declined"):
        OpenAIModel("m", client=FakeOpenAI(refusal="no")).complete("s", "p", SCHEMA)
    with pytest.raises(ModelError, match="ran out of tokens"):
        OpenAIModel("m", client=FakeOpenAI(finish="length")).complete("s", "p", SCHEMA)


# --- cache ----------------------------------------------------------------------------------


def test_cache_returns_stored_reply_without_calling_model(tmp_path):
    inner = CountingModel()
    model = CachedModel(inner, tmp_path / "c.sqlite")

    first = model.complete("s", "p", SCHEMA)
    second = model.complete("s", "p", SCHEMA)

    assert inner.calls == 1
    assert first.cached is False
    assert second.cached is True
    assert second.data == first.data
    assert (second.input_tokens, second.output_tokens) == (10, 2)
    assert (model.hits, model.misses) == (1, 1)


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "c.sqlite"
    CachedModel(CountingModel(), path).complete("s", "p", SCHEMA)
    inner = CountingModel()
    assert CachedModel(inner, path).complete("s", "p", SCHEMA).cached
    assert inner.calls == 0


@pytest.mark.parametrize(
    "change",
    [
        ("other system", "p", SCHEMA),
        ("s", "other prompt", SCHEMA),
        ("s", "p", {**SCHEMA, "required": []}),
    ],
)
def test_any_change_to_the_request_is_a_miss(tmp_path, change):
    inner = CountingModel()
    model = CachedModel(inner, tmp_path / "c.sqlite")
    model.complete("s", "p", SCHEMA)
    model.complete(*change)
    assert inner.calls == 2


def test_different_models_never_share_entries(tmp_path):
    path = tmp_path / "c.sqlite"
    a, b = CountingModel(), CountingModel()
    b.name = "fake:other"
    CachedModel(a, path).complete("s", "p", SCHEMA)
    CachedModel(b, path).complete("s", "p", SCHEMA)
    assert b.calls == 1


def test_errors_are_not_cached(tmp_path):
    class Flaky:
        name = "fake:flaky"
        calls = 0

        def complete(self, system, prompt, schema):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise ModelError("boom")
            return Completion({"verdict": "pass"}, "fake")

    model = CachedModel(Flaky(), tmp_path / "c.sqlite")
    with pytest.raises(ModelError):
        model.complete("s", "p", SCHEMA)
    assert model.complete("s", "p", SCHEMA).data == {"verdict": "pass"}


def test_cache_is_safe_across_threads(tmp_path):
    model = CachedModel(CountingModel(), tmp_path / "c.sqlite")
    prompts = [f"p{i % 5}" for i in range(40)]
    threads = [threading.Thread(target=model.complete, args=("s", p, SCHEMA)) for p in prompts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with_cache = [model.complete("s", f"p{i}", SCHEMA) for i in range(5)]
    assert all(c.cached for c in with_cache)
    assert json.loads(json.dumps(with_cache[0].data))["verdict"] == "pass"


def test_openai_compatible_local_server_needs_no_key(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = OpenAIModel("local", base_url="http://127.0.0.1:8080/v1")
    assert model.client.api_key == "not-needed"
