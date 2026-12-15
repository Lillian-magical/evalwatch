"""Model adapters for scorers that call an LLM (judges, groundedness checks).

evalwatch talks to a model through one small interface, :class:`ChatModel`: send a system
prompt and a user prompt, get back JSON that matches a schema. Two adapters ship with it,
each an optional extra so the core install stays light:

* :class:`AnthropicModel` — ``pip install 'evalwatch-ci[anthropic]'``
* :class:`OpenAIModel` — ``pip install 'evalwatch-ci[openai]'``; also works with any
  OpenAI-compatible server (vLLM, Ollama, LiteLLM) through ``base_url``

Keys come from the providers' usual environment variables (``ANTHROPIC_API_KEY``,
``OPENAI_API_KEY``); evalwatch never reads or stores them itself.

Wrap any model in :class:`CachedModel` so re-scoring the same run costs nothing::

    judge_model = CachedModel(AnthropicModel("claude-sonnet-5-5"))

Anything with a ``name`` and a ``complete(system, prompt, schema)`` method works, which is
also how tests use a fake model without a network call.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

__all__ = [
    "AnthropicModel",
    "CachedModel",
    "ChatModel",
    "Completion",
    "ModelError",
    "OpenAIModel",
    "ask",
]


#: Bumped when the cache layout or key changes, so old entries are never misread.
CACHE_VERSION = 1


class ModelError(RuntimeError):
    """The model call failed or returned something that is not the requested JSON.

    ``completion`` is set when the model did answer but the answer was unusable, so the
    tokens it cost can still be counted.
    """

    def __init__(self, message: str, *, completion: Completion | None = None) -> None:
        super().__init__(message)
        self.completion = completion


Check = Callable[[dict[str, Any]], None]
"""Validates a reply's data; raises ModelError when the reply is unusable."""


def ask(
    model: ChatModel,
    system: str,
    prompt: str,
    schema: Mapping[str, Any],
    *,
    sample: int = 0,
    check: Check | None = None,
) -> Completion:
    """Call ``model`` the way scorers should: any failure becomes a ModelError.

    SDK errors (network, rate limits, server errors) and exceptions from custom models are
    wrapped, so a scorer can record a skipped case instead of crashing the whole run. A
    reply that fails ``check`` raises ModelError and, with a CachedModel, is not stored.
    """
    try:
        if isinstance(model, CachedModel):
            return model.complete(system, prompt, schema, sample=sample, check=check)
        completion = model.complete(system, prompt, schema)
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(f"{type(exc).__name__}: {exc}") from exc
    _check(check, completion)
    return completion


def _check(check: Check | None, completion: Completion) -> None:
    if check is None:
        return
    try:
        check(completion.data)
    except ModelError as exc:
        raise ModelError(str(exc), completion=completion) from None


@dataclass(frozen=True)
class Completion:
    """A model's reply, parsed as JSON, with the usage needed for cost tracking."""

    data: dict[str, Any]
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached: bool = False


class ChatModel(Protocol):
    #: Identifies the provider and model, e.g. ``"anthropic:claude-sonnet-5-5"``. It is part
    #: of the cache key, so two models must never share a name.
    name: str

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Completion: ...


def _parse_json(text: str, model: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise ModelError(f"{model} did not return valid JSON: {text[:200]!r}") from None
    if not isinstance(data, dict):
        raise ModelError(f"{model} returned JSON {type(data).__name__}, expected an object")
    return data


class AnthropicModel:
    """Claude through the official ``anthropic`` SDK, with structured JSON output.

    ``effort`` (``"low"`` … ``"max"``) is passed through as ``output_config.effort``; leave
    it ``None`` for the model's default. Pass ``client`` to reuse a configured
    ``anthropic.Anthropic`` instance.

    No server-side fallback model is configured on purpose: a judge that silently switches
    models mid-run would make its scores incomparable. A refusal is raised as
    :class:`ModelError` instead.
    """

    def __init__(
        self,
        model: str,
        *,
        max_tokens: int = 4096,
        effort: str | None = None,
        client: Any = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.name = f"anthropic:{model}" + (f"@{effort}" if effort else "")
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise ImportError(
                    "AnthropicModel needs the anthropic package: "
                    "pip install 'evalwatch-ci[anthropic]'"
                ) from None
            client = anthropic.Anthropic()
        self.client = client

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Completion:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": dict(schema)}}
        if self.effort:
            output_config["effort"] = self.effort
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
        )
        if response.stop_reason == "refusal":
            raise ModelError(f"{self.model} declined to answer (stop_reason=refusal)")
        if response.stop_reason == "max_tokens":
            raise ModelError(f"{self.model} hit max_tokens={self.max_tokens}; raise it")
        text = "".join(b.text for b in response.content if b.type == "text")
        usage = response.usage
        return Completion(
            data=_parse_json(text, self.model),
            model=self.model,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
        )


class OpenAIModel:
    """OpenAI, or any OpenAI-compatible server, through the official ``openai`` SDK.

    Uses Chat Completions with a strict JSON Schema ``response_format``, which most
    compatible servers (llama.cpp, Ollama, vLLM, LiteLLM) also accept. Point ``base_url``
    at one to judge with a free local model; no API key is needed then.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        max_tokens: int | None = None,
        client: Any = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"openai:{model}" + (f"@{base_url}" if base_url else "")
        if client is None:
            try:
                import openai
            except ImportError:
                raise ImportError(
                    "OpenAIModel needs the openai package: pip install 'evalwatch-ci[openai]'"
                ) from None
            if base_url:
                # Local servers (llama.cpp, Ollama, vLLM) need no key, but the SDK insists
                # on one: use the real key if set, else a placeholder the server ignores.
                key = os.environ.get("OPENAI_API_KEY") or "not-needed"
                client = openai.OpenAI(base_url=base_url, api_key=key)
            else:
                client = openai.OpenAI()
        self.client = client

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Completion:
        kwargs: dict[str, Any] = {}
        if self.max_tokens is not None:
            kwargs["max_completion_tokens"] = self.max_tokens
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "evalwatch_result", "schema": dict(schema), "strict": True},
            },
            **kwargs,
        )
        choice = response.choices[0]
        refusal = getattr(choice.message, "refusal", None)
        if refusal:
            raise ModelError(f"{self.model} declined to answer: {refusal}")
        if choice.finish_reason == "length":
            raise ModelError(f"{self.model} ran out of tokens before finishing its answer")
        usage = response.usage
        return Completion(
            data=_parse_json(choice.message.content or "", self.model),
            model=self.model,  # the requested name, so pricing tables match it
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )


class CachedModel:
    """Remembers replies on disk so the same question is never paid for twice.

    The key is a SHA-256 of the model name, system prompt, user prompt and schema, so
    changing any of them (a rubric edit, a new judge model) is a cache miss. Replies are
    stored in a small SQLite file, ``.evalwatch/cache.sqlite`` by default; delete it to
    start over. Cached completions come back with ``cached=True``.

    The cache assumes a fixed reply per question. That is the point for re-scoring a saved
    run, but it hides the judge's own randomness: to measure self-consistency, pass
    ``samples`` to the judge, which adds the sample number to the key.
    """

    def __init__(self, model: ChatModel, path: str | Path = ".evalwatch/cache.sqlite") -> None:
        self.model = model
        self.name = model.name
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS completions ("
                "key TEXT PRIMARY KEY, model TEXT NOT NULL, reply TEXT NOT NULL)"
            )
        self.hits = 0
        self.misses = 0

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def key(self, system: str, prompt: str, schema: Mapping[str, Any], *, sample: int = 0) -> str:
        request = {
            "v": CACHE_VERSION,
            "model": self.model.name,
            "system": system,
            "prompt": prompt,
            "schema": schema,
        }
        if sample:
            request["sample"] = sample  # sample 0 shares its entry with a plain call
        payload = json.dumps(request, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(
        self,
        system: str,
        prompt: str,
        schema: Mapping[str, Any],
        *,
        sample: int = 0,
        check: Check | None = None,
    ) -> Completion:
        """Return the stored reply, or call the model and store it.

        ``sample`` gives repeated questions their own entries, so asking a judge three
        times gets three independent replies the first time and the same three afterwards.
        A reply that fails ``check`` is never stored, and a stored one that fails it is
        asked again, so one malformed answer is not replayed forever.
        """
        key = self.key(system, prompt, schema, sample=sample)
        with self._lock, self._connect() as db:
            row = db.execute("SELECT reply FROM completions WHERE key = ?", (key,)).fetchone()
        if row is not None:
            stored = json.loads(row[0])
            cached = Completion(
                data=stored["data"],
                model=stored["model"],
                input_tokens=stored.get("input_tokens"),
                output_tokens=stored.get("output_tokens"),
                cached=True,
            )
            try:
                _check(check, cached)
            except ModelError:
                pass  # stored before validation existed, or the check changed: ask again
            else:
                with self._lock:
                    self.hits += 1
                return cached
        completion = self.model.complete(system, prompt, schema)
        _check(check, completion)
        reply = json.dumps(
            {
                "data": completion.data,
                "model": completion.model,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
            },
            ensure_ascii=False,
        )
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO completions (key, model, reply) VALUES (?, ?, ?)",
                (key, self.model.name, reply),
            )
            self.misses += 1
        return completion
