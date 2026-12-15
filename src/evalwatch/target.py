"""Targets: the system under test.

A target takes a test case's ``input`` and returns a :class:`Response`. Two adapters cover
most setups:

* a Python callable, for apps you can import;
* an HTTP endpoint, for apps that run as a service.

A callable may return a plain string, a :class:`Response`, or a mapping with the same
field names (``output``, ``model``, ``input_tokens``, ``output_tokens``, ``retrieved_ids``,
``retrieved_context``, ``metadata``). Usage reported as ``usage: {input_tokens, output_tokens}``
or OpenAI-style ``usage: {prompt_tokens, completion_tokens}`` is understood too.
"""

from __future__ import annotations

import importlib
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "CallableTarget",
    "HttpTarget",
    "Response",
    "Target",
    "TargetError",
    "load_callable",
    "to_response",
]


class TargetError(RuntimeError):
    """Raised when a target cannot be loaded or returns something unusable."""


@dataclass(frozen=True)
class Response:
    """What the system under test produced for one input."""

    output: Any
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    retrieved_ids: tuple[str, ...] = ()
    retrieved_context: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class Target(Protocol):
    def __call__(self, input: Any) -> Response: ...


class CallableTarget:
    """Wraps a Python function: ``fn(input) -> str | Response | mapping``."""

    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self.fn = fn

    def __call__(self, input: Any) -> Response:
        return to_response(self.fn(input))


class HttpTarget:
    """POSTs ``{"input": <case input>}`` as JSON and reads a JSON response.

    The response body is read with the same rules as a callable's mapping return value.
    Non-2xx responses and invalid JSON raise :class:`TargetError`.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
        input_key: str = "input",
    ) -> None:
        if not url.startswith(("http://", "https://")):
            raise TargetError(f"url must start with http:// or https://, got {url!r}")
        self.url = url
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.timeout = timeout
        self.input_key = input_key

    def __call__(self, input: Any) -> Response:
        body = json.dumps({self.input_key: input}).encode("utf-8")
        request = urllib.request.Request(self.url, data=body, headers=self.headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise TargetError(f"HTTP {exc.code} from {self.url}") from None
        except urllib.error.URLError as exc:
            raise TargetError(f"could not reach {self.url}: {exc.reason}") from None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            raise TargetError(f"response from {self.url} is not valid JSON") from None
        return to_response(payload)


def load_callable(spec: str) -> Callable[[Any], Any]:
    """Import ``"package.module:function"``."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise TargetError(f"expected 'module:function', got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise TargetError(f"could not import {module_name!r}: {exc}") from None
    obj: Any = module
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise TargetError(f"{module_name!r} has no attribute {attr!r}") from None
    if not callable(obj):
        raise TargetError(f"{spec!r} is not callable")
    return obj  # type: ignore[no-any-return]


def to_response(value: Any) -> Response:
    """Normalise whatever a target returned into a :class:`Response`."""
    if isinstance(value, Response):
        return value
    if isinstance(value, str):
        return Response(output=value)
    if not isinstance(value, Mapping):
        raise TargetError(
            f"target returned {type(value).__name__}; return a string, a Response, or a mapping"
        )
    if "output" not in value:
        raise TargetError("target returned a mapping without an 'output' key")

    raw_usage = value.get("usage")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    input_tokens = _first_int(value, usage, "input_tokens", "prompt_tokens")
    output_tokens = _first_int(value, usage, "output_tokens", "completion_tokens")
    return Response(
        output=value["output"],
        model=value.get("model"),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        retrieved_ids=tuple(str(x) for x in value.get("retrieved_ids") or ()),
        retrieved_context=tuple(str(x) for x in value.get("retrieved_context") or ()),
        metadata=dict(value.get("metadata") or {}),
    )


def _first_int(top: Mapping[str, Any], usage: Mapping[str, Any], *keys: str) -> int | None:
    for source in (top, usage):
        for key in keys:
            v = source.get(key)
            if isinstance(v, int) and not isinstance(v, bool):
                return v
    return None
