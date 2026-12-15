"""A stand-in support assistant, so `evalwatch run` can be tried without an API key.

It "retrieves" a policy passage by keyword and answers from it. Token counts are a rough
word-based estimate. Swap this for your real app: any function that takes the case input
and returns a string, an `evalwatch.Response`, or a dict with an "output" key works.

    evalwatch run examples/datasets/support_faq.yaml \\
        --target examples.support_bot:answer --pricing examples/prices.example.yaml
"""

from __future__ import annotations

import time

POLICIES = {
    "policy-returns": "Items can be returned within 30 days of delivery for a full refund.",
    "policy-electronics": (
        "Opened electronics can be returned within 14 days if all accessories are included."
    ),
    "policy-refunds": "Refunds are issued to the original payment method within 5 business days.",
    "policy-shipping": (
        "International shipping is available to Egypt, Saudi Arabia and the UAE, "
        "taking 7-10 business days."
    ),
}

KEYWORDS = {
    "policy-electronics": ["opened", "headphones", "electronics"],
    "policy-refunds": ["refund", "credit"],
    "policy-shipping": ["ship", "delivery to", "egypt"],
    "policy-returns": ["return"],
}


def answer(question: str) -> dict:
    time.sleep(0.02)  # pretend to call a model
    q = question.lower()
    hits = [doc for doc, words in KEYWORDS.items() if any(w in q for w in words)]
    context = [POLICIES[d] for d in hits]
    output = context[0] if context else "Sorry, I can only help with orders, returns and shipping."
    prompt_words = len(question.split()) + sum(len(c.split()) for c in context) + 40
    return {
        "output": output,
        "model": "example-small",
        "usage": {
            "input_tokens": round(prompt_words * 1.3),
            "output_tokens": round(len(output.split()) * 1.3),
        },
        "retrieved_ids": hits,
        "retrieved_context": context,
    }


# A "cheaper" version, as a pull request might propose: keep only the single best keyword
# match, checking the broad returns policy first. It answers one question confidently and
# wrongly, which is what `evalwatch compare` is for:
#
#     evalwatch run examples/datasets/support_faq.yaml \
#         --target examples.support_bot:answer_top1 --out runs/candidate.json
CHEAP_ORDER = ["policy-returns", "policy-refunds", "policy-shipping", "policy-electronics"]


def answer_top1(question: str) -> dict:
    time.sleep(0.01)
    q = question.lower()
    hits = [doc for doc in CHEAP_ORDER if any(w in q for w in KEYWORDS[doc])][:1]
    context = [POLICIES[d] for d in hits]
    output = context[0] if context else "Sorry, I can only help with orders, returns and shipping."
    prompt_words = len(question.split()) + sum(len(c.split()) for c in context) + 40
    return {
        "output": output,
        "model": "example-small",
        "usage": {
            "input_tokens": round(prompt_words * 1.3),
            "output_tokens": round(len(output.split()) * 1.3),
        },
        "retrieved_ids": hits,
        "retrieved_context": context,
    }
