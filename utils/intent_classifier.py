"""Intent classification utilities."""

import re
from typing import Optional

from utils.llm import generate_response


VALID_INTENTS = {"greeting", "inquiry", "high_intent", "acknowledgement"}


def _rule_based_intent(user_input: str) -> Optional[str]:
    """Return a deterministic intent when the message has a clear signal."""
    text = user_input.lower().strip()

    greeting_keywords = [
        "hi",
        "hii",
        "hello",
        "helo",
        "hllo",
        "hey",
        "hy",
        "good morning",
        "good evening",
    ]
    acknowledgement_keywords = [
        "thanks",
        "thank you",
        "thx",
        "ok",
        "okay",
        "ohk",
        "cool",
        "great",
        "got it",
        "alright",
    ]
    high_intent_keywords = [
        "i want",
        "i would like",
        "sign up",
        "buy",
        "purchase",
        "get started",
        "try pro",
        "subscribe",
        "how can i have",
        "how can i get",
        "how do i get",
        "can i get",
        "can i have",
        "help me get",
        "help me start",
        "help me subscribe",
        "start my",
        "set me up",
    ]
    inquiry_keywords = [
        "price",
        "pricing",
        "cost",
        "plan",
        "feature",
        "details",
        "how much",
        "what do you offer",
        "which",
        "best",
        "recommend",
    ]

    if not text:
        return "inquiry"

    if any(keyword in text for keyword in high_intent_keywords):
        return "high_intent"

    if any(keyword in text for keyword in inquiry_keywords):
        return "inquiry"

    if any(re.search(rf"\b{re.escape(keyword)}\b", text) for keyword in greeting_keywords):
        return "greeting"

    if any(re.search(rf"\b{re.escape(keyword)}\b", text) for keyword in acknowledgement_keywords):
        return "acknowledgement"

    return None


def classify_intent(user_input: str) -> str:
    """Classify user input into greeting, inquiry, or high_intent."""
    prompt = f"""
Classify the user's message into exactly one intent label.

Allowed labels:
- greeting
- inquiry
- high_intent

Definitions:
- greeting: greetings such as hi, hello, hey, good morning, including simple typos like hllo
- inquiry: questions about pricing, plans, features, policies, recommendations, or details
- high_intent: user wants to buy, sign up, subscribe, get started, purchase, or try Pro
- acknowledgement: user says thanks, okay, got it, or otherwise acknowledges the last answer

Return only one label and no other text.

User message: {user_input}
""".strip()

    rule_intent = _rule_based_intent(user_input)
    if rule_intent:
        return rule_intent

    llm_intent = generate_response(prompt).lower().strip().strip(" .`'\"")
    if llm_intent in VALID_INTENTS:
        return llm_intent

    return "inquiry"
