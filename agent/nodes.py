"""LangGraph node implementations for the conversational agent."""

import re
from typing import Any, Dict, List, Optional, Union

from rag.retriever import retrieve_context
from tools.lead_capture import mock_lead_capture
from utils.intent_classifier import classify_intent
from utils.llm import generate_response

from .state import AgentState


StateInput = Union[AgentState, Dict[str, Any]]


def _coerce_state(state: StateInput) -> AgentState:
    """Convert LangGraph state input into an AgentState instance."""
    if isinstance(state, AgentState):
        return state
    return AgentState(**state)


def _append_message(state: AgentState, response: str) -> List[str]:
    """Append an assistant response to conversation memory."""
    return [*state.messages, f"Assistant: {response}"]


def _recent_messages(messages: List[str], limit: int = 3) -> str:
    """Return recent conversation turns for LLM grounding."""
    recent = messages[-limit:]
    return "\n".join(recent) if recent else "No previous conversation."


def _pricing_requested(query: str) -> bool:
    lowered = query.lower()
    return any(term in lowered for term in ["price", "pricing", "cost", "how much", "plan"])


def _specific_plan(query: str) -> Optional[str]:
    lowered = query.lower()
    if "pro" in lowered:
        return "pro"
    if "basic" in lowered:
        return "basic"
    return None


def _pricing_in_text(text: str) -> bool:
    return bool(re.search(r"\$\d+", text))


def _recent_assistant_text(messages: List[str], limit: int = 4) -> str:
    """Return recent assistant messages for follow-up intent checks."""
    assistant_messages = [
        message.replace("Assistant:", "", 1).strip()
        for message in messages
        if message.startswith("Assistant:")
    ]
    return "\n".join(assistant_messages[-limit:]).lower()


def _plan_followup_high_intent(query: str, messages: List[str]) -> bool:
    """Detect short follow-ups that mean the user wants to start a plan."""
    lowered = query.lower().strip()
    recent_assistant = _recent_assistant_text(messages)

    if not recent_assistant:
        return False

    assistant_discussed_plans = any(
        marker in recent_assistant
        for marker in ["plan", "pricing", "$29", "$79", "recommend", "get started"]
    )
    if not assistant_discussed_plans:
        return False

    followup_phrases = [
        "help me",
        "how can i have one",
        "how can i get one",
        "how do i get one",
        "can i have one",
        "can i get one",
        "i want that",
        "i want this",
        "i will take it",
        "i'll take it",
        "set me up",
        "lets start",
        "let's start",
    ]

    return any(phrase in lowered for phrase in followup_phrases)


def _extract_email(text: str) -> Optional[str]:
    """Extract the first email-like value from text."""
    match = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text)
    return match.group(0) if match else None


def _extract_platform(text: str) -> Optional[str]:
    """Extract a supported social platform from text."""
    lowered = text.lower()

    for platform in ["youtube", "instagram", "tiktok", "twitter"]:
        if platform in lowered:
            return platform

    return None


def _extract_name(text: str) -> Optional[str]:
    """Extract a name from simple lead collection messages."""
    stripped = text.strip(" .,!?")
    lowered = stripped.lower()

    if not stripped or "@" in stripped or _extract_platform(stripped):
        return None

    if "name is" in lowered:
        start = lowered.index("name is") + len("name is")
        candidate = stripped[start:].strip(" .,!?")
        for separator in [",", ";", ".", " and "]:
            candidate = candidate.split(separator)[0].strip(" .,!?")
        return candidate or None

    blocked_terms = [
        "i want",
        "i would like",
        "sign up",
        "buy",
        "purchase",
        "get started",
        "try pro",
        "subscribe",
        "help",
        "help me",
        "price",
        "pricing",
        "cost",
        "plan",
        "feature",
        "details",
        "how much",
    ]

    if any(term in lowered for term in blocked_terms):
        return None

    words = stripped.split()
    if 1 <= len(words) <= 4 and all(re.search(r"[A-Za-z]", word) for word in words):
        return stripped

    return None


def _context_response(context: str, query: str, pricing_shown: bool = False) -> str:
    """Convert retrieved context into a concise fallback response."""
    if not context.strip():
        return "Let me check that for you. Could you be more specific?"

    lowered_query = query.lower()
    plan_query = any(term in lowered_query for term in ["price", "pricing", "cost", "plan", "feature", "best", "recommend"])
    policy_query = any(term in lowered_query for term in ["refund", "support", "policy"])
    recommendation_query = any(term in lowered_query for term in ["best", "recommend", "which"])
    requested_plan = _specific_plan(query)
    plans: List[Dict[str, str]] = []
    policies: List[str] = []

    for block in context.split("\n\n"):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue

        if lines[0].startswith("Plan:"):
            name = lines[0].replace("Plan:", "", 1).strip()
            price = ""
            features = ""

            for line in lines[1:]:
                if line.startswith("Price:"):
                    price = line.replace("Price:", "", 1).strip()
                elif line.startswith("Features:"):
                    features = line.replace("Features:", "", 1).strip()

            plans.append({"name": name, "price": price, "features": features})
        elif lines[0].startswith("Policy:"):
            policies.append(lines[0].replace("Policy:", "", 1).strip())

    if policy_query and not plan_query and policies:
        return " ".join(policies[:2])

    if requested_plan:
        plans = [plan for plan in plans if requested_plan in plan["name"].lower()]

    if recommendation_query and plans:
        pro_plan = next((plan for plan in plans if "pro" in plan["name"].lower()), plans[0])
        return f"I'd recommend {pro_plan['name']} because it includes {pro_plan['features']}. It is the stronger fit if you want higher output volume or more polished videos."

    if pricing_shown and _pricing_requested(query) and plans:
        summaries = [f"{plan['name']} is {plan['price']}" for plan in plans if plan["price"]]
        return f"Quick recap: {', and '.join(summaries)}. I can help you choose based on your content volume and quality needs."

    responses: List[str] = []
    for plan in plans:
        sentence = f"{plan['name']} costs {plan['price']}" if plan["price"] else plan["name"]
        if plan["features"]:
            sentence = f"{sentence} and includes {plan['features']}"
        responses.append(f"{sentence}.")

    if not responses:
        return "Let me check that for you. Could you be more specific?"

    return "\n".join(responses[:3])


def _lead_fields_complete(state: AgentState) -> bool:
    """Return True when all required lead fields are present."""
    return bool(state.name and state.email and state.platform)


def intent_node(state: StateInput) -> Dict[str, Any]:
    """Classify intent and preserve lead collection until it is complete."""
    state = _coerce_state(state)
    intent = classify_intent(state.user_input)

    if intent == "inquiry" and _plan_followup_high_intent(state.user_input, state.messages):
        intent = "high_intent"

    if state.lead_captured and intent == "high_intent":
        intent = "completed"

    if state.intent == "high_intent" and not state.lead_captured and not _lead_fields_complete(state):
        intent = "high_intent"

    return {"intent": intent}


def rag_node(state: StateInput) -> Dict[str, Any]:
    """Retrieve relevant AutoStream knowledge for an inquiry."""
    state = _coerce_state(state)
    return {"context": retrieve_context(state.user_input)}


def response_node(state: StateInput) -> Dict[str, Any]:
    """Generate assistant responses using Gemini for inquiry answers."""
    state = _coerce_state(state)

    if state.intent == "greeting":
        response = "Hi! I can help you with AutoStream pricing, features, or getting started."

    elif state.intent == "acknowledgement":
        response = "You're welcome! I can help you compare plans or get started whenever you're ready."

    elif state.intent == "inquiry":
        recent_conversation = _recent_messages(state.messages)
        pricing_shown = state.pricing_shown or _pricing_in_text("\n".join(state.messages))
        prompt = f"""
You are AutoStream's concise conversational assistant.

Use only the retrieved context below. Do not invent facts.
Use the recent conversation so you do not answer like this is the first message.
If pricing was already shown, do NOT repeat the full pricing table or all plan details.
If the user asks "which is best", give a clear recommendation based only on the context.
If the user mentions a specific plan, focus only on that plan.
If the user asks pricing again, give only a brief recap.
Keep the answer conversational, natural, and 2-3 concise sentences.

Pricing already shown: {pricing_shown}

Recent conversation:
{recent_conversation}

Retrieved context:
{state.context}

Current user message:
{state.user_input}
""".strip()

        response = generate_response(prompt) or _context_response(state.context, state.user_input, pricing_shown)

    elif state.intent == "high_intent":
        response = "Great choice! I can help you get started. Let's set things up."

    elif state.intent == "completed":
        response = "I've already saved your details. Our team will reach out to you shortly."

    else:
        response = "I can help with AutoStream pricing, features, or getting started."

    pricing_shown = state.pricing_shown or _pricing_in_text(response)

    return {
        "messages": _append_message(state, response),
        "pricing_shown": pricing_shown,
    }


def lead_collection_node(state: StateInput) -> Dict[str, Any]:
    """Collect name, email, and platform one missing field at a time."""
    state = _coerce_state(state)
    user_input = state.user_input.strip()

    name = state.name or _extract_name(user_input)
    email = state.email or _extract_email(user_input)
    platform = state.platform or _extract_platform(user_input)

    updates: Dict[str, Any] = {
        "name": name,
        "email": email,
        "platform": platform,
    }

    next_state = state.copy(update=updates)

    if not next_state.name:
        updates["messages"] = _append_message(
            next_state,
            "Great choice! I'll help you get started. Could I have your name?",
        )
    elif not next_state.email:
        updates["messages"] = _append_message(
            next_state,
            "Thanks! Please provide your email.",
        )
    elif not next_state.platform:
        updates["messages"] = _append_message(
            next_state,
            "Got it! Which platform do you create content on? (YouTube, Instagram, etc.)",
        )

    return updates


def tool_node(state: StateInput) -> Dict[str, Any]:
    """Capture the lead only after all required fields exist."""
    state = _coerce_state(state)

    if not _lead_fields_complete(state):
        return {"messages": _append_message(state, "I still need a few details before I can continue.")}

    mock_lead_capture(state.name, state.email, state.platform)

    return {
        "lead_captured": True,
        "messages": _append_message(
            state,
            "You're all set! I've registered your interest. Our team will reach out soon.",
        ),
    }
