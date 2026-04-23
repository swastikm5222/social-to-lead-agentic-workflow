"""LangGraph workflow definition for the conversational agent."""

from typing import Any, Dict, Union

from langgraph.graph import END, START, StateGraph

from .nodes import intent_node, lead_collection_node, rag_node, response_node, tool_node
from .state import AgentState


StateResult = Union[AgentState, Dict[str, Any]]


def _state_from_result(result: StateResult) -> AgentState:
    """Normalize graph state into an AgentState object."""
    if isinstance(result, AgentState):
        return result
    return AgentState(**result)


def _route_after_intent(state: StateResult) -> str:
    """Choose the next node after intent classification."""
    state = _state_from_result(state)

    if state.intent == "greeting":
        return "greeting"

    if state.intent == "acknowledgement":
        return "acknowledgement"

    if state.intent == "high_intent":
        return "high_intent"

    if state.intent == "completed":
        return "completed"

    return "inquiry"


def _route_after_lead_collection(state: StateResult) -> str:
    """Route to the tool only after all lead fields are present."""
    state = _state_from_result(state)

    if state.name and state.email and state.platform:
        return "complete"

    return "incomplete"


def create_workflow():
    """Build and compile the LangGraph workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("intent_node", intent_node)
    workflow.add_node("rag_node", rag_node)
    workflow.add_node("response_node", response_node)
    workflow.add_node("lead_collection_node", lead_collection_node)
    workflow.add_node("tool_node", tool_node)

    workflow.add_edge(START, "intent_node")

    workflow.add_conditional_edges(
        "intent_node",
        _route_after_intent,
        {
            "greeting": "response_node",
            "acknowledgement": "response_node",
            "inquiry": "rag_node",
            "high_intent": "lead_collection_node",
            "completed": "response_node",
        },
    )

    workflow.add_edge("rag_node", "response_node")
    workflow.add_edge("response_node", END)

    workflow.add_conditional_edges(
        "lead_collection_node",
        _route_after_lead_collection,
        {
            "complete": "tool_node",
            "incomplete": END,
        },
    )

    workflow.add_edge("tool_node", END)

    return workflow.compile()


class AgentRunner:
    """Runnable wrapper for the compiled LangGraph workflow."""

    def __init__(self):
        self.workflow = create_workflow()

    def invoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        current_state = dict(state)
        messages = current_state.get("messages") or []
        user_input = current_state.get("user_input", "")

        current_state["messages"] = [*messages, f"User: {user_input}"]

        return self.workflow.invoke(current_state)


def get_agent() -> AgentRunner:
    """Return the runnable agent."""
    return AgentRunner()
