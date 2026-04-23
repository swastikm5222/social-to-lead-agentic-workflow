"""State schema for the LangGraph conversational agent."""

from typing import List, Optional

from pydantic import BaseModel, Field


class AgentState(BaseModel):
    """Conversation state shared across LangGraph nodes."""

    messages: List[str] = Field(default_factory=list)
    user_input: str = ""
    intent: str = ""
    context: str = ""
    name: Optional[str] = None
    email: Optional[str] = None
    platform: Optional[str] = None
    lead_captured: bool = False
    pricing_shown: bool = False
