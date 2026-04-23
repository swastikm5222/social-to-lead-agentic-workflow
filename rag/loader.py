"""Load knowledge base content into LangChain documents."""

import json
from pathlib import Path
from typing import List

from langchain_core.documents import Document


KNOWLEDGE_PATH = Path(__file__).resolve().parents[1] / "data" / "knowledge.json"


def _format_plan(plan: dict) -> str:
    """Convert a plan entry into a searchable text chunk."""
    name = plan.get("name", "Unnamed plan")
    price = plan.get("price", "Price unavailable")
    features = plan.get("features", [])
    feature_text = ", ".join(features) if features else "No listed features"

    return f"Plan: {name}\nPrice: {price}\nFeatures: {feature_text}"


def _format_policy(policy: str) -> str:
    """Convert a policy entry into a searchable text chunk."""
    return f"Policy: {policy}"


def load_documents() -> List[Document]:
    """Returns list of Document objects."""
    with KNOWLEDGE_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    documents: List[Document] = []

    for plan in data.get("plans", []):
        documents.append(
            Document(
                page_content=_format_plan(plan),
                metadata={"source": "knowledge.json", "type": "plan", "name": plan.get("name")},
            )
        )

    for index, policy in enumerate(data.get("policies", []), start=1):
        documents.append(
            Document(
                page_content=_format_policy(policy),
                metadata={"source": "knowledge.json", "type": "policy", "index": index},
            )
        )

    return documents
