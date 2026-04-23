"""Lead capture tool placeholder.

This module will contain tool functions that collect and persist lead details
from qualified conversations.
"""

from typing import Dict


def mock_lead_capture(name: str, email: str, platform: str) -> Dict[str, str]:
    """Return a placeholder payload for a captured lead."""
    return {
        "name": name,
        "email": email,
        "platform": platform,
        "status": "captured",
    }
