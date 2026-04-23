from agent.graph import get_agent


def latest_agent_message(state):
    messages = state.get("messages", [])
    if not messages:
        return ""

    latest = messages[-1]
    if not latest.startswith("Assistant:"):
        return ""

    return latest.replace("Assistant:", "", 1).strip()


def main():
    agent = get_agent()

    state = {
        "messages": [],
        "name": None,
        "email": None,
        "platform": None,
        "lead_captured": False,
    }

    while True:
        user_input = input("You: ")

        if user_input.lower() in ["exit", "quit"]:
            break

        state["user_input"] = user_input

        result = agent.invoke(state)
        state.update(result if isinstance(result, dict) else {})

        print("Agent:", latest_agent_message(state))


if __name__ == "__main__":
    main()
