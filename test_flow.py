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

    inputs = [
        "Hi",
        "Tell me pricing",
        "I want Pro plan",
        "Swastik",
        "[swastik@gmail.com](mailto:swastik@gmail.com)",
        "YouTube",
        "Tell me pricing again",
    ]

    for step, user_input in enumerate(inputs, start=1):
        state["user_input"] = user_input
        result = agent.invoke(state)

        if isinstance(result, dict):
            state.update(result)

        print("User:", user_input)
        print("Agent:", latest_agent_message(state))

        if step == 1:
            print("Validation:", "PASS" if state.get("intent") == "greeting" else "FAIL")

        if step == 2:
            response_text = latest_agent_message(state)
            print("Validation:", "PASS" if "$29" in response_text or "$79" in response_text else "FAIL")

        if step == 3:
            print("Validation:", "PASS" if state.get("intent") == "high_intent" else "FAIL")

        if step in [4, 5, 6]:
            print("Validation:", "Check agent asked or handled one detail only.")

        if step == 6:
            print("Validation:", "PASS" if state.get("lead_captured") is True else "FAIL")

        if step == 7:
            response_text = latest_agent_message(state)
            repeated_completion = "already saved your details" in response_text.lower()
            has_pricing = "$29" in response_text or "$79" in response_text
            print("Validation:", "PASS" if has_pricing and not repeated_completion else "FAIL")

        print()


if __name__ == "__main__":
    main()
