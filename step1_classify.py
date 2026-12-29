"""
Step 1: a tiny LangGraph agent that classifies a support ticket.

The graph has one node:
    START -> classify -> END

Run it with:
    python step1_classify.py
"""

from typing import TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END

# Reads ANTHROPIC_API_KEY from the .env file in this folder.
load_dotenv()

# The LLM the agent uses. Haiku is fast and cheap, good for learning.
llm = ChatAnthropic(model="claude-haiku-5-5")

CATEGORIES = ["connectivity", "security_policy", "performance", "account_access", "other"]


def get_text(message) -> str:
    """Return the text of a model reply, whether it's a string or a list of blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


# 1. STATE: the data that flows through the graph.
#    Every node reads from it and returns the fields it changed.
class TicketState(TypedDict):
    ticket: str      # the customer's ticket text (input)
    category: str    # filled in by the classify node (output)


# 2. NODE: a plain Python function that takes the state and returns updates.
def classify(state: TicketState) -> dict:
    prompt = (
        "You are a support triage assistant for a network security company.\n"
        f"Classify the ticket into exactly one of these categories: {', '.join(CATEGORIES)}.\n"
        "Answer with the category name only.\n\n"
        f"Ticket: {state['ticket']}"
    )
    answer = get_text(llm.invoke(prompt)).strip().lower()

    # Guardrail: if the model answers something unexpected, fall back to "other".
    if answer not in CATEGORIES:
        answer = "other"
    return {"category": answer}


# 3. GRAPH: connect the nodes.
graph = StateGraph(TicketState)
graph.add_node("classify", classify)
graph.add_edge(START, "classify")
graph.add_edge("classify", END)
app = graph.compile()


if __name__ == "__main__":
    examples = [
        "Our Tel Aviv branch lost connection to the internet since this morning.",
        "A firewall rule is blocking Salesforce for the sales team.",
        "Zoom calls from the London office are very slow and choppy.",
    ]
    for ticket in examples:
        result = app.invoke({"ticket": ticket})
        print(f"{result['category']:<16} <- {ticket}")