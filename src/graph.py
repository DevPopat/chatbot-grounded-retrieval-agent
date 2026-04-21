"""LangGraph agent with query planner → researcher architecture."""

import json
import logging
import re
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from src.config import MODEL_NAME
from src.prompts import build_planner_prompt, build_researcher_prompt
from src.tools import execute_sql, fts_search, get_artifact_content


def _parse_planner_response(content: str) -> str:
    """Parse the planner's JSON response into a readable plan string.

    Returns a formatted string for the researcher to read. Falls back
    to raw content if JSON parsing fails.
    """
    # Strip markdown code fences if the LLM wrapped the JSON
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", content.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)

    try:
        plan = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Planner output is not valid JSON, using raw text")
        return content

    lines = []

    # Customers
    customers = plan.get("customers", [])
    if customers:
        entries = [f"{c['name']} ({c['id']})" for c in customers]
        lines.append(f"Customers: {', '.join(entries)}")
    else:
        lines.append("Customers: None specified — use pain_point/SQL filter")

    # Products
    products = plan.get("products", [])
    if products:
        entries = [f"{p['name']} ({p['id']})" for p in products]
        lines.append(f"Products: {', '.join(entries)}")
    else:
        lines.append("Products: Not specified")

    # Competitors
    competitors = plan.get("competitors", [])
    if competitors:
        entries = [f"{c['name']} ({c['id']})" for c in competitors]
        lines.append(f"Competitors: {', '.join(entries)}")
    else:
        lines.append("Competitors: Not specified")

    # Pain points
    pain_points = plan.get("pain_points", [])
    if pain_points:
        lines.append(f"Pain points: {', '.join(pain_points)}")
    else:
        lines.append("Pain points: Not specified")

    # Simple fields
    lines.append(f"Question type: {plan.get('question_type', 'MIXED')}")

    artifact_types = plan.get("artifact_types", [])
    lines.append(f"Artifact types: {', '.join(artifact_types) if artifact_types else 'all'}")

    fts_terms = plan.get("fts_terms", [])
    lines.append(f"FTS terms: {', '.join(fts_terms) if fts_terms else 'none'}")

    lines.append(f"Strategy: {plan.get('strategy', 'Follow standard workflow')}")

    return "\n".join(lines)


def trim_to_conversation_turns(messages):
    """Keep only HumanMessages and the final content-bearing AIMessage of each turn.

    Drops planner AIMessages, researcher tool-call AIMessages, and ToolMessages.
    Result is the alternating user/bot thread — same shape as Slack thread history.
    """
    trimmed = []
    for m in messages:
        if isinstance(m, HumanMessage):
            trimmed.append(m)
        elif (
            isinstance(m, AIMessage)
            and m.content
            and not m.tool_calls
            and getattr(m, "name", None) != "query_planner"
        ):
            trimmed.append(m)
    return trimmed


class AgentState(dict):
    """Agent state with message list."""
    messages: Annotated[list, add_messages]


def build_agent():
    """Build the 2-node agent: query_planner → researcher."""
    model = ChatOpenAI(model=MODEL_NAME)
    planner_prompt = build_planner_prompt()
    researcher_prompt = build_researcher_prompt()

    # Build the researcher as a standalone ReAct agent
    tools = [execute_sql, fts_search, get_artifact_content]
    researcher_agent = create_react_agent(
        model,
        tools,
        prompt=researcher_prompt,
    )

    # Build the outer graph
    graph = StateGraph(state_schema=AgentState)

    # Node 1: Query planner — single LLM call, no tools
    def query_planner(state):
        messages = state["messages"]
        planner_messages = [SystemMessage(content=planner_prompt)] + messages
        response = model.invoke(planner_messages)

        plan_text = _parse_planner_response(response.content)
        plan_message = AIMessage(
            content=f"[RESEARCH PLAN]\n{plan_text}",
            name="query_planner",
        )
        return {"messages": [plan_message]}

    # Node 2: Researcher — delegates to the ReAct agent, returns ALL messages
    # so the outer stream can display tool calls in verbose mode
    def researcher(state):
        result = researcher_agent.invoke(
            {"messages": state["messages"]},
            config={"recursion_limit": 25},
        )
        # Return all new messages (tool calls, tool results, final answer)
        # Skip messages already in state (they came from planner + user)
        input_count = len(state["messages"])
        new_messages = result["messages"][input_count:]
        return {"messages": new_messages}

    graph.add_node("query_planner", query_planner)
    graph.add_node("researcher", researcher)

    graph.add_edge(START, "query_planner")
    graph.add_edge("query_planner", "researcher")
    graph.add_edge("researcher", END)

    return graph.compile()
