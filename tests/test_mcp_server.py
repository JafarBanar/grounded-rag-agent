"""The MCP server: every tool called through MCP, with a scripted fake model (no Ollama needed)."""

import asyncio

from grounded_agent.agent import Agent
from grounded_agent.mcp_server import build_server

from test_agent import FakeClient, call

TOOLS = {"search", "read", "follow_refs", "ask"}


def server(cfg, index, replies=()):
    return build_server("test", agent=Agent(cfg, index=index, client=FakeClient(replies)))


def call_tool(mcp, name, **args):
    return asyncio.run(mcp.call_tool(name, args)).content[0].text


def test_every_tool_declares_all_annotation_hints(cfg, index):
    tools = {t.name: t for t in asyncio.run(server(cfg, index).list_tools())}
    assert set(tools) == TOOLS
    for name, t in tools.items():
        hints = t.annotations.model_dump(by_alias=True, exclude_none=True)
        assert {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"} <= set(hints), name
        assert hints["readOnlyHint"] and not hints["destructiveHint"] and not hints["openWorldHint"], name
        assert hints["idempotentHint"] == (name != "ask"), name     # model output can vary


def test_search_tool(cfg, index):
    text = call_tool(server(cfg, index), "search", query="recruitment")
    assert "[AI Act Annex III(2)(a)]" in text


def test_read_tool(cfg, index):
    mcp = server(cfg, index)
    assert call_tool(mcp, "read", id="AI Act Art. 6(2)").startswith("[AI Act Art. 6(2)]")
    assert call_tool(mcp, "read", id="AI Act Art. 77").startswith("Unknown id")


def test_follow_refs_tool(cfg, index):
    text = call_tool(server(cfg, index), "follow_refs", id="AI Act Art. 6(2)")
    assert "[AI Act Annex III]" in text


def test_ask_tool(cfg, index):
    mcp = server(cfg, index, [
        [call("search", query="recruitment")],
        "Recruitment AI is listed in Annex III [AI Act Annex III(2)(a)].",
    ])
    text = call_tool(mcp, "ask", question="Is a recruitment AI high-risk?")
    assert "status: answered; cited: AI Act Annex III(2)(a)" in text
