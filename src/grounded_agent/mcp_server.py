"""Expose the corpus tools (and the full agent) as an MCP server, for Claude Desktop, IDEs or other agents."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .agent import Agent
from .config import ROOT, CorpusConfig
from .tools import Toolbox

# Every tool only reads the local index and talks to the local Ollama model; nothing is written or sent out.
LOOKUP = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
AGENT = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=False,   # model output can vary
                        open_world_hint=False)


def build_server(corpus: str, agent: Agent | None = None) -> MCPServer:
    agent = agent or Agent(CorpusConfig.load(ROOT / "corpora" / f"{corpus}.yaml"))
    cfg = agent.cfg
    box = Toolbox(agent.index, embed_fn=agent.client.embed)
    mcp = MCPServer(f"grounded-rag-agent ({cfg.name})", instructions="Search, read and cite EU legal provisions; every answer is citation-checked.")

    @mcp.tool(annotations=LOOKUP)
    def search(query: str, doc: str | None = None) -> str:
        """Search the documents and return matching provisions with their citation ids."""
        return box.search(query, doc)[0]

    @mcp.tool(annotations=LOOKUP)
    def read(id: str) -> str:
        """Read the full text of one provision or article by its citation id."""
        return box.read(id)[0]

    @mcp.tool(annotations=LOOKUP)
    def follow_refs(id: str) -> str:
        """List the provisions that a provision refers to."""
        return box.follow_refs(id)[0]

    @mcp.tool(annotations=AGENT)
    def ask(question: str) -> str:
        """Run the full local agent: search, read, answer with checked citations, or refuse."""
        res = agent.run(question)
        return f"{res.answer}\n\nstatus: {res.status}; cited: {', '.join(res.cited) or '-'}"

    return mcp


def run(corpus: str) -> None:
    build_server(corpus).run()   # stdio transport
