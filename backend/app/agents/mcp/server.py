"""MCP server exposing retrieval as a tool for the Retriever agent."""

from mcp.server.fastmcp import FastMCP

from app.agents.mcp.tools import retrieve_evidence

mcp = FastMCP("claim-verifier-rag")


@mcp.tool()
async def retrieve_evidence_tool(
    assertion_text: str,
    assertion_id: str,
    query: str = "",
    use_query_rewrite: bool = True,
) -> list[dict]:
    evidence = await retrieve_evidence(
        assertion_text,
        assertion_id,
        query=query or None,
        use_query_rewrite=use_query_rewrite,
    )
    return [item.model_dump(mode="json") for item in evidence]
