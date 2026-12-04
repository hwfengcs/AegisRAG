"""JSON-RPC 2.0 Model Context Protocol (MCP) Server over stdio for Claude Desktop, Cursor, and OpenCode."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, IO, List, Optional

from aegis_rag import __version__
from aegis_rag.config import AegisConfig
from aegis_rag.rag.engine import AgenticRAGEngine
from aegis_rag.rag.react_agent import AegisResearchAgent


class AegisMCPServer:
    """Exposes AegisRAG's Privacy-First Hybrid RAG Engine as standard MCP tools."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, engine: Optional[AgenticRAGEngine] = None) -> None:
        config = AegisConfig.from_env()
        self.engine = engine or AgenticRAGEngine(config)

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "aegis_privacy_search",
                "description": "Hybrid dense + sparse BM25 (RRF + Rerank) search over the enterprise knowledge base with active 3-layer privacy guardrails.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural language query"},
                        "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "aegis_privacy_ask",
                "description": "Ask a question against the private knowledge base with PII redaction, metadata isolation, and zero-source-leakage output scrubbing.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "User question"},
                        "top_k": {"type": "integer", "default": 6, "minimum": 1, "maximum": 20},
                    },
                    "required": ["question"],
                },
            },
            {
                "name": "aegis_research_agent",
                "description": "Run the budgeted multi-step ReAct Tool-Use Research Agent (tri-modal search, 2-hop entity graph, AST calculator, claim verifier) with span tracing.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "Complex multi-hop or analytical question"},
                        "max_steps": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10},
                    },
                    "required": ["question"],
                },
            },
            {
                "name": "aegis_privacy_audit",
                "description": "Retrieve recent privacy guardrail audit events and index status telemetry.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
                    },
                },
            },
        ]

    def handle_request(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = request.get("method", "")
        req_id = request.get("id")
        params = request.get("params") or {}

        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            return self._ok(
                req_id,
                {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "aegis-rag-mcp", "version": __version__},
                },
            )

        if method == "ping":
            return self._ok(req_id, {})

        if method == "tools/list":
            return self._ok(req_id, {"tools": self.tool_definitions()})

        if method == "tools/call":
            tool_name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                payload = self._dispatch_tool(tool_name, args)
                return self._ok(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ],
                        "isError": False,
                    },
                )
            except Exception as exc:
                return self._ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Tool execution error: {exc}"}],
                        "isError": True,
                    },
                )

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "aegis_privacy_search":
            return self.engine.search(args["query"], top_k=int(args.get("top_k", 5)))
        if name == "aegis_privacy_ask":
            ans = self.engine.ask(args["question"], top_k=int(args.get("top_k", 6)), use_history=False)
            return ans.to_dict()
        if name == "aegis_research_agent":
            res = AegisResearchAgent(self.engine, max_steps=int(args.get("max_steps", 5))).run(args["question"])
            return res.to_dict()
        if name == "aegis_privacy_audit":
            limit = int(args.get("limit", 20))
            return {
                "status": self.engine.status(),
                "recent_events": self.engine.guardrails.get_recent_audit_events(limit=limit),
            }
        raise ValueError(f"Unknown tool: {name}")

    @staticmethod
    def _ok(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def serve_stdio(self, stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout) -> None:
        """Run line-delimited JSON-RPC 2.0 loop over stdin/stdout."""
        for line in stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                stdout.write(json.dumps(err) + "\n")
                stdout.flush()
                continue

            resp = self.handle_request(req)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()


def main() -> None:
    server = AegisMCPServer()
    server.serve_stdio()


if __name__ == "__main__":
    main()
