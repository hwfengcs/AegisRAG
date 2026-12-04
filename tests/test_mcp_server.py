"""Tests for the JSON-RPC 2.0 Model Context Protocol (MCP) Server."""

import json
import tempfile
import unittest
from pathlib import Path

from aegis_rag.config import AegisConfig
from aegis_rag.llm.base import ExtractiveFallbackLLM
from aegis_rag.mcp import AegisMCPServer
from aegis_rag.rag import AgenticRAGEngine


class TestMCPServer(unittest.TestCase):
    def test_mcp_handshake_tools_list_and_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AegisConfig()
            cfg.llm.provider = "mock"
            cfg.privacy.audit_log_path = str(Path(tmp) / "audit.jsonl")
            cfg.retrieval.data_dir = str(Path(__file__).resolve().parents[1] / "examples" / "sample_knowledge_base")
            cfg.retrieval.vector_store_dir = str(Path(tmp) / "vectors")
            cfg.retrieval.embedding_backend = "hash"

            engine = AgenticRAGEngine(cfg, llm=ExtractiveFallbackLLM())
            engine.initialize(force_rebuild=True)
            server = AegisMCPServer(engine=engine)

            init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "aegis-rag-mcp")

            list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            tool_names = [t["name"] for t in list_resp["result"]["tools"]]
            self.assertEqual(
                tool_names,
                ["aegis_privacy_search", "aegis_privacy_ask", "aegis_research_agent", "aegis_privacy_audit"],
            )

            call_resp = server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "aegis_privacy_ask",
                        "arguments": {"question": "What are the three layers of privacy defense?"},
                    },
                }
            )
            self.assertFalse(call_resp["result"]["isError"])
            payload = json.loads(call_resp["result"]["content"][0]["text"])
            self.assertEqual(payload["privacy_mode"], "strict_zero_leak")
            self.assertEqual(payload["sources"], [])


if __name__ == "__main__":
    unittest.main()
