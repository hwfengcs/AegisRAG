"""AegisRAG Command-Line Interface (`aegis serve`, `index`, `search`, `ask`, `eval`, `benchmark`, `mcp`)."""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

from aegis_rag import __version__
from aegis_rag.config import AegisConfig
from aegis_rag.evaluation import EvalCase, RAGEvaluator, format_ablation_markdown, run_ablation_study
from aegis_rag.mcp.server import AegisMCPServer
from aegis_rag.privacy.rbac import AccessContext
from aegis_rag.rag.engine import AgenticRAGEngine


def _default_eval_cases() -> List[EvalCase]:
    return [
        EvalCase(
            query="What are the three layers of enterprise AI data governance and PII redaction?",
            expected_filenames=["01_enterprise_ai_governance_policy.md"],
            expected_keywords=["PII", "audit"],
        ),
        EvalCase(
            query="How does risk suitability assessment classify institutional versus retail clients?",
            expected_filenames=["02_regulatory_compliance_handbook.md"],
            expected_keywords=["suitability", "risk"],
        ),
        EvalCase(
            query="What were the Q3 cloud fintech revenue growth and margin efficiency drivers?",
            expected_filenames=["03_quarterly_fintech_research_sample.md"],
            expected_keywords=["revenue", "margin"],
        ),
    ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aegis",
        description="AegisRAG — Privacy-First Enterprise Agentic RAG CLI",
    )
    parser.add_argument("--version", action="version", version=f"aegis-rag {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the FastAPI REST/SSE server & Web Workbench")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--reload", action="store_true")

    p_index = sub.add_parser("index", help="Ingest documents and build/rebuild the hierarchical hybrid index")
    p_index.add_argument("--data-dir", default=None)
    p_index.add_argument("--force", action="store_true")

    p_search = sub.add_parser("search", help="Run adaptive CRAG hybrid search (Dense + BM25 + RRF + MMR + Rerank)")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--privacy-mode", choices=["strict_zero_leak", "citation_safe", "audit_only"], default=None)
    p_search.add_argument("--tenant", default="default")
    p_search.add_argument("--clearance", type=int, default=3, choices=[0, 1, 2, 3])
    p_search.add_argument("--top-k", type=int, default=5)

    p_ask = sub.add_parser("ask", help="Query the knowledge base under 3-layer privacy guardrails and CRAG routing")
    p_ask.add_argument("question", help="Natural language question")
    p_ask.add_argument("--privacy-mode", choices=["strict_zero_leak", "citation_safe", "audit_only"], default=None)
    p_ask.add_argument("--tenant", default="default")
    p_ask.add_argument("--clearance", type=int, default=3, choices=[0, 1, 2, 3])
    p_ask.add_argument("--top-k", type=int, default=6)
    p_ask.add_argument("--json", action="store_true", dest="as_json")

    p_eval = sub.add_parser("eval", help="Run retrieval quality & zero-leakage privacy compliance gate")
    p_eval.add_argument("--top-k", type=int, default=5)

    p_bench = sub.add_parser("benchmark", help="Run side-by-side ablation study (Dense vs BM25 vs RRF vs Full AegisRAG)")
    p_bench.add_argument("--top-k", type=int, default=3)
    p_bench.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("mcp", help="Launch the JSON-RPC 2.0 Model Context Protocol (MCP) stdio server")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = AegisConfig.from_env()

    if args.command == "serve":
        import uvicorn  # type: ignore

        host = args.host or config.server.host
        port = args.port or config.server.port
        uvicorn.run("aegis_rag.api.app:app", host=host, port=port, reload=args.reload)
        return 0

    if args.command == "index":
        if args.data_dir:
            config.retrieval.data_dir = args.data_dir
        engine = AgenticRAGEngine(config)
        res = engine.initialize(force_rebuild=args.force)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "search":
        if args.privacy_mode:
            config.privacy.mode = args.privacy_mode
        engine = AgenticRAGEngine(config)
        engine.initialize()
        ctx = AccessContext.create(tenant_id=args.tenant, clearance=args.clearance)
        res = engine.search(args.query, top_k=args.top_k, access_context=ctx)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ask":
        if args.privacy_mode:
            config.privacy.mode = args.privacy_mode
        engine = AgenticRAGEngine(config)
        engine.initialize()
        ctx = AccessContext.create(tenant_id=args.tenant, clearance=args.clearance)
        ans = engine.ask(args.question, top_k=args.top_k, use_history=False, access_context=ctx)
        if args.as_json:
            print(json.dumps(ans.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"\n[AegisRAG | mode={ans.privacy_mode} | crag={ans.agentic_trace.get('verdict')} | {ans.latency_ms:.1f}ms]\n")
            print(ans.answer)
            print(f"\nPrivacy Audit: {json.dumps(ans.privacy_report, ensure_ascii=False)}")
        return 0

    if args.command == "eval":
        engine = AgenticRAGEngine(config)
        engine.initialize()
        summary = RAGEvaluator(engine).evaluate(_default_eval_cases(), top_k=args.top_k)
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "benchmark":
        engine = AgenticRAGEngine(config)
        engine.initialize()
        rows = run_ablation_study(engine, _default_eval_cases(), top_k=args.top_k)
        if args.as_json:
            print(json.dumps([r.to_dict() for r in rows], ensure_ascii=False, indent=2))
        else:
            print(format_ablation_markdown(rows))
        return 0

    if args.command == "mcp":
        AegisMCPServer().serve_stdio()
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
