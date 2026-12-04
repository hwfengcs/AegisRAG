# Changelog

All notable changes to **AegisRAG** are documented here.

## [1.0.0] - 2026-12-04

### Added
- **3-Layer Privacy Defense Engine**: Ingress PII/Secret Redactor, Context Metadata Isolation (`STRICT_ZERO_LEAK`, `CITATION_SAFE`, `AUDIT_ONLY`), Egress Provenance Scrubber, and SHA-256 JSONL Compliance Audit Ledger.
- **Hybrid Retrieval + Reranking**: Persistent FAISS dense index + Multilingual Okapi BM25 (EN + CJK bigram/jieba) + Reciprocal Rank Fusion (RRF) + Cross-Encoder & Hybrid Rerankers.
- **Dual-Mode LLM Inference**: Seamless switching between OpenAI-compatible APIs (DeepSeek, OpenAI, vLLM, Ollama) and Air-Gapped Local HuggingFace Transformers with GPU-to-CPU OOM fallback and streaming.
- **Native Model Context Protocol (MCP) Server**: JSON-RPC 2.0 stdio server exposing privacy-guarded search, QA, and compliance audit tools to Claude Desktop, Cursor, and OpenCode.
- **Quantitative Evaluation Harness**: Automated `Recall@K`, `MRR`, `NDCG@K`, keyword grounding, and `Privacy Leakage Rate (PLR)` release gate.
- **Enterprise Web Workbench & Docker Stack**: FastAPI REST/SSE backend, dark-mode workbench with Hybrid Retrieval Inspector and Compliance Audit Dashboard, Dockerfile, docker-compose, and GitHub Actions CI.
