# Contributing to AegisRAG

Thank you for your interest in contributing to **AegisRAG**! We welcome pull requests covering privacy guardrails, PII detectors, hybrid retrieval algorithms, rerankers, local LLM runtimes, MCP tools, and evaluation benchmarks.

## Development Setup

```bash
git clone https://github.com/hwfengcs/AegisRAG.git
cd AegisRAG
python3 -m venv .venv
source .venv/bin/activate
make dev
make test
```

## Engineering Standards

1. **Zero-Leakage First**: Any new retrieval or generation path must respect `PrivacyPolicy` (`STRICT_ZERO_LEAK`, `CITATION_SAFE`, `AUDIT_ONLY`).
2. **Test Coverage**: Add unit tests in `tests/` that run deterministically without requiring paid API keys (use `AEGIS_EMBEDDING_BACKEND=hash` and `ExtractiveFallbackLLM`).
3. **Clean Formatting**: Run `make lint` (`ruff check src tests`) before opening a PR.
4. **No Proprietary Data**: Never commit real client documents, API keys, or binary vector indices.
