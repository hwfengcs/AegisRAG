# Model Context Protocol (MCP) Integration

AegisRAG ships with a native **JSON-RPC 2.0 MCP Server** over `stdio`, allowing AI coding agents and desktop assistants (**Claude Desktop**, **Cursor**, **Windsurf**, **OpenCode**) to query your privacy-guarded enterprise knowledge base directly.

## Exposed MCP Tools

| Tool Name | Description |
|---|---|
| `aegis_privacy_search` | Hybrid Dense + BM25 (RRF + Rerank) search respecting active PrivacyPolicy |
| `aegis_privacy_ask` | Zero-leakage RAG QA with PII redaction and compliance audit logging |
| `aegis_privacy_audit` | Inspect live index metrics and recent privacy guardrail interventions |

## Configuration Examples

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "aegis-rag": {
      "command": "aegis-mcp",
      "env": {
        "AEGIS_PRIVACY_MODE": "strict_zero_leak",
        "AEGIS_DATA_DIR": "/path/to/your/knowledge_base",
        "AEGIS_API_KEY": "your-api-key"
      }
    }
  }
}
```

### Cursor / OpenCode

```json
{
  "mcp": {
    "aegis-rag": {
      "type": "local",
      "command": ["python3", "-m", "aegis_rag.mcp.server"],
      "environment": {
        "PYTHONPATH": "/path/to/AegisRAG/src",
        "AEGIS_PRIVACY_MODE": "strict_zero_leak"
      }
    }
  }
}
```
