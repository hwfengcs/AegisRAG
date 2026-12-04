# Deployment & Air-Gapped Operations Guide

## 1. Docker Compose (Recommended for Production)

```bash
cp .env.example .env
# Edit .env with your API key or set AEGIS_LLM_PROVIDER=local_hf
docker compose up --build -d
```

The Enterprise Web Workbench and FastAPI OpenAPI docs are available at:
- **Workbench UI**: `http://localhost:8000`
- **Interactive OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/api/health`

## 2. Air-Gapped On-Premise Deployment (Zero External Egress)

For regulated networks with no outbound internet access:

1. Pre-download your embedding model (`BAAI/bge-m3` or `BAAI/bge-large-zh-v1.5`) and local causal LLM (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, or `DeepSeek-R1-Distill-Qwen-7B`) into `./models/`.
2. Set in `.env`:

```env
AEGIS_LLM_PROVIDER=local_hf
AEGIS_LOCAL_MODEL_DIR=./models
AEGIS_LOCAL_LLM_NAME=Qwen2.5-7B-Instruct
AEGIS_EMBEDDING_BACKEND=bge
AEGIS_EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5
AEGIS_PRIVACY_MODE=strict_zero_leak
```

`LocalTransformersLLM` automatically detects CUDA GPUs, loads FP16 weights with `device_map="auto"`, streams tokens via `TextIteratorStreamer`, and gracefully falls back to CPU execution if VRAM is exhausted.

## 3. High-Throughput vLLM / Ollama Serving

Point AegisRAG at any internal OpenAI-compatible inference server:

```env
AEGIS_LLM_PROVIDER=openai_compat
AEGIS_API_BASE_URL=http://internal-vllm.corp:8001/v1
AEGIS_API_KEY=internal-token
AEGIS_LLM_MODEL=Qwen/Qwen2.5-32B-Instruct
```
