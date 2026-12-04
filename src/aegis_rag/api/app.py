"""FastAPI application providing REST + SSE endpoints and serving the AegisRAG Web Workbench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aegis_rag import __version__
from aegis_rag.config import AegisConfig
from aegis_rag.llm.factory import LLMFactory
from aegis_rag.privacy.rbac import AccessContext
from aegis_rag.rag.engine import AgenticRAGEngine

STATIC_DIR = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=30)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    use_history: bool = True
    privacy_mode: Optional[str] = None
    tenant_id: str = Field(default="default")
    clearance: int = Field(default=3, ge=0, le=3)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=30)
    tenant_id: str = Field(default="default")
    clearance: int = Field(default=3, ge=0, le=3)


class PrivacyModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(strict_zero_leak|citation_safe|audit_only)$")


class ModelSwitchRequest(BaseModel):
    model_id: str = Field(..., min_length=1)


def create_app(config: Optional[AegisConfig] = None) -> FastAPI:
    cfg = config or AegisConfig.from_env()
    engine = AgenticRAGEngine(cfg)

    application = FastAPI(
        title="AegisRAG API",
        description="Privacy-First Enterprise Agentic RAG Engine",
        version=__version__,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/")
    async def root() -> FileResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="Web workbench assets not found")
        return FileResponse(str(index_html))

    @application.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {"status": "healthy", "version": __version__, "initialized": engine.is_initialized}

    @application.get("/api/status")
    async def status() -> Dict[str, Any]:
        if not engine.is_initialized:
            engine.initialize()
        return {
            "success": True,
            "data": {
                **engine.status(),
                "config": cfg.to_safe_dict(),
                "available_models": LLMFactory.list_available_models(cfg.llm),
            },
        }

    @application.get("/api/documents")
    async def documents() -> Dict[str, Any]:
        if not engine.is_initialized:
            engine.initialize()
        files = engine.vector_store.get_filenames()
        return {"success": True, "data": {"count": len(files), "documents": files}}

    @application.post("/api/index/rebuild")
    async def rebuild_index() -> Dict[str, Any]:
        res = engine.initialize(force_rebuild=True)
        return {"success": True, "data": res}

    @application.post("/api/privacy/mode")
    async def update_privacy_mode(req: PrivacyModeRequest) -> Dict[str, Any]:
        engine.set_privacy_mode(req.mode)
        return {"success": True, "data": {"privacy_mode": engine.policy.mode.value}}

    @application.get("/api/privacy/audit")
    async def privacy_audit(limit: int = 30) -> Dict[str, Any]:
        return {
            "success": True,
            "data": {
                "privacy_mode": engine.policy.mode.value,
                "events": engine.guardrails.get_recent_audit_events(limit=limit),
            },
        }

    @application.post("/api/models/switch")
    async def switch_model(req: ModelSwitchRequest) -> Dict[str, Any]:
        active = engine.switch_model(req.model_id)
        return {"success": True, "data": {"active_model": active}}

    @application.post("/api/search")
    async def hybrid_search(req: SearchRequest) -> Dict[str, Any]:
        ctx = AccessContext.create(tenant_id=req.tenant_id, clearance=req.clearance)
        return {"success": True, "data": engine.search(req.query, top_k=req.top_k, access_context=ctx)}

    @application.post("/api/chat")
    async def chat(req: ChatRequest) -> Dict[str, Any]:
        if req.privacy_mode:
            engine.set_privacy_mode(req.privacy_mode)
        ctx = AccessContext.create(tenant_id=req.tenant_id, clearance=req.clearance)
        answer = engine.ask(
            req.question,
            top_k=req.top_k,
            temperature=req.temperature,
            use_history=req.use_history,
            access_context=ctx,
        )
        return {"success": True, "data": answer.to_dict()}

    @application.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        if req.privacy_mode:
            engine.set_privacy_mode(req.privacy_mode)
        ctx = AccessContext.create(tenant_id=req.tenant_id, clearance=req.clearance)

        def event_stream():
            for event in engine.ask_stream(
                req.question,
                top_k=req.top_k,
                temperature=req.temperature,
                use_history=req.use_history,
                access_context=ctx,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.post("/api/history/clear")
    async def clear_history() -> Dict[str, Any]:
        engine.clear_history()
        return {"success": True, "message": "Conversation memory cleared"}

    return application


app = create_app()
