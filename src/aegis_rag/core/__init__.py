"""Core infrastructure primitives: tenant/policy-scoped caching and OpenTelemetry-compatible span tracing."""

from aegis_rag.core.cache import ScopedQueryCache
from aegis_rag.core.tracing import Span, TraceContext

__all__ = ["ScopedQueryCache", "Span", "TraceContext"]
