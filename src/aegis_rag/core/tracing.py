"""OpenTelemetry-compatible hierarchical Span Tracer for Agentic RAG latency, tool-use, and retrieval profiling."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class Span:
    """Single timed execution unit inside a distributed/agentic trace tree."""

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_ts: float
    end_ts: float = 0.0
    status: str = "ok"
    attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        end = self.end_ts if self.end_ts > 0 else time.perf_counter()
        return max(0.0, (end - self.start_ts) * 1000.0)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "attributes": dict(self.attributes),
        }


class TraceContext:
    """Collects nested execution spans across a single RAG or multi-step Agent trajectory."""

    def __init__(self, trace_id: Optional[str] = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.spans: List[Span] = []
        self._stack: List[str] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        parent_id = self._stack[-1] if self._stack else None
        sp = Span(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:12],
            parent_span_id=parent_id,
            name=name,
            start_ts=time.perf_counter(),
            attributes=dict(attributes),
        )
        self.spans.append(sp)
        self._stack.append(sp.span_id)
        try:
            yield sp
        except Exception as exc:
            sp.status = "error"
            sp.set_attribute("error", str(exc))
            raise
        finally:
            sp.end_ts = time.perf_counter()
            self._stack.pop()

    def summary(self) -> Dict[str, Any]:
        breakdown: Dict[str, float] = {}
        for sp in self.spans:
            breakdown[sp.name] = round(breakdown.get(sp.name, 0.0) + sp.duration_ms, 3)
        return {
            "trace_id": self.trace_id,
            "span_count": len(self.spans),
            "latency_breakdown_ms": breakdown,
            "spans": [sp.to_dict() for sp in self.spans],
        }
