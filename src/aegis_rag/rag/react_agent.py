"""Budgeted Multi-Step ReAct Tool-Use Research Agent with Loop Detection, Safe AST Calculator & Span Tracing."""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from aegis_rag.core.tracing import TraceContext
from aegis_rag.llm.base import ExtractiveFallbackLLM
from aegis_rag.privacy.rbac import AccessContext
from aegis_rag.rag.engine import AgenticRAGEngine

_SAFE_OPS: Dict[Any, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval_math(expression: str) -> float:
    """Safely evaluate basic arithmetic expressions via AST (no `eval()` RCE risk)."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported arithmetic AST node: {type(node).__name__}")

    return round(_eval(tree), 6)


@dataclass
class AgentStep:
    step_index: int
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step_index,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation[:600],
        }


@dataclass
class AgentRunResult:
    answer: str
    steps: List[AgentStep] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)
    privacy_report: Dict[str, Any] = field(default_factory=dict)
    verification: Dict[str, Any] = field(default_factory=dict)
    termination_reason: str = "completed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "steps": [s.to_dict() for s in self.steps],
            "trace": self.trace,
            "privacy_report": self.privacy_report,
            "verification": self.verification,
            "termination_reason": self.termination_reason,
        }


_MATH_EXPR_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*[\+\-\*/]\s*\d+(?:\.\d+)?(?:\s*[\+\-\*/]\s*\d+(?:\.\d+)?)*)\b")


class AegisResearchAgent:
    """Budgeted ReAct Tool-Use Agent operating strictly inside AegisRAG's Privacy & Pre-Fusion RBAC Boundary.

    Tools exposed to the agent:
      1. `tri_modal_search(query, top_k)` — Dense FAISS + BM25 + ACL-Pruned Entity Graph 3-way RRF search
      2. `graph_hop(query, max_hops)`     — Explicit 2-hop entity-relation traversal with explainable paths
      3. `safe_calculator(expression)`    — AST-verified numeric calculation to eliminate LLM math hallucinations
      4. `verify_claims(draft_answer)`    — Mid-loop claim & numeric faithfulness verification against gathered evidence
    """

    REACT_SYSTEM_PROMPT = (
        "You are AegisResearchAgent, a privacy-bounded enterprise research agent. "
        "At each step respond with STRICT JSON using EITHER:\n"
        '{"thought": "...", "action": "tri_modal_search|graph_hop|safe_calculator|verify_claims", "action_input": {...}}\n'
        "OR when you have sufficient verified evidence:\n"
        '{"thought": "...", "final_answer": "..."}\n'
        "Never leak filenames, internal paths, or PII."
    )

    def __init__(self, engine: AgenticRAGEngine, *, max_steps: int = 5) -> None:
        self.engine = engine
        self.max_steps = max_steps

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "tri_modal_search",
                "description": "Search private corpus using Dense FAISS + BM25 + Entity Graph 3-way RRF under RBAC.",
                "parameters": {"query": "str", "top_k": "int"},
            },
            {
                "name": "graph_hop",
                "description": "Execute ACL-pruned 2-hop entity knowledge graph diffusion for cross-document reasoning.",
                "parameters": {"query": "str", "max_hops": "int"},
            },
            {
                "name": "safe_calculator",
                "description": "Evaluate exact arithmetic expressions safely via AST.",
                "parameters": {"expression": "str"},
            },
            {
                "name": "verify_claims",
                "description": "Verify factual and numeric claims in a draft answer against gathered evidence.",
                "parameters": {"draft_answer": "str"},
            },
        ]

    def _execute_tool(
        self,
        action: str,
        args: Dict[str, Any],
        *,
        access_context: Optional[AccessContext],
        gathered_evidence: List[str],
        tracer: TraceContext,
    ) -> str:
        with tracer.span(f"tool:{action}", **args):
            if action == "tri_modal_search":
                res = self.engine.search(
                    str(args.get("query", "")),
                    top_k=int(args.get("top_k", 4)),
                    access_context=access_context,
                )
                for item in res.get("results", []):
                    if item.get("content") and item["content"] not in gathered_evidence:
                        gathered_evidence.append(item["content"])
                return json.dumps(
                    {
                        "hits": len(res.get("results", [])),
                        "crag": res.get("agentic_trace", {}).get("verdict"),
                        "snippets": [r["content"][:220] for r in res.get("results", [])[:3]],
                    },
                    ensure_ascii=False,
                )

            if action == "graph_hop":
                allowed = self.engine.vector_store.permitted_indices(access_context)
                ghits = self.engine.retriever.graph.search(
                    str(args.get("query", "")),
                    top_k=5,
                    allowed_indices=allowed,
                    max_hops=int(args.get("max_hops", 2)),
                )
                paths: List[str] = []
                for gh in ghits:
                    paths.extend(gh.hop_paths)
                    chunk = self.engine.vector_store.chunks[gh.chunk_idx]
                    txt = chunk.parent_content or chunk.content
                    if txt not in gathered_evidence:
                        gathered_evidence.append(txt)
                return json.dumps(
                    {"graph_hits": len(ghits), "hop_paths": sorted(set(paths))[:6]},
                    ensure_ascii=False,
                )

            if action == "safe_calculator":
                val = safe_eval_math(str(args.get("expression", "0")))
                return json.dumps({"result": val})

            if action == "verify_claims":
                rep = self.engine.verifier.verify(str(args.get("draft_answer", "")), gathered_evidence)
                return json.dumps(rep.to_dict(), ensure_ascii=False)

            return json.dumps({"error": f"Unknown tool: {action}"})

    def run(
        self,
        question: str,
        *,
        access_context: Optional[AccessContext] = None,
    ) -> AgentRunResult:
        """Execute a budgeted ReAct trajectory with loop guard, privacy firewall, and full span tracing."""
        tracer = TraceContext()
        if not self.engine.is_initialized:
            self.engine.initialize()

        with tracer.span("agent_run", max_steps=self.max_steps):
            # Step 0: Prompt Injection Firewall
            with tracer.span("injection_firewall"):
                inj = self.engine.guardrails.scan_injection(question)
                if inj.blocked:
                    ans = self.engine.ask(question, use_history=False, use_cache=False, access_context=access_context)
                    return AgentRunResult(
                        answer=ans.answer,
                        steps=[],
                        trace=tracer.summary(),
                        privacy_report=ans.privacy_report,
                        verification=ans.verification,
                        termination_reason="blocked_by_firewall",
                    )

            sanitized_q, report = self.engine.guardrails.sanitize_input(question)
            steps: List[AgentStep] = []
            gathered_evidence: List[str] = []
            seen_actions: set[str] = set()
            final_answer = ""
            termination = "completed"

            # Generative LLM ReAct loop when a real model is active
            if not isinstance(self.engine.llm, ExtractiveFallbackLLM):
                messages: List[Dict[str, str]] = [
                    {"role": "system", "content": self.REACT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Question: {sanitized_q}\nAvailable tools: {json.dumps(self.tool_schemas())}"},
                ]
                for idx in range(1, self.max_steps + 1):
                    with tracer.span(f"react_step_{idx}"):
                        raw = self.engine.llm.generate(messages, temperature=0.1)
                        match = re.search(r"\{.*\}", raw, re.DOTALL)
                        if not match:
                            final_answer = raw
                            break
                        try:
                            decision = json.loads(match.group(0))
                        except json.JSONDecodeError:
                            final_answer = raw
                            break

                        if "final_answer" in decision:
                            final_answer = str(decision["final_answer"])
                            break

                        action = str(decision.get("action", "tri_modal_search"))
                        action_input = decision.get("action_input") or {}
                        sig = f"{action}:{json.dumps(action_input, sort_keys=True)}"
                        if sig in seen_actions:
                            termination = "loop_prevented"
                            break
                        seen_actions.add(sig)

                        obs = self._execute_tool(
                            action,
                            action_input,
                            access_context=access_context,
                            gathered_evidence=gathered_evidence,
                            tracer=tracer,
                        )
                        steps.append(AgentStep(idx, str(decision.get("thought", "")), action, action_input, obs))
                        messages.append({"role": "assistant", "content": raw})
                        messages.append({"role": "user", "content": f"Observation: {obs}"})
                else:
                    termination = "max_steps_reached"
            else:
                # Deterministic multi-step research policy for offline preview / CI testing
                # Step 1: Tri-Modal Search
                obs1 = self._execute_tool(
                    "tri_modal_search",
                    {"query": sanitized_q, "top_k": 4},
                    access_context=access_context,
                    gathered_evidence=gathered_evidence,
                    tracer=tracer,
                )
                steps.append(AgentStep(1, "Run tri-modal RRF retrieval under RBAC & privacy policy.", "tri_modal_search", {"query": sanitized_q, "top_k": 4}, obs1))

                # Step 2: 2-Hop ACL-Pruned Entity Graph Traversal for cross-document context
                obs2 = self._execute_tool(
                    "graph_hop",
                    {"query": sanitized_q, "max_hops": 2},
                    access_context=access_context,
                    gathered_evidence=gathered_evidence,
                    tracer=tracer,
                )
                steps.append(AgentStep(2, "Traverse 2-hop ACL-pruned entity graph for cross-document linkages.", "graph_hop", {"query": sanitized_q, "max_hops": 2}, obs2))

                # Step 3 (Optional): Exact AST arithmetic evaluation if the query contains numeric expressions
                math_match = _MATH_EXPR_RE.search(sanitized_q)
                calc_note = ""
                if math_match:
                    expr = math_match.group(1)
                    obs_calc = self._execute_tool(
                        "safe_calculator",
                        {"expression": expr},
                        access_context=access_context,
                        gathered_evidence=gathered_evidence,
                        tracer=tracer,
                    )
                    steps.append(AgentStep(len(steps) + 1, f"Compute exact arithmetic for `{expr}` via AST sandbox.", "safe_calculator", {"expression": expr}, obs_calc))
                    calc_note = f"\n- Exact computed value (`{expr}`): {json.loads(obs_calc)['result']}"

                rag_ans = self.engine.ask(sanitized_q, top_k=5, use_history=False, use_cache=False, access_context=access_context)
                final_answer = rag_ans.answer + calc_note

                # Step 4: Self-Reflection Claim & Numeric Grounding Verification
                obs_ver = self._execute_tool(
                    "verify_claims",
                    {"draft_answer": final_answer},
                    access_context=access_context,
                    gathered_evidence=gathered_evidence,
                    tracer=tracer,
                )
                steps.append(AgentStep(len(steps) + 1, "Self-verify factual claims and numeric figures against gathered evidence.", "verify_claims", {"draft_answer": final_answer[:120]}, obs_ver))

            with tracer.span("egress_scrub_and_verify"):
                if not final_answer:
                    rag_ans = self.engine.ask(sanitized_q, top_k=5, use_history=False, use_cache=False, access_context=access_context)
                    final_answer = rag_ans.answer
                safe_answer, report = self.engine.guardrails.scrub_output(final_answer, report)
                verification = self.engine.verifier.verify(safe_answer, gathered_evidence)
                self.engine.guardrails.record_audit(
                    "agent_run",
                    question,
                    report,
                    {"steps": len(steps), "termination": termination, "faithfulness": verification.faithfulness_score},
                )

        return AgentRunResult(
            answer=safe_answer,
            steps=steps,
            trace=tracer.summary(),
            privacy_report=report.to_dict(),
            verification=verification.to_dict(),
            termination_reason=termination,
        )
