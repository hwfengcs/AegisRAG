"""ACL-Aware Entity-Relation Knowledge Graph for Multi-Hop Retrieval (GraphRAG-Lite with Zero Transitive ACL Leakage)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from aegis_rag.ingestion.chunker import DocumentChunk
from aegis_rag.privacy.rbac import AccessContext

# High-precision bilingual technical/regulatory entity extractors
_ACRONYM_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}[A-Z0-9_\-]*|SHA-256|EU\s+AI\s+Act|SOC\s+2|45\s+CFR|C[1-5]|R[1-5])\b")
_TITLE_PHRASE_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
_CJK_ENTITY_RE = re.compile(
    r"(?:零泄露|伪名化|哈希链|混合检索|倒数排名融合|父子层次|多租户|密级过滤|提示词注入|合规审计|适当性|最大边际相关性|向量检索|重排)"
)

_ENTITY_STOP = {
    "The", "This", "That", "These", "Those", "Executive Summary", "Purpose", "Scope",
    "Overview", "Outlook", "Sample", "Layer", "Section", "Global", "Financial",
}


def extract_entities(text: str) -> List[str]:
    """Extract normalized domain entities (acronyms, multi-word proper concepts, and CJK technical terms)."""
    found: Set[str] = set()
    for m in _ACRONYM_ENTITY_RE.finditer(text):
        tok = m.group(0).strip()
        if len(tok) >= 2 and tok not in _ENTITY_STOP:
            found.add(tok.upper())
    for m in _TITLE_PHRASE_RE.finditer(text):
        phrase = m.group(0).strip()
        if phrase not in _ENTITY_STOP and len(phrase) >= 5:
            found.add(phrase.lower())
    for m in _CJK_ENTITY_RE.finditer(text):
        found.add(m.group(0))
    return sorted(found)


@dataclass
class GraphHit:
    chunk_idx: int
    score: float
    matched_entities: List[str] = field(default_factory=list)
    hop_paths: List[str] = field(default_factory=list)


class EntityGraphIndex:
    """In-memory Entity-Chunk Bipartite & Entity-Entity Co-occurrence Graph with Per-Edge ACL Pruning.

    Unlike naive GraphRAG where 2-hop graph walks can traverse restricted edges across Chinese Walls,
    every entity-chunk incidence and entity-entity edge is filtered against `allowed_indices` BEFORE diffusion.
    """

    def __init__(self, damping: float = 0.55) -> None:
        self.damping = damping
        self._entity_to_chunks: Dict[str, Set[int]] = defaultdict(set)
        self._chunk_to_entities: Dict[int, Set[str]] = defaultdict(set)
        # Edge map: (u, v) -> set of chunk indices supporting that co-occurrence edge
        self._adj: Dict[str, Dict[str, Set[int]]] = defaultdict(lambda: defaultdict(set))
        self._num_chunks: int = 0

    def build(self, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        self._entity_to_chunks.clear()
        self._chunk_to_entities.clear()
        self._adj.clear()
        self._num_chunks = len(chunks)

        for idx, chunk in enumerate(chunks):
            entities = extract_entities(chunk.content)
            for ent in entities:
                self._entity_to_chunks[ent].add(idx)
                self._chunk_to_entities[idx].add(ent)
            # Build co-occurrence edges anchored to chunk idx (so ACL can prune per edge!)
            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    u, v = entities[i], entities[j]
                    self._adj[u][v].add(idx)
                    self._adj[v][u].add(idx)

        return self.stats()

    def _entity_idf(self, entity: str) -> float:
        df = len(self._entity_to_chunks.get(entity, ()))
        if df == 0 or self._num_chunks == 0:
            return 0.0
        return math.log(1.0 + (self._num_chunks + 1.0) / (df + 1.0))

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        allowed_indices: Optional[Set[int]] = None,
        max_hops: int = 2,
    ) -> List[GraphHit]:
        """Execute ACL-pruned 2-hop entity diffusion and score chunks by IDF-weighted entity reachability."""
        if self._num_chunks == 0:
            return []

        seed_entities = set(extract_entities(query))
        # Also match partial lowercase query substrings against known entity nodes
        q_lower = query.lower()
        for ent in self._entity_to_chunks:
            if len(ent) >= 3 and ent.lower() in q_lower:
                seed_entities.add(ent)

        if not seed_entities:
            return []

        # Step 1: 1-hop activation on seed entities
        entity_weights: Dict[str, float] = {}
        entity_paths: Dict[str, str] = {}
        for ent in seed_entities:
            if ent in self._entity_to_chunks:
                w = self._entity_idf(ent)
                entity_weights[ent] = max(entity_weights.get(ent, 0.0), w)
                entity_paths[ent] = ent

        # Step 2: ACL-pruned 2-hop diffusion across authorized supporting edges ONLY
        if max_hops >= 2:
            hop1_entities = list(entity_weights.items())
            for u, u_weight in hop1_entities:
                for v, edge_chunks in self._adj.get(u, {}).items():
                    if v in seed_entities:
                        continue
                    # Enforce pre-fusion ACL on EVERY traversed edge (prevents transitive Chinese Wall leak!)
                    permitted_edges = edge_chunks if allowed_indices is None else (edge_chunks & allowed_indices)
                    if not permitted_edges:
                        continue
                    transferred = u_weight * self.damping * (self._entity_idf(v) / (1.0 + math.log(1.0 + len(self._adj[u]))))
                    if transferred > entity_weights.get(v, 0.0):
                        entity_weights[v] = transferred
                        entity_paths[v] = f"{u} -> {v}"

        # Step 3: Aggregate authorized chunk scores from activated entity frontier
        chunk_scores: Dict[int, float] = defaultdict(float)
        chunk_entities: Dict[int, List[str]] = defaultdict(list)
        chunk_paths: Dict[int, List[str]] = defaultdict(list)

        for ent, weight in entity_weights.items():
            supporting = self._entity_to_chunks.get(ent, set())
            permitted = supporting if allowed_indices is None else (supporting & allowed_indices)
            for idx in permitted:
                chunk_scores[idx] += weight
                chunk_entities[idx].append(ent)
                if ent in entity_paths:
                    chunk_paths[idx].append(entity_paths[ent])

        ranked = sorted(chunk_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        return [
            GraphHit(
                chunk_idx=idx,
                score=round(score, 6),
                matched_entities=sorted(set(chunk_entities[idx]))[:6],
                hop_paths=sorted(set(chunk_paths[idx]))[:4],
            )
            for idx, score in ranked
        ]

    def stats(self) -> Dict[str, Any]:
        edge_count = sum(len(nbrs) for nbrs in self._adj.values()) // 2
        return {
            "entities": len(self._entity_to_chunks),
            "edges": edge_count,
            "indexed_chunks": self._num_chunks,
        }


def compute_allowed_indices(chunks: List[DocumentChunk], access: Optional[AccessContext]) -> Optional[Set[int]]:
    if access is None:
        return None
    return {idx for idx, c in enumerate(chunks) if access.permits(c.get_security_label())}
