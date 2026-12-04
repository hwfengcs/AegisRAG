"""Pre-fusion Multi-Tenant RBAC & Security Clearance Access Control."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, FrozenSet, Iterable, Optional


class ClearanceLevel(IntEnum):
    """Hierarchical enterprise data classification tiers."""

    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED = 3


@dataclass(frozen=True)
class SecurityLabel:
    """Attached to each document/chunk at ingestion time and enforced BEFORE ranking."""

    tenant_id: str = "default"
    clearance: ClearanceLevel = ClearanceLevel.INTERNAL
    allowed_roles: FrozenSet[str] = field(default_factory=frozenset)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "clearance": int(self.clearance),
            "allowed_roles": sorted(self.allowed_roles),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SecurityLabel":
        if not data:
            return cls()
        return cls(
            tenant_id=str(data.get("tenant_id", "default")),
            clearance=ClearanceLevel(int(data.get("clearance", ClearanceLevel.INTERNAL))),
            allowed_roles=frozenset(data.get("allowed_roles", [])),
        )


@dataclass(frozen=True)
class AccessContext:
    """Caller security principal evaluated prior to dense/sparse retrieval fusion."""

    tenant_id: str = "default"
    clearance: ClearanceLevel = ClearanceLevel.RESTRICTED
    roles: FrozenSet[str] = field(default_factory=frozenset)

    @classmethod
    def create(
        cls,
        tenant_id: str = "default",
        clearance: int | ClearanceLevel = ClearanceLevel.RESTRICTED,
        roles: Optional[Iterable[str]] = None,
    ) -> "AccessContext":
        return cls(
            tenant_id=tenant_id,
            clearance=ClearanceLevel(int(clearance)),
            roles=frozenset(roles or ()),
        )

    def permits(self, label: SecurityLabel) -> bool:
        """Return True iff the principal is authorized to retrieve chunks bearing `label`."""
        if label.tenant_id != self.tenant_id:
            return False
        if int(self.clearance) < int(label.clearance):
            return False
        if label.allowed_roles and not (self.roles & label.allowed_roles):
            return False
        return True

    def cache_key_part(self) -> str:
        role_str = ",".join(sorted(self.roles))
        return f"{self.tenant_id}:L{int(self.clearance)}:{role_str}"
