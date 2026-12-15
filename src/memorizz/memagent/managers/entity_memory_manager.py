# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Entity memory management for MemAgent."""

import logging
from typing import Any, Dict, List, Optional, Sequence

from ...long_term.semantic.entity_memory import EntityMemory

logger = logging.getLogger(__name__)


# What the model reads when it names an entity by an ID this conversation's
# memory doesn't hold (a hallucinated or another scope's ID) and gives no name.
UNKNOWN_ENTITY_ID = (
    "No entity with that entity_id is in this conversation's memory. Pass the "
    "entity's name instead (without entity_id), or find its ID with "
    "entity_memory_lookup."
)


def _with_event_date(attribute: Dict[str, Any]) -> Any:
    """An event's value with the day it happened, so the model can answer
    "when did I...?": ``Ran a 10k (on 2026-04-19)``. An event whose time
    words named no day keeps those words: ``(recently)``."""
    value = attribute.get("value")
    if attribute.get("kind") != "event" or not isinstance(value, str):
        return value
    day = str(attribute.get("valid_from") or "")[:10]
    if len(day) == 10 and day[4] == "-" and day not in value:
        return f"{value} (on {day})"
    said = str(attribute.get("when_said") or "").strip()
    if said and not day and said.lower() not in value.lower():
        return f"{value} ({said})"
    return value


class EntityMemoryManager:
    """Simple wrapper that exposes entity memory operations to MemAgent."""

    def __init__(self, memory_provider=None):
        self.memory_provider = memory_provider
        self._entity_memory: Optional[EntityMemory] = None

        if memory_provider and self._provider_supports_entity_memory(memory_provider):
            try:
                self._entity_memory = EntityMemory(memory_provider)
                logger.debug("Entity memory manager initialized")
            except Exception as exc:
                logger.warning(f"Failed to initialize entity memory: {exc}")

    def set_history_limit(self, limit: int) -> None:
        """How many replaced values each attribute keeps (EntityPolicy)."""
        if self._entity_memory is not None:
            self._entity_memory.attribute_history_limit = max(0, int(limit))

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def is_enabled(self) -> bool:
        return self._entity_memory is not None

    def build_context_with_diagnostics(
        self,
        query: str,
        memory_id: Optional[str],
        limit: int = 3,
        user_id: Optional[str] = None,
        self_identity_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return prompt profiles plus content-free retrieval diagnostics.

        With ``self_identity_key`` (an agent whose entity memory holds only
        its user, ``EntityPolicy(subjects="self")``) the one profile record is
        read by its key: no query embedding and no vector search per turn.
        """
        if self_identity_key and self.is_enabled():
            record = self._entity_memory.get_by_identity_key(
                self_identity_key, memory_id=memory_id, user_id=user_id
            )
            profiles = (
                [self._simplify_record(record)]
                if record and record.get("entity_id") and record.get("attributes")
                else []
            )
            return {
                "profiles": profiles,
                "retrieval": {
                    "selector": "self_identity",
                    "retrieval_mode": "exact",
                    "semantic_attempted": False,
                    "fallback_used": False,
                    "match_count": len(profiles),
                    "degraded": False,
                    "degraded_reason": None,
                    "scope": {
                        "memory_id_bound": memory_id is not None,
                        "user_id_bound": user_id is not None,
                    },
                },
            }
        if not self.is_enabled() or not query:
            return {
                "profiles": [],
                "retrieval": {
                    "retrieval_mode": "disabled" if not self.is_enabled() else "exact",
                    "match_count": 0,
                    "degraded": not self.is_enabled(),
                    "degraded_reason": (
                        "entity_memory_disabled"
                        if not self.is_enabled()
                        else "empty_query"
                    ),
                },
            }

        records, diagnostics = self._entity_memory.search_entities_with_diagnostics(
            query, limit=limit, memory_id=memory_id, user_id=user_id
        )
        if diagnostics.get("fallback_used"):
            logger.info(
                "Entity context retrieval fallback " "(mode=%s, reason=%s, matches=%s)",
                diagnostics.get("retrieval_mode"),
                diagnostics.get("degraded_reason"),
                diagnostics.get("match_count"),
            )
        profiles = [
            self._simplify_record(record)
            for record in records
            if record and record.get("entity_id")
        ]
        diagnostics["match_count"] = len(profiles)
        return {"profiles": profiles, "retrieval": diagnostics}

    def lookup_entities_with_diagnostics(
        self,
        *,
        entity_id: Optional[str] = None,
        name: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 5,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Lookup entities and return safe metadata for traces/observability."""
        safe_limit = max(1, min(int(limit or 5), 100))
        base_diagnostics: Dict[str, Any] = {
            "selector": "list",
            "retrieval_mode": "exact",
            "fallback_used": False,
            "match_count": 0,
            "legacy_scope_match_count": 0,
            "degraded": False,
            "degraded_reason": None,
            "scope": {
                "memory_id_bound": memory_id is not None,
                "user_id_bound": user_id is not None,
            },
        }
        if not self.is_enabled():
            base_diagnostics.update(
                {
                    "degraded": True,
                    "degraded_reason": "entity_memory_disabled",
                }
            )
            return {"matches": [], "retrieval": base_diagnostics}

        if entity_id:
            base_diagnostics["selector"] = "entity_id"
            record = self._entity_memory.get_entity(
                entity_id, memory_id=memory_id, user_id=user_id
            )
            records = [record] if record else []

        elif name:
            base_diagnostics["selector"] = "name"
            record = self._entity_memory.get_entity_by_name(
                name, memory_id=memory_id, user_id=user_id
            )
            records = [record] if record else []

        elif query:
            (
                records,
                query_diagnostics,
            ) = self._entity_memory.search_entities_with_diagnostics(
                query,
                limit=safe_limit,
                memory_id=memory_id,
                user_id=user_id,
            )
            matches = [
                self._simplify_record(record)
                for record in records
                if record and record.get("entity_id")
            ]
            query_diagnostics["match_count"] = len(matches)
            return {"matches": matches, "retrieval": query_diagnostics}

        else:
            records = self._entity_memory.list_entities(
                memory_id=memory_id, user_id=user_id
            )[:safe_limit]

        matches = [
            self._simplify_record(record)
            for record in records
            if record and record.get("entity_id")
        ]
        base_diagnostics.update(
            {
                "match_count": len(matches),
                "legacy_scope_match_count": 0,
            }
        )
        return {"matches": matches, "retrieval": base_diagnostics}

    def upsert_entity_from_tool(
        self,
        *,
        entity_id: Optional[str],
        name: Optional[str],
        entity_type: Optional[str],
        attributes: Optional[Sequence[Dict[str, Any]]],
        relations: Optional[Sequence[Dict[str, Any]]],
        metadata: Optional[Dict[str, Any]],
        memory_id: str,
        user_id: Optional[str] = None,
        identity_key: Optional[str] = None,
        report: bool = False,
        source_level: int = 2,
    ) -> Any:
        """Persist entity updates triggered via the built-in tool.

        ``source_level`` is 2 by default: the model calls this tool when the
        user states or corrects a fact in conversation, so the write ranks
        as stated by the user, above an inference and below the host.

        ``identity_key`` is host authority (for example
        ``"authenticated_user"``), added by the application around the tool
        call; the model-visible tool never accepts it. With it, updates land on
        the one canonical record for that identity.

        Returns the entity_id, or with ``report=True`` the dict of
        :meth:`EntityMemory.upsert_entity_with_report` (``entity_id`` and what
        the vector covers).
        """
        if not self.is_enabled():
            raise RuntimeError("Entity memory is not enabled for this provider.")
        if not memory_id:
            raise ValueError("memory_id is required to store entity updates.")
        if entity_id and not self._entity_memory.get_entity(
            entity_id, memory_id=memory_id, user_id=user_id
        ):
            # An LLM may only update an ID that it could resolve inside the
            # server-bound tenant scope. This prevents an attacker-supplied or
            # hallucinated ID from overwriting a different tenant in providers
            # that use entity_id as their physical upsert key. The unknown ID
            # is dropped, and the update lands by name inside this scope: the
            # host's canonical identity, the name given, or a name the model
            # passed as the ID.
            if not identity_key and not name:
                named = self._entity_memory.get_entity_by_name(
                    entity_id, memory_id=memory_id, user_id=user_id
                )
                if not named or not named.get("entity_id"):
                    raise ValueError(UNKNOWN_ENTITY_ID)
                entity_id = named["entity_id"]
            else:
                entity_id = None

        result = self._entity_memory.upsert_entity_with_report(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
            attributes=attributes,
            relations=relations,
            metadata=metadata,
            identity_key=identity_key,
            memory_id=memory_id,
            user_id=user_id,
            source_level=source_level,
        )
        return result if report else result["entity_id"]

    def has_entities(
        self, *, memory_id: Optional[str], user_id: Optional[str] = None
    ) -> bool:
        """Whether the scope holds any entity (cached briefly per scope).
        True when entity memory is off or the store cannot tell."""
        if not self.is_enabled():
            return True
        return self._entity_memory.has_entities(memory_id=memory_id, user_id=user_id)

    def summarize_for_prompt(self, profiles: List[Dict[str, Any]]) -> str:
        """Format entity profiles for inclusion in the system prompt."""
        if not profiles:
            return ""

        lines: List[str] = []
        for profile in profiles:
            attr_pairs = [
                f"{key}: {value}"
                for key, value in profile.get("attributes", {}).items()
            ]
            attr_text = (
                "; ".join(attr_pairs) if attr_pairs else "No attributes recorded"
            )
            entity_line = (
                f"- {profile.get('name') or profile.get('entity_id')}: {attr_text}"
            )
            if profile.get("relations"):
                relations = ", ".join(
                    f"{rel.get('relation_type')}->{rel.get('entity_id')}"
                    for rel in profile["relations"]
                    if rel.get("entity_id")
                )
                if relations:
                    entity_line += f" | Relations: {relations}"
            lines.append(entity_line)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _simplify_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        if not record:
            return {}

        attribute_map = {
            attr.get("name"): _with_event_date(attr)
            for attr in record.get("attributes", [])
            if attr.get("name")
        }
        relations = [
            {
                "entity_id": rel.get("entity_id"),
                "relation_type": rel.get("relation_type"),
                "confidence": rel.get("confidence"),
            }
            for rel in record.get("relations", [])
            if rel.get("entity_id") and rel.get("relation_type")
        ]

        simplified = {
            "entity_id": record.get("entity_id"),
            "name": record.get("name"),
            "entity_type": record.get("entity_type"),
            "attributes": attribute_map,
            "relations": relations,
            "updated_at": record.get("updated_at"),
        }
        if "score" in record:
            simplified["score"] = record["score"]
        return simplified

    def _provider_supports_entity_memory(self, provider: Any) -> bool:
        """Best-effort detection for providers that expose entity memory."""
        if provider is None:
            return False

        support_fn = getattr(provider, "supports_entity_memory", None)
        if callable(support_fn):
            try:
                return bool(support_fn())
            except Exception as exc:
                logger.debug(f"supports_entity_memory check failed: {exc}")

        return hasattr(provider, "entity_memory_collection")
