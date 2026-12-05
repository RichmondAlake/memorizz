# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Deterministic seed selection for the MemoRizz prospection loop.

Candidate seeds are ranked by configured drive weights (adapted from outcome
traces) across real stored memories:

1. ``commitment`` — open commitments or unresolved requests in conversation / summaries
2. ``deadline`` — dated events, time-bound follow-ups, approaching deadlines
3. ``activity`` — what the user is actively viewing / working on
4. ``failure`` — recent tool errors (``TOOL_LOG``) or failed workflows (``WORKFLOW_MEMORY``)
5. ``source`` — connected declared read-only external sources
6. ``important`` — memories flagged with high importance or recently updated entities/facts
7. ``pattern`` — recurring user habits (when ``policy.predict=True``)

Every seed carries a real, traceable ``source_memory_id`` so the recombiner can
cite verified sources when writing a prospect.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from ..enums import MemoryType
from .models import ProspectSeed
from .policy import ProspectionPolicy
from .store import effective_seed_weight, parse_epoch

logger = logging.getLogger(__name__)

_COMMITMENT_RE = re.compile(
    r"\b("
    r"i['’]?ll|i will|we['’]?ll|we should|need to|have to|must|don['’]?t forget|"
    r"remind me|follow[\s-]?up|todo|to-do|action item|promise|plan to|planning to|"
    r"still need|book|schedule|prepare|draft|send|check back|revisit|pending"
    r")\b",
    re.IGNORECASE,
)

_DEADLINE_RE = re.compile(
    r"\b("
    r"by\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"tomorrow|tonight|eod|end of (?:day|week|month)|next week|\d{1,2}\s+\w+|\w+\s+\d{1,2})|"
    r"deadline|due\s+(?:on|by|in|tomorrow|next)|expires?|before\s+\w+|"
    r"on\s+\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*|"
    r"\b20\d{2}-\d{2}-\d{2}\b"
    r")\b",
    re.IGNORECASE,
)


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _row_id(row: Dict[str, Any], *keys: str) -> str:
    for key in (*keys, "_id", "id"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return hashlib.sha256(
        json.dumps(row, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def _row_text(row: Any) -> str:
    if not isinstance(row, dict):
        return str(row or "")
    if row.get("name") and (row.get("attributes") or row.get("entity_type")):
        facts = []
        for item in row.get("attributes") or []:
            if isinstance(item, dict) and item.get("name"):
                facts.append(f"{item.get('name')}: {item.get('value')}")
        return (
            f"{row.get('name')} ({row.get('entity_type') or 'entity'}): "
            + "; ".join(facts)
        )
    for key in ("text", "content", "summary_content", "summary", "description"):
        value = row.get(key)
        if isinstance(value, dict):
            value = value.get("content") or value.get("text")
        if isinstance(value, str) and value.strip():
            return value
    return ""


class SeedSelector:
    """Rank candidate memory seeds for one prospection pass."""

    def __init__(self, agent: Any):
        self.agent = agent

    def _history_rows(
        self,
        memory_id: Optional[str],
        thread_id: Optional[str],
        user_id: Optional[str],
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        provider = getattr(self.agent, "memory_provider", None)
        read = getattr(
            provider, "retrieve_conversation_history_ordered_by_timestamp", None
        )
        if not callable(read) or not memory_id:
            return []
        kwargs: Dict[str, Any] = {"limit": limit}
        if thread_id:
            kwargs["thread_id"] = thread_id
        if user_id is not None or getattr(self.agent, "multi_tenant", False):
            kwargs["user_id"] = user_id
        try:
            rows = read(memory_id, **kwargs) or []
        except Exception as exc:
            logger.debug("Seed conversation read skipped: %s", exc)
            return []
        return [r for r in rows if isinstance(r, dict)][-limit:]

    def _list_rows(
        self,
        memory_type: MemoryType,
        *,
        memory_id: Optional[str],
        user_id: Optional[str],
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        provider = getattr(self.agent, "memory_provider", None)
        if provider is None:
            return []
        try:
            kwargs: Dict[str, Any] = {}
            if user_id is not None or getattr(self.agent, "multi_tenant", False):
                kwargs["user_id"] = user_id
            rows = provider.list_all(memory_type, **kwargs) or []
        except TypeError:
            try:
                rows = provider.list_all(memory_type) or []
            except Exception:
                return []
        except Exception:
            return []

        agent_id = str(getattr(self.agent, "agent_id", "") or "")
        filtered: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if (
                agent_id
                and row.get("agent_id")
                and str(row.get("agent_id")) != agent_id
            ):
                continue
            if (
                memory_id
                and row.get("memory_id")
                and str(row.get("memory_id")) != str(memory_id)
                and memory_type not in (MemoryType.KNOWLEDGE_BASE, MemoryType.SKILLBOX)
            ):
                continue
            filtered.append(row)
        filtered.sort(
            key=lambda r: parse_epoch(
                r.get("updated_at") or r.get("timestamp") or r.get("created_at")
            )
            or 0.0,
            reverse=True,
        )
        return filtered[:limit]

    def select(
        self,
        *,
        policy: ProspectionPolicy,
        state: Dict[str, Any],
        activity: Optional[Dict[str, str]] = None,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        scan_tool_names: Optional[List[str]] = None,
    ) -> Tuple[List[ProspectSeed], Dict[str, Dict[str, str]], str]:
        """Select top ranked seeds, evidence lookup map, and memory fingerprint.

        Returns ``(seeds, source_catalog, fingerprint)``.
        ``source_catalog`` maps every real ``source_memory_id`` to
        ``{"label": ..., "url": ..., "kind": ...}``.
        """
        candidates: List[ProspectSeed] = []
        source_catalog: Dict[str, Dict[str, str]] = {}
        fp_parts: List[Any] = []

        # 1. Explicit live activity seed
        act = activity or {}
        if act.get("text") or act.get("title"):
            act_digest = hashlib.sha256(
                json.dumps(act, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
            src_id = f"activity:{act_digest}"
            weight = effective_seed_weight("activity", policy, state)
            summary = _clip(
                f"{act.get('title', '')}: {act.get('text', '')}".strip(": "), 280
            )
            source_catalog[src_id] = {
                "label": act.get("title") or "Current activity",
                "url": act.get("url") or "",
                "kind": "activity",
            }
            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind="activity",
                    summary=summary,
                    memory_type="activity",
                    priority=weight,
                )
            )
            fp_parts.append(("activity", act_digest))

        # 2. Episodic conversation rows -> commitments, deadlines, important
        history = self._history_rows(memory_id, thread_id, user_id, limit=20)
        for idx, row in enumerate(reversed(history)):
            role = str(row.get("role") or "").lower()
            if role not in ("user", "assistant"):
                continue
            text = _row_text(row)
            if not text.strip():
                continue
            rid = _row_id(row)
            src_id = f"conversation_memory:{rid}"
            source_catalog[src_id] = {
                "label": f"Conversation ({role})",
                "url": "",
                "kind": "episodic",
            }
            fp_parts.append(
                (src_id, row.get("updated_at") or row.get("timestamp") or text[:80])
            )

            has_deadline = bool(_DEADLINE_RE.search(text))
            has_commitment = bool(_COMMITMENT_RE.search(text))
            imp = float(row.get("importance") or 0.0)
            recency_bonus = max(0.0, 0.15 - (idx * 0.01))

            if has_deadline:
                kind = "deadline"
                priority = (
                    effective_seed_weight("deadline", policy, state)
                    + recency_bonus
                    + 0.05
                )
            elif has_commitment:
                kind = "commitment"
                priority = (
                    effective_seed_weight("commitment", policy, state) + recency_bonus
                )
            elif imp >= 0.7:
                kind = "important"
                priority = (
                    effective_seed_weight("important", policy, state) * imp
                    + recency_bonus
                )
            elif idx < 2 and len(text.strip()) >= 20:
                # Always keep the latest substantive exchange eligible as a commitment/context seed
                kind = "commitment"
                priority = (
                    effective_seed_weight("commitment", policy, state) * 0.75
                    + recency_bonus
                )
            else:
                continue

            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind=kind,
                    summary=_clip(f"[{role}] {text}", 280),
                    memory_type=MemoryType.CONVERSATION_MEMORY.value,
                    timestamp=str(row.get("timestamp") or row.get("created_at") or ""),
                    priority=min(1.5, priority),
                )
            )

        # 3. Summaries -> commitments & deadlines
        for row in self._list_rows(
            MemoryType.SUMMARIES, memory_id=memory_id, user_id=user_id, limit=6
        ):
            text = _row_text(row)
            if not text.strip():
                continue
            rid = _row_id(row, "summary_id")
            src_id = f"summaries:{rid}"
            source_catalog[src_id] = {"label": "Summary", "url": "", "kind": "episodic"}
            fp_parts.append((src_id, row.get("created_at") or text[:60]))
            kind = "deadline" if _DEADLINE_RE.search(text) else "commitment"
            priority = effective_seed_weight(kind, policy, state) * 0.85
            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind=kind,
                    summary=_clip(text, 280),
                    memory_type=MemoryType.SUMMARIES.value,
                    timestamp=str(row.get("created_at") or ""),
                    priority=priority,
                )
            )

        # 4. Failures & corrections -> failed TOOL_LOG and WORKFLOW_MEMORY
        for row in self._list_rows(
            MemoryType.TOOL_LOG, memory_id=memory_id, user_id=user_id, limit=12
        ):
            failed = (row.get("success") is False) or (
                str(row.get("outcome") or "").lower() == "error"
            )
            if not failed:
                continue
            rid = _row_id(row, "tool_log_id")
            src_id = f"tool_log:{rid}"
            tool_name = str(row.get("tool_name") or "tool")
            err = _clip(row.get("error") or row.get("result") or "failed", 200)
            source_catalog[src_id] = {
                "label": f"Failed tool call: {tool_name}",
                "url": "",
                "kind": "failure",
            }
            fp_parts.append((src_id, row.get("timestamp") or err[:60]))
            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind="failure",
                    summary=f"Tool {tool_name} failed: {err}",
                    memory_type=MemoryType.TOOL_LOG.value,
                    timestamp=str(row.get("timestamp") or ""),
                    priority=effective_seed_weight("failure", policy, state),
                )
            )

        for row in self._list_rows(
            MemoryType.WORKFLOW_MEMORY, memory_id=memory_id, user_id=user_id, limit=10
        ):
            if str(row.get("status") or "").lower() != "failed":
                continue
            rid = _row_id(row, "workflow_id")
            src_id = f"workflow_memory:{rid}"
            name = str(row.get("name") or rid)
            source_catalog[src_id] = {
                "label": f"Failed workflow: {name}",
                "url": "",
                "kind": "failure",
            }
            fp_parts.append((src_id, row.get("updated_at") or name))
            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind="failure",
                    summary=_clip(
                        f"Workflow {name} failed: {row.get('description') or row.get('user_query') or ''}",
                        280,
                    ),
                    memory_type=MemoryType.WORKFLOW_MEMORY.value,
                    timestamp=str(row.get("updated_at") or row.get("created_at") or ""),
                    priority=effective_seed_weight("failure", policy, state),
                )
            )

        # 5. Important semantic memories -> ENTITY_MEMORY and KNOWLEDGE_BASE
        for row in self._list_rows(
            MemoryType.ENTITY_MEMORY, memory_id=memory_id, user_id=user_id, limit=10
        ):
            text = _row_text(row)
            if not text.strip():
                continue
            rid = _row_id(row, "entity_id")
            src_id = f"entity_memory:{rid}"
            source_catalog[src_id] = {
                "label": str(row.get("name") or "Entity"),
                "url": "",
                "kind": "semantic",
            }
            fp_parts.append((src_id, row.get("updated_at") or text[:60]))
            kind = "deadline" if _DEADLINE_RE.search(text) else "important"
            priority = effective_seed_weight(kind, policy, state) * 0.8
            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind=kind,
                    summary=_clip(text, 280),
                    memory_type=MemoryType.ENTITY_MEMORY.value,
                    timestamp=str(row.get("updated_at") or row.get("created_at") or ""),
                    priority=priority,
                )
            )

        for row in self._list_rows(
            MemoryType.KNOWLEDGE_BASE, memory_id=memory_id, user_id=user_id, limit=10
        ):
            if str(row.get("status") or "").lower() == "superseded":
                continue
            text = _row_text(row)
            if not text.strip():
                continue
            imp = float(row.get("importance") or 0.5)
            has_cue = bool(_DEADLINE_RE.search(text) or _COMMITMENT_RE.search(text))
            if imp < 0.7 and not has_cue:
                continue
            rid = _row_id(row)
            src_id = f"knowledge_base:{rid}"
            source_catalog[src_id] = {
                "label": "Knowledge base",
                "url": "",
                "kind": "semantic",
            }
            fp_parts.append((src_id, row.get("updated_at") or text[:60]))
            kind = "deadline" if _DEADLINE_RE.search(text) else "important"
            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind=kind,
                    summary=_clip(text, 280),
                    memory_type=MemoryType.KNOWLEDGE_BASE.value,
                    timestamp=str(row.get("updated_at") or row.get("created_at") or ""),
                    priority=effective_seed_weight(kind, policy, state) * max(imp, 0.7),
                )
            )

        # 6. Connected read-only external sources
        for name in scan_tool_names or []:
            src_id = f"source:{name}"
            source_catalog[src_id] = {"label": name, "url": "", "kind": "source"}
            candidates.append(
                ProspectSeed(
                    memory_id=src_id,
                    kind="source",
                    summary=f"Connected read-only source tool: {name}",
                    memory_type="source",
                    priority=effective_seed_weight("source", policy, state),
                )
            )

        # 7. Recurring patterns when predict=True
        if policy.predict:
            routines = state.get("routines") or {}
            for slug, meta in list(routines.items())[:5]:
                if not isinstance(meta, dict):
                    continue
                src_id = f"pattern:{slug}"
                source_catalog[src_id] = {
                    "label": str(meta.get("title") or slug),
                    "url": "",
                    "kind": "pattern",
                }
                candidates.append(
                    ProspectSeed(
                        memory_id=src_id,
                        kind="pattern",
                        summary=(
                            f"Recurring pattern '{slug}' ({meta.get('title') or slug}), "
                            f"accepted {meta.get('accepted', 0)} times."
                        ),
                        memory_type="pattern",
                        timestamp=meta.get("last"),
                        priority=effective_seed_weight("pattern", policy, state),
                    )
                )

        # Deduplicate seeds by memory_id, keeping highest priority
        by_id: Dict[str, ProspectSeed] = {}
        for seed in candidates:
            prev = by_id.get(seed.memory_id)
            if prev is None or seed.priority > prev.priority:
                by_id[seed.memory_id] = seed

        ranked = sorted(
            by_id.values(),
            key=lambda s: (float(s.priority), parse_epoch(s.timestamp) or 0.0),
            reverse=True,
        )[: max(1, int(policy.max_seeds_per_pass))]

        fingerprint = hashlib.sha256(
            json.dumps(fp_parts[:40], ensure_ascii=False, default=str).encode()
        ).hexdigest()
        return ranked, source_catalog, fingerprint
