# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""First-class prospect store backed by ``MemoryType.PROSPECTS``.

Every prospect is persisted as its own record in ``MemoryType.PROSPECTS``
(never in ``CONVERSATION_MEMORY`` or ``KNOWLEDGE_BASE``), so simulations are
isolated from ordinary episodic/semantic recall and only returned by explicit
prospection queries.

Per-(agent, user) scheduler, cooldown, token budget, and adaptive feedback
state lives alongside them in a single ``record_type="prospection_state"``
record in ``MemoryType.PROSPECTS`` that is excluded from prospect listings.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from ..enums import MemoryType
from .models import LIVE_STATUSES, OUTCOMES, Prospect
from .policy import ProspectionPolicy

logger = logging.getLogger(__name__)

T = TypeVar("T")

PROSPECT_RECORD_TYPE = "prospect"
STATE_RECORD_TYPE = "prospection_state"

_locks: Dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()
#: Volatile fallback for agents instantiated without a memory provider.
_volatile_prospects: Dict[str, Dict[str, Dict[str, Any]]] = {}
_volatile_states: Dict[str, Dict[str, Any]] = {}

_SOURCE_PREFIX_TO_MEMORY_TYPE: Dict[str, MemoryType] = {
    "conversation_memory": MemoryType.CONVERSATION_MEMORY,
    "episodic": MemoryType.CONVERSATION_MEMORY,
    "entity_memory": MemoryType.ENTITY_MEMORY,
    "entity": MemoryType.ENTITY_MEMORY,
    "knowledge_base": MemoryType.KNOWLEDGE_BASE,
    "kb": MemoryType.KNOWLEDGE_BASE,
    "summaries": MemoryType.SUMMARIES,
    "summary": MemoryType.SUMMARIES,
    "workflow_memory": MemoryType.WORKFLOW_MEMORY,
    "workflow": MemoryType.WORKFLOW_MEMORY,
    "skillbox": MemoryType.SKILLBOX,
    "skill": MemoryType.SKILLBOX,
    "tool_log": MemoryType.TOOL_LOG,
    "short_term_memory": MemoryType.SHORT_TERM_MEMORY,
    "stm": MemoryType.SHORT_TERM_MEMORY,
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_epoch(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _tokens(text: str) -> set:
    return {
        tok for tok in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(tok) > 2
    }


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def effective_seed_weight(
    kind: str, policy: ProspectionPolicy, state: Dict[str, Any]
) -> float:
    """Seed priority weight adjusted by recorded outcome feedback."""
    base = float(policy.seed_weight_map().get(kind, 0.7))
    outcomes = (state.get("seed_outcomes") or {}).get(kind) or {}
    useful = int(outcomes.get("useful") or 0)
    not_useful = int(outcomes.get("not_useful") or 0)
    no_occur = int(outcomes.get("situation_did_not_occur") or 0)
    rejected = int(outcomes.get("rejected") or 0)
    negative = not_useful + (0.6 * no_occur) + (0.4 * rejected)
    total = useful + negative
    if total <= 0:
        return round(base, 4)
    # Smoothly shift weight between 0.5x and 1.4x based on usefulness trace.
    ratio = (useful + 1.0) / (total + 2.0)
    multiplier = 0.55 + (0.85 * ratio)
    return round(max(0.2, min(1.5, base * multiplier)), 4)


def effective_token_budget(policy: ProspectionPolicy, state: Dict[str, Any]) -> int:
    """Daily token budget scaled by adaptive usefulness multiplier."""
    base = int(policy.token_budget_per_day)
    if base <= 0:
        return 0
    if not policy.adaptive_budget:
        return base
    mult = float(state.get("budget_multiplier", 1.0) or 1.0)
    mult = max(0.25, min(2.0, mult))
    return max(1000, int(round(base * mult)))


class ProspectStore:
    """Persistent store for prospects and prospection state on ``MemoryType.PROSPECTS``."""

    def __init__(self, provider: Any, agent_id: str, user_id: Optional[str] = None):
        self.provider = provider
        self.agent_id = str(agent_id)
        self.user_id = None if user_id is None else str(user_id)
        digest = hashlib.sha256(
            (self.agent_id + "\x00" + (self.user_id or "")).encode()
        ).hexdigest()
        self.scope_key = digest[:40]
        self.state_id = "prospection-state-" + self.scope_key
        #: Dedicated memory_id for isolated recombiner turns (never the user's).
        self.memory_id = "prospection-" + digest[:24]
        with _locks_guard:
            self._lock = _locks.setdefault(self.state_id, threading.RLock())

    # --------------------------------------------------------- raw store I/O

    def _matches_scope(self, row: Any) -> bool:
        if not isinstance(row, dict):
            return False
        if str(row.get("agent_id") or "") != self.agent_id:
            return False
        row_user = row.get("user_id")
        normalized_user = None if row_user is None else str(row_user)
        return normalized_user == self.user_id

    def _raw_rows(self) -> List[Dict[str, Any]]:
        if self.provider is None:
            bucket = _volatile_prospects.get(self.scope_key) or {}
            return [copy.deepcopy(v) for v in bucket.values()]
        try:
            rows = (
                self.provider.list_all(MemoryType.PROSPECTS, user_id=self.user_id) or []
            )
        except TypeError:
            try:
                rows = self.provider.list_all(MemoryType.PROSPECTS) or []
            except Exception as exc:
                logger.debug("Prospects could not be listed: %s", exc)
                return []
        except Exception as exc:
            logger.debug("Prospects could not be listed: %s", exc)
            return []
        return [dict(row) for row in rows if self._matches_scope(row)]

    # ------------------------------------------------------------------ state

    def load_state(self) -> Dict[str, Any]:
        with self._lock:
            if self.provider is None:
                return copy.deepcopy(_volatile_states.get(self.state_id) or {})
            try:
                row = self.provider.retrieve_by_id(self.state_id, MemoryType.PROSPECTS)
            except Exception as exc:
                logger.debug("Prospection state could not be read: %s", exc)
                row = None
            if not isinstance(row, dict) or row.get("record_type") != STATE_RECORD_TYPE:
                return {}
            if not self._matches_scope(row):
                return {}
            state = row.get("state")
            if isinstance(state, dict):
                return copy.deepcopy(state)
            return {}

    def save_state(self, state: Dict[str, Any]) -> None:
        now = utcnow()
        with self._lock:
            payload = copy.deepcopy(state or {})
            if self.provider is None:
                _volatile_states[self.state_id] = payload
                return
            doc = {
                "_id": self.state_id,
                "id": self.state_id,
                "prospect_id": self.state_id,
                "record_type": STATE_RECORD_TYPE,
                "memory_type": MemoryType.PROSPECTS.value,
                "agent_id": self.agent_id,
                "memory_id": self.memory_id,
                "user_id": self.user_id,
                "status": "state",
                "state": payload,
                "updated_at": now,
                "created_at": payload.get("created_at") or now,
            }
            self.provider.store(doc, MemoryType.PROSPECTS)

    def update_state(self, change: Callable[[Dict[str, Any]], T]) -> T:
        with self._lock:
            state = self.load_state()
            result = change(state)
            self.save_state(state)
            return result

    # -------------------------------------------------------------- prospects

    def put_prospect(self, prospect: Prospect) -> Prospect:
        """Persist a prospect. Enforces mandatory ``source_memory_ids``."""
        if not prospect.source_memory_ids:
            raise ValueError(
                "A prospect must cite at least one source_memory_id. No sources, no write."
            )
        prospect.agent_id = self.agent_id
        prospect.user_id = self.user_id
        prospect.updated_at = utcnow()
        doc = prospect.to_dict()
        doc["_id"] = prospect.prospect_id
        with self._lock:
            if self.provider is None:
                bucket = _volatile_prospects.setdefault(self.scope_key, {})
                bucket[prospect.prospect_id] = copy.deepcopy(doc)
            else:
                self.provider.store(doc, MemoryType.PROSPECTS)
        return prospect

    def get_prospect(self, prospect_id: str) -> Optional[Prospect]:
        pid = str(prospect_id or "").strip()
        if not pid or pid == self.state_id:
            return None
        if self.provider is None:
            row = (_volatile_prospects.get(self.scope_key) or {}).get(pid)
            if isinstance(row, dict) and row.get("record_type") != STATE_RECORD_TYPE:
                return Prospect.from_dict(copy.deepcopy(row))
            return None
        try:
            row = self.provider.retrieve_by_id(pid, MemoryType.PROSPECTS)
        except Exception as exc:
            logger.debug("Prospect %s could not be read: %s", pid, exc)
            row = None
        if (
            not isinstance(row, dict)
            or row.get("record_type") == STATE_RECORD_TYPE
            or not self._matches_scope(row)
        ):
            return None
        return Prospect.from_dict(row)

    def update_prospect(self, prospect_id: str, changes: Dict[str, Any]) -> Prospect:
        with self._lock:
            current = self.get_prospect(prospect_id)
            if current is None:
                raise KeyError("Prospect not found")
            data = current.to_dict()
            data.update(changes)
            data["updated_at"] = utcnow()
            updated = Prospect.from_dict(data)
            return self.put_prospect(updated)

    def list_prospects(
        self,
        *,
        status: Optional[str] = None,
        memory_id: Optional[str] = None,
        include_expired: bool = True,
        limit: int = 50,
    ) -> List[Prospect]:
        rows = [
            row
            for row in self._raw_rows()
            if row.get("record_type", PROSPECT_RECORD_TYPE) != STATE_RECORD_TYPE
            and row.get("prospect_id") != self.state_id
        ]
        prospects = [Prospect.from_dict(row) for row in rows]
        if status:
            prospects = [p for p in prospects if p.status == status]
        if not include_expired:
            prospects = [p for p in prospects if p.status != "expired"]
        if memory_id is not None:
            prospects = [
                p
                for p in prospects
                if p.memory_id is None or str(p.memory_id) == str(memory_id)
            ]
        prospects.sort(
            key=lambda p: (
                parse_epoch(p.updated_at or p.created_at) or 0.0,
                p.score,
            ),
            reverse=True,
        )
        return prospects[: max(0, int(limit))]

    # ---------------------------------------------- deduplication & expiry

    def find_duplicate(
        self,
        *,
        dedup_key: str,
        predicted_situation: str,
        action_description: str,
        seed_kind: Optional[str] = None,
    ) -> Optional[Prospect]:
        """Match live prospects by exact ``dedup_key`` first, then text overlap."""
        live = [p for p in self.list_prospects(limit=200) if p.status in LIVE_STATUSES]
        if dedup_key:
            for existing in live:
                if existing.dedup_key and existing.dedup_key == dedup_key:
                    return existing
        candidate_tokens = _tokens(f"{predicted_situation} {action_description}")
        if len(candidate_tokens) < 3:
            return None
        for existing in live:
            existing_tokens = _tokens(
                f"{existing.predicted_situation} {existing.prompt}"
            )
            sim = _jaccard(candidate_tokens, existing_tokens)
            same_kind = seed_kind and str(
                (existing.seed or {}).get("kind") or ""
            ) == str(seed_kind)
            threshold = 0.72 if same_kind else 0.80
            if sim >= threshold:
                return existing
        return None

    def expire_stale(
        self,
        *,
        now: Optional[float] = None,
        adaptive_budget: bool = True,
    ) -> int:
        """Transition expired live prospects to ``status='expired'`` (kept for trace)."""
        now_epoch = time.time() if now is None else float(now)
        expired_count = 0
        for prospect in self.list_prospects(limit=500):
            if prospect.status not in LIVE_STATUSES:
                continue
            exp = parse_epoch(prospect.expires_at)
            if exp is not None and exp <= now_epoch:
                self.update_prospect(
                    prospect.prospect_id,
                    {"status": "expired"},
                )
                self.record_feedback_signal(
                    str((prospect.seed or {}).get("kind") or "commitment"),
                    "expired",
                    adaptive_budget=adaptive_budget,
                )
                expired_count += 1
        return expired_count

    def validate_sources(self, prospect: Prospect) -> Tuple[bool, str]:
        """Lazy source invalidation: check cited source memories still exist & match."""
        if not prospect.source_memory_ids:
            return False, "Prospect cites no source memories."
        if self.provider is None:
            return True, ""
        prospect_created = parse_epoch(prospect.created_at)
        for ref in prospect.source_memory_ids:
            if ":" not in ref:
                continue
            prefix, rec_id = ref.split(":", 1)
            prefix_norm = prefix.strip().lower()
            rec_id = rec_id.strip()
            if not rec_id:
                continue
            mtype = _SOURCE_PREFIX_TO_MEMORY_TYPE.get(prefix_norm)
            if mtype is None:
                continue
            try:
                row = self.provider.retrieve_by_id(rec_id, mtype)
            except Exception:
                continue
            if row is None:
                return False, f"Cited source memory {ref} was deleted."
            if isinstance(row, dict):
                status = str(row.get("status") or "").lower()
                if status in ("superseded", "deleted", "demoted", "archived"):
                    return (
                        False,
                        f"Cited source memory {ref} is now {status}.",
                    )
                row_updated = parse_epoch(row.get("updated_at"))
                if (
                    row_updated is not None
                    and prospect_created is not None
                    and row_updated > prospect_created + 1.0
                ):
                    return (
                        False,
                        f"Cited source memory {ref} was updated after prospect creation.",
                    )
        return True, ""

    def pull_for_gate(
        self,
        *,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.4,
        adaptive_budget: bool = True,
    ) -> List[Prospect]:
        """Pull top-k valid live prospects for the main thread at a turn boundary."""
        if top_k <= 0:
            return []
        self.expire_stale(adaptive_budget=adaptive_budget)
        candidates = [
            p
            for p in self.list_prospects(
                status="proposed",
                memory_id=memory_id,
                include_expired=False,
                limit=200,
            )
            if p.score >= min_score
        ]
        # Prefer prospects on the current thread first when scores tie.
        candidates.sort(
            key=lambda p: (
                float(p.score),
                1 if (thread_id and p.thread_id == thread_id) else 0,
                float(p.confidence),
                parse_epoch(p.created_at) or 0.0,
            ),
            reverse=True,
        )
        pulled: List[Prospect] = []
        for prospect in candidates:
            valid, why = self.validate_sources(prospect)
            if not valid:
                try:
                    self.update_prospect(
                        prospect.prospect_id,
                        {"status": "stale", "reason": why},
                    )
                except Exception:
                    logger.debug("Could not mark prospect stale", exc_info=True)
                continue
            pulled.append(prospect)
            if len(pulled) >= top_k:
                break
        return pulled

    # ------------------------------------------------------- outcome feedback

    def record_feedback_signal(
        self,
        seed_kind: str,
        signal: str,
        *,
        adaptive_budget: bool = True,
    ) -> None:
        """Update per-seed-kind stats and adaptive budget multiplier.

        Budget increases ONLY on ``useful`` outcomes (never on acceptance
        alone), and decreases on ``not_useful``, ``situation_did_not_occur``,
        ``rejected``, or ``expired`` unused.
        """
        kind = str(seed_kind or "commitment").strip().lower()

        def _apply(state: Dict[str, Any]) -> None:
            seed_map = state.setdefault("seed_outcomes", {})
            row = seed_map.setdefault(
                kind,
                {
                    "useful": 0,
                    "not_useful": 0,
                    "situation_did_not_occur": 0,
                    "accepted": 0,
                    "rejected": 0,
                    "expired": 0,
                },
            )
            row[signal] = int(row.get(signal) or 0) + 1
            if not adaptive_budget:
                return
            mult = float(state.get("budget_multiplier", 1.0) or 1.0)
            if signal == "useful":
                mult = min(2.0, mult * 1.15)
            elif signal == "not_useful":
                mult = max(0.25, mult * 0.85)
            elif signal == "situation_did_not_occur":
                mult = max(0.25, mult * 0.92)
            elif signal == "rejected":
                mult = max(0.25, mult * 0.92)
            elif signal == "expired":
                mult = max(0.25, mult * 0.96)
            state["budget_multiplier"] = round(mult, 4)

        self.update_state(_apply)

    def record_outcome(
        self,
        prospect_id: str,
        outcome: str,
        *,
        adaptive_budget: bool = True,
    ) -> Prospect:
        """Record final usefulness outcome on a prospect and update adaptive state."""
        normalized = str(outcome or "").strip().lower()
        if normalized not in OUTCOMES:
            raise ValueError(
                f"outcome must be one of {', '.join(OUTCOMES)}, not {outcome!r}"
            )
        prospect = self.get_prospect(prospect_id)
        if prospect is None:
            raise KeyError("Prospect not found")
        previous = prospect.outcome
        updated = self.update_prospect(prospect_id, {"outcome": normalized})
        if previous != normalized:
            seed_kind = str((updated.seed or {}).get("kind") or "commitment")
            self.record_feedback_signal(
                seed_kind, normalized, adaptive_budget=adaptive_budget
            )
        return updated

    # --------------------------------------------------------------- metrics

    def metrics(
        self, policy: ProspectionPolicy, *, expire: bool = True
    ) -> Dict[str, Any]:
        """Compute quantitative trace metrics for tuning and observability."""
        if expire:
            self.expire_stale(adaptive_budget=policy.adaptive_budget)
        all_prospects = self.list_prospects(limit=1000)
        state = self.load_state()
        by_status: Dict[str, int] = {}
        by_outcome: Dict[str, int] = {}
        by_seed: Dict[str, Dict[str, int]] = {}
        for p in all_prospects:
            by_status[p.status] = by_status.get(p.status, 0) + 1
            if p.outcome:
                by_outcome[p.outcome] = by_outcome.get(p.outcome, 0) + 1
            kind = str((p.seed or {}).get("kind") or "commitment")
            bucket = by_seed.setdefault(
                kind,
                {
                    "total": 0,
                    "accepted": 0,
                    "rejected": 0,
                    "useful": 0,
                    "not_useful": 0,
                },
            )
            bucket["total"] += 1
            if p.status in ("accepted", "executed") or p.by == "user":
                bucket["accepted"] += 1
            elif p.status == "rejected":
                bucket["rejected"] += 1
            if p.outcome == "useful":
                bucket["useful"] += 1
            elif p.outcome in ("not_useful", "situation_did_not_occur"):
                bucket["not_useful"] += 1

        decided = (
            by_status.get("accepted", 0)
            + by_status.get("executed", 0)
            + by_status.get("rejected", 0)
        )
        accepted_total = by_status.get("accepted", 0) + by_status.get("executed", 0)
        rated_total = sum(by_outcome.values())
        today = datetime.now(timezone.utc).date().isoformat()
        same_day = state.get("day") == today
        tokens_today = int(state.get("daily_tokens") or 0) if same_day else 0
        eff_budget = effective_token_budget(policy, state)
        adapted_weights = {
            kind: effective_seed_weight(kind, policy, state)
            for kind in policy.seed_weight_map()
        }
        return {
            "total_prospects": len(all_prospects),
            "by_status": by_status,
            "by_outcome": by_outcome,
            "by_seed_kind": by_seed,
            "acceptance_rate": round(accepted_total / decided, 4) if decided else None,
            "usefulness_rate": (
                round(by_outcome.get("useful", 0) / rated_total, 4)
                if rated_total
                else None
            ),
            "adapted_seed_weights": adapted_weights,
            "budget_multiplier": round(
                float(state.get("budget_multiplier", 1.0) or 1.0), 4
            ),
            "token_budget_base": int(policy.token_budget_per_day),
            "token_budget_effective": eff_budget,
            "tokens_used_today": tokens_today,
            "usage": dict(state.get("usage") or {}),
        }

    # ---------------------------------------------------------------- forget

    def forget(self) -> bool:
        """Delete all prospects and scheduler state for this (agent, user) scope."""
        deleted = False
        with self._lock:
            if self.provider is None:
                if _volatile_prospects.pop(self.scope_key, None) is not None:
                    deleted = True
                if _volatile_states.pop(self.state_id, None) is not None:
                    deleted = True
                return deleted
            for row in self._raw_rows():
                rid = row.get("prospect_id") or row.get("_id") or row.get("id")
                if rid:
                    try:
                        if self.provider.delete_by_id(str(rid), MemoryType.PROSPECTS):
                            deleted = True
                    except Exception as exc:
                        logger.debug("Prospect %s could not be deleted: %s", rid, exc)
            try:
                if self.provider.delete_by_id(self.state_id, MemoryType.PROSPECTS):
                    deleted = True
            except Exception as exc:
                logger.debug("Prospection state could not be deleted: %s", exc)
        return deleted


def reconcile_store(
    store: ProspectStore,
    proposals: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Reconcile prospects waiting on approval against the approval store."""
    waiting = [
        p
        for p in store.list_prospects(status="awaiting_approval", limit=200)
        if p.proposal_id
    ]
    if not waiting:
        return
    if proposals is None:
        try:
            from ..approval import default_approval_store

            proposals = [
                p.to_dict(include_arguments=False)
                for p in default_approval_store().list(
                    owner_id=store.agent_id, limit=200
                )
            ]
        except Exception:
            return
    by_id = {
        p.get("proposal_id"): str(p.get("status") or "")
        for p in proposals
        if isinstance(p, dict)
    }
    outcome = {
        "consumed": "executed",
        "rejected": "rejected",
        "expired": "expired",
    }
    for prospect in waiting:
        new_status = outcome.get(by_id.get(prospect.proposal_id or "", ""))
        if not new_status:
            continue
        change: Dict[str, Any] = {"status": new_status}
        if new_status == "executed" and not prospect.result:
            change["result"] = "You approved it, and it ran."
        try:
            store.update_prospect(prospect.prospect_id, change)
            if new_status in ("rejected", "expired"):
                store.record_feedback_signal(
                    str((prospect.seed or {}).get("kind") or "commitment"),
                    new_status,
                )
        except Exception:
            logger.debug("Could not reconcile prospect %s", prospect.prospect_id)
