# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Pre-inference deduplication and selection for retrieved memory candidates.

Everything retrieved for a turn (episodic recall, knowledge-base chunks,
entity facts) passes through :func:`dedupe_and_select` before it is rendered
into the context window. The pipeline is the standard assembly-time stack:

1. Exact dedup — normalized-content fingerprints, cheapest first.
2. History dedup — drop candidates already present (verbatim or contained)
   in the conversation window going into this prompt, so the model never
   pays twice for the same text.
3. Near-dup dedup — cosine similarity >= ``similarity_threshold`` between
   candidate embeddings (vectors come back from the store with the rows, so
   this costs no extra embedding calls).
4. MMR selection — maximal marginal relevance balances query relevance
   against diversity; near-identical survivors score ~zero marginal
   relevance, making this an implicit second dedup stage. Relevance blends
   cosine-to-query with a recency decay when timestamps are available.
5. Character budget — each item is cut to ``max_chars_per_item`` and, when
   ``max_total_chars`` is set, the selected items share that total in
   relevance order (the best item is served first; an item with too little
   room left is dropped).
6. Stable ordering — selected items are emitted oldest-first, ordered by
   (timestamp, id) rather than relevance score, so the rendered block is
   deterministic across turns (re-ranking retrieved chunks between turns is
   a documented prompt-cache killer).

Candidate sets are tiny (tens of items), so the shared cosine helper's
pure-Python path is more than fast enough.
"""

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..._time import to_epoch
from ...enums.memory_type import MemoryType
from ...memory_provider.vectors import cosine

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")

# Cosine similarity at/above which two memories are treated as the same fact.
# Published guidance puts the "same fact" band at 0.95–0.99; agent memories
# tolerate the looser end because paraphrased repeats are common.
DEFAULT_SIMILARITY_THRESHOLD = 0.95

# MMR relevance/diversity balance (0.5 = equal weight, the common default).
DEFAULT_MMR_LAMBDA = 0.5

# Blend weight of recency into MMR relevance when timestamps exist.
DEFAULT_RECENCY_WEIGHT = 0.25

# Characters of text kept per recalled item unless the caller says otherwise.
DEFAULT_MAX_CHARS_PER_ITEM = 600

# Under a total budget, an item that does not fit whole is cut to the room
# left only when at least this much room is left; a smaller stub is dropped.
_MIN_BUDGET_SLICE_CHARS = 120

# Exponential recency decay per hour since the memory was written
# (Generative-Agents style scoring, adapted from per-game-hour to wall-clock).
_RECENCY_DECAY_PER_HOUR = 0.995

# Memories under an hour apart are close to equally recent by that decay.
# Min-max alone would stretch even a gap of milliseconds across the whole 0..1
# range, so the order a batch was written in would decide its ranking.
_MIN_RECENCY_SPAN_HOURS = 1.0

# Ratings share one fixed 0..1 scale, so a small gap is a small difference, not
# the whole range. Only a gap of half the scale or more uses all of it.
_MIN_IMPORTANCE_SPAN = 0.5
# A candidate less than this share as relevant as the most relevant one found
# waits until the more relevant ones are placed. Recall refreshes a memory's
# last access, so without this a few records recalled every turn (the chunks
# of a small handbook) keep full recency and are chosen again whatever is
# asked, ahead of a memory that answers the question.
_RELEVANCE_GATE = 0.5

_WORKFLOW_SOURCE_LABELS = frozenset(
    {
        "workflow",
        "workflows",
        "workflow_memory",
        "procedural_workflow",
    }
)
_PROVENANCE_FIELDS = (
    "source_id",
    "parent_source_id",
    "linked_source_ids",
    "memory_type",
    "workflow_id",
    "canonical_hash",
    "promoted_skill_id",
)


def normalize_text(text: Any) -> str:
    """Lowercase and collapse whitespace so cosmetic diffs don't defeat dedup."""
    return _WHITESPACE_RE.sub(" ", str(text or "").strip().lower())


def content_fingerprint(text: Any) -> str:
    """Stable fingerprint of normalized content for exact-duplicate detection."""
    normalized = normalize_text(text)
    return hashlib.sha1(normalized.encode("utf-8", errors="replace")).hexdigest()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Cosine similarity; None when either vector is unusable."""
    return cosine(a, b, on_mismatch="none")


def _parse_timestamp(value: Any, naive: str = "utc") -> Optional[float]:
    """Best-effort conversion of stored timestamp shapes to epoch seconds.

    ``naive`` says how a value without a UTC offset was written (see
    :func:`naive_time_convention`).
    """
    return to_epoch(value, naive=naive)


# Sources whose rows were stamped with ``datetime.now()`` (local time, no
# offset) before MemoRizz wrote UTC: conversation turns everywhere, and the
# ``created_at`` / ``updated_at`` of knowledge-base chunks, workflows and
# skills. Entity records and the filesystem provider's default ``timestamp``
# used ``datetime.utcnow()``; recall times have always carried an offset.
_LOCAL_TIME_SOURCES = frozenset(
    {"episodic", "conversation", MemoryType.CONVERSATION_MEMORY.value}
)
_LOCAL_CREATED_SOURCES = frozenset(
    {
        MemoryType.KNOWLEDGE_BASE.value,
        MemoryType.WORKFLOW_MEMORY.value,
        MemoryType.SKILLBOX.value,
    }
    | _WORKFLOW_SOURCE_LABELS
)
_CREATED_FIELDS = frozenset({"created_at", "createdAt", "updated_at"})


def naive_time_convention(source: Any, field: str) -> str:
    """How ``field`` of a ``source`` row was written when it has no offset:
    ``"local"`` (``datetime.now()``) or ``"utc"`` (``datetime.utcnow()``)."""
    label = str(getattr(source, "value", source) or "").strip().lower()
    if field in _CREATED_FIELDS and label in _LOCAL_CREATED_SOURCES:
        return "local"
    if field in _CREATED_FIELDS | {"timestamp"} and label in _LOCAL_TIME_SOURCES:
        return "local"
    return "utc"


_RECENCY_ANCHORS = ("last_accessed", "created")


@dataclass(frozen=True)
class RetrievalScoring:
    """Generative-Agents retrieval scoring (Park et al. 2023), adapted to MemoRizz.

    ``score = alpha_recency * recency + alpha_importance * importance
    + alpha_relevance * relevance`` where each term is min-max normalised over
    the candidate set when ``normalize`` is true; candidates under an hour
    apart share only part of the recency range, and ratings under half the
    scale apart only part of the importance range. Recency is an exponential
    decay per hour since the memory was *last accessed* (falls back to its
    creation time when no access has been recorded), importance is the
    stored 0..1 rating (``default_importance`` when a record has none) and
    relevance is cosine-to-query or the provider score. The paper uses
    0.995 per hour and equal weights of 1.
    """

    recency_decay_per_hour: float = 0.995
    recency_anchor: str = "last_accessed"
    alpha_recency: float = 1.0
    alpha_importance: float = 1.0
    alpha_relevance: float = 1.0
    normalize: bool = True
    default_importance: float = 0.5

    def __post_init__(self) -> None:
        if self.recency_anchor not in _RECENCY_ANCHORS:
            object.__setattr__(self, "recency_anchor", "last_accessed")
        decay = float(self.recency_decay_per_hour)
        if not (0.0 < decay <= 1.0):
            object.__setattr__(self, "recency_decay_per_hour", 0.995)
        for name in ("alpha_recency", "alpha_importance", "alpha_relevance"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                object.__setattr__(self, name, 1.0)
        importance = float(self.default_importance)
        object.__setattr__(self, "default_importance", min(1.0, max(0.0, importance)))

    @property
    def weight_total(self) -> float:
        total = self.alpha_recency + self.alpha_importance + self.alpha_relevance
        return total if total > 0.0 else 1.0

    @classmethod
    def from_mapping(
        cls, value: Any, *, base: Optional["RetrievalScoring"] = None
    ) -> "RetrievalScoring":
        """Overlay a config mapping (str/float values) on ``base``; bad values are ignored."""
        current = base or cls()
        if not isinstance(value, dict):
            return current
        updates: Dict[str, Any] = {}
        for name in (
            "recency_decay_per_hour",
            "alpha_recency",
            "alpha_importance",
            "alpha_relevance",
            "default_importance",
        ):
            if name in value and value[name] not in (None, ""):
                try:
                    updates[name] = float(value[name])
                except (TypeError, ValueError):
                    continue
        anchor = value.get("recency_anchor")
        if isinstance(anchor, str) and anchor.strip().lower() in _RECENCY_ANCHORS:
            updates["recency_anchor"] = anchor.strip().lower()
        if "normalize" in value and value["normalize"] not in (None, ""):
            raw = value["normalize"]
            updates["normalize"] = (
                raw
                if isinstance(raw, bool)
                else str(raw).strip().lower() in {"1", "true", "yes", "on"}
            )
        return replace(current, **updates) if updates else current

    @classmethod
    def from_env(cls, environ: Optional[Dict[str, str]] = None) -> "RetrievalScoring":
        """Global defaults from ``MEMORIZZ_*`` settings (the Settings page writes these)."""
        env = os.environ if environ is None else environ
        mapping = {
            "recency_decay_per_hour": env.get("MEMORIZZ_RECENCY_DECAY_PER_HOUR"),
            "recency_anchor": env.get("MEMORIZZ_RECENCY_ANCHOR"),
            "alpha_recency": env.get("MEMORIZZ_ALPHA_RECENCY"),
            "alpha_importance": env.get("MEMORIZZ_ALPHA_IMPORTANCE"),
            "alpha_relevance": env.get("MEMORIZZ_ALPHA_RELEVANCE"),
            "default_importance": env.get("MEMORIZZ_DEFAULT_IMPORTANCE"),
            "normalize": env.get("MEMORIZZ_SCORE_NORMALIZE"),
        }
        return cls.from_mapping(
            {k: v for k, v in mapping.items() if v not in (None, "")}
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recency_decay_per_hour": self.recency_decay_per_hour,
            "recency_anchor": self.recency_anchor,
            "alpha_recency": self.alpha_recency,
            "alpha_importance": self.alpha_importance,
            "alpha_relevance": self.alpha_relevance,
            "normalize": self.normalize,
            "default_importance": self.default_importance,
        }


def _recency_score(
    timestamp: Optional[float],
    now: Optional[float] = None,
    decay_per_hour: float = _RECENCY_DECAY_PER_HOUR,
) -> float:
    """Exponential decay in [0, 1]; 1.0 for missing timestamps (no penalty)."""
    if timestamp is None:
        return 1.0
    if now is None:
        now = datetime.now(timezone.utc).timestamp()
    hours = max(0.0, (now - timestamp) / 3600.0)
    return decay_per_hour**hours


def _candidate_last_accessed(row: Any) -> Optional[float]:
    """Epoch seconds of the last recorded recall of this memory, if any."""
    if not isinstance(row, dict):
        return None
    for key in ("last_accessed_at", "last_accessed", "last_recalled_at"):
        value = _parse_timestamp(row.get(key))
        if value is not None:
            return value
    content = row.get("content")
    if isinstance(content, dict):
        for key in ("last_accessed_at", "last_accessed"):
            value = _parse_timestamp(content.get(key))
            if value is not None:
                return value
    return None


def _candidate_importance(row: Any) -> Optional[float]:
    """Stored 0..1 importance rating, or None when the record has none."""
    if not isinstance(row, dict):
        return None
    value = row.get("importance")
    if value is None and isinstance(row.get("content"), dict):
        value = row["content"].get("importance")
    if value is None and isinstance(row.get("metadata"), dict):
        value = row["metadata"].get("importance")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if number > 1.0 and number <= 10.0:
        number = number / 10.0  # Generative-Agents 1..10 poignancy scale
    return min(1.0, max(0.0, number))


def is_suppressed(row: Any) -> bool:
    """True when governed forgetting hid this record from retrieval.

    Suppression is reversible metadata (``retention_state == "suppressed"``)
    written by an approved forgetting plan; the record itself is retained.
    """
    if not isinstance(row, dict):
        return False
    for holder in (row, row.get("content"), row.get("metadata")):
        if isinstance(holder, dict):
            state = holder.get("retention_state")
            if isinstance(state, str) and state.strip().lower() == "suppressed":
                return True
    return False


def _minmax(values: List[float]) -> List[float]:
    """Min-max normalise to [0, 1]; a constant signal maps to 1.0 (no penalty)."""
    if not values:
        return values
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def _minmax_share(values: List[float], share: float) -> List[float]:
    """Min-max using only ``share`` of the range; the top stays at 1.0."""
    return [1.0 - share * (1.0 - value) for value in _minmax(values)]


def _normalized_recency(
    raw: List[float], anchors: List[Optional[float]], now: float
) -> List[float]:
    """Min-max recency, scaled by how far apart the candidates are in time.

    An hour or more apart uses the whole range. A shorter gap gets its share,
    so candidates written together all score about 1.0 (no penalty). A missing
    timestamp counts as now, as it does in ``_recency_score``.
    """
    ages = [0.0 if anchor is None else max(0.0, now - anchor) for anchor in anchors]
    span_hours = (max(ages) - min(ages)) / 3600.0
    return _minmax_share(raw, min(1.0, span_hours / _MIN_RECENCY_SPAN_HOURS))


def _normalized_importance(raw: List[float]) -> List[float]:
    """Min-max importance, scaled by how far apart the ratings are."""
    span = max(raw) - min(raw)
    return _minmax_share(raw, min(1.0, span / _MIN_IMPORTANCE_SPAN))


def score_candidates(
    kept: List[Dict[str, Any]],
    *,
    scoring: RetrievalScoring,
    now: Optional[float] = None,
) -> None:
    """Attach ``_relevance`` (0..1) and ``_scoring`` parts to each candidate in place.

    ``cand["_raw_relevance"]`` must already hold cosine-to-query or the
    provider score. The blended value is divided by the weight total so MMR
    can compare it against cosine similarities on the same scale.
    """
    if not kept:
        return
    if now is None:
        now = datetime.now(timezone.utc).timestamp()
    anchors = []
    for cand in kept:
        anchor = cand.get("timestamp")
        if (
            scoring.recency_anchor == "last_accessed"
            and cand.get("last_accessed") is not None
        ):
            anchor = cand["last_accessed"]
        anchors.append(anchor)
    recency_raw = [
        _recency_score(anchor, now, scoring.recency_decay_per_hour)
        for anchor in anchors
    ]
    importance_raw = [
        cand["importance"]
        if cand.get("importance") is not None
        else scoring.default_importance
        for cand in kept
    ]
    relevance_raw = [float(cand.get("_raw_relevance") or 0.0) for cand in kept]
    if scoring.normalize and len(kept) > 1:
        recency = _normalized_recency(recency_raw, anchors, now)
        importance = _normalized_importance(importance_raw)
        relevance = _minmax(relevance_raw)
    else:
        recency, importance, relevance = recency_raw, importance_raw, relevance_raw
    total = scoring.weight_total
    for index, cand in enumerate(kept):
        score = (
            scoring.alpha_recency * recency[index]
            + scoring.alpha_importance * importance[index]
            + scoring.alpha_relevance * relevance[index]
        ) / total
        cand["_relevance"] = score
        cand["_scoring"] = {
            "recency": round(recency[index], 6),
            "importance": round(importance[index], 6),
            "relevance": round(relevance[index], 6),
            "recency_raw": round(recency_raw[index], 6),
            "importance_raw": round(importance_raw[index], 6),
            "relevance_raw": round(relevance_raw[index], 6),
            "score": round(score, 6),
            "anchor": scoring.recency_anchor
            if cand.get("last_accessed") is not None
            else "created",
        }


def _by_relevance_gate(
    kept: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split scored candidates into those near the most relevant one and the
    rest (see ``_RELEVANCE_GATE``). With no relevance signal, all are near."""
    top = max((float(c.get("_raw_relevance") or 0.0) for c in kept), default=0.0)
    if top <= 0:
        return list(kept), []
    floor = top * _RELEVANCE_GATE
    near = [c for c in kept if float(c.get("_raw_relevance") or 0.0) >= floor]
    return near, [c for c in kept if float(c.get("_raw_relevance") or 0.0) < floor]


def candidate_text(row: Any) -> str:
    """Extract display text from the row shapes memory providers return.

    Handles conversation rows (``{"content": {"role", "content"}}``),
    knowledge-base rows (``{"content": "..."}``), and pre-shaped candidates
    (``{"text": "..."}``).
    """
    if row is None:
        return ""
    if isinstance(row, str):
        return row
    if not isinstance(row, dict):
        return str(row)
    text = row.get("text")
    if isinstance(text, str) and text.strip():
        return text
    content = row.get("content")
    if isinstance(content, dict):
        nested = content.get("content") or content.get("text")
        if nested is not None:
            return str(nested)
        return ""
    if content is not None:
        return str(content)
    return ""


def candidate_embedding(row: Any) -> Optional[List[float]]:
    """Extract the stored embedding vector from a provider row, if present."""
    if not isinstance(row, dict):
        return None
    for key in ("embedding", "vector"):
        value = row.get(key)
        if isinstance(value, (list, tuple)) and value:
            try:
                return [float(x) for x in value]
            except (TypeError, ValueError):
                return None
    content = row.get("content")
    if isinstance(content, dict):
        value = content.get("embedding")
        if isinstance(value, (list, tuple)) and value:
            try:
                return [float(x) for x in value]
            except (TypeError, ValueError):
                return None
    return None


def _candidate_timestamp(row: Any, source: Any = None) -> Optional[float]:
    if not isinstance(row, dict):
        return None
    for key in ("timestamp", "created_at", "createdAt", "period_end"):
        parsed = _parse_timestamp(row.get(key), naive_time_convention(source, key))
        if parsed is not None:
            return parsed
    content = row.get("content")
    if isinstance(content, dict):
        return _parse_timestamp(
            content.get("timestamp"), naive_time_convention(source, "timestamp")
        )
    return None


def _candidate_id(row: Any) -> str:
    if not isinstance(row, dict):
        return ""
    for key in (
        "parent_source_id",
        "source_id",
        "_id",
        "id",
        "memory_id",
        "summary_id",
    ):
        value = row.get(key)
        if value:
            return str(value)
    return ""


def _candidate_origin(row: Any) -> Dict[str, str]:
    """The stored record's own id, thread and memory, for retrieval
    evaluation and for saying where a recalled item came from.

    Kept apart from ``id`` (which prefers a parent source) so that the
    identifiers and fingerprints built from selected items do not change.
    """
    if not isinstance(row, dict):
        return {}
    origin: Dict[str, str] = {}
    for key in ("_id", "id"):
        value = row.get(key)
        if value:
            origin["record_id"] = str(value)
            break
    content = row.get("content") if isinstance(row.get("content"), dict) else {}
    thread = (
        row.get("thread_id")
        or row.get("conversation_id")
        or content.get("thread_id")
        or content.get("conversation_id")
    )
    if thread:
        origin["thread_id"] = str(thread)
    memory = row.get("memory_id") or content.get("memory_id")
    if memory:
        origin["memory_id"] = str(memory)
    return origin


#: Where a row says it came from, under the names ingestion metadata uses.
_REFERENCE_KEYS = {
    "url": ("url", "source_url", "link", "uri"),
    "title": ("title", "source_title", "document_title"),
}


def source_reference(row: Any) -> Dict[str, str]:
    """The document a stored row was taken from: its ``title`` and ``url``,
    as the caller gave them in ``metadata`` when it was ingested. Empty when
    the row names neither."""
    if not isinstance(row, dict):
        return {}
    nested = row.get("metadata")
    if isinstance(nested, str):
        try:
            nested = json.loads(nested)
        except ValueError:
            nested = None
    places = [row, nested if isinstance(nested, dict) else {}]
    reference: Dict[str, str] = {}
    for name, keys in _REFERENCE_KEYS.items():
        for place in places:
            value = next(
                (
                    place[key]
                    for key in keys
                    if isinstance(place.get(key), str) and place[key].strip()
                ),
                None,
            )
            if value:
                reference[name] = " ".join(value.split())[:500]
                break
    return reference


def reference_label(reference: Any) -> str:
    """A reference as the model reads it: ``Title, https://…``."""
    if not isinstance(reference, dict):
        return ""
    return ", ".join(
        str(reference[name]) for name in ("title", "url") if reference.get(name)
    )


def _clip(text: str, limit: Optional[int]) -> str:
    if limit and limit > 0 and len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def _candidate_score(row: Any) -> float:
    """Provider similarity score (vector-search rank), 0.0 when absent."""
    if not isinstance(row, dict):
        return 0.0
    try:
        return float(row.get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _provenance_width(row: Any) -> int:
    linked = _field(row, "linked_source_ids")
    if isinstance(linked, (list, tuple, set)):
        values = {str(item) for item in linked if str(item)}
        if values:
            return len(values)
    return int(bool(_field(row, "parent_source_id") or _field(row, "source_id")))


def _field(value: Any, name: str) -> Any:
    """Read a field from an object or provider-shaped mapping."""
    if isinstance(value, dict):
        direct = value.get(name)
        if direct is not None:
            return direct
        for container_name in ("content", "metadata"):
            nested = value.get(container_name)
            if isinstance(nested, dict) and nested.get(name) is not None:
                return nested.get(name)
        return None
    return getattr(value, name, None)


def _candidate_provenance(row: Any) -> Dict[str, Any]:
    """Keep only the fields needed for downstream context suppression."""
    return {
        field: value
        for field in _PROVENANCE_FIELDS
        if (value := _field(row, field)) is not None
    }


def _identity_values(value: Any) -> set[str]:
    if value is None:
        return set()
    values = value if isinstance(value, (list, tuple, set)) else (value,)
    return {str(item) for item in values if item is not None and str(item)}


def _is_workflow_memory(item: Any) -> bool:
    """Return whether a selected context item represents a raw workflow."""
    source = _field(item, "source")
    memory_type = _field(item, "memory_type")
    for value in (source, memory_type):
        if value is None:
            continue
        label = getattr(value, "value", value)
        normalized = str(label).strip().lower().replace("-", "_").replace(" ", "_")
        if (
            normalized in _WORKFLOW_SOURCE_LABELS
            or normalized.rsplit(".", 1)[-1] in _WORKFLOW_SOURCE_LABELS
        ):
            return True
    # Provider workflow documents are self-identifying even if a direct
    # caller omitted the source label while shaping retrieved context.
    return _field(item, "workflow_id") is not None


def filter_skill_covered_workflows(
    retrieved_memories: Iterable[Dict[str, Any]],
    activated_skills: Iterable[Any],
) -> List[Dict[str, Any]]:
    """Prevent a learned skill and its source workflows sharing one prompt.

    Promotion stamps source workflows, but this assembly-time filter is the
    final correctness boundary for callers that manually supply retrieved
    context or bypass :meth:`Workflow.retrieve_workflows_by_query`.
    Workflow items without enough provenance to prove they are distinct are
    dropped while a learned skill is being rendered.
    """
    memories = list(retrieved_memories or [])
    scored_skills = list(activated_skills or [])
    if not memories or not scored_skills:
        return memories

    skill_ids: set[str] = set()
    canonical_hashes: set[str] = set()
    workflow_ids: set[str] = set()
    for scored in scored_skills:
        skill = _field(scored, "skill") or scored
        skill_ids.update(_identity_values(_field(skill, "skill_id")))
        canonical_hashes.update(
            _identity_values(_field(skill, "source_canonical_hash"))
        )
        workflow_ids.update(_identity_values(_field(skill, "source_workflow_ids")))
        workflow_ids.update(_identity_values(_field(skill, "exemplar_workflow_id")))

    kept: List[Dict[str, Any]] = []
    suppressed = 0
    for item in memories:
        if not _is_workflow_memory(item):
            kept.append(item)
            continue

        promoted_ids = _identity_values(_field(item, "promoted_skill_id"))
        item_hashes = _identity_values(_field(item, "canonical_hash"))
        item_workflow_ids = _identity_values(_field(item, "workflow_id"))
        item_workflow_ids.update(_identity_values(_field(item, "id")))
        has_provenance = bool(promoted_ids or item_hashes or item_workflow_ids)
        covered = bool(
            promoted_ids.intersection(skill_ids)
            or item_hashes.intersection(canonical_hashes)
            or item_workflow_ids.intersection(workflow_ids)
        )
        if covered or not has_provenance:
            suppressed += 1
            continue
        kept.append(item)

    if suppressed:
        logger.debug(
            "Suppressed %d raw workflow context item(s) covered by rendered skills",
            suppressed,
        )
    return kept


# Retrieval source labels -> the memory type of the store holding the record.
_SOURCE_MEMORY_TYPES = {
    "episodic": MemoryType.CONVERSATION_MEMORY.value,
    "conversation": MemoryType.CONVERSATION_MEMORY.value,
    "knowledge_base": MemoryType.KNOWLEDGE_BASE.value,
    "entity": MemoryType.ENTITY_MEMORY.value,
    "summaries": MemoryType.SUMMARIES.value,
    "workflow": MemoryType.WORKFLOW_MEMORY.value,
}


def _row_record_id(row: Dict[str, Any]) -> Optional[str]:
    for key in ("_id", "id"):
        if row.get(key):
            return str(row[key])
    return None


def retrieved_record_entries(
    semantic: Iterable[Dict[str, Any]],
    semantic_refs: Sequence[Dict[str, Any]],
    entities: Iterable[Dict[str, Any]],
    entity_refs: Sequence[Dict[str, Any]],
    evidence_items: Iterable[Any],
    *,
    fingerprint: Callable[[Any], str],
) -> List[Dict[str, Any]]:
    """The stored records behind a turn's evidence refs, with plain ids.

    ``semantic`` and ``entities`` pair up with ``semantic_refs`` and
    ``entity_refs`` by position. Each entry keeps the ``ref`` fingerprint
    it explains, plus ``memory_type``, ``record_id``, ``thread_id`` and
    ``score``. This is for retrieval evaluation by the agent's own caller;
    it must never be written to traces.
    """
    entries: List[Dict[str, Any]] = []
    for row, ref in zip(semantic, semantic_refs):
        origin = row.get("origin") if isinstance(row.get("origin"), dict) else {}
        scoring = row.get("scoring") if isinstance(row.get("scoring"), dict) else {}
        source = str(row.get("source") or "memory")
        entry = {
            "ref": ref["ref"],
            "source": source,
            "memory_type": _SOURCE_MEMORY_TYPES.get(source)
            or str(row.get("memory_type") or source),
            "record_id": origin.get("record_id") or _row_record_id(row),
            "thread_id": origin.get("thread_id")
            or row.get("thread_id")
            or row.get("conversation_id"),
            "score": row["score"]
            if row.get("score") is not None
            else scoring.get("score"),
        }
        source_id = row.get("parent_source_id") or row.get("source_id")
        if source_id:
            entry["source_id"] = str(source_id)
        if row.get("truncated"):
            entry["truncated"] = True
        entries.append(entry)
    for profile, ref in zip(entities, entity_refs):
        entries.append(
            {
                "ref": ref["ref"],
                "source": "entity",
                "memory_type": MemoryType.ENTITY_MEMORY.value,
                "record_id": (
                    str(profile["entity_id"])
                    if profile.get("entity_id")
                    else _row_record_id(profile)
                ),
                "thread_id": profile.get("thread_id"),
                "score": profile.get("score"),
            }
        )
    for item in evidence_items:
        metadata = getattr(item, "metadata", None) or {}
        entries.append(
            {
                "ref": fingerprint(f"{item.source_type}:{item.source_id}"),
                "source": "evidence_pack",
                "memory_type": str(item.source_type),
                "record_id": str(item.source_id or "") or None,
                "thread_id": metadata.get("thread_id"),
                "score": getattr(item, "relevance", None),
            }
        )
    return entries


def dedupe_and_select(
    candidates: Iterable[Tuple[str, Any]],
    *,
    history_texts: Iterable[Any] = (),
    query_embedding: Optional[Sequence[float]] = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    recency_weight: float = DEFAULT_RECENCY_WEIGHT,
    scoring: Optional[RetrievalScoring] = None,
    max_items: int = 5,
    max_chars_per_item: Optional[int] = DEFAULT_MAX_CHARS_PER_ITEM,
    max_total_chars: Optional[int] = None,
    dedupe_parent_sources: bool = False,
    selection_ledger: Optional[List[Dict[str, Any]]] = None,
    rerank: Optional[Callable[[List[str]], List[float]]] = None,
) -> List[Dict[str, Any]]:
    """Dedupe retrieved memory rows and select a diverse, budgeted subset.

    Parameters
    ----------
    candidates : iterable of (source, row)
        ``source`` labels where the row came from (``"episodic"``,
        ``"knowledge_base"``, ...); ``row`` is the raw provider dict.
    history_texts : iterable
        Message texts already going into this prompt's conversation window.
        Candidates whose normalized text matches — or is contained in — any
        of these are dropped (the model already sees them).
    query_embedding : sequence of float, optional
        Embedding of the user query; enables MMR relevance ranking.
    max_items : int
        Hard cap on selected memories (post-dedup).
    max_chars_per_item : int or None
        Rendered text is truncated to this many characters per memory.
        None (or 0) keeps each memory whole.
    max_total_chars : int or None
        Total characters of text across the selected memories. They are
        served in selection (relevance) order; one that no longer fits is
        cut to the room left, or dropped when less than a short slice is
        left. None (the default) sets no total budget.
    scoring : RetrievalScoring, optional
        Recency/importance/relevance weights and decay (see
        :class:`RetrievalScoring`). Defaults to the ``MEMORIZZ_*`` environment
        settings, which are the Generative-Agents values when unset. The
        legacy ``recency_weight`` argument is accepted but no longer used.
    dedupe_parent_sources : bool
        Keep only the highest-scoring candidate for a shared parent source.
        This is useful when an original record and a derived semantic record
        are retrieved together. It is opt-in because independent chunks from
        one long source can both be useful in general agent workloads.
    rerank : callable, optional
        Scores the surviving candidates' texts against the query (0-1, e.g. a
        fine-tuned reranker or relevance decision model). Its score replaces
        cosine/provider relevance; recency, importance and MMR still apply.

    Returns
    -------
    list of dict
        Selected candidates as ``{"source", "text", "id", "timestamp"}``
        plus any workflow provenance required for prompt-time suppression,
        ordered oldest-first with deterministic tie-breaks. ``origin`` holds
        the stored record's own ``record_id`` and ``thread_id`` when the row
        has them, and ``truncated`` is True when the text was cut.
    """
    history_fingerprints = set()
    history_normalized: List[str] = []
    for text in history_texts:
        normalized = normalize_text(text)
        if not normalized:
            continue
        history_fingerprints.add(content_fingerprint(normalized))
        history_normalized.append(normalized)

    fingerprint_indexes: Dict[str, int] = {}
    pool: List[Dict[str, Any]] = []

    def mark(candidate, reason, selected=False):
        entry = candidate.get("_decision")
        if entry is not None:
            entry.update(selection_reason=reason, selected=selected)

    for rank, (source, row) in enumerate(candidates, 1):
        decision = None
        if selection_ledger is not None and len(selection_ledger) < 64:
            from ...observability.privacy import pseudonym

            score = _candidate_score(row)
            decision = {
                "resource": {
                    "resource_type": "memory",
                    "ref": pseudonym(
                        _candidate_id(row) or content_fingerprint(candidate_text(row)),
                        scope="memory-ref",
                    ),
                    "role": "retrieved_supporting_evidence",
                },
                "candidate_rank": rank,
                "relevance_score": score if math.isfinite(score) else None,
                "selected": False,
                "selection_reason": "selection_not_observed",
            }
            selection_ledger.append(decision)
        if is_suppressed(row):
            if decision is not None:
                decision["selection_reason"] = "suppressed"
            continue
        text = candidate_text(row).strip()
        if not text:
            if decision is not None:
                decision["selection_reason"] = "not_ready"
            continue
        normalized = normalize_text(text)
        fingerprint = content_fingerprint(normalized)

        # 2. Already in the conversation window (verbatim or contained).
        if fingerprint in history_fingerprints:
            if decision is not None:
                decision["selection_reason"] = "already_in_history"
            continue
        if any(normalized in h for h in history_normalized):
            if decision is not None:
                decision["selection_reason"] = "already_in_history"
            continue

        shaped = {
            "_decision": decision,
            "source": source,
            "text": text,
            "normalized": normalized,
            "embedding": candidate_embedding(row),
            "timestamp": _candidate_timestamp(row, source),
            "last_accessed": _candidate_last_accessed(row),
            "importance": _candidate_importance(row),
            "id": _candidate_id(row),
            "score": _candidate_score(row),
            "_origin": _candidate_origin(row),
            "_reference": source_reference(row),
            **_candidate_provenance(row),
        }

        # 1. Exact dedup across sources and query variants. A later expanded
        # query can return the same row with a stronger score; retain that
        # evidence instead of freezing the first variant's weaker score.
        existing_index = fingerprint_indexes.get(fingerprint)
        if existing_index is not None:
            current = pool[existing_index]
            if shaped["score"] > current["score"]:
                mark(current, "exact_duplicate")
                pool[existing_index] = shaped
            else:
                mark(shaped, "exact_duplicate")
            continue
        fingerprint_indexes[fingerprint] = len(pool)
        pool.append(shaped)

    if not pool:
        return []

    # 3. Near-duplicate dedup via stored embeddings (order: higher provider
    # score first so the better-ranked copy of a near-dup pair survives).
    if dedupe_parent_sources:
        representatives: Dict[str, Dict[str, Any]] = {}
        ungrouped: List[Dict[str, Any]] = []
        for candidate in pool:
            identity = str(
                candidate.get("parent_source_id") or candidate.get("source_id") or ""
            ).strip()
            if not identity:
                ungrouped.append(candidate)
                continue
            current = representatives.get(identity)
            if current is None or (_provenance_width(candidate), candidate["score"]) > (
                _provenance_width(current),
                current["score"],
            ):
                if current is not None:
                    mark(current, "parent_source_duplicate")
                representatives[identity] = candidate
            else:
                mark(candidate, "parent_source_duplicate")
        pool = [*representatives.values(), *ungrouped]
    pool.sort(key=lambda c: (-c["score"], c["id"]))
    kept: List[Dict[str, Any]] = []
    seen_parent_sources: set[str] = set()
    for cand in pool:
        parent_source = str(
            cand.get("parent_source_id") or cand.get("source_id") or ""
        ).strip()
        if dedupe_parent_sources and parent_source in seen_parent_sources:
            mark(cand, "parent_source_duplicate")
            continue
        is_dup = False
        if cand["embedding"] is not None:
            for other in kept:
                if other["embedding"] is None:
                    continue
                sim = cosine_similarity(cand["embedding"], other["embedding"])
                if sim is not None and sim >= similarity_threshold:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(cand)
            if dedupe_parent_sources and parent_source:
                seen_parent_sources.add(parent_source)
        else:
            mark(cand, "near_duplicate")

    # 4. Selection. With a query embedding, run MMR over relevance
    # (cosine-to-query blended with recency); otherwise fall back to the
    # provider score order already established above.
    now = datetime.now(timezone.utc).timestamp()
    resolved_scoring = scoring or RetrievalScoring.from_env()
    reranked: Optional[List[float]] = None
    if rerank is not None and kept:
        try:
            reranked = [float(v) for v in rerank([c["text"] for c in kept])]
            if len(reranked) != len(kept):
                reranked = None
        except Exception as exc:  # a broken reranker must not break recall
            logger.warning("Reranker failed; keeping retrieval order: %s", exc)
            reranked = None
    if query_embedding is not None:
        query_vec = list(query_embedding)
        for cand in kept:
            relevance = None
            if cand["embedding"] is not None:
                relevance = cosine_similarity(query_vec, cand["embedding"])
            if relevance is None:
                relevance = cand["score"]
            else:
                # A candidate may have been found by a label-blind expanded
                # query. Preserve that provider evidence instead of scoring it
                # only against the less-specific original query.
                relevance = max(relevance, cand["score"])
            cand["_raw_relevance"] = relevance
        if reranked is not None:
            for cand, value in zip(kept, reranked):
                cand["_raw_relevance"] = value
                if cand.get("_decision") is not None:
                    cand["_decision"]["rerank_score"] = round(value, 4)
        score_candidates(kept, scoring=resolved_scoring, now=now)

        selected: List[Dict[str, Any]] = []
        remaining, waiting = _by_relevance_gate(kept)
        while (remaining or waiting) and len(selected) < max_items:
            if not remaining:
                # Every candidate near the most relevant one is placed.
                remaining, waiting = waiting, []
            best = None
            best_value = -math.inf
            for cand in remaining:
                max_sim_to_selected = 0.0
                if cand["embedding"] is not None:
                    for chosen in selected:
                        if chosen["embedding"] is None:
                            continue
                        sim = cosine_similarity(cand["embedding"], chosen["embedding"])
                        if sim is not None:
                            max_sim_to_selected = max(max_sim_to_selected, sim)
                value = (
                    mmr_lambda * cand["_relevance"]
                    - (1.0 - mmr_lambda) * max_sim_to_selected
                )
                if value > best_value:
                    best_value = value
                    best = cand
            if best is None:
                break
            selected.append(best)
            remaining.remove(best)
    else:
        # No query vector: the provider score is the relevance signal, and
        # recency/importance still apply (Generative Agents always blends all three).
        for cand in kept:
            cand["_raw_relevance"] = cand["score"]
        if reranked is not None:
            for cand, value in zip(kept, reranked):
                cand["_raw_relevance"] = value
                if cand.get("_decision") is not None:
                    cand["_decision"]["rerank_score"] = round(value, 4)
        score_candidates(kept, scoring=resolved_scoring, now=now)
        near, rest = _by_relevance_gate(kept)
        ranked = [
            cand
            for group in (near, rest)
            for cand in sorted(group, key=lambda c: (-c["_relevance"], c["id"]))
        ]
        selected = ranked[:max_items]

    placed = {id(cand) for cand in selected}

    # 5. Character budget, served in selection order so the most relevant
    # memory gets its text first.
    remaining = max_total_chars if max_total_chars and max_total_chars > 0 else None
    within_budget: List[Dict[str, Any]] = []
    for cand in selected:
        text = _clip(cand["text"], max_chars_per_item)
        if remaining is not None and len(text) > remaining:
            if within_budget and remaining < _MIN_BUDGET_SLICE_CHARS:
                continue
            text = _clip(text, remaining)
        if remaining is not None:
            remaining -= len(text)
        cand["_rendered_text"] = text
        within_budget.append(cand)
    selected = within_budget

    # Not chosen: it waited behind more relevant candidates, or it was
    # chosen and the item or character budget left it out.
    waited = {id(cand) for cand in _by_relevance_gate(kept)[1]} - placed
    for candidate in kept:
        mark(
            candidate,
            "less_relevant" if id(candidate) in waited else "budget_exceeded",
        )
    for candidate in selected:
        mark(
            candidate,
            "mmr_selected" if query_embedding is not None else "provider_rank_selected",
            selected=True,
        )

    # 6. Deterministic, chronology-preserving render order.
    selected.sort(key=lambda c: (c["timestamp"] or 0.0, c["id"], c["normalized"]))

    results: List[Dict[str, Any]] = []
    for cand in selected:
        text = cand["_rendered_text"]
        result = {
            "source": cand["source"],
            "text": text,
            "id": cand["id"],
            "timestamp": cand["timestamp"],
        }
        if text != cand["text"]:
            result["truncated"] = True
        if cand.get("_origin"):
            result["origin"] = dict(cand["_origin"])
        if cand.get("_reference"):
            result["reference"] = dict(cand["_reference"])
        if cand.get("_scoring") is not None:
            result["scoring"] = dict(cand["_scoring"])
        if cand.get("last_accessed") is not None:
            result["last_accessed_at"] = cand["last_accessed"]
        if cand.get("importance") is not None:
            result["importance"] = cand["importance"]
        for field in _PROVENANCE_FIELDS:
            if cand.get(field) is not None:
                result[field] = cand[field]
        results.append(result)
    return results
