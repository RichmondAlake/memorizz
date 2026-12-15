# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Memory consolidation: tidy an agent's memory between conversations.

An agent writes memory one turn at a time, so over many conversations its
store collects duplicate entities, the same fact under two names, values the
user has since changed, and things the user said that the agent never wrote
down. Letta runs a "sleep-time" agent for this and Anthropic's Managed Agents
call it "dreaming". MemoRizz runs one consolidation pass, usually on the
agent's background model and off the user's turn:

1. **Duplicate entities** (no model): records for the same entity are merged
   with ``EntityMemory.consolidate_duplicate_entities``.
2. **Duplicate rows** (no model): summaries, and optionally knowledge-base
   chunks, whose text is the same as another row's are suppressed.
3. **Attribute review** (model): within an entity, a fact stored under two
   names, or one a newer fact contradicts, is retired.
4. **New facts** (model): durable facts the user stated in recent
   conversations, and the agent never stored, are added to entity memory.
   Every new fact must quote the user's own words from the transcript.

A pass is a dry-run plan first. Applying it needs a named approver, and
nothing is deleted: rows are suppressed (``retention_state``), retired
attributes move to the entity's metadata, and added facts carry the plan id,
so :meth:`MemoryConsolidator.restore` undoes a plan.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from .._time import utc_now_iso
from ..enums.memory_type import MemoryType
from ..memagent.utils.context_dedup import (
    _parse_timestamp,
    is_suppressed,
    naive_time_convention,
)
from ..retrieval import SEALED_STATE
from .models import canonical_json

logger = logging.getLogger(__name__)

MERGE_ENTITIES = "merge_entities"
SUPPRESS_DUPLICATE = "suppress_duplicate"
RETIRE_ATTRIBUTE = "retire_attribute"
ADD_FACT = "add_fact"
#: The user stated a value memory already holds: one more confirmation.
REINFORCE_FACT = "reinforce_fact"
#: Count of stated facts kept beside a value the host wrote, in an apply result.
FACT_NOT_APPLIED = "fact_not_applied"
LINK_ROWS = "link_rows"

#: Knowledge-base notes the agent wrote itself, which relations compare.
RELATION_NAMESPACES = ("remembered", "procedures")

AUTOMATIC_APPROVER = "memorizz:consolidation"

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ConsolidationConfig:
    """When and how a background consolidation pass runs.

    ``every_n_turns`` and ``every_hours`` schedule a pass after a turn: the
    first one reached wins. ``auto_apply`` applies a scheduled plan as
    ``memorizz:consolidation``; otherwise the plan waits for review.
    """

    enabled: bool = False
    every_n_turns: int = 20
    every_hours: float = 24.0
    auto_apply: bool = True
    review_attributes: bool = True
    extract_facts: bool = True
    max_entities: int = 40
    max_threads: int = 5
    max_messages_per_thread: int = 40
    #: A decision model compares the agent's own knowledge-base notes in
    #: pairs (the closest older notes of each): the same fact said again is
    #: hidden, a note a newer one refines or contradicts is hidden (kept,
    #: superseded by it), and another fact about the same subject is
    #: linked. True uses the agent's decision model; a name ("d1", "jev",
    #: ...) picks one. Runs in every pass, scheduled ones included.
    relations: Any = None
    relation_min_similarity: float = 0.5
    #: A relation acts only when the model gives it at least this.
    relation_threshold: float = 0.5
    max_relation_pairs: int = 60
    #: Run upkeep (consolidation, promotion, persona learning, retention) as
    #: one ordered refine cycle in place of the separate turn counters. The
    #: counters stop when this is on, so nothing runs twice.
    refine_cycle: bool = False
    #: Hours between scheduled refine cycles.
    refine_interval_hours: float = 24.0
    #: The cycle's verify job: check stored notes against the conversations
    #: they cite and flag what is not supported. Nothing is deleted.
    refine_verify: bool = True
    #: Captured facts the verify job may ask the background model about in
    #: one cycle, when code alone cannot tell. 0 keeps it to code checks.
    refine_verify_model_checks: int = 3
    #: The cycle's toolbox job: "propose" reviews the agent's tool calls and
    #: leaves revisions for a person, "auto" applies them, "off" skips it.
    refine_tool_review: str = "propose"
    #: The cycle's compact job: re-embed records whose vector is missing or
    #: the wrong size, and fold repeated unapplied offers of one value.
    refine_compact: bool = True
    #: Also drop the vectors of suppressed rows (they are embedded again when
    #: a row is restored and the next cycle runs). Off by default.
    refine_drop_suppressed_vectors: bool = False
    #: A memory manager (memorizz.memory_manager) reviews the user's own
    #: record in place of the background model: it proposes merges of facts
    #: said twice, the newer of two that disagree and summaries of old
    #: events, as operations of the plan. None follows the agent's
    #: ``memory_manager``; False keeps the background model; True,
    #: ``"finetuned:<run id>"`` or a model folder turns it on here.
    manager: Any = None

    def __post_init__(self) -> None:
        from ..decision_models import feature_setting
        from ..memory_manager import manager_setting

        object.__setattr__(self, "manager", manager_setting(self.manager))

        object.__setattr__(self, "refine_cycle", _truthy(self.refine_cycle))
        for name in ("refine_verify", "refine_compact"):
            object.__setattr__(self, name, _truthy(getattr(self, name)))
        object.__setattr__(
            self,
            "refine_drop_suppressed_vectors",
            _truthy(self.refine_drop_suppressed_vectors),
        )
        object.__setattr__(
            self,
            "refine_verify_model_checks",
            max(0, min(int(self.refine_verify_model_checks or 0), 50)),
        )
        mode = str(self.refine_tool_review or "off").strip().lower()
        if mode in {"true", "1", "on", "yes"}:
            mode = "propose"
        object.__setattr__(
            self,
            "refine_tool_review",
            mode if mode in {"propose", "auto"} else "off",
        )
        object.__setattr__(
            self,
            "refine_interval_hours",
            max(0.25, min(float(self.refine_interval_hours or 24.0), 24.0 * 30)),
        )

        object.__setattr__(self, "relations", feature_setting(self.relations))
        object.__setattr__(
            self,
            "relation_min_similarity",
            max(0.0, min(float(self.relation_min_similarity), 1.0)),
        )
        object.__setattr__(
            self, "max_relation_pairs", max(1, min(int(self.max_relation_pairs), 500))
        )
        object.__setattr__(
            self,
            "relation_threshold",
            max(0.0, min(float(self.relation_threshold), 1.0)),
        )
        object.__setattr__(self, "enabled", _truthy(self.enabled))
        object.__setattr__(self, "auto_apply", _truthy(self.auto_apply))
        object.__setattr__(self, "review_attributes", _truthy(self.review_attributes))
        object.__setattr__(self, "extract_facts", _truthy(self.extract_facts))
        object.__setattr__(self, "every_n_turns", max(1, int(self.every_n_turns)))
        object.__setattr__(self, "every_hours", max(0.0, float(self.every_hours)))
        for name, ceiling in (
            ("max_entities", 500),
            ("max_threads", 50),
            ("max_messages_per_thread", 400),
        ):
            object.__setattr__(
                self, name, max(1, min(int(getattr(self, name)), ceiling))
            )

    @classmethod
    def from_value(cls, value: Any) -> "ConsolidationConfig":
        if isinstance(value, cls):
            return value
        if value is None or value is False:
            return cls()
        if value is True:
            return cls(enabled=True)
        if not isinstance(value, Mapping):
            raise TypeError("memory_consolidation must be a bool or a mapping")
        known = {item for item in cls.__dataclass_fields__}
        data = {key: value[key] for key in value if key in known}
        data.setdefault("enabled", True)
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        from ..decision_models import saved_setting
        from ..memory_manager import saved_setting as saved_manager

        out = {name: getattr(self, name) for name in self.__dataclass_fields__}
        out["relations"] = saved_setting(self.relations)
        out["manager"] = saved_manager(self.manager)
        return out


@dataclass(frozen=True)
class ConsolidationOp:
    """One change a plan proposes."""

    kind: str
    memory_type: str
    target_id: str
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "memory_type": self.memory_type,
            "target_id": self.target_id,
            "reason": self.reason,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ConsolidationOp":
        return cls(
            kind=str(value["kind"]),
            memory_type=str(value.get("memory_type") or ""),
            target_id=str(value.get("target_id") or ""),
            reason=str(value.get("reason") or ""),
            details=dict(value.get("details") or {}),
        )


@dataclass(frozen=True)
class ConsolidationPlan:
    """A dry run: what a consolidation pass would change, and why."""

    plan_id: str
    memory_id: str
    user_id: Optional[str]
    ops: Tuple[ConsolidationOp, ...]
    model: Optional[str] = None
    created_at: str = field(default_factory=utc_now_iso)
    warnings: Tuple[str, ...] = ()

    @staticmethod
    def make_id(
        memory_id: str, user_id: Optional[str], ops: Sequence[ConsolidationOp]
    ) -> str:
        payload = canonical_json(
            {
                "memory_id": memory_id,
                "user_id": user_id,
                "ops": [op.to_dict() for op in ops],
            }
        )
        return "consolidate-" + hashlib.sha256(payload.encode()).hexdigest()[:28]

    @property
    def counts(self) -> Dict[str, int]:
        counts = {
            MERGE_ENTITIES: 0,
            SUPPRESS_DUPLICATE: 0,
            RETIRE_ATTRIBUTE: 0,
            ADD_FACT: 0,
        }
        for optional in (LINK_ROWS, REINFORCE_FACT):
            if any(op.kind == optional for op in self.ops):
                counts[optional] = 0
        for op in self.ops:
            counts[op.kind] = counts.get(op.kind, 0) + 1
        return counts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "dry_run": True,
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "model": self.model,
            "created_at": self.created_at,
            "counts": self.counts,
            "ops": [op.to_dict() for op in self.ops],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ConsolidationPlan":
        return cls(
            plan_id=str(value["plan_id"]),
            memory_id=str(value.get("memory_id") or ""),
            user_id=value.get("user_id"),
            ops=tuple(
                ConsolidationOp.from_dict(item)
                for item in value.get("ops") or []
                if isinstance(item, Mapping)
            ),
            model=value.get("model"),
            created_at=str(value.get("created_at") or utc_now_iso()),
            warnings=tuple(str(item) for item in value.get("warnings") or []),
        )


@dataclass(frozen=True)
class ConsolidationResult:
    plan_id: str
    approved_by: str
    applied: Dict[str, int]
    errors: Tuple[str, ...] = ()
    applied_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "dry_run": False,
            "approved_by": self.approved_by,
            "applied": dict(self.applied),
            "errors": list(self.errors),
            "applied_at": self.applied_at,
            "ok": not self.errors,
        }


def _model_provider_and_name(model: Any) -> Tuple[str, str]:
    try:
        config = (
            model.get_config() if callable(getattr(model, "get_config", None)) else None
        )
    except Exception:
        config = None
    provider = ""
    name = ""
    if isinstance(config, Mapping):
        provider = str(config.get("provider") or "").strip().lower()
        name = str(config.get("model") or config.get("deployment_name") or "").strip()
    if not name:
        name = str(getattr(model, "model", "") or "").strip()
    if not provider:
        cls_name = type(model).__name__.lower()
        if "openai" in cls_name:
            provider = "openai"
        elif "anthropic" in cls_name or "claude" in cls_name:
            provider = "anthropic"
        elif "gemini" in cls_name or "google" in cls_name:
            provider = "gemini"
        elif "liquid" in cls_name:
            provider = "liquid"
    return provider, name


def _emit_background_usage(model: Any, response: Any = None) -> None:
    from ..observability.usage_hooks import consume_thread_usage, report_auxiliary_usage

    recorded_on_thread, usage = consume_thread_usage(model)
    if not recorded_on_thread:
        if response is not None:
            raw_usage = getattr(response, "usage", None)
            if isinstance(raw_usage, Mapping):
                usage = raw_usage
            elif raw_usage is not None:
                usage = {
                    "prompt_tokens": getattr(raw_usage, "prompt_tokens", None)
                    or getattr(raw_usage, "input_tokens", None),
                    "completion_tokens": getattr(raw_usage, "completion_tokens", None)
                    or getattr(raw_usage, "output_tokens", None),
                    "total_tokens": getattr(raw_usage, "total_tokens", None),
                }
        if usage is None:
            getter = getattr(model, "get_last_usage", None)
            if callable(getter):
                try:
                    usage = getter()
                except Exception:
                    usage = None
        if usage is None:
            usage = getattr(model, "_last_usage", None)
    if not usage:
        return
    try:
        provider, model_name = _model_provider_and_name(model)
        report_auxiliary_usage(
            kind="background",
            provider=provider,
            model=model_name,
            usage=usage,
        )
    except Exception:
        logger.debug("Reporting background model usage failed", exc_info=True)


def _same_stem(one: str, other: str) -> bool:
    """Two forms of one word: "refund" and "refundable", "cancel" and
    "cancellation". Numbers and codes have to match exactly."""
    if one == other:
        return True
    if not (one.isalpha() and other.isalpha()):
        return False
    shared = 0
    for left, right in zip(one, other):
        if left != right:
            break
        shared += 1
    return shared >= 5 or (shared >= 4 and shared == min(len(one), len(other)))


def _value_rests_on(value: str, evidence: str) -> bool:
    """Whether the quoted words say the value: they share a word, in any of
    its forms. The extractor rewords ("a hotel room I can cancel for a
    refund" becomes "refundable cancellation"), and a value that shared no
    exact word with its quote used to be dropped as unsupported."""
    value_words = set(re.findall(r"[a-z0-9]{3,}", value.casefold()))
    if not value_words:
        return True
    evidence_words = set(re.findall(r"[a-z0-9]{3,}", evidence))
    if value_words & evidence_words:
        return True
    return any(
        _same_stem(word, said) for word in value_words for said in evidence_words
    )


def text_generator(model: Any) -> Optional[Callable[[str], str]]:
    """A one-prompt text call on any MemoRizz model, or None without one."""
    if model is None:
        return None
    from ..observability.usage_hooks import clear_thread_usage

    text_fn = getattr(model, "generate_text", None)
    if callable(text_fn):

        def _call_text(prompt: str) -> str:
            clear_thread_usage()
            result = text_fn(prompt)
            _emit_background_usage(model)
            return str(result or "")

        return _call_text
    generate = getattr(model, "generate", None)
    if not callable(generate):
        return None

    def _call(prompt: str) -> str:
        clear_thread_usage()
        response = generate([{"role": "user", "content": prompt}])
        _emit_background_usage(model, response)
        if isinstance(response, str):
            return response
        choices = getattr(response, "choices", None)
        if choices:
            message = getattr(choices[0], "message", None)
            return str(getattr(message, "content", "") or "")
        return str(response or "")

    return _call


def model_for_agent(record: Any) -> Any:
    """The model a saved agent's consolidation runs on: its background
    model, else its chat model (None when it has neither)."""
    from ..llms.llm_factory import create_llm_provider

    data = record if isinstance(record, Mapping) else getattr(record, "__dict__", {})
    config = data.get("background_llm_config") or data.get("llm_config")
    return create_llm_provider(dict(config)) if config else None


def _model_label(model: Any) -> Optional[str]:
    if model is None:
        return None
    try:
        config = model.get_config()
    except Exception:
        config = None
    if isinstance(config, Mapping) and config.get("model"):
        provider = config.get("provider")
        return f"{provider}/{config['model']}" if provider else str(config["model"])
    return getattr(model, "model", None) or type(model).__name__


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    """The JSON object in a model reply, forgiving the slips small models
    make: code fences, a trailing comma, a stray ``)`` after a list."""
    cleaned = _FENCE_RE.sub("", str(text or "").strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    candidate = cleaned[start : end + 1]
    repaired = re.sub(r",\s*([\]}])", r"\1", re.sub(r"\]\s*\)", "]", candidate))
    for attempt in (candidate, repaired):
        try:
            value = json.loads(attempt)
        except ValueError:
            continue
        return value if isinstance(value, dict) else None
    return None


def _normalized(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def _name_key(text: Any) -> str:
    """A name as its words only, so case, spacing, underscores and hyphens
    do not make two entities of one."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").casefold()))


def _row_text(row: Mapping[str, Any]) -> str:
    for key in ("text", "summary_content", "content", "excerpt"):
        value = row.get(key)
        if isinstance(value, Mapping):
            value = value.get("content") or value.get("text")
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _row_id(row: Mapping[str, Any]) -> str:
    return str(row.get("_id") or row.get("id") or row.get("record_id") or "")


def _row_thread(row: Mapping[str, Any]) -> str:
    content = row.get("content")
    nested = content if isinstance(content, Mapping) else {}
    return str(
        row.get("thread_id")
        or row.get("conversation_id")
        or nested.get("thread_id")
        or nested.get("conversation_id")
        or ""
    )


def _row_time(row: Mapping[str, Any], memory_type: Any = None) -> float:
    """Epoch seconds a row was written (0.0 when it records none)."""
    for key in ("created_at", "timestamp", "updated_at"):
        value = _parse_timestamp(row.get(key), naive_time_convention(memory_type, key))
        if value is not None:
            return value
    return 0.0


def _said_at(messages: Any, evidence: Any) -> float:
    """When the user last wrote the quoted words in these messages (0.0 when
    no message holds them or none is dated)."""
    quote = re.sub(r"^(?:-\s*)?(?:user\s*:\s*)?", "", _normalized(evidence)).strip(
        " \"'."
    )
    latest = 0.0
    for row in messages or []:
        if str(row.get("role") or "").lower() != "user":
            continue
        if quote and quote in _normalized(_row_text(row)):
            latest = max(latest, _row_time(row, MemoryType.CONVERSATION_MEMORY))
    return latest


def _attribute_time(record: Any, attribute: str) -> float:
    """When an entity's current value for ``attribute`` was written."""
    for item in (record or {}).get("attributes") or []:
        if (
            isinstance(item, dict)
            and str(item.get("name") or "").casefold() == str(attribute).casefold()
        ):
            for key in ("updated_at", "created_at"):
                value = _parse_timestamp(
                    item.get(key), naive_time_convention(MemoryType.ENTITY_MEMORY, key)
                )
                if value is not None:
                    return value
    return 0.0


def _heard_in(record: Any, attribute: str, thread_id: str) -> bool:
    """True when ``thread_id`` is where an entity's current value for
    ``attribute`` came from, or a conversation that already confirmed it."""
    thread = str(thread_id or "")
    for item in (record or {}).get("attributes") or []:
        if (
            not isinstance(item, dict)
            or str(item.get("name") or "").casefold() != str(attribute).casefold()
        ):
            continue
        if str(item.get("thread_id") or "") == thread:
            return True
        value = _normalized(item.get("value"))
        heard = [
            *(item.get("confirmed_by") or []),
            *[
                entry
                for entry in item.get("history") or []
                if isinstance(entry, dict) and _normalized(entry.get("value")) == value
            ],
        ]
        return any(
            isinstance(entry, dict) and str(entry.get("thread_id") or "") == thread
            for entry in heard
        )
    return False


def _superseded_since(record: Any, value: Any, said_at: float) -> bool:
    """True when ``value`` is one this entity held and has replaced since the
    user said it: an earlier value in an attribute's history, or one a
    consolidation pass retired. Said again from an older conversation, it
    is the past, whatever attribute name the model files it under."""
    wanted = _normalized(value)
    if not wanted or not said_at or not isinstance(record, Mapping):
        return False

    def same(other: Any) -> bool:
        held = _normalized(other)
        return bool(held) and (
            held == wanted
            or (len(held) >= 4 and held in wanted)
            or (len(wanted) >= 4 and wanted in held)
        )

    def after(stamp: Any) -> bool:
        when = _parse_timestamp(
            stamp, naive_time_convention(MemoryType.ENTITY_MEMORY, "updated_at")
        )
        return when is not None and when >= said_at

    for attribute in record.get("attributes") or []:
        if not isinstance(attribute, dict):
            continue
        for item in attribute.get("history") or []:
            if (
                isinstance(item, dict)
                and item.get("applied") is not False
                and same(item.get("value"))
                and after(item.get("valid_to") or attribute.get("created_at"))
            ):
                return True
    metadata = record.get("metadata")
    retired = metadata.get("retired_attributes") if isinstance(metadata, dict) else None
    return any(
        isinstance(item, dict)
        and same(item.get("value"))
        and after(item.get("retired_at"))
        for item in retired or []
    )


def _type_key(value: Any) -> str:
    """An entity type for comparison: case and British or American spelling
    ("organisation", "Organization") are not a difference."""
    return re.sub(r"is(ation|e|ed|ing)\b", r"iz\1", str(value or "").casefold().strip())


def _names_agree(left: Any, right: Any) -> bool:
    """True when two entity names are one name: the same words whatever the
    case and spacing, or one the initials of the other ("CFU" and "Counter
    Fraud Unit")."""
    first = re.findall(r"[a-z0-9]+", str(left or "").casefold())
    second = re.findall(r"[a-z0-9]+", str(right or "").casefold())
    if not first or not second:
        return False
    if first == second:
        return True
    for short, long in ((first, second), (second, first)):
        if (
            len(short) == 1
            and len(long) >= 2
            and len(short[0]) == len(long)
            and short[0] == "".join(word[0] for word in long)
        ):
            return True
    return False


#: Attribute names a model gives a request it mistook for a fact
#: ("Add a task: renew my passport" filed as user.task).
_REQUEST_ATTRIBUTES = frozenset(
    {
        "task",
        "tasks",
        "todo",
        "to_do",
        "todo_item",
        "request",
        "requested_task",
        "action",
        "action_item",
        "instruction",
        "command",
    }
)


def _statement_words(text: Any) -> set:
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in re.findall(r"[a-z0-9]{3,}", str(text or "").casefold())
    }


def _same_statement(left: Any, right: Any) -> bool:
    """Two values that say one thing in nearly the same words.

    Only for values of several words (a preference, a habit): a city or a
    name shares too few words with anything to be judged this way.
    """
    a, b = _statement_words(left), _statement_words(right)
    shared = a & b
    return len(shared) >= 3 and len(shared) / len(a | b) >= 0.6


def _held_by_host(record: Any, attribute: str) -> bool:
    """True when the entity's current value for ``attribute`` came from the
    host application (source level 3).

    A stated fact is the user's own later words, quoted, so it may replace
    what the user said before or what the agent inferred. It never replaces
    a value the host wrote."""
    from ..long_term.semantic.entity_memory.entity_memory import source_level

    for item in (record or {}).get("attributes") or []:
        if (
            isinstance(item, dict)
            and str(item.get("name") or "").casefold() == str(attribute).casefold()
        ):
            return source_level(item) >= 3
    return False


def _op_label(op: "ConsolidationOp") -> str:
    """What a change did, for the memory history journal."""
    details = op.details
    if op.kind == MERGE_ENTITIES:
        names = [name for name in details.get("names") or [] if name]
        return (
            "Merged " + " and ".join(dict.fromkeys(names))
            if len(set(names)) > 1
            else "Merged duplicates of " + str(names[0] if names else op.target_id)
        )
    if op.kind == SUPPRESS_DUPLICATE:
        relation = details.get("relation")
        if relation in {"refines", "contradicts"}:
            return "Hid a note a newer one " + (
                "says more about" if relation == "refines" else "contradicts"
            )
        if relation == "same":
            return "Hid a note that says the same as an older one"
        kind = "summary" if op.memory_type == "summaries" else "knowledge-base chunk"
        return f"Hid a duplicate {kind}"
    if op.kind == LINK_ROWS:
        return "Linked two notes about the same subject"
    if op.kind == ADD_FACT:
        if details.get("beside") is not None:
            return (
                f"Noted {details.get('entity')}.{details.get('attribute')} "
                "beside the host's value"
            )
        verb = "Updated" if details.get("replaces") is not None else "Added"
        return f"{verb} {details.get('entity')}.{details.get('attribute')}"
    if op.kind == REINFORCE_FACT:
        return f"Confirmed {details.get('entity')}.{details.get('attribute')}"
    return op.reason


def _state_before(row: Mapping[str, Any]) -> str:
    """The ``retention_state`` a row had before it was suppressed."""
    meta = (
        row.get("retention_meta")
        if isinstance(row.get("retention_meta"), Mapping)
        else {}
    )
    previous = row.get("suppressed_from") or meta.get("suppressed_from")
    return str(previous or "active")


def _flag(row: Mapping[str, Any], name: str) -> bool:
    if _truthy(row.get(name)):
        return True
    metadata = row.get("metadata")
    return isinstance(metadata, Mapping) and _truthy(metadata.get(name))


def _cosine(left: Any, right: Any) -> float:
    try:
        a = [float(x) for x in left]
        b = [float(x) for x in right]
    except (TypeError, ValueError):
        return 0.0
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _accepts(fn: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(
        item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
    )


_REVIEW_PROMPT = """You maintain an assistant's memory of facts about people and things.
Below are entities, each with its stored attributes.

1. Within one entity, find pairs of attributes that are about the same thing: the same
   fact under two names (favorite_drink and preferred_drink), or an answer to the same
   question that changed (home_city and current_city). Different facts that merely look
   alike are not a pair.
2. Find entities that are the same person or thing under two names, including a short
   form or the initials of a longer name ("CFU" and "Counter Fraud Unit"). An entity
   named "user" is the person the assistant talks to; if another entity is that person,
   it is the same entity.

Only list what you are sure of. Reply with JSON only, in this shape:
{"same_fact": [{"entity_id": "...", "attributes": ["<name>", "<name>"]}],
 "same_entity": [{"entity_ids": ["...", "..."]}]}
Reply {"same_fact": [], "same_entity": []} when there is nothing.

Entities:
"""


def known_facts(
    records: Any,
) -> Tuple[Dict[Tuple[str, str], Tuple[str, Mapping[str, Any]]], set, List[str]]:
    """What entity memory already holds, as the fact checks read it: the
    value per (entity, attribute), the values on their own, and prompt lines."""
    known: Dict[Tuple[str, str], Tuple[str, Mapping[str, Any]]] = {}
    for record in records or []:
        for attribute in record.get("attributes") or []:
            if isinstance(attribute, dict) and attribute.get("name"):
                known[
                    (
                        _normalized(record.get("name")),
                        str(attribute["name"]).casefold(),
                    )
                ] = (str(attribute.get("value") or ""), record)
    known_values = {
        _normalized(value)
        for value, _record in known.values()
        if len(_normalized(value)) >= 4
    } | {(name, _normalized(value)) for (_entity, name), (value, _r) in known.items()}
    known_lines = [
        f"- {entity}.{name} = {value[:120]}"
        for (entity, name), (value, _record) in list(known.items())[:80]
    ] or ["(nothing yet)"]
    return known, known_values, known_lines


_EXTRACT_PROMPT = """You maintain an assistant's long-term memory about the user.
Below are the messages the user wrote in one conversation, one per line.
List durable facts they state about themselves or about people, projects and things in
their life: names, roles, preferences, plans, relationships. Skip anything temporary,
guesses, and facts already known. Something the user asks the assistant to do now
("add a task", "book a room", "send this") is a request, not a fact: skip it.
State each fact once, under one attribute. When a fact restates or changes one under
"Already known", use that entity and attribute name exactly; never a second name for it.

For each fact, "evidence" is a short phrase (at most 12 words) copied exactly from one
of the user's lines. Use "user" as the entity for facts about the user. Attribute names
are short snake_case. Reply with JSON only, in this shape:
{"facts": [{"entity": "user", "entity_type": "person", "attribute": "...", "value": "...", "evidence": "..."}]}
Reply {"facts": []} when there is nothing new.

When the user states again something listed under "Already known", do not put it in
"facts". Add it to a second list, "confirmed", naming the known entity and attribute and
quoting the user: {"confirmed": [{"entity": "...", "attribute": "...", "evidence": "..."}]}

Already known:
{known}

The user's messages:
{transcript}
"""


class MemoryConsolidator:
    """Plan, apply and undo consolidation of one memory and user."""

    def __init__(
        self,
        provider: Any,
        *,
        agent_id: Optional[str] = None,
        model: Any = None,
        config: Optional[ConsolidationConfig] = None,
        knowledge_base_ids: Iterable[str] = (),
        decision_model: Any = None,
        manager: Any = None,
        entity_policy: Any = None,
        observe: Optional[Callable[[Dict[str, Any]], None]] = None,
        manager_reads_turns: bool = False,
    ) -> None:
        if provider is None:
            raise ValueError("Memory consolidation requires a memory provider")
        from ..decision_models import DecisionModelConfig
        from ..long_term.semantic.entity_memory import EntityMemory

        self.provider = provider
        self.agent_id = str(agent_id or "").strip() or None
        self.model = model
        self.config = config or ConsolidationConfig()
        #: The agent's decision model, for ``relations=True``.
        self.decision_model = DecisionModelConfig.from_value(decision_model)
        self.knowledge_base_ids = frozenset(str(item) for item in knowledge_base_ids)
        self.entities = EntityMemory(provider)
        #: A :class:`~memorizz.memory_manager.MemoryManager` that reviews the
        #: user's own record in place of the background model, the policy
        #: that says which record that is, and where its call is traced.
        self.manager = manager
        self.entity_policy = entity_policy
        self._observe = observe
        #: The manager also read each turn as it happened, so conversations
        #: are not mined for facts a second time.
        self.manager_reads_turns = bool(manager_reads_turns)

    # -- planning ------------------------------------------------------------

    def recent_threads(
        self, memory_id: str, user_id: Optional[str] = None, limit: Optional[int] = None
    ) -> List[str]:
        """The memory's conversations, most recently active first.

        Threads that ran sealed hold only sealed rows and are left out.
        """
        retrieve = getattr(
            self.provider, "retrieve_conversation_history_ordered_by_timestamp", None
        )
        if not callable(retrieve):
            return []
        kwargs: Dict[str, Any] = {"memory_id": memory_id}
        if _accepts(retrieve, "user_id"):
            kwargs["user_id"] = user_id
        if _accepts(retrieve, "include_embedding"):
            kwargs["include_embedding"] = False
        latest: Dict[str, float] = {}
        for row in retrieve(**kwargs) or []:
            if (
                not isinstance(row, dict)
                or row.get("user_id") != user_id
                or str(row.get("retention_state") or "").lower() == SEALED_STATE
            ):
                continue
            thread = _row_thread(row)
            if thread:
                when = _row_time(row, MemoryType.CONVERSATION_MEMORY)
                latest[thread] = max(latest.get(thread, 0.0), when)
        ordered = sorted(latest, key=lambda thread: latest[thread], reverse=True)
        return ordered[: limit or self.config.max_threads]

    def plan(
        self,
        *,
        memory_id: str,
        user_id: Optional[str] = None,
        thread_ids: Sequence[str] = (),
        since: Optional[float] = None,
        knowledge_base: bool = False,
        entities: bool = True,
    ) -> ConsolidationPlan:
        """Dry run over one memory and user; nothing is changed.

        ``thread_ids`` are the conversations mined for new facts (none are
        mined without them); ``since`` (epoch seconds) limits that to
        newer messages.
        ``knowledge_base`` also suppresses duplicate knowledge-base chunks,
        which every user of the agent shares. ``entities=False`` leaves
        entity memory alone (an agent that keeps entity facts per thread).
        """
        memory = str(memory_id or "").strip()
        if not memory:
            raise ValueError("memory_id is required for memory consolidation")
        ops: List[ConsolidationOp] = []
        warnings: List[str] = []
        supports_entities = getattr(self.provider, "supports_entity_memory", None)
        if entities and (not callable(supports_entities) or supports_entities()):
            ops.extend(self._entity_duplicates(memory, user_id, warnings))
        ops.extend(
            self._duplicate_rows(MemoryType.SUMMARIES, memory, user_id, warnings)
        )
        if knowledge_base:
            ops.extend(
                self._duplicate_rows(
                    MemoryType.KNOWLEDGE_BASE, memory, user_id, warnings
                )
            )
        if self.config.relations is not None:
            # The agent's own notes of this memory and user only, so it runs
            # in scheduled passes too.
            ops.extend(
                self._related_rows(
                    memory,
                    user_id,
                    warnings,
                    already={
                        op.target_id for op in ops if op.kind == SUPPRESS_DUPLICATE
                    },
                )
            )
        generate = text_generator(self.model)
        # The memory manager reviews the user's own record. When it also
        # read each turn as it happened, no conversation is mined for facts
        # a second time.
        managed: Optional[set] = None
        if entities and self.manager is not None and self.config.review_attributes:
            merged_now = {
                entity_id
                for op in ops
                if op.kind == MERGE_ENTITIES
                for entity_id in (op.target_id, *op.details["duplicate_entity_ids"])
            }
            found = self._manager_review(memory, user_id, merged_now, warnings)
            if found is not None:
                ops.extend(found[0])
                managed = found[1]
        if generate is not None and entities:
            if self.config.review_attributes:
                merged = {
                    entity_id
                    for op in ops
                    if op.kind == MERGE_ENTITIES
                    for entity_id in (op.target_id, *op.details["duplicate_entity_ids"])
                }
                ops.extend(
                    self._attribute_review(
                        generate, memory, user_id, merged, warnings, skip=managed
                    )
                )
            if managed is not None and self.manager_reads_turns:
                pass
            elif self.config.extract_facts and thread_ids:
                ops.extend(
                    self._new_facts(
                        generate, memory, user_id, list(thread_ids), since, warnings
                    )
                )
        elif (
            generate is None
            and managed is None
            and entities
            and (
                self.config.review_attributes
                or (self.config.extract_facts and thread_ids)
            )
        ):
            warnings.append("no model: attribute review and fact extraction skipped")
        labels = [
            f"memory manager {self.manager.label}" if managed is not None else None,
            _model_label(self.model) if generate is not None else None,
        ]
        return ConsolidationPlan(
            plan_id=ConsolidationPlan.make_id(memory, user_id, ops),
            memory_id=memory,
            user_id=user_id,
            ops=tuple(ops),
            model=" + ".join(label for label in labels if label) or None,
            warnings=tuple(warnings),
        )

    def _manager_review(
        self,
        memory_id: str,
        user_id: Optional[str],
        merged: set,
        warnings: List[str],
    ) -> Optional[Tuple[List[ConsolidationOp], set]]:
        """The memory manager's review of the user's own record, as plan
        operations, with the ids of the records it covered.

        MERGE, RESOLVE and SUMMARISE each retire the facts they name and add
        the one that stands for them, so the plan is approved and restored
        like any other. When the merged wording is one of the facts as it
        stands, that fact stays and only the others are retired. None when
        there is no such record, or the reply could not be used (the
        background model then reviews it)."""
        from datetime import datetime as _datetime
        from datetime import timezone as _timezone

        from .. import memory_manager as mm
        from ..memagent.managed_memory import attribute_rows, number, user_record

        try:
            records = self.entities.list_entities(memory_id=memory_id, user_id=user_id)
        except Exception as exc:
            warnings.append(f"memory manager review skipped: {type(exc).__name__}")
            return None
        record = user_record(self.entity_policy, records)
        if (
            not record
            or str(record.get("entity_id")) in merged
            or record.get("superseded_by")
        ):
            return None
        entity_id = str(record.get("entity_id"))
        rows = [row for row in attribute_rows(record) if not row["ref"].get("pinned")]
        if len(rows) < 2:
            return [], {entity_id}
        view, refs = number(rows, limit=self.manager.manifest.max_memories)
        started_at = _datetime.now(_timezone.utc)
        reply = self.manager.consolidate(view)
        if callable(self._observe):
            try:
                self._observe(
                    {
                        "feature": "memory manager consolidation",
                        "model": reply.model,
                        "backend": self.manager.config.backend,
                        "count": 1,
                        "answers": [reply.summary()],
                        "loads": reply.loads,
                        "status": "success" if reply.ok else "error",
                        "duration_ms": round(reply.seconds * 1000, 3),
                        "started_at": started_at,
                    }
                )
            except Exception:
                logger.debug("Tracing a memory manager call failed", exc_info=True)
        try:
            mm.ManagerLog(self.provider).record_call(
                self.agent_id or "",
                {
                    **reply.to_dict(),
                    "user": "",
                    "assistant": "",
                    "memory_id": memory_id,
                    "user_id": user_id,
                    "fallback": not reply.ok,
                },
            )
        except Exception as exc:
            logger.debug("Logging a memory manager call failed: %s", exc)
        if not reply.ok:
            warnings.append(
                "the memory manager's reply could not be used; "
                "the background model reviewed instead"
            )
            return None
        for item in reply.skipped:
            warnings.append(
                f"memory manager {item.op.get('op')} skipped: {item.reason}"
            )
        by_id = {row["id"]: row for row in view}
        names = {
            str(attribute.get("name") or "").casefold()
            for attribute in record.get("attributes") or []
            if isinstance(attribute, dict)
        }
        why = {"MERGE": "duplicate", "RESOLVE": "outdated", "SUMMARISE": "summarised"}
        said = {
            "MERGE": "the memory manager merged it with {kept}",
            "RESOLVE": "the memory manager kept the newer {kept}",
            "SUMMARISE": "the memory manager summarised it in {kept}",
        }
        ops: List[ConsolidationOp] = []
        for checked in reply.to_apply:
            op = checked.op
            name = op["op"]
            sources = [refs[str(i)] for i in op["ids"]]
            if any(ref.get("store") != "entity" for ref in sources):
                continue
            content = " ".join(str(op["content"]).split())[:500]
            kept = next(
                (
                    ref
                    for ref in sources
                    if _normalized(ref.get("value")) == _normalized(content)
                ),
                None,
            )
            kept_name = kept["name"] if kept else mm.slug(content)
            if kept is None:
                taken = names | {
                    str(o.details.get("attribute") or "").casefold()
                    for o in ops
                    if o.kind == ADD_FACT
                }
                base, n = kept_name, 2
                while kept_name.casefold() in taken:
                    kept_name, n = f"{base}_{n}", n + 1
                dates = sorted(
                    str(by_id[str(i)].get("event_date"))
                    for i in op["ids"]
                    if by_id[str(i)].get("event_date")
                )
                episodic = name == "SUMMARISE" or op.get("type") == "episodic"
                ops.append(
                    ConsolidationOp(
                        kind=ADD_FACT,
                        memory_type=MemoryType.ENTITY_MEMORY.value,
                        target_id=entity_id,
                        reason=f"memory manager {name.lower()} of "
                        + ", ".join(str(ref["name"]) for ref in sources),
                        details={
                            "entity": record.get("name"),
                            "entity_type": record.get("entity_type"),
                            "attribute": kept_name,
                            "value": content,
                            "fact_kind": "event"
                            if episodic
                            else next(
                                (
                                    ref["kind"]
                                    for ref in sources
                                    if ref.get("kind") in ("fact", "preference")
                                ),
                                "fact",
                            ),
                            "valid_from": dates[0] if episodic and dates else None,
                            "manager_op": name,
                            "sources": [str(ref["name"]) for ref in sources],
                        },
                    )
                )
            for ref in sources:
                if kept is not None and ref is kept:
                    continue
                ops.append(
                    ConsolidationOp(
                        kind=RETIRE_ATTRIBUTE,
                        memory_type=MemoryType.ENTITY_MEMORY.value,
                        target_id=entity_id,
                        reason=said[name].format(kept=kept_name),
                        details={
                            "entity": record.get("name"),
                            "attribute": ref["name"],
                            "value": ref.get("value"),
                            "kept": kept_name,
                            "kept_value": content,
                            "why": why[name],
                            "manager_op": name,
                        },
                    )
                )
        return ops, {entity_id}

    def _entity_duplicates(
        self, memory_id: str, user_id: Optional[str], warnings: List[str]
    ) -> List[ConsolidationOp]:
        try:
            report = self.entities.consolidate_duplicate_entities(
                memory_id=memory_id,
                user_id=user_id,
                apply=False,
                allow_legacy_scope=user_id is None,
            )
        except Exception as exc:
            warnings.append(f"entity duplicates skipped: {type(exc).__name__}")
            return []
        groups = report.get("groups") or []
        names: Dict[str, Any] = {}
        if groups:
            names = {
                str(record.get("entity_id")): record.get("name")
                for record in self.entities.list_entities(
                    memory_id=memory_id, user_id=user_id
                )
            }
        return [
            ConsolidationOp(
                kind=MERGE_ENTITIES,
                memory_type=MemoryType.ENTITY_MEMORY.value,
                target_id=group["canonical_entity_id"],
                reason=f"{group['record_count']} records for the same entity",
                details={
                    "duplicate_entity_ids": list(group["duplicate_entity_ids"]),
                    "names": [
                        names.get(entity_id)
                        for entity_id in (
                            group["canonical_entity_id"],
                            *group["duplicate_entity_ids"],
                        )
                    ],
                    "conflicting_attribute_names": list(
                        group.get("conflicting_attribute_names") or []
                    ),
                },
            )
            for group in groups
        ]

    def _rows(self, memory_type: MemoryType, user_id: Optional[str]) -> List[Dict]:
        """Rows of one user, or every row of a knowledge base (shared by all users)."""
        if memory_type == MemoryType.KNOWLEDGE_BASE:
            rows = self.provider.list_all(memory_type)
        else:
            try:
                rows = self.provider.list_all(memory_type, user_id=user_id)
            except TypeError:
                rows = self.provider.list_all(memory_type)
        return [row for row in rows or [] if isinstance(row, dict)]

    def _duplicate_rows(
        self,
        memory_type: MemoryType,
        memory_id: str,
        user_id: Optional[str],
        warnings: List[str],
    ) -> List[ConsolidationOp]:
        """Rows whose text repeats another row's in the same scope.

        The oldest row stays (other records may cite it). Summaries of one
        thread also count as duplicates at cosine similarity 0.97 or more.
        """
        try:
            rows = self._rows(memory_type, user_id)
        except Exception as exc:
            warnings.append(
                f"{memory_type.value} duplicates skipped: {type(exc).__name__}"
            )
            return []
        is_knowledge = memory_type == MemoryType.KNOWLEDGE_BASE
        groups: Dict[Tuple[str, ...], List[Dict]] = {}
        for row in rows:
            if is_suppressed(row) or not _row_id(row):
                continue
            if not is_knowledge and row.get("user_id") != user_id:
                continue
            if is_knowledge:
                base = str(row.get("knowledge_base_id") or "")
                if (
                    base not in self.knowledge_base_ids
                    and row.get("memory_id") != memory_id
                ):
                    continue
                key = (
                    base or str(row.get("memory_id") or ""),
                    str(row.get("namespace") or ""),
                )
            else:
                if row.get("memory_id") != memory_id:
                    continue
                if self.agent_id and row.get("agent_id") not in (None, self.agent_id):
                    continue
                key = (_row_thread(row),)
            if _row_text(row):
                groups.setdefault(key, []).append(row)
        ops: List[ConsolidationOp] = []
        for key, members in sorted(groups.items()):
            members.sort(key=lambda row: (_row_time(row, memory_type), _row_id(row)))
            kept: List[Dict] = []
            for row in members:
                text = _normalized(_row_text(row))
                original = next(
                    (
                        other
                        for other in kept
                        if _normalized(_row_text(other)) == text
                        or (
                            not is_knowledge
                            and _cosine(row.get("embedding"), other.get("embedding"))
                            >= 0.97
                        )
                    ),
                    None,
                )
                if original is None or _flag(row, "pinned") or _flag(row, "verified"):
                    kept.append(row)
                    continue
                exact = _normalized(_row_text(original)) == text
                ops.append(
                    ConsolidationOp(
                        kind=SUPPRESS_DUPLICATE,
                        memory_type=memory_type.value,
                        target_id=_row_id(row),
                        reason=(
                            "same text as an older row"
                            if exact
                            else "near-identical to an older summary of this thread"
                        ),
                        details={"duplicate_of": _row_id(original)},
                    )
                )
        return ops

    def _related_rows(
        self,
        memory_id: str,
        user_id: Optional[str],
        warnings: List[str],
        already: set,
    ) -> List[ConsolidationOp]:
        """The agent's own notes in this memory and user, compared in pairs
        with the closest older notes by a decision model (see
        ``ConsolidationConfig.relations``)."""
        from ..decision_models import (
            RELATION,
            decider,
            option_probabilities,
            relation_state,
        )

        try:
            model = decider(
                self.config.relations,
                default=self.decision_model,
                provider=self.provider,
                generate=text_generator(self.model),
                model_label=_model_label(self.model),
            )
        except (TypeError, ValueError) as exc:
            warnings.append(f"relations skipped: {exc}")
            return []
        if model is None:
            return []
        try:
            rows = self._rows(MemoryType.KNOWLEDGE_BASE, user_id)
        except Exception as exc:
            warnings.append(f"relations skipped: {type(exc).__name__}")
            return []
        notes = [
            row
            for row in rows
            if _row_id(row)
            and _row_id(row) not in already
            and not is_suppressed(row)
            and row.get("memory_id") == memory_id
            and row.get("user_id") == user_id
            and str(row.get("namespace") or "") in RELATION_NAMESPACES
            and _row_text(row)
        ]
        without_vectors = sum(1 for row in notes if not row.get("embedding"))
        if without_vectors:
            warnings.append(
                f"relations: {without_vectors} note(s) without an embedding skipped"
            )
        notes = [row for row in notes if row.get("embedding")]
        notes.sort(
            key=lambda row: (_row_time(row, MemoryType.KNOWLEDGE_BASE), _row_id(row))
        )
        pairs: List[Tuple[Dict, Dict]] = []
        for index in range(len(notes) - 1, 0, -1):
            newer = notes[index]
            close = sorted(
                (
                    (_cosine(newer.get("embedding"), older.get("embedding")), older)
                    for older in notes[:index]
                ),
                key=lambda item: -item[0],
            )
            for similarity, older in close[:3]:
                if similarity >= self.config.relation_min_similarity:
                    pairs.append((newer, older))
            if len(pairs) >= self.config.max_relation_pairs:
                warnings.append(
                    f"relations: stopped at {self.config.max_relation_pairs} pairs"
                )
                break
        # The newest notes are compared first (they are the likeliest to
        # change something); the pairs are then settled oldest first, so a
        # fact is replaced by the note that first changed it.
        pairs = pairs[: self.config.max_relation_pairs][::-1]
        if not pairs:
            return []
        try:
            answers = model.decide_many(
                [
                    (
                        relation_state(
                            _row_text(newer)[:2000], _row_text(older)[:2000]
                        ),
                        {"r": RELATION},
                    )
                    for newer, older in pairs
                ]
            )
        except Exception as exc:
            warnings.append(f"relations failed: {type(exc).__name__}")
            return []
        ops: List[ConsolidationOp] = []
        hidden: set = set()
        for (newer, older), answer in zip(pairs, answers):
            ranked = option_probabilities(answer.get("r"))
            if not ranked:
                continue
            relation, confidence = next(iter(ranked.items()))
            newer_id, older_id = _row_id(newer), _row_id(older)
            if newer_id in hidden or older_id in hidden:
                continue
            if float(confidence) < self.config.relation_threshold:
                continue  # unsure: leave both notes as they are
            details = {"relation": relation, "confidence": round(float(confidence), 4)}
            if relation == "same":
                if _flag(newer, "pinned") or _flag(newer, "verified"):
                    continue
                hidden.add(newer_id)
                ops.append(
                    ConsolidationOp(
                        kind=SUPPRESS_DUPLICATE,
                        memory_type=MemoryType.KNOWLEDGE_BASE.value,
                        target_id=newer_id,
                        reason="says the same as an older note",
                        details={**details, "duplicate_of": older_id},
                    )
                )
            elif relation in {"refines", "contradicts"}:
                if _flag(older, "pinned") or _flag(older, "verified"):
                    continue
                hidden.add(older_id)
                ops.append(
                    ConsolidationOp(
                        kind=SUPPRESS_DUPLICATE,
                        memory_type=MemoryType.KNOWLEDGE_BASE.value,
                        target_id=older_id,
                        reason=(
                            "a newer note says it with more detail"
                            if relation == "refines"
                            else "a newer note says it is no longer true"
                        ),
                        details={**details, "duplicate_of": newer_id},
                    )
                )
            elif relation == "complements":
                linked = newer.get("related_ids") or (
                    (newer.get("metadata") or {}).get("related_ids")
                    if isinstance(newer.get("metadata"), Mapping)
                    else None
                )
                if older_id in (linked or []):
                    continue
                ops.append(
                    ConsolidationOp(
                        kind=LINK_ROWS,
                        memory_type=MemoryType.KNOWLEDGE_BASE.value,
                        target_id=newer_id,
                        reason="another fact about the same subject",
                        details={**details, "related_id": older_id},
                    )
                )
        return ops

    def _ask(self, generate: Callable[[str], str], prompt: str, warnings: List[str]):
        try:
            answer = _parse_json(generate(prompt))
        except Exception as exc:
            warnings.append(f"model call failed: {type(exc).__name__}")
            return None
        if answer is None:
            warnings.append("model reply was not JSON; skipped")
        return answer

    def _attribute_review(
        self,
        generate: Callable[[str], str],
        memory_id: str,
        user_id: Optional[str],
        merged: set,
        warnings: List[str],
        skip: Optional[set] = None,
    ) -> List[ConsolidationOp]:
        """The model names the pairs; the code decides what goes. Records in
        ``skip`` were reviewed by the memory manager and are left out.

        Of two attributes holding one fact, the newer stays. Two entities
        merge only when they also share at least two facts word for word, or
        one when their names already say so (the same name, or one the
        initials of the other).
        """
        try:
            records = self.entities.list_entities(memory_id=memory_id, user_id=user_id)
        except Exception as exc:
            warnings.append(f"attribute review skipped: {type(exc).__name__}")
            return []

        def _facts(record: Mapping[str, Any]) -> int:
            return len(
                [a for a in record.get("attributes") or [] if isinstance(a, dict)]
            )

        # A record with one fact is reviewed only when its name pairs it with
        # another record: there is nothing else in it to compare.
        paired = {
            str(record.get("entity_id"))
            for record in records
            for other in records
            if record is not other
            and _names_agree(record.get("name"), other.get("name"))
        }
        candidates = [
            record
            for record in records
            if str(record.get("entity_id")) not in (skip or ())
            and (
                _facts(record) >= 2
                or (_facts(record) == 1 and str(record.get("entity_id")) in paired)
            )
        ]
        candidates.sort(
            key=lambda record: str(record.get("updated_at") or ""), reverse=True
        )
        candidates = candidates[: self.config.max_entities]
        ops: List[ConsolidationOp] = []
        for start in range(0, len(candidates), 8):
            batch = {
                str(record.get("entity_id")): record
                for record in candidates[start : start + 8]
            }
            listing = [
                {
                    "entity_id": entity_id,
                    "name": record.get("name"),
                    "type": record.get("entity_type"),
                    "attributes": [
                        {
                            "name": attribute.get("name"),
                            "value": str(attribute.get("value") or "")[:300],
                            "updated_at": attribute.get("updated_at"),
                        }
                        for attribute in record.get("attributes") or []
                        if isinstance(attribute, dict)
                    ],
                }
                for entity_id, record in batch.items()
            ]
            answer = self._ask(
                generate,
                _REVIEW_PROMPT + json.dumps(listing, ensure_ascii=False),
                warnings,
            )
            if not answer:
                continue
            merges = self._same_entity_ops(answer.get("same_entity"), batch, merged)
            ops.extend(merges)
            ops.extend(
                self._same_fact_ops(answer.get("same_fact"), batch, merged, warnings)
            )
        return ops

    @staticmethod
    def _same_entity_ops(
        proposals: Any, batch: Mapping[str, Mapping[str, Any]], merged: set
    ) -> List[ConsolidationOp]:
        from ..long_term.semantic.entity_memory import EntityMemory

        ops: List[ConsolidationOp] = []
        for item in proposals if isinstance(proposals, list) else []:
            raw = item.get("entity_ids") if isinstance(item, Mapping) else None
            ids = list(dict.fromkeys(str(value) for value in raw or [] if value))
            if len(ids) < 2 or any(i not in batch or i in merged for i in ids):
                continue
            records = [batch[i] for i in ids]
            types = {
                _type_key(record.get("entity_type"))
                for record in records
                if record.get("entity_type")
            }
            facts = [
                {
                    (str(a.get("name")).casefold(), _normalized(a.get("value")))
                    for a in record.get("attributes") or []
                    if isinstance(a, dict) and a.get("name")
                }
                for record in records
            ]
            shared = set.intersection(*facts)
            # Names that already agree are evidence too, so one shared fact
            # is enough; names alone never are.
            named = all(
                _names_agree(records[0].get("name"), record.get("name"))
                for record in records[1:]
            )
            if len(types) > 1 or len(shared) < (1 if named else 2):
                continue
            canonical = EntityMemory._choose_canonical(records)
            merged.update(ids)
            ops.append(
                ConsolidationOp(
                    kind=MERGE_ENTITIES,
                    memory_type=MemoryType.ENTITY_MEMORY.value,
                    target_id=str(canonical["entity_id"]),
                    reason=(
                        f"one entity under {len(ids)} names, sharing "
                        f"{len(shared)} fact{'' if len(shared) == 1 else 's'}"
                        + (" and a matching name" if named else "")
                    ),
                    details={
                        "duplicate_entity_ids": sorted(
                            i for i in ids if i != str(canonical["entity_id"])
                        ),
                        "names": [record.get("name") for record in records],
                        "conflicting_attribute_names": EntityMemory._attribute_conflicts(
                            records
                        ),
                    },
                )
            )
        return ops

    @staticmethod
    def _same_fact_ops(
        proposals: Any,
        batch: Mapping[str, Mapping[str, Any]],
        merged: set,
        warnings: List[str],
    ) -> List[ConsolidationOp]:
        from ..long_term.semantic.entity_memory.entity_memory import source_level

        ops: List[ConsolidationOp] = []
        retired: Dict[str, set] = {}
        kept: Dict[str, set] = {}
        for item in proposals if isinstance(proposals, list) else []:
            if not isinstance(item, Mapping) or not isinstance(
                item.get("attributes"), list
            ):
                continue
            entity_id = str(item.get("entity_id") or "")
            record = batch.get(entity_id)
            names = [str(name or "").casefold() for name in item["attributes"]]
            # An entity merged in this plan is reviewed again on the next.
            if record is None or entity_id in merged:
                continue
            attributes = {
                str(attribute.get("name") or "").casefold(): attribute
                for attribute in record.get("attributes") or []
                if isinstance(attribute, dict) and attribute.get("name")
            }
            if len(names) != 2 or names[0] == names[1]:
                continue
            if any(name not in attributes for name in names):
                continue
            first, second = attributes[names[0]], attributes[names[1]]
            same_value = _normalized(first.get("value")) == _normalized(
                second.get("value")
            )
            first_at = str(first.get("updated_at") or "")
            second_at = str(second.get("updated_at") or "")
            # The source rule decides first: the value from the stronger
            # source stays, whichever is newer. At the same level the newer
            # one stays, as before.
            first_level, second_level = source_level(first), source_level(second)
            by_level = first_level != second_level
            if by_level:
                older, newer = (
                    (second, first) if first_level > second_level else (first, second)
                )
            elif first_at == second_at and not same_value:
                warnings.append(
                    f"kept {entity_id}.{first.get('name')} and "
                    f"{second.get('name')}: they disagree and neither is newer"
                )
                continue
            else:
                older, newer = (
                    (first, second) if first_at <= second_at else (second, first)
                )
            name = str(older.get("name")).casefold()
            keep = str(newer.get("name")).casefold()
            gone = retired.setdefault(entity_id, set())
            stays = kept.setdefault(entity_id, set())
            if keep in gone or name in stays or name in gone:
                continue
            gone.add(name)
            stays.add(keep)
            ops.append(
                ConsolidationOp(
                    kind=RETIRE_ATTRIBUTE,
                    memory_type=MemoryType.ENTITY_MEMORY.value,
                    target_id=entity_id,
                    reason=(
                        f"same fact as {newer.get('name')}"
                        if same_value
                        else f"{newer.get('name')} comes from a stronger source"
                        if by_level
                        else f"replaced by the newer {newer.get('name')}"
                    ),
                    details={
                        "entity": record.get("name"),
                        "attribute": older.get("name"),
                        "value": older.get("value"),
                        "kept": newer.get("name"),
                        "kept_value": newer.get("value"),
                        "why": "duplicate" if same_value else "outdated",
                    },
                )
            )
        return ops

    def _thread_messages(
        self,
        memory_id: str,
        user_id: Optional[str],
        thread_id: str,
        since: Optional[float],
    ) -> List[Dict]:
        retrieve = getattr(
            self.provider, "retrieve_conversation_history_ordered_by_timestamp", None
        )
        if not callable(retrieve):
            return []
        kwargs: Dict[str, Any] = {"memory_id": memory_id}
        if _accepts(retrieve, "user_id"):
            kwargs["user_id"] = user_id
        if _accepts(retrieve, "thread_id"):
            kwargs["thread_id"] = thread_id
        if _accepts(retrieve, "include_embedding"):
            kwargs["include_embedding"] = False
        rows = [
            row
            for row in retrieve(**kwargs) or []
            if isinstance(row, dict)
            and row.get("user_id") == user_id
            and _row_thread(row) == str(thread_id)
            and not is_suppressed(row)
            and str(row.get("retention_state") or "").lower() != SEALED_STATE
            and str(row.get("role") or "").lower() in {"user", "assistant"}
        ]
        if since:
            rows = [
                row
                for row in rows
                if _row_time(row, MemoryType.CONVERSATION_MEMORY) > since
            ]
        return rows[-self.config.max_messages_per_thread :]

    def _new_facts(
        self,
        generate: Callable[[str], str],
        memory_id: str,
        user_id: Optional[str],
        thread_ids: List[str],
        since: Optional[float],
        warnings: List[str],
    ) -> List[ConsolidationOp]:
        try:
            records = self.entities.list_entities(memory_id=memory_id, user_id=user_id)
        except Exception as exc:
            warnings.append(f"fact extraction skipped: {type(exc).__name__}")
            return []
        known, known_values, known_lines = known_facts(records)
        # The newest statement of each fact wins, whichever conversation the
        # model read first; a statement older than the stored value is not
        # an update at all.
        newest: Dict[Tuple[str, str], Tuple[float, ConsolidationOp]] = {}
        for thread_id in thread_ids[: self.config.max_threads]:
            try:
                messages = self._thread_messages(memory_id, user_id, thread_id, since)
            except Exception as exc:
                warnings.append(f"thread {thread_id} skipped: {type(exc).__name__}")
                continue
            said = " ".join(
                _normalized(_row_text(row))
                for row in messages
                if str(row.get("role") or "").lower() == "user"
            )
            if not said:
                continue
            transcript = "\n".join(
                "- " + " ".join(_row_text(row).split())[:1200]
                for row in messages
                if str(row.get("role") or "").lower() == "user"
            )
            answer = self._ask(
                generate,
                _EXTRACT_PROMPT.replace("{known}", "\n".join(known_lines)).replace(
                    "{transcript}", transcript
                ),
                warnings,
            )
            stated = list((answer or {}).get("facts") or [])
            for item in (answer or {}).get("confirmed") or []:
                # A known fact the user said again: its value is the stored
                # one, so it can only ever be a confirmation.
                if isinstance(item, Mapping):
                    held = known.get(
                        (
                            self._stored_name(item.get("entity"), known),
                            str(item.get("attribute") or "").strip().casefold(),
                        )
                    )
                    if held is not None:
                        stated.append({**item, "value": held[0]})
            for item in stated:
                op = self._valid_fact(item, said, known, known_values, thread_id)
                if op is None:
                    continue
                # The stored name, however the model spelled it: the time
                # check below has to find the value it is compared with.
                key = (
                    self._stored_name(op.details["entity"], known),
                    op.details["attribute"].casefold(),
                )
                said_at = _said_at(messages, op.details.get("evidence"))
                if op.kind == REINFORCE_FACT:
                    # Words older than the stored value are where it came
                    # from, or the past; only a later statement confirms it.
                    held = known.get(key)
                    stored_at = _attribute_time(held[1] if held else None, key[1])
                    if not said_at or (stored_at and stored_at >= said_at):
                        continue
                elif op.details.get("replaces") is not None and said_at:
                    held = known.get(key)
                    stored_at = _attribute_time(held[1] if held else None, key[1])
                    if stored_at and stored_at >= said_at:
                        continue
                elif op.details.get("beside") is None and said_at:
                    # Filed under a name memory does not use for it, an
                    # old statement would bring a replaced value back.
                    record = next(
                        (
                            held
                            for (name, _), (_, held) in known.items()
                            if name == key[0]
                        ),
                        None,
                    )
                    if _superseded_since(record, op.details["value"], said_at):
                        continue
                earlier = newest.get(key)
                if earlier is None or said_at > earlier[0]:
                    newest[key] = (said_at, op)
        # One statement, one attribute: a model names the same preference
        # differently each time it reads it ("brief_format_preference",
        # "brief_ending_preference"). A new attribute whose value says what
        # another one of that entity already says is not added again.
        kept: List[Tuple[str, ConsolidationOp]] = []
        for (name, attribute), (_, op) in newest.items():
            fresh = (
                op.kind == ADD_FACT
                and op.details.get("replaces") is None
                and op.details.get("beside") is None
            )
            if fresh and (
                any(
                    held_name == name
                    and held_attribute != attribute
                    and _same_statement(op.details["value"], held[0])
                    for (held_name, held_attribute), held in known.items()
                )
                or any(
                    other_name == name
                    and other.kind == ADD_FACT
                    and _same_statement(op.details["value"], other.details["value"])
                    for other_name, other in kept
                )
            ):
                continue
            kept.append((name, op))
        return [op for _, op in kept]

    @staticmethod
    def _stored_name(
        entity: Any,
        known: Mapping[Tuple[str, str], Tuple[str, Mapping[str, Any]]],
    ) -> str:
        """The name memory holds an entity under. The model may spell it its
        own way ("surveyor_panel" for "Surveyor Panel"): the same words are
        the same entity."""
        wanted = _normalized(entity)
        if any(name == wanted for name, _ in known):
            return wanted
        spelled = _name_key(entity)
        return next((name for name, _ in known if _name_key(name) == spelled), wanted)

    @staticmethod
    def _valid_fact(
        item: Any,
        said: str,
        known: Mapping[Tuple[str, str], Tuple[str, Mapping[str, Any]]],
        known_values: set,
        thread_id: str,
    ) -> Optional[ConsolidationOp]:
        if not isinstance(item, Mapping):
            return None
        entity = " ".join(str(item.get("entity") or "").split())[:80]
        attribute = re.sub(
            r"[^a-z0-9_]+", "_", str(item.get("attribute") or "").strip().lower()
        )
        attribute = attribute.strip("_")[:60]
        value = " ".join(str(item.get("value") or "").split())[:300]
        evidence = re.sub(
            r"^(?:-\s*)?(?:user\s*:\s*)?", "", _normalized(item.get("evidence"))
        ).strip(" \"'.")
        if not entity or not attribute or not value or len(evidence) < 3:
            return None
        # A request to do something is not a fact about anyone.
        if attribute in _REQUEST_ATTRIBUTES:
            return None
        # The fact has to rest on words the user actually wrote, and those
        # words have to say it.
        if evidence not in said:
            return None
        if not _value_rests_on(value, evidence):
            return None
        wanted = MemoryConsolidator._stored_name(entity, known)
        existing = known.get((wanted, attribute))
        if existing is not None and _normalized(existing[0]) == _normalized(value):
            # Said again. Unless this conversation is where the value came
            # from (or it has confirmed it already), that is a confirmation.
            if _heard_in(existing[1], attribute, thread_id):
                return None
            return ConsolidationOp(
                kind=REINFORCE_FACT,
                memory_type=MemoryType.ENTITY_MEMORY.value,
                target_id=str(existing[1].get("entity_id") or ""),
                reason="the user said this again; memory already holds it",
                details={
                    "entity": str(existing[1].get("name") or entity),
                    "attribute": attribute,
                    "value": existing[0],
                    "evidence": str(item.get("evidence") or "")[:300],
                    "thread_id": thread_id,
                },
            )
        # Already stored, under this entity or another name for it.
        if existing is None and (
            _normalized(value) in known_values
            or (attribute, _normalized(value)) in known_values
        ):
            return None
        record = existing[1] if existing is not None else None
        if record is None:
            # A new attribute of an entity memory already holds: add it to
            # that record, under the name the record has.
            record = next(
                (held for (name, _), (_, held) in known.items() if name == wanted),
                None,
            )
        details: Dict[str, Any] = {
            "entity": entity,
            "entity_type": str(item.get("entity_type") or "").strip()[:40] or None,
            "attribute": attribute,
            "value": value,
            "evidence": str(item.get("evidence") or "")[:300],
            "thread_id": thread_id,
        }
        stronger = existing is not None and _held_by_host(record, attribute)
        if stronger:
            # The host's value stands: what the user said is kept beside it
            # in the attribute's history and replaces nothing.
            details["beside"] = existing[0]
        elif existing is not None:
            details["replaces"] = existing[0]
        return ConsolidationOp(
            kind=ADD_FACT,
            memory_type=MemoryType.ENTITY_MEMORY.value,
            target_id=str((record or {}).get("entity_id") or ""),
            reason=(
                "the user said this; the stored value came from the host "
                "application, so it stays and this is kept beside it"
                if stronger
                else "the user said this; memory still had the old value"
                if existing is not None
                else "the user said this and it was not in memory"
            ),
            details=details,
        )

    # -- applying ------------------------------------------------------------

    def apply(
        self,
        plan: ConsolidationPlan,
        *,
        approved_by: str,
        reason: Optional[str] = None,
    ) -> ConsolidationResult:
        """Make a plan's changes. Every one can be undone with :meth:`restore`.

        Each change is journalled (when memory history is on) with the
        approver as writer, ``consolidation:<plan id>`` as source and a label
        that says what it did, such as "Merged duplicates of Ada Lovelace".
        """
        approver = str(approved_by or "").strip()
        if not approver:
            raise ValueError("approved_by is required to apply a consolidation plan")
        if plan.plan_id != ConsolidationPlan.make_id(
            plan.memory_id, plan.user_id, plan.ops
        ):
            raise ValueError("Consolidation plan content does not match its plan_id")
        from ..memory_history import memory_change_context

        applied = {
            MERGE_ENTITIES: 0,
            SUPPRESS_DUPLICATE: 0,
            RETIRE_ATTRIBUTE: 0,
            ADD_FACT: 0,
        }
        for optional in (LINK_ROWS, REINFORCE_FACT):
            if any(op.kind == optional for op in plan.ops):
                applied[optional] = 0
        errors: List[str] = []
        source = f"consolidation:{plan.plan_id}"
        # Retirements are applied per entity, one write each.
        retirements: Dict[str, List[ConsolidationOp]] = {}
        with memory_change_context(
            actor=approver, source=source, agent_id=self.agent_id
        ):
            for op in plan.ops:
                if op.kind == RETIRE_ATTRIBUTE:
                    retirements.setdefault(op.target_id, []).append(op)
                    continue
                try:
                    with memory_change_context(label=_op_label(op)):
                        self._apply_one(op, plan, approver, reason, source)
                    if op.kind == ADD_FACT and op.details.get("beside") is not None:
                        applied[FACT_NOT_APPLIED] = applied.get(FACT_NOT_APPLIED, 0) + 1
                    else:
                        applied[op.kind] += 1
                except Exception as exc:
                    errors.append(f"{op.kind} {op.target_id}: {exc}")
            for entity_id, ops in retirements.items():
                label = "Retired " + ", ".join(
                    f"{op.details.get('entity')}.{op.details['attribute']}"
                    for op in ops
                )
                try:
                    with memory_change_context(label=label):
                        applied[RETIRE_ATTRIBUTE] += self.entities.retire_attributes(
                            entity_id,
                            memory_id=plan.memory_id,
                            user_id=plan.user_id,
                            retirements=[
                                {
                                    "name": op.details["attribute"],
                                    "reason": op.reason,
                                    "kept": op.details.get("kept"),
                                }
                                for op in ops
                            ],
                            retired_by=plan.plan_id,
                        )
                except Exception as exc:
                    errors.append(f"{RETIRE_ATTRIBUTE} {entity_id}: {exc}")
        return ConsolidationResult(
            plan_id=plan.plan_id,
            approved_by=approver,
            applied=applied,
            errors=tuple(errors),
        )

    def _apply_one(
        self,
        op: ConsolidationOp,
        plan: ConsolidationPlan,
        approver: str,
        reason: Optional[str],
        source: str,
    ) -> None:
        if op.kind == MERGE_ENTITIES:
            self.entities.consolidate_duplicate_entities(
                memory_id=plan.memory_id,
                user_id=plan.user_id,
                apply=True,
                allow_legacy_scope=plan.user_id is None,
                entity_ids=[op.target_id, *op.details["duplicate_entity_ids"]],
                provenance=plan.plan_id,
            )
        elif op.kind == SUPPRESS_DUPLICATE:
            self._suppress(op, plan.plan_id, approver, reason)
        elif op.kind == ADD_FACT:
            self._add_fact(op, plan, source)
        elif op.kind == REINFORCE_FACT:
            self._reinforce(op, plan, source)
        elif op.kind == LINK_ROWS:
            self._link(op, plan.plan_id)
        else:
            raise ValueError(f"unknown operation {op.kind}")

    def _link(self, op: ConsolidationOp, plan_id: str) -> None:
        memory_type = MemoryType(op.memory_type)
        row = self.provider.retrieve_by_id(op.target_id, memory_type)
        if not isinstance(row, dict):
            raise ValueError("record no longer exists")
        before = list(row.get("related_ids") or [])
        related = list(dict.fromkeys([*before, op.details["related_id"]]))
        ok = self.provider.update_by_id(
            op.target_id,
            {
                "related_ids": related,
                "related_ids_before": before,
                "linked_by": plan_id,
            },
            memory_type,
        )
        if ok is False:
            raise ValueError("provider refused the update")

    def _suppress(
        self,
        op: ConsolidationOp,
        plan_id: str,
        approver: str,
        reason: Optional[str],
    ) -> None:
        memory_type = MemoryType(op.memory_type)
        row = self.provider.retrieve_by_id(op.target_id, memory_type)
        if not isinstance(row, dict):
            raise ValueError("record no longer exists")
        if is_suppressed(row):
            raise ValueError("record is already suppressed")
        if _flag(row, "pinned") or _flag(row, "verified"):
            raise ValueError("pinned and verified records are kept")
        ok = self.provider.update_by_id(
            op.target_id,
            {
                "retention_state": "suppressed",
                "suppressed_by": plan_id,
                "suppressed_at": utc_now_iso(),
                "suppression_reason": op.reason,
                "suppression_approver": approver[:240],
                "suppression_note": str(reason or "")[:2000],
                "superseded_by": op.details.get("duplicate_of"),
                "suppressed_from": row.get("retention_state") or "active",
            },
            memory_type,
        )
        if ok is False:
            raise ValueError("provider refused the update")

    def _add_fact(
        self, op: ConsolidationOp, plan: ConsolidationPlan, source: str
    ) -> None:
        details = op.details
        target_id, record = self._live_target(op, plan)
        # Two records that this plan merged can each have asked for the same
        # fact; the survivor needs it once.
        for held in record.get("attributes") or []:
            if (
                isinstance(held, dict)
                and str(held.get("name") or "").casefold()
                == str(details["attribute"]).casefold()
                and str(held.get("value") or "").strip().casefold()
                == str(details["value"]).strip().casefold()
            ):
                return
        # A plan made before the source rule could ask to replace a value the
        # host wrote: that value stays, whatever the plan says.
        replaces = details.get("replaces") is not None and not _held_by_host(
            record, details["attribute"]
        )
        replaced_value = next(
            (
                str(held.get("value") or "")
                for held in record.get("attributes") or []
                if isinstance(held, dict)
                and str(held.get("name") or "").casefold()
                == str(details["attribute"]).casefold()
            ),
            "",
        )
        if replaces and target_id:
            self.entities.retire_attributes(
                target_id,
                memory_id=plan.memory_id,
                user_id=plan.user_id,
                retirements=[
                    {
                        "name": details["attribute"],
                        "reason": "replaced by what the user said later",
                        "kept": details["attribute"],
                    }
                ],
                retired_by=plan.plan_id,
            )
        written = self.entities.upsert_entity(
            entity_id=target_id or None,
            # A fact added to a record keeps the record's own name and type:
            # the model's spelling of them is not a rename.
            name=record.get("name") or details["entity"],
            entity_type=record.get("entity_type") or details.get("entity_type"),
            attributes=[
                {
                    "name": details["attribute"],
                    "value": details["value"],
                    "confidence": 0.7,
                    "source": source,
                    # A memory manager's merge says what kind of fact stands
                    # for the ones it replaced, and when a summary's events
                    # began.
                    **(
                        {"kind": details["fact_kind"]}
                        if details.get("fact_kind") in ("fact", "preference", "event")
                        else {}
                    ),
                    **(
                        {"valid_from": details["valid_from"]}
                        if details.get("valid_from")
                        else {}
                    ),
                }
            ],
            memory_id=plan.memory_id,
            user_id=plan.user_id,
            # Written at the lowest source level: a later statement from the
            # user or a write from the host replaces it, and on its own it
            # never replaces a value the host wrote.
            source_level=1,
        )
        # The user's words stay with the fact, so a later pass can check
        # they are still in the conversation (learning/verification.py).
        from .verification import record_fact_evidence

        record_fact_evidence(
            self.provider,
            self.agent_id,
            entity_id=str(target_id or (written if isinstance(written, str) else "")),
            entity=str(record.get("name") or details["entity"]),
            attribute=details["attribute"],
            value=details["value"],
            evidence=str(details.get("evidence") or ""),
            thread_id=details.get("thread_id"),
            memory_id=plan.memory_id,
            user_id=plan.user_id,
            plan_id=plan.plan_id,
        )
        if replaces and target_id and replaced_value:
            # The old value went to the retired shelf, not the history, so
            # the write above did not see a value being replaced.
            self.entities.notify_superseded(
                {**record, "entity_id": target_id},
                [
                    {
                        "attribute": details["attribute"],
                        "old_value": replaced_value,
                        "new_value": details["value"],
                        "at": utc_now_iso(),
                    }
                ],
            )

    def _reinforce(
        self, op: ConsolidationOp, plan: ConsolidationPlan, source: str
    ) -> None:
        details = op.details
        target_id, _record = self._live_target(op, plan)
        counted = self.entities.reinforce_attribute(
            details["attribute"],
            entity_id=target_id or None,
            value=details["value"],
            source=source,
            thread_id=details.get("thread_id"),
            source_level=2,
            memory_id=plan.memory_id,
            user_id=plan.user_id,
        )
        if not counted:
            raise ValueError("the value is no longer current")

    def _live_target(
        self, op: ConsolidationOp, plan: ConsolidationPlan
    ) -> Tuple[str, Dict]:
        """The record a fact should land on: the op's own, or, when this plan
        merged that record away, the copy the merge kept. A fact aimed at a
        merged-away id would otherwise fail, or start a stray record."""

        def live(entity_id: Any) -> Optional[Dict]:
            if not entity_id:
                return None
            found = self.entities.get_entity(
                str(entity_id), memory_id=plan.memory_id, user_id=plan.user_id
            )
            if isinstance(found, dict) and not found.get("superseded_by"):
                return found
            return None

        record = live(op.target_id)
        if record is not None or not op.target_id:
            return op.target_id, record or {}
        for other in plan.ops:
            if other.kind != MERGE_ENTITIES:
                continue
            group = [other.target_id, *other.details.get("duplicate_entity_ids", [])]
            if op.target_id not in group:
                continue
            for entity_id in group:
                kept = live(entity_id)
                if kept is not None:
                    return str(entity_id), kept
        return op.target_id, {}

    # -- undoing -------------------------------------------------------------

    def restore(
        self,
        plan_id: str,
        *,
        memory_id: str,
        user_id: Optional[str] = None,
        approved_by: str,
    ) -> Dict[str, int]:
        """Undo one applied plan in this memory and user."""
        approver = str(approved_by or "").strip()
        if not approver:
            raise ValueError("approved_by is required")
        from ..memory_history import memory_change_context

        with memory_change_context(
            actor=approver,
            source=f"consolidation:{plan_id}:restore",
            agent_id=self.agent_id,
            label="Undid memory consolidation",
        ):
            counts = self.entities.restore_consolidation(
                plan_id, memory_id=memory_id, user_id=user_id
            )
            counts["rows"] = 0
            for memory_type in (MemoryType.SUMMARIES, MemoryType.KNOWLEDGE_BASE):
                for row in self._rows(memory_type, user_id):
                    if row.get("linked_by") == plan_id and _row_id(row):
                        ok = self.provider.update_by_id(
                            _row_id(row),
                            {
                                "related_ids": list(
                                    row.get("related_ids_before") or []
                                ),
                                "linked_by": None,
                            },
                            memory_type,
                        )
                        if ok is not False:
                            counts["rows"] += 1
                    if row.get("suppressed_by") != plan_id or not _row_id(row):
                        continue
                    ok = self.provider.update_by_id(
                        _row_id(row),
                        {
                            "retention_state": _state_before(row),
                            "unsuppressed_by": approver[:240],
                            "unsuppressed_at": utc_now_iso(),
                        },
                        memory_type,
                    )
                    if ok is not False:
                        counts["rows"] += 1
        return counts


__all__ = [
    "ADD_FACT",
    "AUTOMATIC_APPROVER",
    "LINK_ROWS",
    "MERGE_ENTITIES",
    "REINFORCE_FACT",
    "RETIRE_ATTRIBUTE",
    "SUPPRESS_DUPLICATE",
    "ConsolidationConfig",
    "ConsolidationOp",
    "ConsolidationPlan",
    "ConsolidationResult",
    "MemoryConsolidator",
    "model_for_agent",
    "text_generator",
]
