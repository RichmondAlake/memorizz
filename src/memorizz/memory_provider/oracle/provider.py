# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

import array
import base64
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

try:
    import oracledb
except ImportError:
    raise ImportError(
        "oracledb package is required for Oracle provider. "
        "Install it with: pip install oracledb"
    )

from ..._time import to_epoch
from ...embeddings import embed_as_query
from ...enums.memory_type import MemoryType
from ...long_term.procedural.toolbox.indexing import NOT_AGENT_TOOLS
from ...long_term.semantic.persona.persona import Persona
from ...long_term.semantic.persona.role_type import RoleType
from ...memagent import MemAgentModel
from ..base import _UNSET as _ANY_USER
from ..base import (
    AGENT_WIDE_STORES,
    FilteredSkillboxSearchMixin,
    GlobalEmbeddingFallbackMixin,
    MemoryProvider,
    MemoryProviderCapabilities,
    filter_tool_log_rows,
    user_scope_matches,
)
from .timestamps import (
    UTC_NOW_SQL,
    utc_bind,
    utc_epoch,
    utc_iso,
    utc_now_bind,
    utc_read,
)
from .vector_staging import SHADOW_COLUMNS, OracleVectorStaging

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# Sentinel used to distinguish "user_id filter not supplied" from
# "user_id explicitly set to None" (which means anonymous/legacy scope).
class _UserIdUnset:
    """Unique sentinel so ``user_id=None`` is not conflated with "no filter"."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "<user_id unset>"


_UNSET = _UserIdUnset()


# Memory types that are per-user data. Shared app-level config (agents,
# personas, toolbox, shared_memory) is intentionally NOT user-scoped.
_USER_SCOPED_MEMORY_TYPES = frozenset(
    {
        MemoryType.CONVERSATION_MEMORY,
        MemoryType.KNOWLEDGE_BASE,
        MemoryType.SHORT_TERM_MEMORY,
        MemoryType.WORKFLOW_MEMORY,
        MemoryType.SUMMARIES,
        MemoryType.SEMANTIC_CACHE,
        MemoryType.ENTITY_MEMORY,
        MemoryType.TOOL_LOG,
        MemoryType.PROSPECTS,
        MemoryType.SKILLBOX,
    }
)


def _memory_type_supports_user_id(memory_type: Any) -> bool:
    """Return True when rows of this memory type carry a user_id column."""
    try:
        if isinstance(memory_type, str):
            memory_type = MemoryType(memory_type)
    except Exception:
        return False
    return memory_type in _USER_SCOPED_MEMORY_TYPES


def _user_scope_sql(memory_type: Any, user_id: Any, bind: str) -> tuple:
    """``(predicate, binds)`` for a read scoped to ``user_id``.

    ``None`` is the anonymous scope (``IS NULL``). In AGENT_WIDE_STORES a
    user also sees the agent-wide rows, the ones with no user_id; personal
    stores keep exact isolation.
    """
    if user_id is None:
        return "user_id IS NULL", {}
    predicate = f"user_id = :{bind}"
    if str(getattr(memory_type, "value", memory_type) or "") in AGENT_WIDE_STORES:
        predicate = f"({predicate} OR user_id IS NULL)"
    return predicate, {bind: user_id}


# Oracle allows at most 1000 expressions in one IN list (ORA-01795).
_IN_LIST_LIMIT = 1000


def _in_list_sql(
    column: str, values: List[Any], prefix: str, params: Dict[str, Any], *, negate=False
) -> str:
    """``column IN (...)`` over binds for ``values`` (not empty), split into
    OR'ed lists of at most 1000; with ``negate``, AND'ed ``NOT IN`` lists.
    The binds are added to ``params``."""
    names = []
    for index, value in enumerate(values):
        params[f"{prefix}_{index}"] = value
        names.append(f":{prefix}_{index}")
    operator, joiner = ("NOT IN", " AND ") if negate else ("IN", " OR ")
    lists = [
        f"{column} {operator} ({', '.join(names[start : start + _IN_LIST_LIMIT])})"
        for start in range(0, len(names), _IN_LIST_LIMIT)
    ]
    return lists[0] if len(lists) == 1 else "(" + joiner.join(lists) + ")"


# ---------------------------------------------------------------------------
# Row→dict registry
# ---------------------------------------------------------------------------
#
# The relational read paths (``retrieve_by_id``, ``_list_all_from_table``,
# ``_vector_search`` and the agent-tool lookups) all share the same shape:
# SELECT an explicit column list, then map the positional row into a dict
# with per-column post-processing (LOB reads, JSON deserialization,
# timestamp formatting, RAW(16) → uuid strings, ...).  Historically every
# memory type re-implemented that mapping inline per path, and the copies
# drifted — e.g. ``retrieve_by_id`` returned raw CLOB locators for
# ``personas.background`` / ``toolbox.description`` while ``_vector_search``
# read them into strings.
#
# The specs below are now the single source of truth: each ``_Field``
# couples one SQL column with the dict key(s) it emits and the transform
# ("kind") applied to the raw value.  ``OracleProvider._apply_row_fields``
# interprets the kinds; the SELECT lists are built from the same specs so
# projection and mapping can never drift apart again.  Kinds:
#
#   plain          value emitted as-is
#   plain_or       ``value if value else default``
#   lob            ``_read_lob_value`` (CLOBs → str) — uniform on every path
#   lob_or         ``_read_lob_value(value) or default``
#   json           ``_deserialize_json_field``; falsy → default when given
#   json_pre       ``_deserialize_json_field(value) if value else default``
#                  (legacy pre-check variant kept for exact parity)
#   json_opt       key only emitted when the deserialized value is truthy
#   json_spread    ``json`` (default ``dict``), and once the whole row is
#                  mapped each key also becomes a row key unless the row
#                  already has a value for it (the fields a record carried
#                  that have no column of their own)
#
# TIMESTAMP columns hold UTC wall-clock time (see ``timestamps.py``); every
# timestamp kind reads them as UTC:
#
#   ts             ISO-8601 with ``+00:00`` if truthy, else None
#   ts_attr        ISO-8601 for a datetime, otherwise the raw value
#   ts_str         ISO-8601 for a datetime, else ``str(value)`` if truthy
#   ts_str_nn      ISO-8601 for a datetime, else ``str(value)`` if not None
#   ts_opt         key only emitted when truthy (ISO-8601/str)
#   ts_dt          aware UTC datetime (None stays None)
#   epoch          epoch seconds (None stays None)
#   epoch_now      epoch seconds, fallback ``time.time()``
#   uuid           RAW(16) → canonical uuid string (None-safe)
#   int/float/bool coerce when not None, otherwise default
#   score          ``float(value)`` (vector-search score column)
#   vector         ``list(value)`` or None (always emitted)
#   vector_or_empty ``list(value)`` or []
#   vector_opt     emitted only when include_embedding and value is not None
#   vector_opt_raw as vector_opt but without the ``list()`` conversion
#
# Container defaults are passed as factories (``list``/``dict``) so each row
# gets a fresh instance.


class _Field:
    """One SELECT column and the dict emission(s) derived from it."""

    __slots__ = ("col", "emits")

    def __init__(self, col: str, emits: tuple):
        self.col = col
        self.emits = emits


def _c(col: str, key: Any = ..., kind: str = "plain", default: Any = None) -> _Field:
    """Build a field spec. ``key`` defaults to the column name; ``None``
    means the column is selected but not emitted; a tuple emits the same
    transformed value under several keys."""
    if key is ...:
        key = col
    if key is None:
        emits: tuple = ()
    elif isinstance(key, tuple):
        emits = tuple((k, kind, default) for k in key)
    else:
        emits = ((key, kind, default),)
    return _Field(col, emits)


def _cm(col: str, *emits: tuple) -> _Field:
    """Field spec emitting several keys with distinct transforms."""
    return _Field(col, emits)


def _select_list(fields: tuple) -> str:
    return ", ".join(f.col for f in fields)


def _lobs_as_values(cursor: Any, metadata: Any) -> Any:
    """Output type handler: CLOB/NCLOB columns arrive as ``str`` and BLOBs as
    ``bytes``, read with their rows.

    A LOB locator is read over the connection that fetched it. Much of this
    provider fetches inside ``with self._get_connection()`` and decodes the
    rows after the block, by which time the connection is back in the pool;
    a LOB read then waited for that connection while another thread held it,
    and under concurrent requests every pooled connection could end up
    waiting (the UI froze at 0% CPU). Values also save one round trip per
    LOB."""
    arraysize = getattr(cursor, "arraysize", 100)
    if metadata.type_code is oracledb.DB_TYPE_CLOB:
        return cursor.var(oracledb.DB_TYPE_LONG, arraysize=arraysize)
    if metadata.type_code is oracledb.DB_TYPE_NCLOB:
        return cursor.var(oracledb.DB_TYPE_LONG_NVARCHAR, arraysize=arraysize)
    if metadata.type_code is oracledb.DB_TYPE_BLOB:
        return cursor.var(oracledb.DB_TYPE_LONG_RAW, arraysize=arraysize)
    return None


# A session can't be trusted after one of these: ORA-031xx are network and
# protocol (TTC) errors, and the others mean the server has ended it.
_SESSION_ERROR_CODES = re.compile(
    r"ORA-031\d\d|ORA-00028|ORA-01012|ORA-02396|DPY-1001|DPY-4011"
)


def _breaks_session(exc: Optional[BaseException]) -> bool:
    if not isinstance(exc, oracledb.Error) or not exc.args:
        return False
    code = getattr(exc.args[0], "full_code", None) or str(exc)
    return bool(_SESSION_ERROR_CODES.match(code))


class _PooledConnection:
    """A pooled connection that leaves the pool when its session breaks.

    Closing a connection whose session the server ended rolls back over the
    dead socket: ``close()`` raises DPY-4011 and the pool goes on counting
    the connection as busy, so after ``pool_max`` such errors every acquire
    waits for good. ``pool.drop()`` of it instead ends the pool's background
    thread in python-oracledb 26. So a connection that saw a session error is
    pinged first: a dead one is then closed without a round trip, and a live
    one is dropped, since the server ends a session that keeps sending
    malformed packets (ORA-03138)."""

    __slots__ = ("_pool", "_connection")

    def __init__(self, pool: Any, connection: Any):
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_connection", connection)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._connection, name, value)

    def __enter__(self) -> "_PooledConnection":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._release(suspect=_breaks_session(exc))
        except oracledb.Error:
            if exc is None:
                raise
            # The error that ended the block is the one worth raising.
            logger.warning("Could not return an Oracle connection to the pool")

    def close(self) -> None:
        self._release(suspect=False)

    def _release(self, *, suspect: bool) -> None:
        connection = self._connection
        if connection is None:
            return
        object.__setattr__(self, "_connection", None)
        if suspect:
            try:
                connection.ping()
            except oracledb.Error:
                pass  # ended: close() below skips the round trip
            if connection.is_healthy():
                self._pool.drop(connection)
                return
        connection.close()


class _GuardedPool:
    """The provider's connection pool; ``acquire()`` returns a
    ``_PooledConnection``, so callers outside the provider that share the
    pool are guarded too."""

    __slots__ = ("_pool",)

    def __init__(self, pool: Any):
        self._pool = pool

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)

    def acquire(self, *args: Any, **kwargs: Any) -> _PooledConnection:
        return _PooledConnection(self._pool, self._pool.acquire(*args, **kwargs))


_TS_CREATED = _c("created_at", kind="ts")
_TS_UPDATED = _c("updated_at", kind="ts")
_EMB_FULL = _c("embedding", kind="vector")
_EMB_OPT = _c("embedding", kind="vector_opt")
_EMB_HIDDEN = _c("embedding", key=None)
_SCORE_FIELD = _c(
    "(1 - VECTOR_DISTANCE(embedding, :query_vec, COSINE)) as score",
    key="score",
    kind="score",
)

_PERSONA_CORE = (
    _c("persona_id", key=("_id", "persona_id")),
    _c("name"),
    _c("role_type"),
    _c("background", kind="lob"),
    _c("traits", kind="json"),
    _c("expertise", kind="json"),
    _c("memory_id"),
    _c("agent_id"),
)

# Persona evolution state (migration 010), one of the ``_OPTIONAL_FIELDS``
# so schemas the startup migration could not alter still load personas
# (NULL projections).
_PERSONA_EVOLUTION_FIELDS = (
    _c("goals", kind="lob_or", default=""),
    _c("version", kind="int", default=1),
    _c("evolution_history", kind="json", default=list),
    # Rules learning cannot write (migration 014).
    _c("guardrails", kind="json", default=list),
    # Rules a named owner approved (migration 015).
    _c("standing_rules", kind="json", default=list),
)

_TOOLBOX_HEAD = (
    _c("name"),
    _c("description", kind="lob"),
    _c("signature"),
    _c("docstring", kind="lob"),
    _c("tool_type"),
)

_TOOLBOX_SCHEMA = (
    _c("parameters", kind="json", default=dict),
    _c("input_schema", kind="json", default=dict),
    _c("tool_policy", kind="json", default=dict),
    _c("aliases", kind="json", default=list),
    _c("deprecated_arguments", kind="json", default=dict),
    _c("queries", kind="json", default=list),
    _c("import_reference"),
    _c("user_id"),
)

_SUMMARY_CORE = (
    _c("summary_id", key=("_id", "summary_id")),
    _c("content", kind="lob"),
    _c("source_message_ids", kind="json", default=list),
    _c("summary_type"),
    _c("memory_id"),
    _c("agent_id"),
    _c("user_id"),
    _c("thread_id"),
    _c("period_start", kind="float"),
    _c("period_end", kind="float"),
    _c("memory_units_count", kind="int", default=0),
)

_SKILLBOX_CORE = (
    _c("skill_id", key=("_id", "skill_id")),
    _c("name"),
    _c("description", kind="lob"),
    _c("content", kind="lob"),
    _c("preconditions", kind="json", default=list),
    _c("tools_used", kind="json", default=list),
    _c("queries", kind="json", default=list),
    _c("agent_id"),
    _c("user_id"),
    _c("source_canonical_hash"),
    _c("source_workflow_ids", kind="json", default=list),
    _c("exemplar_workflow_id"),
    _c("status"),
    _c("injection_role", default="user"),
    _c("version", kind="int", default=1),
    _c("promoted_at", kind="ts"),
    _c("demoted_at", kind="ts"),
    _c("demotion_reason", kind="lob"),
    _c("baseline", kind="json", default=dict),
    _c("stats", kind="json", default=dict),
)


def _workflow_body(steps_default: Any) -> tuple:
    return (
        _c("name"),
        _c("description", kind="lob"),
        _c("steps", kind="json", default=steps_default),
        _c("current_step"),
        _c("status"),
        _c("outcome", kind="json"),
        _c("memory_id"),
        _c("agent_id"),
        _c("user_id"),
        _c("user_query", kind="lob"),
    )


_WORKFLOW_TAIL = (
    _c("canonical_hash"),
    _c("canonical_signature", kind="json"),
    _c("step_count", kind="int"),
    _c("promoted_skill_id"),
    _c("skills_activated", kind="json", default=list),
    _c("shadow_evaluations", kind="json", default=list),
    _c("outcome_verified", kind="bool", default=False),
    _c("skills_held_out", kind="json", default=list),
)


def _tool_log_fields(ts_kind: str) -> tuple:
    return (
        _c("id", key="_id", kind="uuid"),
        _c("tool_log_id"),
        _c("tool_name"),
        _c("arguments", kind="lob"),
        _c("result", kind="lob"),
        _c("success", kind="bool", default=True),
        _c("error", kind="lob"),
        _c("outcome"),
        _c("outcome_details", kind="json", default=dict),
        _c("timestamp", kind=ts_kind),
        _c("agent_id"),
        _c("tool_call_id"),
        _c("thread_id"),
        _c("memory_id"),
        _c("user_id"),
    )


def _prospect_fields() -> tuple:
    return (
        _c("prospect_id", key=("_id", "prospect_id")),
        _c("record_type", default="prospect"),
        _c("agent_id"),
        _c("memory_id"),
        _c("thread_id"),
        _c("user_id"),
        _c("status", default="proposed"),
        _c("outcome"),
        _c("decision"),
        _c("predicted_situation", kind="lob"),
        _c("title"),
        _c("message", kind="lob"),
        _c("seed", kind="json", default=dict),
        _c("proposed_action", kind="json", default=dict),
        _c("source_memory_ids", kind="json", default=list),
        _c("confidence", kind="float"),
        _c("score", kind="float"),
        _c("risk_tier", kind="int", default=1),
        _c("dedup_key"),
        _c("proposal_id"),
        _c("external", kind="bool", default=False),
        _c("metadata", kind="json_spread", default=dict),
        _TS_CREATED,
        _TS_UPDATED,
        _c("expires_at", kind="ts"),
    )


_KNOWLEDGE_BASE_HEAD = (
    _c("id", key="_id", kind="uuid"),
    _c("memory_id"),
    _c("content", kind="lob"),
    _c("memory_type"),
    _c("importance"),
    _c("last_accessed", kind="ts_attr"),
    _c("access_count"),
    _c("agent_id"),
    _c("user_id"),
    _c("source_id"),
    _c("parent_source_id"),
    _c("linked_source_ids", kind="json", default=list),
    # Holds the record's fields that have no column (source_path,
    # source_sha256, caller metadata, ...); they are spread back onto the row.
    _c("metadata", kind="json_spread", default=dict),
)


def _conversation_fields(ts_kind: str, thread_column: str = "thread_id") -> tuple:
    """Base conversation columns; legacy schemas still call the thread column
    ``conversation_id`` and the timestamp kind differs per read path."""
    return (
        _c("id", key="_id", kind="uuid"),
        _c("memory_id"),
        _c(thread_column, key="thread_id"),
        _c("role"),
        _c("content", kind="lob"),
        _c("timestamp", kind=ts_kind),
        _c("agent_id"),
    )


# Columns later migrations added to conversation rows.
_CONVERSATION_SCOPE_COLUMNS = ("user_id", "summary_id")

# delete_scope(keep_traces=True) spares legacy trace bundles: tool rows in
# conversation memory holding a trace bundle's JSON.
_KEEP_LEGACY_TRACE_BUNDLES_SQL = (
    "(role <> 'tool' OR COALESCE(JSON_VALUE(content, '$.type' "
    "RETURNING VARCHAR2(64) NULL ON ERROR), ' ') <> 'trace_bundle')"
)

# retrieve_by_id(SHARED_MEMORY): ``content`` stays the exact serialized
# snapshot (compare-and-swap compares whitespace and key order), and the
# optional keys are only emitted when present.
_SHARED_MEMORY_BY_ID = (
    _c("id", key="_id", kind="uuid"),
    _c("memory_id"),
    _c("content", kind="lob"),
    _c("memory_type"),
    _c("scope"),
    _c("owner_agent_id"),
    _EMB_OPT,
    _TS_CREATED,
    _TS_UPDATED,
    _c("access_list", kind="json_opt"),
)

_SHORT_TERM_CORE = (
    _c("id", key="_id", kind="uuid"),
    _c("memory_id"),
    _c("content", kind="lob"),
    _c("memory_type"),
    _c("ttl"),
    _c("agent_id"),
    _c("user_id"),
)

# Chunking metadata (knowledge_base_id, namespace, chunk_*) is optional on
# older schemas — ``_knowledge_base_chunk_fields`` swaps in NULL projections
# until the additive startup migration or migration 005 has run, keeping the
# tuple shape stable during rolling upgrades.
_KB_CHUNK_COLUMNS = (
    "knowledge_base_id",
    "namespace",
    "chunk_index",
    "chunk_count",
    "chunking_strategy",
)

_SEMANTIC_CACHE_CORE = (
    _c("id", key="_id", kind="uuid"),
    _c("cache_key"),
    _c("query_text", kind="lob"),
    _c("response", kind="lob"),
    _c("scope"),
    _c("similarity_threshold", kind="float", default=0.85),
    # hit_count is also mapped to usage_count for API compatibility.
    _c("hit_count", key=("hit_count", "usage_count"), kind="int", default=0),
    _c("agent_id"),
    _c("memory_id"),
    _c("session_id"),
    _c("user_id"),
    _c("metadata", kind="json", default=dict),
)

_SEMANTIC_CACHE_TAIL = (
    _cm(
        "created_at",
        ("timestamp", "epoch_now", None),
        ("created_at", "ts_dt", None),
    ),
    _c("expires_at", kind="ts_dt"),
)

# Columns later migrations added, appended to every projection of their
# table by ``_extended_fields``. Each one is projected as NULL until the
# column exists, so reads keep working (and keep their shape) mid-upgrade.
_OPTIONAL_FIELDS: Dict[MemoryType, tuple] = {
    MemoryType.PERSONAS: _PERSONA_EVOLUTION_FIELDS,
    # The conversation a run came from (migration 015). Tool learning reads
    # it to find a request the user had to make twice.
    MemoryType.WORKFLOW_MEMORY: (_c("origin_thread_id"),),
    # Supersede lifecycle (migration 014).
    MemoryType.KNOWLEDGE_BASE: (
        _c("status"),
        _c("superseded_by"),
        _c("superseded_at", kind="ts"),
    ),
    # The record's fields without a column of their own (migration 014).
    MemoryType.SHORT_TERM_MEMORY: (_c("metadata", kind="json_spread", default=dict),),
    MemoryType.SEMANTIC_CACHE: (_c("last_accessed", kind="epoch"),),
    # Where a tool comes from: built_in, custom or mcp (migration 018).
    MemoryType.TOOLBOX: (_c("origin"),),
}


# retrieve_by_id: rows addressed by their logical string id. Workflows,
# tool logs (and friends) need these dedicated specs because the generic
# ``SELECT id, data`` fallback has no ``data`` column to read — without
# them, by-id loads silently returned None.
_BY_ID_SPECS: Dict[MemoryType, tuple] = {
    MemoryType.KNOWLEDGE_BASE: (
        "id",
        _KNOWLEDGE_BASE_HEAD + (_EMB_FULL, _TS_CREATED, _TS_UPDATED),
    ),
    MemoryType.SHORT_TERM_MEMORY: (
        "id",
        _SHORT_TERM_CORE + (_EMB_FULL, _TS_CREATED, _c("expires_at", kind="ts_attr")),
    ),
    MemoryType.PERSONAS: (
        "persona_id",
        _PERSONA_CORE + (_EMB_FULL, _TS_CREATED, _TS_UPDATED),
    ),
    MemoryType.TOOLBOX: (
        "tool_id",
        (_c("tool_id", key=("_id", "tool_id")),)
        + _TOOLBOX_HEAD
        + _TOOLBOX_SCHEMA
        + (
            _c("memory_id"),
            _c("agent_id"),
            _EMB_FULL,
            _TS_CREATED,
            _TS_UPDATED,
        ),
    ),
    MemoryType.SKILLBOX: (
        "skill_id",
        _SKILLBOX_CORE + (_EMB_FULL, _TS_CREATED, _TS_UPDATED),
    ),
    MemoryType.WORKFLOW_MEMORY: (
        "workflow_id",
        (_c("workflow_id", key=("_id", "workflow_id")),)
        + _workflow_body(steps_default=dict)
        + _WORKFLOW_TAIL
        + (_EMB_FULL, _TS_CREATED, _TS_UPDATED),
    ),
    MemoryType.TOOL_LOG: ("tool_log_id", _tool_log_fields("ts_str_nn")),
    MemoryType.PROSPECTS: ("prospect_id", _prospect_fields()),
    MemoryType.SUMMARIES: (
        "summary_id",
        _SUMMARY_CORE + (_EMB_FULL, _TS_CREATED),
    ),
    MemoryType.SEMANTIC_CACHE: (
        "cache_key",
        _SEMANTIC_CACHE_CORE + (_EMB_FULL,) + _SEMANTIC_CACHE_TAIL,
    ),
}

# _list_all_from_table: full-table scans. (fields, order_by)
_LIST_SPECS: Dict[MemoryType, tuple] = {
    MemoryType.ENTITY_MEMORY: (
        (
            _c("id", key="_id", kind="uuid"),
            _c("entity_id"),
            _c("name"),
            _c("entity_type"),
            _c("attributes", kind="json", default=list),
            _c("relations", kind="json", default=list),
            _c("metadata", kind="json", default=dict),
            _c("memory_id"),
            _c("agent_id"),
            _c("user_id"),
            _c("embedding", kind="vector_opt_raw"),
            _c("created_at", kind="ts_opt"),
            _c("updated_at", kind="ts_opt"),
        ),
        None,
    ),
    MemoryType.CONVERSATION_MEMORY: (
        _conversation_fields("ts_str")
        + tuple(_c(col) for col in _CONVERSATION_SCOPE_COLUMNS)
        + (_EMB_OPT,),
        "timestamp",
    ),
    MemoryType.TOOLBOX: (
        (_c("id", key="_id", kind="uuid"), _c("tool_id"))
        + _TOOLBOX_HEAD
        + _TOOLBOX_SCHEMA
        + (
            _c("memory_id"),
            _c("agent_id"),
            _EMB_OPT,
            _c("created_at", key=None),
            _c("updated_at", key=None),
        ),
        None,
    ),
    MemoryType.SKILLBOX: (
        _SKILLBOX_CORE + (_EMB_OPT, _TS_CREATED, _TS_UPDATED),
        None,
    ),
    MemoryType.WORKFLOW_MEMORY: (
        (_c("id", key="_id", kind="uuid"), _c("workflow_id"))
        + _workflow_body(steps_default=None)
        + _WORKFLOW_TAIL
        + (_EMB_OPT, _TS_CREATED, _TS_UPDATED),
        None,
    ),
    MemoryType.SUMMARIES: (
        (_c("id", key="row_id", kind="uuid"),)
        + _SUMMARY_CORE
        + (_EMB_OPT, _c("created_at", kind="ts_opt")),
        None,
    ),
    MemoryType.TOOL_LOG: (_tool_log_fields("ts_str"), "timestamp"),
    MemoryType.PROSPECTS: (_prospect_fields(), "created_at"),
    MemoryType.PERSONAS: (
        _PERSONA_CORE + (_EMB_OPT, _TS_CREATED, _TS_UPDATED),
        None,
    ),
    MemoryType.SEMANTIC_CACHE: (
        _SEMANTIC_CACHE_CORE + (_EMB_OPT,) + _SEMANTIC_CACHE_TAIL,
        "created_at",
    ),
    MemoryType.KNOWLEDGE_BASE: (
        _KNOWLEDGE_BASE_HEAD
        + (
            _EMB_OPT,
            _c("created_at", kind="ts_attr"),
            _c("updated_at", kind="ts_attr"),
        ),
        None,
    ),
    MemoryType.SHORT_TERM_MEMORY: (
        _SHORT_TERM_CORE
        + (
            _EMB_OPT,
            _c("created_at", kind="ts_attr"),
            _c("expires_at", kind="ts_attr"),
        ),
        None,
    ),
    MemoryType.SHARED_MEMORY: (
        (
            _c("id", key="_id", kind="uuid"),
            _c("memory_id"),
            _c("content", kind="json"),
            _c("memory_type"),
            _c("scope"),
            _c("owner_agent_id"),
            _c("access_list", kind="json"),
            _EMB_OPT,
            _c("created_at", kind="ts_opt"),
            _c("updated_at", kind="ts_opt"),
        ),
        "created_at",
    ),
}

# _vector_search result rows (score column included).
_VECTOR_SPECS: Dict[MemoryType, tuple] = {
    MemoryType.SEMANTIC_CACHE: _SEMANTIC_CACHE_CORE
    + (_c("embedding", kind="vector_or_empty"),)
    + _SEMANTIC_CACHE_TAIL
    + (_SCORE_FIELD,),
    MemoryType.PERSONAS: _PERSONA_CORE
    + (_EMB_HIDDEN, _TS_CREATED, _TS_UPDATED, _SCORE_FIELD),
    MemoryType.TOOLBOX: (_c("tool_id", key=("_id", "tool_id")),)
    + _TOOLBOX_HEAD
    + _TOOLBOX_SCHEMA
    + (
        _c("memory_id"),
        _c("agent_id"),
        _EMB_HIDDEN,
        _TS_CREATED,
        _TS_UPDATED,
        _SCORE_FIELD,
    ),
    MemoryType.SKILLBOX: _SKILLBOX_CORE
    + (_EMB_HIDDEN, _TS_CREATED, _TS_UPDATED, _SCORE_FIELD),
    MemoryType.WORKFLOW_MEMORY: (_c("workflow_id", key=("_id", "workflow_id")),)
    + _workflow_body(steps_default=dict)
    + _WORKFLOW_TAIL
    + (_EMB_HIDDEN, _TS_CREATED, _TS_UPDATED, _SCORE_FIELD),
    MemoryType.SUMMARIES: (
        *_SUMMARY_CORE,
        _EMB_HIDDEN,
        _TS_CREATED,
        _SCORE_FIELD,
    ),
    MemoryType.ENTITY_MEMORY: (
        _c("entity_id", key=("_id", "entity_id")),
        _c("name"),
        _c("entity_type"),
        _c("attributes", kind="json", default=list),
        _c("relations", kind="json", default=list),
        _c("metadata", kind="json", default=dict),
        _c("memory_id"),
        _c("agent_id"),
        _c("user_id"),
        _EMB_HIDDEN,
        _TS_CREATED,
        _TS_UPDATED,
        _SCORE_FIELD,
    ),
    MemoryType.CONVERSATION_MEMORY: _conversation_fields("ts_attr")
    + tuple(_c(col) for col in _CONVERSATION_SCOPE_COLUMNS)
    + (_EMB_HIDDEN, _SCORE_FIELD),
    # Chunking metadata is appended at runtime (after the score column) so
    # the agent-scoped filter in ``knowledge_base_lookup`` has a real
    # ``knowledge_base_id`` to match against.
    MemoryType.KNOWLEDGE_BASE: _KNOWLEDGE_BASE_HEAD
    + (_EMB_HIDDEN, _TS_CREATED, _TS_UPDATED, _SCORE_FIELD),
    MemoryType.SHORT_TERM_MEMORY: _SHORT_TERM_CORE
    + (_EMB_HIDDEN, _TS_CREATED, _c("expires_at", kind="ts_attr"), _SCORE_FIELD),
    MemoryType.SHARED_MEMORY: (
        _c("id", key="_id", kind="uuid"),
        _c("memory_id"),
        _c("content", kind="json"),
        _c("memory_type"),
        _c("scope"),
        _c("owner_agent_id"),
        _c("access_list", kind="json"),
        _EMB_HIDDEN,
        _TS_CREATED,
        _TS_UPDATED,
        _SCORE_FIELD,
    ),
}

# Exact-match predicates accepted by ``_vector_search`` per memory type.
_ALLOWED_FILTERS: Dict[MemoryType, frozenset] = {
    MemoryType.PERSONAS: frozenset({"memory_id", "agent_id", "name", "role_type"}),
    MemoryType.TOOLBOX: frozenset(
        {"memory_id", "agent_id", "user_id", "name", "tool_type"}
    ),
    MemoryType.SKILLBOX: frozenset({"agent_id", "user_id", "name", "status"}),
    MemoryType.WORKFLOW_MEMORY: frozenset(
        {"memory_id", "agent_id", "status", "name", "user_id"}
    ),
    MemoryType.SUMMARIES: frozenset(
        {"memory_id", "agent_id", "summary_type", "thread_id", "user_id"}
    ),
    MemoryType.SEMANTIC_CACHE: frozenset(
        {"cache_key", "scope", "agent_id", "memory_id", "session_id", "user_id"}
    ),
    MemoryType.ENTITY_MEMORY: frozenset(
        {"memory_id", "agent_id", "entity_type", "name", "user_id"}
    ),
    MemoryType.CONVERSATION_MEMORY: frozenset(
        {"memory_id", "agent_id", "thread_id", "role", "user_id"}
    ),
    MemoryType.KNOWLEDGE_BASE: frozenset(
        {"memory_id", "agent_id", "memory_type", "namespace", "user_id"}
    ),
    MemoryType.SHORT_TERM_MEMORY: frozenset(
        {"memory_id", "agent_id", "memory_type", "user_id"}
    ),
    MemoryType.SHARED_MEMORY: frozenset({"memory_id", "owner_agent_id", "scope"}),
    MemoryType.MEMAGENT: frozenset(
        {"agent_id", "name", "application_mode", "tool_access"}
    ),
}

# Generative-Agents forgetting fields carried by every primary record type.
# ``retention_meta`` is a JSON blob whose keys (the suppression audit trail)
# are flattened back onto the row on read.
_RETENTION_TYPES = frozenset(
    {
        MemoryType.CONVERSATION_MEMORY,
        MemoryType.KNOWLEDGE_BASE,
        MemoryType.ENTITY_MEMORY,
        MemoryType.SUMMARIES,
        MemoryType.WORKFLOW_MEMORY,
    }
)
_RETENTION_COLUMNS = (
    "importance",
    "last_accessed_at",
    "access_count",
    "retention_state",
    "retention_meta",
)
_RETENTION_META_KEYS = (
    "suppressed_by",
    "suppressed_at",
    "suppression_reason",
    "suppression_approver",
    "suppression_note",
    "unsuppressed_by",
    "unsuppressed_at",
    "unsuppression_note",
    "suppressed_from",
)
_RETENTION_FIELDS = (
    _c("importance", kind="float"),
    _c("last_accessed_at", kind="ts_attr"),
    _c("access_count", kind="int", default=0),
    _c("retention_state", kind="plain_or", default="active"),
    _c("retention_meta", kind="json_flatten"),
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _filterable_columns() -> Dict[MemoryType, frozenset]:
    """Columns a dict query may name as an exact-match predicate.

    Derived from the projection registry so every filterable name is a real
    column of that table; ``_retrieve_by_filter`` rejects anything else
    before it can be interpolated into SQL.
    """
    columns: Dict[MemoryType, set] = {}

    def add(memory_type: MemoryType, fields: tuple) -> None:
        bucket = columns.setdefault(memory_type, set())
        for field in fields:
            if _IDENTIFIER_RE.match(field.col) and field.col != "embedding":
                bucket.add(field.col)

    for memory_type, (fields, _order_by) in _LIST_SPECS.items():
        add(memory_type, fields)
    for memory_type, (_id_column, fields) in _BY_ID_SPECS.items():
        add(memory_type, fields)
    for memory_type, fields in _VECTOR_SPECS.items():
        add(memory_type, fields)
    for memory_type, fields in _OPTIONAL_FIELDS.items():
        add(memory_type, fields)
    for memory_type, names in _ALLOWED_FILTERS.items():
        columns.setdefault(memory_type, set()).update(names)
    columns.setdefault(MemoryType.KNOWLEDGE_BASE, set()).update(_KB_CHUNK_COLUMNS)
    for memory_type in _RETENTION_TYPES:
        columns.setdefault(memory_type, set()).update(_RETENTION_COLUMNS)
    return {memory_type: frozenset(names) for memory_type, names in columns.items()}


_FILTER_COLUMNS = _filterable_columns()

# Columns whose known writers bind naive local time (``datetime.now()``):
# MemoryManager's conversation and tool-log timestamps and the skillbox
# promotion/demotion stamps. A naive value bound to any other TIMESTAMP
# column is read as UTC; aware values are converted either way.
_NAIVE_LOCAL_COLUMNS: Dict[MemoryType, frozenset] = {
    MemoryType.CONVERSATION_MEMORY: frozenset({"timestamp"}),
    MemoryType.TOOL_LOG: frozenset({"timestamp"}),
    MemoryType.SKILLBOX: frozenset({"promoted_at", "demoted_at"}),
}

# Keys that are never part of a record's metadata JSON: identities, vectors,
# search scores and the metadata document itself.
_NOT_RECORD_METADATA = frozenset(
    {"_id", "id", "row_id", "embedding", "metadata", "score"}
)

# Columns ``update_by_id`` may rewrite on a shared-memory row.
_SHARED_MEMORY_UPDATABLE = frozenset(
    {"content", "access_list", "memory_type", "scope", "owner_agent_id"}
)

# Agent-tool loads skip rows that describe tools but are not the agent's own
# callables (MCP server settings, MCP tool-index rows). The literals come from
# a constant, never from input. The generic toolbox search keeps them.
_AGENT_TOOL_TYPE_FILTER = (
    "(tool_type IS NULL OR LOWER(tool_type) NOT IN ("
    + ", ".join(f"'{tool_type.lower()}'" for tool_type in NOT_AGENT_TOOLS)
    + "))"
)

# Tool metadata as served to agents (retrieve_tools_for_agent and the
# semantic tool search): defaulted, LLM-facing key names ("type", not
# "tool_type").
_AGENT_TOOL_FIELDS = (
    _c("tool_id", key="_id", kind="plain_or"),
    _c("name", kind="plain_or", default="unknown"),
    _c("description", kind="lob_or", default=""),
    _c("signature", kind="plain_or", default=""),
    _c("docstring", kind="lob_or", default=""),
    _c("tool_type", key="type", kind="plain_or", default="function"),
    _c("parameters", kind="json", default=dict),
    _c("input_schema", kind="json", default=dict),
    _c("tool_policy", kind="json", default=dict),
    _c("aliases", kind="json", default=list),
    _c("deprecated_arguments", kind="json", default=dict),
    _c("queries", kind="json", default=list),
    _c("import_reference"),
    _c("user_id"),
    _c("memory_id", kind="plain_or"),
    _c("origin"),
    _c("embedding", kind="vector"),
)

# Same projection as _AGENT_TOOL_FIELDS minus the embedding, in the column
# order retrieve_memagent has always used for an agent's private tools.
_MEMAGENT_TOOL_FIELDS = (
    _c("tool_id", key="_id"),
    _c("name"),
    _c("description", kind="lob_or", default=""),
    _c("signature", kind="plain_or", default=""),
    _c("docstring", kind="lob_or", default=""),
    _c("tool_type", key="type", kind="plain_or", default="function"),
    _c("memory_id"),
    _c("parameters", kind="json", default=dict),
    _c("input_schema", kind="json", default=dict),
    _c("tool_policy", kind="json", default=dict),
    _c("aliases", kind="json", default=list),
    _c("deprecated_arguments", kind="json", default=dict),
    _c("queries", kind="json", default=list),
    _c("import_reference"),
    _c("user_id"),
    _c("origin"),
)


# MemAgentModel fields stored in ``agents`` columns or link tables. Every
# other field, ``llm_config`` included, rides in agent_llm_configs'
# additional_config JSON, so a field added to the model round-trips without
# another list to update. ``model`` is a live client and never stored.
_MEMAGENT_NATIVE_FIELDS = frozenset(
    {
        "model",
        "agent_id",
        "name",
        "instruction",
        "application_mode",
        "max_steps",
        "tool_access",
        "semantic_cache",
        "is_favorite",
        "memory_ids",
        "knowledge_base_ids",
        "delegates",
        "tools",
        "persona",
    }
)

# agent_llm_configs' fixed columns. Rows saved before additional_config kept
# the whole llm_config load their llm_config from these.
_LLM_CONFIG_COLUMNS = (
    "provider",
    "model",
    "temperature",
    "max_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
)


@dataclass
class OracleConfig:
    """Configuration for the Oracle provider."""

    def __init__(
        self,
        user: str,
        password: str,
        dsn: str,
        schema: Optional[str] = None,
        lazy_vector_indexes: Optional[bool] = None,
        index_policy: str = "lazy",
        selected_vector_indexes: Optional[List[Union[str, MemoryType]]] = None,
        in_database_embedding: bool = True,
        embedding_provider=None,
        embedding_config: Dict[str, Any] = None,
        pool_min: int = 1,
        pool_max: int = 5,
        pool_increment: int = 1,
        vector_search_mode: str = "exact",
        pool_wait_timeout: Optional[float] = 60.0,
        read_only: bool = False,
        config_dir: Optional[str] = None,
        wallet_location: Optional[str] = None,
        wallet_password: Optional[str] = None,
        pool_ping_interval: Optional[int] = None,
        pool_timeout: Optional[int] = None,
    ):
        """
        Initialize the Oracle provider with configuration settings.

        Parameters:
        -----------
        user : str
            Oracle database username
        password : str
            Oracle database password
        dsn : str
            Oracle DSN (Data Source Name) or connection string
            Examples:
            - "localhost:1521/FREEPDB1"
            - "myhost.example.com:1521/XEPDB1"
            - Full TNS string
        schema : str, optional
            Schema name for tables (default: None, uses username as schema)
        lazy_vector_indexes : bool
            If True, vector indexes are created only when needed
            If False, vector indexes are created immediately during initialization
            Default: False
        in_database_embedding : bool
            Use an ONNX embedding model inside Oracle AI Database when no
            explicit ``embedding_provider`` is supplied. The default is True.
            Model, dimensions, ONNX source, and installation behavior can be
            overridden through ``embedding_config``.
        embedding_provider : str or EmbeddingManager, optional
            Embedding provider to use. Can be:
            - EmbeddingManager instance (explicit injection)
            - String provider name ("openai", "ollama", "voyageai")
            - None (uses Oracle in-database embeddings by default)
        embedding_config : Dict[str, Any], optional
            Configuration for the embedding provider
            Example: {"model": "text-embedding-3-small", "dimensions": 512}
        pool_min : int
            Minimum number of connections in the pool (default: 1)
        pool_max : int
            Maximum number of connections in the pool (default: 5)
        pool_increment : int
            Number of connections to add when pool is exhausted (default: 1)
        pool_wait_timeout : float, optional
            Seconds to wait for a connection when all ``pool_max`` are in use
            before raising DPY-4005 (default: 60). None waits for good.
        read_only : bool
            Make no schema changes (default: False): no tables, columns or
            indexes are created, vector indexes included, and the in-database
            embedding model is never installed. Missing tables are listed in
            ``OracleProvider.missing_tables`` instead of being created.
        """
        self.user = user
        self.password = password
        self.dsn = dsn
        self.schema = schema if schema is not None else user
        if lazy_vector_indexes is not None:
            index_policy = "lazy" if lazy_vector_indexes else "eager"
        normalized_policy = str(index_policy or "lazy").strip().lower()
        if normalized_policy not in {"none", "lazy", "selected", "eager"}:
            raise ValueError("index_policy must be one of: none, lazy, selected, eager")
        self.index_policy = normalized_policy
        if vector_search_mode not in {"exact", "approximate"}:
            raise ValueError("vector_search_mode must be exact or approximate")
        if vector_search_mode == "approximate" and normalized_policy == "none":
            raise ValueError(
                "Approximate search requires an enabled vector index policy"
            )
        # Exact remains the default for existing applications. Approximate reads
        # opt in to Oracle's HNSW query rewrite; merely creating an index is not enough.
        self.vector_search_mode = vector_search_mode
        # Compatibility attribute retained for applications that inspect it.
        self.lazy_vector_indexes = normalized_policy == "lazy"
        selected: set[MemoryType] = set()
        for item in selected_vector_indexes or []:
            if isinstance(item, MemoryType):
                selected.add(item)
                continue
            text = str(item).strip()
            try:
                selected.add(MemoryType(text))
            except ValueError:
                selected.add(MemoryType[text.upper()])
        self.selected_vector_indexes = selected
        self.in_database_embedding = bool(in_database_embedding)
        self.embedding_provider = embedding_provider
        self.embedding_config = embedding_config or {}
        self.pool_min = pool_min
        self.pool_max = pool_max
        self.pool_increment = pool_increment
        self.pool_wait_timeout = pool_wait_timeout
        self.read_only = bool(read_only)
        self.config_dir = config_dir
        self.wallet_location = wallet_location
        self.wallet_password = wallet_password
        self.pool_ping_interval = pool_ping_interval
        self.pool_timeout = pool_timeout


class OracleProvider(
    OracleVectorStaging,
    GlobalEmbeddingFallbackMixin,
    FilteredSkillboxSearchMixin,
    MemoryProvider,
):
    """Oracle Database implementation of the MemoryProvider interface."""

    SUPPORTED_EMBEDDING_PROVIDERS = {
        "openai",
        "azure",
        "ollama",
        "voyageai",
        "huggingface",
    }

    VECTOR_INDEX_NAME_OVERRIDES = {
        MemoryType.CONVERSATION_MEMORY: "idx_conv_vec",
        MemoryType.KNOWLEDGE_BASE: "idx_kb_vec",
        MemoryType.SHORT_TERM_MEMORY: "idx_stm_vec",
        MemoryType.SEMANTIC_CACHE: "idx_cache_vec",
        MemoryType.ENTITY_MEMORY: "idx_entity_memory_vec",
    }
    NAME_FILTER_TYPES = {
        MemoryType.PERSONAS,
        MemoryType.TOOLBOX,
        MemoryType.SKILLBOX,
        MemoryType.WORKFLOW_MEMORY,
        MemoryType.ENTITY_MEMORY,
        MemoryType.MEMAGENT,
    }

    def memory_capabilities(self) -> MemoryProviderCapabilities:
        return MemoryProviderCapabilities(
            provider=type(self).__name__,
            batch_store=False,
            transactional_batch=False,
            scoped_search=True,
            result_scores=True,
            provenance=True,
            native_vector_search=True,
            vector_store=True,
            native_hybrid_search=False,
        )

    @classmethod
    def from_env(
        cls,
        *,
        provision_if_missing: bool = False,
        index_policy: Optional[str] = None,
        selected_vector_indexes: Optional[List[Union[str, MemoryType]]] = None,
        **overrides: Any,
    ) -> "OracleProvider":
        """Construct a provider from the documented Oracle environment."""
        user = str(overrides.pop("user", os.getenv("ORACLE_USER", ""))).strip()
        password = str(
            overrides.pop("password", os.getenv("ORACLE_PASSWORD", ""))
        ).strip()
        dsn = str(overrides.pop("dsn", os.getenv("ORACLE_DSN", ""))).strip()
        if not user or not password or not dsn:
            raise ValueError(
                "ORACLE_USER, ORACLE_PASSWORD, and ORACLE_DSN are required"
            )
        if provision_if_missing:
            from .runtime import LocalOracleRuntime

            LocalOracleRuntime(
                user=user,
                password=password,
                dsn=dsn,
                provision_if_missing=True,
            ).ensure_ready()

        resolved_index_policy = (
            str(index_policy or os.getenv("MEMORIZZ_ORACLE_INDEX_POLICY", "") or "lazy")
            .strip()
            .lower()
        )

        if "in_database_embedding" not in overrides:
            from ..._env_io import resolve_oracle_in_database_embedding_from_env

            overrides[
                "in_database_embedding"
            ] = resolve_oracle_in_database_embedding_from_env()
        config = OracleConfig(
            user=user,
            password=password,
            dsn=dsn,
            index_policy=resolved_index_policy,
            selected_vector_indexes=selected_vector_indexes,
            **overrides,
        )
        return cls(config)

    def __init__(self, config: OracleConfig):
        """
        Initialize the Oracle provider with configuration settings.

        Parameters:
        -----------
        config : OracleConfig
            Configuration object containing connection parameters
        """
        self.config = config
        self._apply_embedding_defaults_from_env_if_needed(self.config)
        self._embedding_dimension_mismatch_detected = False
        self._embedding_mismatch_warning_emitted = False
        # Disable vector search per memory type once Oracle reports a vector dimension mismatch.
        self._vector_search_disabled_for = set()
        self._vector_dimension_mismatch_warning_emitted_for = set()
        # Cache of ``{table_name: {column, ...}}`` populated on first use.  We
        # consult this to skip ``user_id`` on schemas where the 001 migration
        # has not been run yet — see ``_table_has_column``.
        self._table_columns_cache: Dict[str, set] = {}

        # Initialize connection pool. A pool that runs out raises after
        # ``pool_wait_timeout`` instead of leaving the caller waiting for good.
        wait_options: Dict[str, Any] = {}
        if config.pool_wait_timeout is not None:
            wait_options = {
                "getmode": oracledb.POOL_GETMODE_TIMEDWAIT,
                "wait_timeout": int(config.pool_wait_timeout * 1000),
            }
        if config.config_dir:
            wait_options["config_dir"] = config.config_dir
        if config.wallet_location:
            wait_options["wallet_location"] = config.wallet_location
        if config.wallet_password:
            wait_options["wallet_password"] = config.wallet_password
        if config.pool_ping_interval is not None:
            wait_options["ping_interval"] = int(config.pool_ping_interval)
        if config.pool_timeout is not None:
            wait_options["timeout"] = int(config.pool_timeout)
        try:
            self.pool = _GuardedPool(
                oracledb.create_pool(
                    user=config.user,
                    password=config.password,
                    dsn=config.dsn,
                    min=config.pool_min,
                    max=config.pool_max,
                    increment=config.pool_increment,
                    **wait_options,
                )
            )
            logger.info("Oracle connection pool created successfully")
        except Exception as e:
            logger.error(f"Failed to create Oracle connection pool: {e}")
            raise

        # Track which vector indexes have been created
        self._vector_indexes_created = set()
        self._vector_indexes_unavailable = set()
        self._vector_index_diagnostic_emitted = False

        # Tables the bundled schema expects that this schema lacks; only a
        # read-only connection leaves them missing.
        self.missing_tables: List[str] = []

        # Process embedding provider configuration
        self._embedding_provider = self._setup_embedding_provider(config)

        # Create all memory store tables, or, read-only, list the missing ones.
        if config.read_only:
            self.missing_tables = self._find_missing_tables()
            if self.missing_tables:
                logger.warning(
                    "Read-only Oracle connection: %d table(s) are missing and "
                    "won't be created: %s",
                    len(self.missing_tables),
                    ", ".join(self.missing_tables),
                )
        else:
            self._create_memory_stores()

        from .archive import load_extensions

        load_extensions(self)

        # Existing Oracle VECTOR columns have immutable dimensions. Fail
        # during provider construction instead of advertising a configured
        # model dimension and surfacing ORA-51803 on the first later write.
        if config.in_database_embedding:
            self.validate_vector_schema_dimensions()

        # Indexes are optional accelerators: exact VECTOR_DISTANCE search is
        # always available when a compatible VECTOR column exists.
        eager_types: Optional[List[MemoryType]] = None
        if config.read_only:
            pass  # A read-only connection creates no indexes.
        elif config.index_policy == "eager":
            eager_types = list(MemoryType)
        elif config.index_policy == "selected":
            eager_types = list(config.selected_vector_indexes)
        if eager_types:
            try:
                self._create_vector_indexes_for_memory_stores(eager_types)
            except Exception as e:
                self._emit_vector_index_diagnostic(e)

    def _setup_embedding_provider(self, config: OracleConfig):
        """Setup the embedding provider based on configuration."""
        if config.embedding_provider is None and config.in_database_embedding:
            from ...embeddings import set_global_embedding_manager
            from .embedding import (
                OracleInDatabaseEmbeddingProvider,
                in_database_embedding_options,
            )

            options = in_database_embedding_options(config.embedding_config)
            if config.read_only:
                # Loading the ONNX model writes to the database.
                options["install_if_missing"] = False
            provider = OracleInDatabaseEmbeddingProvider(self.pool, **options)
            provider.ensure_model()
            set_global_embedding_manager(provider)
            logger.info(
                "Using Oracle in-database embedding model %s (%d dimensions)",
                provider.get_default_model(),
                provider.get_dimensions(),
            )
            return provider
        elif config.embedding_provider is None:
            return None
        elif isinstance(config.embedding_provider, str):
            try:
                from ...embeddings import EmbeddingManager, set_global_embedding_manager

                provider = EmbeddingManager(
                    config.embedding_provider, config.embedding_config
                )
                set_global_embedding_manager(provider)
                # Sanitize provider info to remove sensitive data
                provider_info = provider.get_provider_info()
                sanitized_info = provider_info.copy()
                if "config" in sanitized_info and isinstance(
                    sanitized_info["config"], dict
                ):
                    sanitized_config = sanitized_info["config"].copy()
                    # Remove sensitive keys
                    for key in ["api_key", "apiKey", "API_KEY", "token", "password"]:
                        if key in sanitized_config:
                            sanitized_config[key] = "***REDACTED***"
                    sanitized_info["config"] = sanitized_config
                logger.info(f"Created embedding provider: {sanitized_info}")
                return provider
            except Exception as e:
                logger.error(
                    f"Failed to create embedding provider '{config.embedding_provider}': {e}"
                )
                raise
        else:
            from ...embeddings import set_global_embedding_manager

            # A provider object comes back wrapped in a manager.
            return set_global_embedding_manager(config.embedding_provider)

    @classmethod
    def _safe_int_from_env(cls, value: Optional[str]) -> Optional[int]:
        """Parse an integer environment value safely."""
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        try:
            parsed = int(text)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    @classmethod
    def _resolve_embedding_defaults_from_env(
        cls,
    ) -> Optional[tuple[str, Dict[str, Any]]]:
        """
        Resolve Oracle embedding defaults from environment variables.

        Environment variables:
        - MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER
        - MEMORIZZ_DEFAULT_EMBEDDING_MODEL
        - MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS
        - MEMORIZZ_DEFAULT_EMBEDDING_BASE_URL / _API_KEY (``openai`` only: an
          OpenAI-compatible server)
        """
        provider = os.getenv("MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER", "").strip().lower()
        if not provider:
            return None

        if provider not in cls.SUPPORTED_EMBEDDING_PROVIDERS:
            logger.warning(
                "Ignoring unsupported MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER=%s. "
                "Supported: %s",
                provider,
                sorted(cls.SUPPORTED_EMBEDDING_PROVIDERS),
            )
            return None

        resolved: Dict[str, Any] = {}
        model = os.getenv("MEMORIZZ_DEFAULT_EMBEDDING_MODEL", "").strip()
        if model:
            resolved["model"] = model

        dims = cls._safe_int_from_env(
            os.getenv("MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS")
        )
        if dims:
            if provider == "voyageai":
                resolved["output_dimension"] = dims
            else:
                resolved["dimensions"] = dims

        if provider == "openai":
            from ...embeddings import openai_endpoint_settings

            # An OpenAI-compatible server gets its own key, never OpenAI's.
            endpoint = openai_endpoint_settings(os.environ)
            resolved.update(endpoint)
            api_key = "" if endpoint else os.getenv("OPENAI_API_KEY", "").strip()
            if api_key:
                resolved["api_key"] = api_key
        elif provider == "azure":
            api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
            endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
            api_version = os.getenv("AZURE_OPENAI_API_VERSION", "").strip()
            if api_key:
                resolved["api_key"] = api_key
            if endpoint:
                resolved["endpoint"] = endpoint
            if api_version:
                resolved["api_version"] = api_version
        elif provider == "voyageai":
            api_key = os.getenv("VOYAGE_API_KEY", "").strip()
            if api_key:
                resolved["api_key"] = api_key
        elif provider == "huggingface":
            token = os.getenv("HF_TOKEN", "").strip()
            if token:
                resolved["token"] = token
        elif provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "").strip()
            if base_url:
                resolved["base_url"] = base_url

        return provider, resolved

    @classmethod
    def _apply_embedding_defaults_from_env_if_needed(cls, config: OracleConfig) -> None:
        """
        Apply default embedding provider/config from env when not explicitly provided.
        """
        if config.embedding_provider is not None or config.in_database_embedding:
            return

        defaults = cls._resolve_embedding_defaults_from_env()
        if not defaults:
            return

        provider, env_config = defaults
        merged_config = dict(env_config)
        if isinstance(config.embedding_config, dict):
            for key, value in config.embedding_config.items():
                if value not in (None, ""):
                    merged_config[key] = value

        config.embedding_provider = provider
        config.embedding_config = merged_config
        logger.info(
            "OracleProvider using default embedding provider from env: %s",
            provider,
        )

    @staticmethod
    def _is_embedding_dimension_mismatch_error(error_text: str) -> bool:
        """Return True when Oracle reports VECTOR dimension mismatch."""
        return any(
            code in error_text for code in ("ORA-51803", "ORA-51932", "ORA-42692")
        )

    @staticmethod
    def _is_vector_distance_dimension_mismatch_error(error_text: str) -> bool:
        """Return True when Oracle reports VECTOR_DISTANCE dimension mismatch."""
        return "ORA-51808" in error_text

    @staticmethod
    def _extract_dimension_pair_from_oracle_vector_error(
        error_text: str,
    ) -> Optional[tuple[int, int]]:
        """
        Extract the dimension pair from Oracle VECTOR errors like:
        "... different dimension counts (2050, 256)."
        """
        match = re.search(r"\((\d+)\s*,\s*(\d+)\)", str(error_text))
        if not match:
            return None
        try:
            return int(match.group(1)), int(match.group(2))
        except (TypeError, ValueError):
            return None

    def _handle_embedding_dimension_mismatch(
        self, store_name: str, exc: Exception
    ) -> None:
        """
        Mark this provider instance as embedding-write disabled after a dimension mismatch.
        """
        self._embedding_dimension_mismatch_detected = True
        if not self._embedding_mismatch_warning_emitted:
            self._embedding_mismatch_warning_emitted = True
            logger.warning(
                "%s embedding dimension mismatch detected. "
                "Disabling auto-embedding writes for this OracleProvider instance. "
                "Align MEMORIZZ_DEFAULT_EMBEDDING_* / OracleConfig embedding settings "
                "with the schema VECTOR dimensions (or use a separate schema). Error: %s",
                store_name,
                exc,
            )

    def _generate_embedding_if_needed(
        self, content: str, existing_embedding=None
    ) -> Optional[List[float]]:
        """
        Generate embedding for content if needed.

        Args:
            content: Text content to embed
            existing_embedding: Existing embedding value (if any)

        Returns:
            Embedding vector or None
        """
        if self._embedding_dimension_mismatch_detected:
            # Prevent repeated Oracle VECTOR mismatch retries in long-running sessions.
            return None

        # If embedding already exists, use it (normalized to array.array so it binds
        # to a VECTOR column — a raw list raises ORA-01484 in thin mode).
        if existing_embedding is not None:
            return self._prepare_vector_value(existing_embedding)

        # If no embedding provider configured, return None
        if self._embedding_provider is None:
            return None

        # If no content to embed, return None
        if not content:
            return None

        # Generate embedding
        try:
            embedding = self._embedding_provider.get_embedding(content)
            logger.debug(f"Generated embedding with {len(embedding)} dimensions")
            return self._prepare_vector_value(embedding)
        except Exception as e:
            logger.warning(f"Failed to generate embedding: {e}")
            return None

    def get_observability_index(self):
        from ...observability.sql_index import OracleSpanIndex

        if not hasattr(self, "_observability_index"):
            self._observability_index = OracleSpanIndex(self)
        return self._observability_index

    def _get_connection(self):
        """Get a connection from the pool; it fetches LOBs as plain values
        (see ``_lobs_as_values``)."""
        connection = self.pool.acquire()
        connection.outputtypehandler = _lobs_as_values
        return connection

    @staticmethod
    def _vector_dimension_from_ddl(ddl: str, column_name: str) -> Optional[int]:
        """Extract ``VECTOR(n, ...)`` for one column from Oracle table DDL."""
        pattern = re.compile(
            rf'"?{re.escape(str(column_name))}"?\s+VECTOR\s*\(\s*(\d+)\s*,',
            re.IGNORECASE,
        )
        match = pattern.search(str(ddl or ""))
        return int(match.group(1)) if match else None

    @staticmethod
    def _quoted(name: str) -> str:
        return '"' + str(name).replace('"', '""') + '"'

    @staticmethod
    def _dimension_from_vector_info(info: Any) -> Optional[int]:
        """``VECTOR(768,FLOAT32,DENSE)`` gives 768; a flexible ``*`` gives None."""
        match = re.search(r"VECTOR\s*\(\s*(\d+)", str(info or ""), re.IGNORECASE)
        return int(match.group(1)) if match else None

    def _declared_vector_dimension(
        self, cursor: Any, owner: str, table_name: str, column_name: str
    ) -> Optional[int]:
        """One VECTOR column's declared dimension, or None when it is flexible.

        Tried in order: the driver's column metadata (python-oracledb reports
        a VECTOR column's dimension on a zero-row query), ``VECTOR_INFO`` in
        the data dictionary, and last the table DDL from ``DBMS_METADATA``.
        ``DBMS_METADATA`` needs the XDB library, which the Oracle AI Database
        Free lite image lacks: there it fails with ORA-00600 [unable to load
        XDB library] and ends the session, so it is only a fallback.
        """
        cursor.execute(
            f"SELECT {self._quoted(column_name)} "
            f"FROM {self._quoted(owner)}.{self._quoted(table_name)} WHERE 1 = 0"
        )
        description = cursor.description[0] if cursor.description else None
        if description is not None and hasattr(description, "vector_dimensions"):
            dimension = description.vector_dimensions
            return int(dimension) if dimension else None
        try:
            cursor.execute(
                """
                SELECT vector_info
                FROM all_tab_cols
                WHERE owner = :owner
                  AND table_name = :table_name
                  AND column_name = :column_name
                """,
                {"owner": owner, "table_name": table_name, "column_name": column_name},
            )
            row = cursor.fetchone()
            if row is not None:
                return self._dimension_from_vector_info(row[0])
        except Exception:
            pass  # releases without VECTOR_INFO: fall back to the DDL
        cursor.execute(
            "SELECT DBMS_METADATA.GET_DDL('TABLE', :table_name, :owner) FROM dual",
            {"table_name": table_name, "owner": owner},
        )
        row = cursor.fetchone()
        ddl_value = row[0] if row else None
        ddl = ddl_value.read() if hasattr(ddl_value, "read") else str(ddl_value or "")
        return self._vector_dimension_from_ddl(ddl, column_name)

    def get_vector_schema_dimensions(self) -> Dict[str, int]:
        """Return declared dimensions for schema ``EMBEDDING`` columns.

        Flexible columns (``VECTOR(*, ...)``) accept any dimension and are
        left out. ``USER_VECTOR_COLUMNS`` is not used because it is not
        available in every release that supports the VECTOR type.
        """
        owner = str(self.config.schema or self.config.user).strip().upper()
        dimensions: Dict[str, int] = {}
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT table_name, column_name
                    FROM all_tab_columns
                    WHERE owner = :owner
                      AND data_type = 'VECTOR'
                      AND column_name = 'EMBEDDING'
                    ORDER BY table_name, column_name
                    """,
                    {"owner": owner},
                )
                columns = cursor.fetchall()
                for table_name, column_name in columns:
                    dimension = self._declared_vector_dimension(
                        cursor, owner, table_name, column_name
                    )
                    if dimension is not None:
                        dimensions[f"{table_name}.{column_name}"] = dimension
                cursor.close()
        except Exception as exc:
            raise RuntimeError(
                f"Could not inspect Oracle VECTOR dimensions for schema "
                f"{owner}: {exc}"
            ) from exc
        return dimensions

    def validate_vector_schema_dimensions(
        self, expected_dimensions: Optional[int] = None
    ) -> Dict[str, int]:
        """Fail fast when existing VECTOR columns mismatch the embedder."""
        expected = int(
            expected_dimensions
            if expected_dimensions is not None
            else self._get_embedding_dimensions_safe()
        )
        declared = self.get_vector_schema_dimensions()
        mismatches = {
            name: dimension
            for name, dimension in declared.items()
            if dimension != expected
        }
        if mismatches:
            details = ", ".join(
                f"{name}={dimension}" for name, dimension in sorted(mismatches.items())
            )
            raise RuntimeError(
                "Oracle VECTOR dimension mismatch: the configured embedding "
                f"provider outputs {expected} dimensions, but schema "
                f"{self.config.schema or self.config.user} declares {details}. "
                "Use a fresh schema or migrate every affected VECTOR column; "
                "Oracle cannot reshape existing vector columns automatically."
            )
        return declared

    def _schema_owner(self) -> str:
        """Upper-cased owner used for data-dictionary lookups.

        ``OracleConfig.schema`` defaults to the connecting user, but it may
        point at another schema; every ``ALL_*`` dictionary read binds this
        owner so introspection follows the configured tables rather than
        whatever the session user happens to own.
        """
        return str(self.config.schema).upper()

    def _qualified_table(self, table: str) -> str:
        """Schema-qualified identifier for a bare table name."""
        return f"{self.config.schema}.{table}"

    def _table_has_column(self, cursor: Any, table_name: str, column_name: str) -> bool:
        """Return True when a table column exists in the configured schema."""
        try:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM all_tab_columns
                WHERE owner = :owner
                  AND table_name = :table_name
                  AND column_name = :column_name
                """,
                {
                    "owner": self._schema_owner(),
                    "table_name": table_name.upper(),
                    "column_name": column_name.upper(),
                },
            )
            row = cursor.fetchone()
            return bool(row and int(row[0]) > 0)
        except Exception as exc:
            logger.debug(
                "Could not inspect schema column %s.%s: %s",
                table_name,
                column_name,
                exc,
            )
            return False

    def _get_table_name(self, memory_type: MemoryType) -> str:
        """Get the table name for a memory type."""
        return self._qualified_table(memory_type.value)

    def _memory_type_has_column(
        self, memory_type: MemoryType, column_name: str
    ) -> bool:
        """Return True when the base table exposes ``column_name``.

        Used to safely skip optional columns (``user_id`` in particular) on
        schemas where the 001 migration has not been applied yet.
        """
        table_key = memory_type.value.upper()
        column_key = column_name.upper()
        cache = getattr(self, "_table_columns_cache", None)
        if cache is None:
            cache = self._table_columns_cache = {}
        if table_key in cache:
            return column_key in cache[table_key]

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT column_name FROM all_tab_columns
                    WHERE owner = :owner
                      AND table_name = :table_name
                    """,
                    {"owner": self._schema_owner(), "table_name": table_key},
                )
                columns = {row[0].upper() for row in cursor.fetchall()}
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Could not introspect columns for %s: %s", table_key, exc)
            columns = set()

        cache[table_key] = columns
        return column_key in columns

    def _find_missing_tables(self) -> List[str]:
        """Tables ``schema_relational.sql`` creates that the schema lacks."""
        from pathlib import Path

        from .setup import parse_sql_file

        schema_path = Path(__file__).parent / "schema_relational.sql"
        expected = []
        for statement in parse_sql_file(schema_path, embedding_dim=1):
            match = re.match(r"^\s*CREATE\s+TABLE\s+(\w+)", statement, re.I)
            if match:
                expected.append(match.group(1).upper())
        owner = str(self.config.schema or self.config.user).strip().upper()
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT table_name FROM all_tables WHERE owner = :owner",
                    {"owner": owner},
                )
                present = {row[0] for row in cursor.fetchall()}
        except Exception as exc:
            logger.warning("Could not list the schema's tables: %s", exc)
            return []
        return [name.lower() for name in expected if name not in present]

    #: What to do about the usual reasons a table cannot be created.
    _SCHEMA_ERROR_HINTS = {
        "ORA-43853": (
            "This schema's default tablespace does not use automatic segment "
            "space management, which VECTOR columns need. Give the user a "
            "default tablespace that does (USERS or DATA on most databases, "
            "never SYSTEM) and start again."
        ),
        "ORA-01031": "The database user needs the CREATE TABLE privilege.",
        "ORA-01950": "The database user needs a quota on its default tablespace.",
        "ORA-00902": (
            "This database has no VECTOR type; MemoRizz needs Oracle Database "
            "23ai or later."
        ),
    }

    def _raise_for_missing_tables(
        self, table_errors: Dict[str, str], catalog: Dict[str, Any]
    ) -> None:
        """Stop at start-up when tables MemoRizz needs could not be created.

        The failures were only logged, the provider came up, and the first
        write failed with ORA-00942 (table does not exist), far from the
        cause. ``table_errors`` holds each failed CREATE TABLE and its error.
        """
        present = catalog.get("columns") or {}
        missing = sorted(name for name in table_errors if name not in present)
        if not missing:
            return
        self.missing_tables = [name.lower() for name in missing]
        first = table_errors[missing[0]]
        hint = next(
            (
                text
                for code, text in self._SCHEMA_ERROR_HINTS.items()
                if any(code in table_errors[name] for name in missing)
            ),
            "",
        )
        shown = ", ".join(self.missing_tables[:6])
        if len(missing) > 6:
            shown += f" and {len(missing) - 6} more"
        raise RuntimeError(
            f"Oracle schema setup failed: {len(missing)} table(s) MemoRizz needs "
            f"could not be created in {self._schema_owner()} ({shown}). "
            f"First error: {first}" + (f" {hint}" if hint else "")
        )

    def _create_memory_stores(self) -> None:
        """Create all memory store tables from the bundled relational schema.

        Historically this method built each table from an inline CREATE
        fallback that used a generic ``(id, data CLOB, embedding, ...)``
        shape. That shape didn't match the code — ``agents`` needs
        ``semantic_cache``, ``instruction``, ``application_mode``, etc. and
        ``knowledge_base`` needs the chunking columns — which surfaced as
        ``ORA-00904: "SEMANTIC_CACHE": invalid identifier`` on agent create
        and a missing Knowledge Base panel in the UI.

        The fix: drive table creation from ``schema_relational.sql`` — the
        same file ``memorizz oracle setup`` uses. One source of truth.

        Existing tables are preserved; Oracle returns ``ORA-00955`` for
        "already exists" which we swallow. Missing objects on a partially-
        initialized schema get filled in on the next connect.
        """
        # Reuse the SQL parser from setup.py so we apply the same embedding-
        # dimension substitution and comment-stripping logic everywhere.
        from pathlib import Path

        from .setup import parse_sql_file

        try:
            dimensions = self._get_embedding_dimensions_safe()
        except Exception:
            # Fallbacks in order: explicit env var → OpenAI 3-small default (256)
            # → legacy 1536. Picking 1536 blindly (what we used to do) causes
            # ORA-51803 whenever the runtime embedder actually produces
            # fewer dims, because Oracle VECTOR columns pin the dim count
            # at CREATE time.
            import os as _os

            env_dim = _os.environ.get("MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS")
            if env_dim and env_dim.isdigit():
                dimensions = int(env_dim)
            else:
                dimensions = 256
            logger.warning(
                "Using default dimensions %d for table creation (set "
                "MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS to override)",
                dimensions,
            )

        schema_path = Path(__file__).parent / "schema_relational.sql"
        if not schema_path.exists():
            logger.error(
                "schema_relational.sql not found at %s — cannot bootstrap tables",
                schema_path,
            )
            return

        statements = parse_sql_file(schema_path, embedding_dim=dimensions)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            created = skipped = failed = 0
            # Tables whose CREATE failed, with the reason, to say so at once
            # rather than on the first write (see _raise_for_missing_tables).
            table_errors: Dict[str, str] = {}
            for stmt in statements:
                # Vector indexes are governed separately by index_policy.
                # Exact VECTOR_DISTANCE queries do not require an index.
                if re.match(r"^\s*CREATE\s+VECTOR\s+INDEX\b", stmt, re.I):
                    skipped += 1
                    continue
                try:
                    cursor.execute(stmt)
                    created += 1
                except Exception as exc:
                    msg = str(exc).upper()
                    statement = stmt.upper()
                    rolling_scope_index = "ORA-00904" in msg and any(
                        index_name in statement
                        for index_name in (
                            "IDX_SUMMARIES_MEMORY_THREAD",
                            "IDX_KB_NAMESPACE",
                        )
                    )
                    # ORA-00955: object already exists. ORA-01408: index
                    # already on those columns. ORA-02275: dupe fk
                    # constraint. A scope index can also run before the
                    # additive column migration on an upgraded schema; the
                    # migration below creates it after adding the column.
                    if rolling_scope_index or any(
                        code in msg for code in ("ORA-00955", "ORA-01408", "ORA-02275")
                    ):
                        skipped += 1
                    else:
                        failed += 1
                        table = re.match(r"^\s*CREATE\s+TABLE\s+(\w+)", stmt, re.I)
                        if table:
                            table_errors.setdefault(
                                table.group(1).upper(), str(exc).splitlines()[0]
                            )
                        if failed <= 3:
                            # Verbose for the first few so operators can
                            # diagnose a genuinely broken schema file.
                            logger.warning("Schema statement failed: %s", exc)
            conn.commit()

            logger.info(
                "Memory stores bootstrapped from schema_relational.sql "
                "(created=%d, skipped=%d, failed=%d)",
                created,
                skipped,
                failed,
            )

            # One dictionary read serves both the supplemental index helper
            # and the additive column migration below, so startup issues DDL
            # only for objects that are actually missing.
            catalog = self._load_schema_catalog(cursor)
            self._raise_for_missing_tables(table_errors, catalog)
            self._create_standard_indexes(cursor, conn, catalog)
            self._create_observability_indexes(cursor, conn, catalog)

        # Ensure existing tables have all the columns the provider expects.
        self._migrate_table_schemas(catalog)

    # Column definitions that the vector-search, store, and retrieve code
    # paths rely on.  Only columns beyond the generic set (id, data,
    # embedding, name, memory_id, agent_id, created_at, updated_at) are
    # listed — those already exist on every table created by
    # _create_memory_stores().
    _REQUIRED_COLUMNS: Dict[MemoryType, List[tuple]] = {
        MemoryType.ENTITY_MEMORY: [
            ("entity_id", "VARCHAR2(255)"),
            ("entity_type", "VARCHAR2(255)"),
            ("attributes", "CLOB"),
            ("relations", "CLOB"),
            ("metadata", "CLOB"),
            ("importance", "NUMBER(5,4)"),
            ("last_accessed_at", "TIMESTAMP"),
            ("access_count", "NUMBER(10) DEFAULT 0"),
            ("retention_state", "VARCHAR2(32) DEFAULT 'active'"),
            ("retention_meta", "CLOB CHECK (retention_meta IS JSON)"),
        ],
        MemoryType.CONVERSATION_MEMORY: [
            ("memory_id", "VARCHAR2(255)"),
            ("thread_id", "VARCHAR2(255)"),
            ("role", "VARCHAR2(50)"),
            ("content", "CLOB"),
            ("timestamp", f"TIMESTAMP DEFAULT {UTC_NOW_SQL}"),
            ("summary_id", "VARCHAR2(255)"),
            ("importance", "NUMBER(5,4)"),
            ("last_accessed_at", "TIMESTAMP"),
            ("access_count", "NUMBER(10) DEFAULT 0"),
            ("retention_state", "VARCHAR2(32) DEFAULT 'active'"),
            ("retention_meta", "CLOB CHECK (retention_meta IS JSON)"),
        ],
        MemoryType.KNOWLEDGE_BASE: [
            ("memory_id", "VARCHAR2(255)"),
            ("content", "CLOB"),
            ("memory_type", "VARCHAR2(50)"),
            ("importance", "NUMBER(3,2)"),
            ("last_accessed", "TIMESTAMP"),
            ("access_count", "NUMBER(10) DEFAULT 0"),
            ("knowledge_base_id", "VARCHAR2(64)"),
            ("namespace", "VARCHAR2(255)"),
            ("chunk_index", "NUMBER(10) DEFAULT 0"),
            ("chunk_count", "NUMBER(10) DEFAULT 1"),
            ("chunking_strategy", "VARCHAR2(32)"),
            ("source_id", "VARCHAR2(512)"),
            ("parent_source_id", "VARCHAR2(512)"),
            ("linked_source_ids", "CLOB"),
            ("metadata", "CLOB"),
            # importance / access_count already exist on knowledge_base.
            ("last_accessed_at", "TIMESTAMP"),
            ("retention_state", "VARCHAR2(32) DEFAULT 'active'"),
            ("retention_meta", "CLOB CHECK (retention_meta IS JSON)"),
            ("status", "VARCHAR2(32)"),
            ("superseded_by", "VARCHAR2(255)"),
            ("superseded_at", "TIMESTAMP"),
        ],
        MemoryType.SHORT_TERM_MEMORY: [
            ("memory_id", "VARCHAR2(255)"),
            ("content", "CLOB"),
            ("memory_type", "VARCHAR2(50)"),
            ("ttl", "NUMBER(10)"),
            ("expires_at", "TIMESTAMP"),
            ("metadata", "CLOB"),
        ],
        MemoryType.PERSONAS: [
            ("persona_id", "VARCHAR2(255)"),
            ("role_type", "VARCHAR2(600 CHAR)"),
            ("background", "CLOB"),
            ("traits", "CLOB"),
            ("expertise", "CLOB"),
            ("goals", "CLOB"),
            ("version", "NUMBER(10) DEFAULT 1"),
            ("evolution_history", "CLOB CHECK (evolution_history IS JSON)"),
            ("guardrails", "CLOB CHECK (guardrails IS JSON)"),
            ("standing_rules", "CLOB CHECK (standing_rules IS JSON)"),
        ],
        MemoryType.TOOLBOX: [
            ("tool_id", "VARCHAR2(255)"),
            ("description", "CLOB"),
            ("signature", "VARCHAR2(4000)"),
            ("docstring", "CLOB"),
            ("tool_type", "VARCHAR2(50)"),
            ("parameters", "CLOB"),
            ("input_schema", "CLOB"),
            ("tool_policy", "CLOB"),
            ("aliases", "CLOB"),
            ("deprecated_arguments", "CLOB"),
            ("queries", "CLOB"),
            ("import_reference", "VARCHAR2(1000)"),
            ("user_id", "VARCHAR2(255)"),
            ("origin", "VARCHAR2(20)"),
        ],
        MemoryType.SKILLBOX: [
            ("skill_id", "VARCHAR2(255)"),
            ("description", "CLOB"),
            ("content", "CLOB"),
            ("preconditions", "CLOB"),
            ("tools_used", "CLOB"),
            ("queries", "CLOB"),
            ("user_id", "VARCHAR2(255)"),
            ("source_canonical_hash", "VARCHAR2(255)"),
            ("source_workflow_ids", "CLOB"),
            ("exemplar_workflow_id", "VARCHAR2(255)"),
            ("status", "VARCHAR2(50)"),
            ("injection_role", "VARCHAR2(20) DEFAULT 'user' NOT NULL"),
            ("version", "NUMBER(10) DEFAULT 1"),
            ("promoted_at", "TIMESTAMP"),
            ("demoted_at", "TIMESTAMP"),
            ("demotion_reason", "CLOB"),
            ("baseline", "CLOB"),
            ("stats", "CLOB"),
        ],
        MemoryType.WORKFLOW_MEMORY: [
            ("workflow_id", "VARCHAR2(255)"),
            ("description", "CLOB"),
            ("steps", "CLOB"),
            ("current_step", "VARCHAR2(255)"),
            ("status", "VARCHAR2(50)"),
            ("outcome", "CLOB"),
            ("user_id", "VARCHAR2(255)"),
            ("user_query", "CLOB"),
            ("canonical_hash", "VARCHAR2(255)"),
            ("canonical_signature", "CLOB"),
            ("step_count", "NUMBER(10)"),
            ("promoted_skill_id", "VARCHAR2(255)"),
            ("skills_activated", "CLOB"),
            ("shadow_evaluations", "CLOB CHECK (shadow_evaluations IS JSON)"),
            ("outcome_verified", "NUMBER(1) DEFAULT 0"),
            ("skills_held_out", "CLOB CHECK (skills_held_out IS JSON)"),
            ("origin_thread_id", "VARCHAR2(255)"),
            ("importance", "NUMBER(5,4)"),
            ("last_accessed_at", "TIMESTAMP"),
            ("access_count", "NUMBER(10) DEFAULT 0"),
            ("retention_state", "VARCHAR2(32) DEFAULT 'active'"),
            ("retention_meta", "CLOB CHECK (retention_meta IS JSON)"),
        ],
        MemoryType.SHARED_MEMORY: [
            ("content", "CLOB"),
            ("memory_type", "VARCHAR2(50)"),
            ("scope", "VARCHAR2(50)"),
            ("owner_agent_id", "VARCHAR2(255)"),
            ("access_list", "CLOB"),
        ],
        MemoryType.SUMMARIES: [
            ("summary_id", "VARCHAR2(255)"),
            ("content", "CLOB"),
            ("source_message_ids", "CLOB"),
            ("summary_type", "VARCHAR2(50)"),
            ("period_start", "NUMBER"),
            ("period_end", "NUMBER"),
            ("memory_units_count", "NUMBER(10) DEFAULT 0"),
            ("thread_id", "VARCHAR2(255)"),
            ("importance", "NUMBER(5,4)"),
            ("last_accessed_at", "TIMESTAMP"),
            ("access_count", "NUMBER(10) DEFAULT 0"),
            ("retention_state", "VARCHAR2(32) DEFAULT 'active'"),
            ("retention_meta", "CLOB CHECK (retention_meta IS JSON)"),
        ],
        MemoryType.SEMANTIC_CACHE: [
            ("memory_id", "VARCHAR2(255)"),
            ("session_id", "VARCHAR2(255)"),
            ("user_id", "VARCHAR2(255)"),
            ("metadata", "CLOB"),
            ("last_accessed", "TIMESTAMP"),
        ],
        MemoryType.TOOL_LOG: [
            ("tool_log_id", "VARCHAR2(255)"),
            ("tool_name", "VARCHAR2(255)"),
            ("arguments", "CLOB"),
            ("result", "CLOB"),
            ("success", "NUMBER(1) DEFAULT 1"),
            ("error", "CLOB"),
            ("outcome", "VARCHAR2(32) DEFAULT 'success'"),
            ("outcome_details", "CLOB"),
            ("timestamp", f"TIMESTAMP DEFAULT {UTC_NOW_SQL}"),
            ("tool_call_id", "VARCHAR2(255)"),
            ("thread_id", "VARCHAR2(255)"),
        ],
        MemoryType.PROSPECTS: [
            ("prospect_id", "VARCHAR2(255)"),
            ("record_type", "VARCHAR2(64) DEFAULT 'prospect'"),
            ("agent_id", "VARCHAR2(255)"),
            ("memory_id", "VARCHAR2(255)"),
            ("thread_id", "VARCHAR2(255)"),
            ("user_id", "VARCHAR2(255)"),
            ("status", "VARCHAR2(32) DEFAULT 'proposed'"),
            ("outcome", "VARCHAR2(64)"),
            ("decision", "VARCHAR2(64)"),
            ("predicted_situation", "CLOB"),
            ("title", "VARCHAR2(512)"),
            ("message", "CLOB"),
            ("seed", "CLOB"),
            ("proposed_action", "CLOB"),
            ("source_memory_ids", "CLOB"),
            ("confidence", "NUMBER(5,4)"),
            ("score", "NUMBER(7,4)"),
            ("risk_tier", "NUMBER(2) DEFAULT 1"),
            ("dedup_key", "VARCHAR2(255)"),
            ("proposal_id", "VARCHAR2(255)"),
            ("external", "NUMBER(1) DEFAULT 0"),
            ("metadata", "CLOB"),
            ("expires_at", "TIMESTAMP"),
        ],
    }

    def _load_schema_catalog(self, cursor: Any) -> Dict[str, Any]:
        """Read the configured schema's tables, columns and indexes once.

        Returns ``{"columns": {TABLE: {COLUMN, ...}}, "indexes": {INDEX, ...},
        "indexed_columns": {(TABLE, COLUMN), ...}, "timestamp_defaults":
        {(TABLE, COLUMN): default}}`` (names upper-cased), where
        ``indexed_columns`` lists the leading column of every single-column
        index and ``timestamp_defaults`` the default of every plain TIMESTAMP
        column that has one. Startup DDL consults this instead of probing the
        dictionary per column and per index.
        """
        owner = self._schema_owner()
        columns: Dict[str, set] = {}
        timestamp_defaults: Dict[tuple, str] = {}
        cursor.execute(
            """
            SELECT table_name, column_name, data_type, data_default
            FROM all_tab_columns
            WHERE owner = :owner
            """,
            {"owner": owner},
        )
        for row in cursor.fetchall():
            table_name, column_name = str(row[0]).upper(), str(row[1]).upper()
            columns.setdefault(table_name, set()).add(column_name)
            data_type, default = (tuple(row[2:4]) + (None, None))[:2]
            default = self._read_lob_value(default)
            if (
                isinstance(default, str)
                and str(data_type or "").upper().startswith("TIMESTAMP")
                and "TIME ZONE" not in str(data_type).upper()
            ):
                timestamp_defaults[(table_name, column_name)] = default

        indexes: set = set()
        per_index: Dict[tuple, List[str]] = {}
        cursor.execute(
            """
            SELECT index_name, table_name, column_name
            FROM all_ind_columns
            WHERE index_owner = :owner
            ORDER BY index_name, column_position
            """,
            {"owner": owner},
        )
        for index_name, table_name, column_name in cursor.fetchall():
            index_key = str(index_name).upper()
            indexes.add(index_key)
            per_index.setdefault((index_key, str(table_name).upper()), []).append(
                str(column_name).upper()
            )
        indexed_columns = {
            (table_name, index_columns[0])
            for (_index_name, table_name), index_columns in per_index.items()
            if len(index_columns) == 1
        }
        return {
            "columns": columns,
            "indexes": indexes,
            "indexed_columns": indexed_columns,
            "timestamp_defaults": timestamp_defaults,
        }

    #: A persona's role is free text ("Night-shift harbour pilot who trains
    #: the junior pilots"), not one of a few short role names.
    _PERSONA_ROLE_CHARS = 600

    def _widen_persona_role(self, cursor, conn) -> None:
        """Make ``personas.role_type`` wide enough for a role written as a
        sentence. The column was created 50 bytes wide, and a longer role
        failed the whole agent save with ORA-12899. Adding missing columns
        never widens one that exists, so this does."""
        try:
            cursor.execute(
                """
                SELECT char_length, char_used
                FROM all_tab_columns
                WHERE owner = :owner
                  AND table_name = 'PERSONAS'
                  AND column_name = 'ROLE_TYPE'
                """,
                {"owner": self._schema_owner()},
            )
            row = cursor.fetchone()
            if not row:
                return
            wide_enough = (
                int(row[0] or 0) >= self._PERSONA_ROLE_CHARS and str(row[1]) == "C"
            )
            if wide_enough:
                return
            cursor.execute(
                f"ALTER TABLE {self._get_table_name(MemoryType.PERSONAS)} "
                f"MODIFY (role_type VARCHAR2({self._PERSONA_ROLE_CHARS} CHAR))"
            )
            conn.commit()
            logger.info(
                "Migrated personas: role_type widened to %s characters",
                self._PERSONA_ROLE_CHARS,
            )
        except Exception as exc:
            conn.rollback()
            logger.warning(
                "Could not widen personas.role_type (run migrations/"
                "016_persona_role_length.sql): %s",
                exc,
            )

    def _migrate_table_schemas(self, catalog: Optional[Dict[str, Any]] = None) -> None:
        """Add any missing columns to existing tables.

        Tables originally created with the generic schema (id, data,
        embedding, …) lack the specific columns that vector search and
        store methods expect.  This method inspects the schema once at
        startup (``catalog``) and issues ALTER TABLE ADD only for columns
        that are actually missing.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if catalog is None:
                catalog = self._load_schema_catalog(cursor)
            table_columns: Dict[str, set] = catalog["columns"]

            for memory_type, columns in self._REQUIRED_COLUMNS.items():
                table_bare = memory_type.value  # e.g. "entity_memory"
                table_full = self._get_table_name(memory_type)

                # Only migrate tables that already exist.
                existing = table_columns.get(table_bare.upper())
                if existing is None:
                    continue

                for col_name, col_type in columns:
                    if col_name.upper() in existing:
                        continue
                    try:
                        cursor.execute(
                            f"ALTER TABLE {table_full} ADD ({col_name} {col_type})"
                        )
                        conn.commit()
                        existing.add(col_name.upper())
                        logger.info(
                            "Migrated %s: added column %s", table_bare, col_name
                        )
                    except Exception as exc:
                        conn.rollback()
                        # ORA-01430 = column already exists (race / concurrent start)
                        if "ORA-01430" in str(exc):
                            existing.add(col_name.upper())
                        else:
                            logger.warning(
                                "Could not add column %s to %s: %s",
                                col_name,
                                table_bare,
                                exc,
                            )

            if "ROLE_TYPE" in (
                table_columns.get(MemoryType.PERSONAS.value.upper()) or ()
            ):
                self._widen_persona_role(cursor, conn)

            # Canonicalize legacy summary source IDs after both columns exist.
            summary_columns = table_columns.get(MemoryType.SUMMARIES.value.upper())
            if summary_columns and {"SOURCE_MESSAGE_IDS", "ORIGINAL_MEMORY_IDS"} <= (
                summary_columns
            ):
                try:
                    cursor.execute(
                        f"""
                        UPDATE {self._get_table_name(MemoryType.SUMMARIES)}
                        SET source_message_ids = original_memory_ids
                        WHERE source_message_ids IS NULL
                          AND original_memory_ids IS NOT NULL
                        """
                    )
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    logger.debug("Legacy summary source-ID migration skipped: %s", exc)

            # A normalized link table gives summary expansion a durable,
            # ordered relationship while source_message_ids remains a portable
            # document projection for non-relational providers.
            if "SUMMARY_MESSAGE_LINKS" not in table_columns:
                try:
                    cursor.execute(
                        f"""
                        CREATE TABLE {self._qualified_table("summary_message_links")} (
                            summary_id VARCHAR2(255) NOT NULL,
                            message_id RAW(16) NOT NULL,
                            position NUMBER(10) NOT NULL,
                            created_at TIMESTAMP DEFAULT {UTC_NOW_SQL},
                            PRIMARY KEY (summary_id, message_id),
                            CONSTRAINT fk_summary_link_summary FOREIGN KEY (summary_id)
                                REFERENCES {self._get_table_name(MemoryType.SUMMARIES)}(summary_id)
                                ON DELETE CASCADE,
                            CONSTRAINT fk_summary_link_message FOREIGN KEY (message_id)
                                REFERENCES {self._get_table_name(MemoryType.CONVERSATION_MEMORY)}(id)
                                ON DELETE CASCADE
                        )
                        """
                    )
                    conn.commit()
                    table_columns["SUMMARY_MESSAGE_LINKS"] = {
                        "SUMMARY_ID",
                        "MESSAGE_ID",
                        "POSITION",
                        "CREATED_AT",
                    }
                except Exception as exc:
                    conn.rollback()
                    if "ORA-00955" not in str(exc):
                        logger.warning("Could not create summary link table: %s", exc)

            # Add the exact-scope indexes after additive column migration so
            # upgraded installations get the same query plan as fresh schemas.
            for index_name, memory_type, columns in (
                (
                    "idx_summaries_memory_thread",
                    MemoryType.SUMMARIES,
                    ("memory_id", "thread_id"),
                ),
                ("idx_kb_namespace", MemoryType.KNOWLEDGE_BASE, ("namespace",)),
            ):
                self._create_index_if_missing(
                    cursor, conn, catalog, index_name, memory_type, columns
                )

            self._ensure_utc_timestamp_defaults(cursor, conn, catalog)

            # Later ``_memory_type_has_column`` calls can be served from memory.
            for table_key, column_names in table_columns.items():
                self._table_columns_cache[table_key] = set(column_names)

    # Tables MemoRizz creates; only their timestamp defaults are rewritten.
    _UTC_DEFAULT_TABLES = frozenset(
        {memory_type.value.upper() for memory_type in MemoryType}
        | {
            "AGENT_LLM_CONFIGS",
            "AGENT_MEMORIES",
            "AGENT_KNOWLEDGE_BASES",
            "AGENT_DELEGATES",
            "SUMMARY_MESSAGE_LINKS",
            "AUTOMATION_JOBS",
            "AUTOMATION_RUNS",
            "AUTOMATION_DELIVERIES",
        }
    )
    _LOCAL_CLOCK_DEFAULT = re.compile(
        r"\s*(CURRENT_TIMESTAMP|LOCALTIMESTAMP|SYSTIMESTAMP)\s*(\(\s*\d*\s*\))?\s*",
        re.IGNORECASE,
    )

    def _ensure_utc_timestamp_defaults(self, cursor, conn, catalog) -> None:
        """Point every plain TIMESTAMP default of MemoRizz's tables at UTC.

        Schemas created before the UTC convention default ``created_at``,
        ``updated_at`` and ``timestamp`` to ``CURRENT_TIMESTAMP`` (the
        session's local time). A default only affects later inserts, so this
        runs at startup from the catalog (``timestamp_defaults``), issuing DDL
        only for columns that still need it; migration 012 does the same out
        of band. Existing values are converted by migration 013, which is
        never run automatically.
        """
        for (table_name, column_name), default in sorted(
            (catalog.get("timestamp_defaults") or {}).items()
        ):
            if (
                table_name not in self._UTC_DEFAULT_TABLES
                or not _IDENTIFIER_RE.match(column_name)
                or not self._LOCAL_CLOCK_DEFAULT.fullmatch(default)
            ):
                continue
            try:
                cursor.execute(
                    f"ALTER TABLE {self._qualified_table(table_name.lower())} "
                    f"MODIFY ({column_name.lower()} DEFAULT {UTC_NOW_SQL})"
                )
                conn.commit()
                catalog["timestamp_defaults"][(table_name, column_name)] = UTC_NOW_SQL
            except Exception as exc:
                conn.rollback()
                logger.warning(
                    "Could not default %s.%s to UTC (run migrations/"
                    "012_utc_timestamp_defaults.sql): %s",
                    table_name,
                    column_name,
                    exc,
                )

    def _create_index_if_missing(
        self,
        cursor,
        conn,
        catalog: Dict[str, Any],
        index_name: str,
        memory_type: MemoryType,
        columns: tuple,
    ) -> None:
        """``CREATE INDEX`` in its own transaction unless the catalog already
        shows it (by name, or a single-column index on the same column) or
        the table lacks one of ``columns``; records the new index in
        ``catalog`` so later callers see it without another dictionary read.
        """
        index_key = index_name.upper()
        table_key = memory_type.value.upper()
        existing = catalog["columns"].get(table_key) or set()
        if index_key in catalog["indexes"]:
            return
        if any(column.upper() not in existing for column in columns):
            return
        if len(columns) == 1 and (
            (table_key, columns[0].upper()) in catalog["indexed_columns"]
        ):
            return
        try:
            cursor.execute(
                f"CREATE INDEX {index_name} "
                f"ON {self._get_table_name(memory_type)} ({', '.join(columns)})"
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            if not any(code in str(exc) for code in ("ORA-00955", "ORA-01408")):
                logger.warning("Could not create index %s: %s", index_name, exc)
            return
        catalog["indexes"].add(index_key)
        if len(columns) == 1:
            catalog["indexed_columns"].add((table_key, columns[0].upper()))

    def _create_standard_indexes(
        self, cursor, conn, catalog: Optional[Dict[str, Any]] = None
    ):
        """Create standard B-tree indexes on commonly queried fields.

        Only issues ``CREATE INDEX`` for a column that exists and is not
        already covered by a single-column index (the schema file creates
        most of them under its own names).
        """
        if catalog is None:
            catalog = self._load_schema_catalog(cursor)
        for memory_type in MemoryType:
            for column in ("name", "memory_id", "agent_id", "created_at"):
                self._create_index_if_missing(
                    cursor,
                    conn,
                    catalog,
                    f"idx_{memory_type.value}_{column}",
                    memory_type,
                    (column,),
                )

    def _create_vector_indexes_for_memory_stores(
        self, memory_types: Optional[List[MemoryType]] = None
    ) -> None:
        """Create vector indexes selected by the configured policy."""
        for memory_type in memory_types or list(MemoryType):
            try:
                self._ensure_vector_index(memory_type)
            except Exception as e:
                self._emit_vector_index_diagnostic(e)

    def _emit_vector_index_diagnostic(self, error: Exception) -> None:
        if self._vector_index_diagnostic_emitted:
            logger.debug("Additional Oracle vector-index failure: %s", error)
            return
        self._vector_index_diagnostic_emitted = True
        logger.warning(
            "Oracle vector indexes are unavailable; MemoRizz will use exact "
            "VECTOR_DISTANCE search. Check VECTOR_MEMORY_SIZE and privileges "
            "with provider.preflight(). First error: %s",
            error,
        )

    def _ensure_vector_index(self, memory_type: MemoryType):
        """Ensure vector index exists for a memory type."""
        index_name = self.VECTOR_INDEX_NAME_OVERRIDES.get(
            memory_type, f"idx_{memory_type.value}_vec"
        )
        index_key = index_name

        if index_key in self._vector_indexes_created:
            return
        if getattr(getattr(self, "config", None), "read_only", False):
            # Exact VECTOR_DISTANCE search needs no index.
            self._vector_indexes_created.add(index_key)
            return

        with self._get_connection() as conn:
            cursor = conn.cursor()

            if not self._table_has_column(cursor, memory_type.value, "embedding"):
                logger.debug(
                    "Skipping vector index %s: %s has no embedding column",
                    index_name,
                    memory_type.value,
                )
                self._vector_indexes_created.add(index_key)
                return

            table_name = self._get_table_name(memory_type)

            # Check if index exists
            cursor.execute(
                """
                SELECT COUNT(*) FROM all_indexes
                WHERE owner = :owner
                  AND index_name = UPPER(:index_name)
                """,
                {"owner": self._schema_owner(), "index_name": index_name},
            )
            exists = cursor.fetchone()[0] > 0
            if not exists:
                try:
                    cursor.execute(
                        """
                        SELECT COUNT(*)
                        FROM all_ind_columns
                        WHERE table_owner = UPPER(:owner_name)
                          AND table_name = UPPER(:table_name)
                          AND column_name = 'EMBEDDING'
                        """,
                        {
                            "owner_name": self.config.schema,
                            "table_name": memory_type.value,
                        },
                    )
                    exists = cursor.fetchone()[0] > 0
                except Exception:
                    cursor.execute(
                        """
                        SELECT COUNT(*)
                        FROM user_ind_columns
                        WHERE table_name = UPPER(:table_name)
                          AND column_name = 'EMBEDDING'
                        """,
                        {"table_name": memory_type.value},
                    )
                    exists = cursor.fetchone()[0] > 0

            if not exists:
                try:
                    # Create vector index
                    # Oracle 23ai+ supports HNSW and IVF indexes
                    cursor.execute(
                        f"""
                        CREATE VECTOR INDEX {index_name}
                        ON {table_name} (embedding)
                        ORGANIZATION INMEMORY NEIGHBOR GRAPH
                        DISTANCE COSINE
                        WITH TARGET ACCURACY 95
                        """
                    )
                    conn.commit()
                    logger.info(f"Created vector index: {index_name}")
                    self._vector_indexes_created.add(index_key)
                except Exception as e:
                    error_str = str(e)
                    if "ORA-01408" in error_str:
                        logger.info(
                            f"Vector index already exists on {memory_type.value}.embedding"
                        )
                        self._vector_indexes_created.add(index_key)
                    else:
                        self._vector_indexes_unavailable.add(index_key)
                        self._vector_indexes_created.add(index_key)
                        self._emit_vector_index_diagnostic(e)
                    conn.rollback()
            else:
                self._vector_indexes_created.add(index_key)

    def _doc_to_dict(
        self, doc_data: str, include_embedding: bool = False
    ) -> Dict[str, Any]:
        """Convert JSON document to dictionary."""
        if not doc_data:
            return {}
        result = json.loads(doc_data)
        if not include_embedding and "embedding" in result:
            del result["embedding"]
        return result

    def _ensure_json_text(self, payload: Any) -> Optional[str]:
        """Convert payloads to JSON strings for storage in ``IS JSON`` columns.

        Notes:
        - If payload is already a JSON string, it is returned as-is.
        - If payload is a non-JSON string (e.g. ``success``), it is JSON-encoded
          as a string (e.g. ``\"success\"``) so it passes ``IS JSON`` checks.
        """
        if payload is None:
            return None
        if isinstance(payload, str):
            text = payload.strip()
            if not text:
                return None
            try:
                json.loads(text)
                return text
            except Exception:
                return json.dumps(text)
        # Sanitize payload to handle JsonId objects before JSON serialization
        sanitized = self._sanitize_for_json(payload)
        return json.dumps(sanitized)

    @staticmethod
    def _sanitize_for_json(value: Any) -> Any:
        """Recursively convert objects into JSON-serializable structures, handling JsonId objects."""
        from datetime import datetime

        if isinstance(value, datetime):
            return value.isoformat()
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        # Handle oracledb JsonId objects
        # Check both by isinstance and by type name for robustness
        try:
            from oracledb import JsonId

            if isinstance(value, JsonId):
                return str(value)
        except (ImportError, AttributeError):
            pass

        # Also check by type name in case isinstance fails
        type_str = str(type(value))
        class_name = getattr(value, "__class__", None)
        class_name_str = str(class_name) if class_name else ""
        if "JsonId" in type_str or "JsonId" in class_name_str:
            try:
                return str(value)
            except Exception:
                pass

        if hasattr(value, "as_json"):
            try:
                result = value.as_json()
                if isinstance(result, str):
                    return json.loads(result)
                return result
            except Exception:
                pass

        if hasattr(value, "as_dict"):
            return OracleProvider._sanitize_for_json(value.as_dict())

        if hasattr(value, "value"):
            return OracleProvider._sanitize_for_json(value.value)

        if isinstance(value, dict):
            return {k: OracleProvider._sanitize_for_json(v) for k, v in value.items()}

        if isinstance(value, list):
            return [OracleProvider._sanitize_for_json(item) for item in value]

        # For bytes, try to convert to UUID string if it's 16 bytes
        if isinstance(value, bytes) and len(value) == 16:
            try:
                return str(uuid.UUID(bytes=value))
            except (ValueError, TypeError):
                pass

        return str(value)

    def _deserialize_json_field(self, value: Any):
        """Convert Oracle LOB/string JSON fields to Python objects."""
        if value is None:
            return None
        if hasattr(value, "as_json"):
            try:
                text = value.as_json()
                return json.loads(text) if isinstance(text, str) else text
            except Exception:
                try:
                    return value.as_json()
                except Exception:
                    pass
        if hasattr(value, "as_dict"):
            try:
                return value.as_dict()
            except Exception:
                return None
        if hasattr(value, "value"):
            try:
                return self._deserialize_json_field(value.value)
            except Exception:
                return value.value
        if hasattr(value, "read"):
            value = value.read()
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    @staticmethod
    def _read_lob_value(value: Any) -> Any:
        """Read Oracle LOB values into plain Python types."""
        if value is None:
            return None
        if hasattr(value, "read"):
            value = value.read()
        if isinstance(value, bytes):
            try:
                return value.decode("utf-8")
            except Exception:
                return value
        return value

    def _generic_row_to_dict(
        self,
        cursor: Any,
        row: tuple,
        memory_store_type: MemoryType,
        include_embedding: bool,
    ) -> Dict[str, Any]:
        """Map a ``SELECT *`` row onto a dict, reading LOB locators as text.

        Used by the paths without a registry projection (``retrieve_by_name``
        and the generic ``_retrieve_by_filter`` branch); without it CLOB
        columns came back as ``oracledb.LOB`` handles.
        """
        columns = [desc[0].lower() for desc in cursor.description]
        doc = {
            # LOBs as text; TIMESTAMP columns hold UTC (aware datetimes).
            column: (
                self._read_lob_value(value)
                if hasattr(value, "read")
                else utc_read(value)
            )
            for column, value in zip(columns, row)
            if column not in SHADOW_COLUMNS  # staged/previous vectors of a swap
        }
        if memory_store_type == MemoryType.ENTITY_MEMORY:
            for key in ("attributes", "relations", "metadata"):
                doc[key] = self._deserialize_json_field(doc.get(key))
        if not include_embedding:
            doc.pop("embedding", None)
        return doc

    def _apply_row_fields(
        self, fields: tuple, row: tuple, include_embedding: bool = True
    ) -> Dict[str, Any]:
        """Map a positional row onto a dict as described by a field spec.

        This is the single row→dict interpreter behind ``retrieve_by_id``,
        ``_list_all_from_table``, ``_vector_search`` and the agent-tool
        lookups (see the registry at module level for the kind semantics).
        ``include_embedding`` only affects ``vector_opt*`` fields.
        """
        doc: Dict[str, Any] = {}
        spread: List[Dict[str, Any]] = []
        for value, field in zip(row, fields):
            for key, kind, default in field.emits:
                if kind == "plain":
                    doc[key] = value
                elif kind == "plain_or":
                    doc[key] = value if value else default
                elif kind == "lob":
                    doc[key] = self._read_lob_value(value)
                elif kind == "lob_or":
                    doc[key] = self._read_lob_value(value) or default
                elif kind == "json":
                    parsed = self._deserialize_json_field(value)
                    if default is not None and not parsed:
                        parsed = default()
                    doc[key] = parsed
                elif kind == "json_pre":
                    doc[key] = (
                        self._deserialize_json_field(value) if value else default()
                    )
                elif kind == "json_opt":
                    parsed = self._deserialize_json_field(value)
                    if parsed:
                        doc[key] = parsed
                elif kind == "json_flatten":
                    # Audit-trail blob (retention_meta): its keys become row
                    # keys so callers read ``suppressed_by`` etc. directly.
                    parsed = self._deserialize_json_field(value)
                    if isinstance(parsed, dict):
                        for meta_key, meta_value in parsed.items():
                            doc.setdefault(meta_key, meta_value)
                elif kind == "json_spread":
                    parsed = self._deserialize_json_field(value)
                    if not isinstance(parsed, dict):
                        parsed = default() if default is not None else None
                    doc[key] = parsed
                    if parsed:
                        spread.append(parsed)
                elif kind == "ts":
                    doc[key] = utc_iso(value) if value else None
                elif kind == "ts_attr":
                    doc[key] = utc_iso(value)
                elif kind == "ts_str":
                    moment = utc_iso(value)
                    doc[key] = (
                        str(moment)
                        if moment and not isinstance(moment, str)
                        else moment
                    )
                elif kind == "ts_str_nn":
                    moment = utc_iso(value)
                    doc[key] = str(moment) if moment is not None else None
                elif kind == "ts_opt":
                    if value:
                        doc[key] = str(utc_iso(value))
                elif kind == "ts_dt":
                    doc[key] = utc_read(value)
                elif kind == "epoch":
                    doc[key] = utc_epoch(value)
                elif kind == "uuid":
                    doc[key] = str(uuid.UUID(bytes=value)) if value else None
                elif kind == "int":
                    doc[key] = int(value) if value is not None else default
                elif kind == "float":
                    doc[key] = float(value) if value is not None else default
                elif kind == "bool":
                    doc[key] = bool(value) if value is not None else default
                elif kind == "score":
                    doc[key] = float(value)
                elif kind == "epoch_now":
                    moment = utc_epoch(value)
                    doc[key] = moment if moment is not None else time.time()
                elif kind == "vector":
                    doc[key] = list(value) if value is not None else None
                elif kind == "vector_or_empty":
                    doc[key] = list(value) if value is not None else []
                elif kind == "vector_opt":
                    if include_embedding and value is not None:
                        doc[key] = list(value)
                elif kind == "vector_opt_raw":
                    if include_embedding and value is not None:
                        doc[key] = value
                else:  # pragma: no cover - registry authoring error
                    raise ValueError(f"Unknown field kind: {kind}")
        for extras in spread:
            for extra_key, extra_value in extras.items():
                if doc.get(extra_key) is None:
                    doc[extra_key] = extra_value
        return doc

    def _knowledge_base_chunk_fields(self) -> tuple:
        """Chunking-metadata fields for knowledge_base projections.

        Gracefully returns NULL projections when migration 002 hasn't run,
        so pre-migration schemas keep a stable tuple shape.
        """
        has_chunking = all(
            self._memory_type_has_column(MemoryType.KNOWLEDGE_BASE, col)
            for col in _KB_CHUNK_COLUMNS
        )
        if has_chunking:
            return tuple(_c(col) for col in _KB_CHUNK_COLUMNS)
        return tuple(_c("NULL", key=col) for col in _KB_CHUNK_COLUMNS)

    def _optional_fields(self, memory_type: MemoryType) -> tuple:
        """``_OPTIONAL_FIELDS`` projections for one table.

        Each column is projected as NULL until the additive startup
        migration has added it, so tuple shapes stay stable mid-upgrade.
        """
        return tuple(
            field
            if self._memory_type_has_column(memory_type, field.col)
            else _Field("NULL", field.emits)
            for field in _OPTIONAL_FIELDS.get(memory_type, ())
        )

    def _tool_select_list(self, fields: tuple) -> str:
        """The select list of an agent's tool rows. ``origin`` is read as
        NULL until the column exists (migration 018), so a schema this
        process may not alter, such as a read-only console's, still loads
        its agents."""
        if not self._memory_type_has_column(MemoryType.TOOLBOX, "origin"):
            fields = tuple(
                _Field("NULL", field.emits) if field.col == "origin" else field
                for field in fields
            )
        return _select_list(fields)

    def _extended_fields(self, memory_type: MemoryType, fields: tuple) -> tuple:
        """``fields`` plus every column later migrations added to the table
        (chunking, optional and forgetting fields), NULL-projected until the
        column exists. Every registry read path projects through this."""
        if memory_type == MemoryType.KNOWLEDGE_BASE:
            fields = fields + self._knowledge_base_chunk_fields()
        return (
            fields
            + self._retention_fields(memory_type)
            + self._optional_fields(memory_type)
        )

    def _retention_fields(self, memory_type: MemoryType) -> tuple:
        """Forgetting-field projections for one of the primary record types.

        Returns NULL projections until the additive startup migration has
        added the columns, so tuple shapes stay stable mid-upgrade.
        """
        if memory_type not in _RETENTION_TYPES:
            return ()
        fields = _RETENTION_FIELDS
        if memory_type == MemoryType.KNOWLEDGE_BASE:
            # knowledge_base already projects importance / access_count.
            fields = tuple(
                field
                for field in fields
                if field.col not in ("importance", "access_count")
            )
        if self._memory_type_has_column(memory_type, "retention_meta"):
            return fields
        return tuple(
            _Field(
                "NULL", tuple((key, kind, default) for key, kind, default in f.emits)
            )
            for f in fields
        )

    def _conversation_scope_fields(self, memory_type: MemoryType) -> tuple:
        """Conversation columns that only exist once their migration has run
        (``user_id``/``summary_id``) plus the forgetting fields."""
        fields = tuple(
            _c(column)
            for column in _CONVERSATION_SCOPE_COLUMNS
            if self._memory_type_has_column(memory_type, column)
        )
        return fields + self._retention_fields(memory_type)

    def _coerce_retention_value(self, column: str, value: Any) -> Any:
        """Bind value for one forgetting column."""
        if column == "importance":
            from ...memagent.utils.importance import clamp_importance

            return clamp_importance(value)
        if column == "last_accessed_at":
            return self._coerce_utc_timestamp_bind(value)
        if column == "access_count":
            try:
                return max(0, int(value or 0))
            except (TypeError, ValueError):
                return 0
        if column == "retention_state":
            text = str(value).strip().lower() if value is not None else ""
            return text or None
        if column == "retention_meta":
            return self._ensure_json_text(value or {})
        return value

    def _retention_bind_values(
        self, data: Dict[str, Any], *, exclude: tuple = ()
    ) -> Dict[str, Any]:
        """Column binds for the forgetting fields a store payload carries.

        Only keys present in ``data`` are bound (column defaults apply to the
        rest); the suppression keys are folded into one ``retention_meta``
        JSON document.
        """
        values: Dict[str, Any] = {}
        for column in (
            "importance",
            "last_accessed_at",
            "access_count",
            "retention_state",
        ):
            if column in data and column not in exclude:
                values[column] = self._coerce_retention_value(column, data[column])
        meta: Dict[str, Any] = {}
        raw_meta = data.get("retention_meta")
        if isinstance(raw_meta, dict):
            meta.update(raw_meta)
        for key in _RETENTION_META_KEYS:
            if key in data:
                meta[key] = data[key]
        if meta and "retention_meta" not in exclude:
            values["retention_meta"] = json.dumps(
                self._sanitize_for_json(meta), default=str
            )
        return values

    def _existing_retention_binds(
        self, memory_type: MemoryType, data: Dict[str, Any], *, exclude: tuple = ()
    ) -> Dict[str, Any]:
        """``_retention_bind_values`` restricted to columns the table has."""
        return {
            column: value
            for column, value in self._retention_bind_values(
                data, exclude=exclude
            ).items()
            if self._memory_type_has_column(memory_type, column)
        }

    @staticmethod
    def _prepare_vector_value(embedding: Any) -> Any:
        """Normalize embedding values for VECTOR bindings."""
        if embedding is None:
            return None
        if isinstance(embedding, array.array):
            return embedding
        if isinstance(embedding, list):
            return array.array("f", embedding)
        return embedding

    @staticmethod
    def _normalize_raw_uuid(value: Any) -> bytes:
        """Normalize UUID-like values into RAW(16) bytes for Oracle tables."""
        if isinstance(value, uuid.UUID):
            return value.bytes

        if isinstance(value, (bytes, bytearray, memoryview)):
            raw_value = bytes(value)
            if len(raw_value) == 16:
                return raw_value
            try:
                return uuid.UUID(raw_value.decode("utf-8")).bytes
            except Exception as exc:
                raise ValueError("Invalid UUID bytes payload") from exc

        if isinstance(value, str):
            return uuid.UUID(value).bytes

        raise ValueError(f"Unsupported UUID payload type: {type(value).__name__}")

    @staticmethod
    def _set_vector_input_size(cursor, param_name: str) -> None:
        """Hint vector binding type for Oracle drivers that support it."""
        try:
            cursor.setinputsizes(**{param_name: oracledb.DB_TYPE_VECTOR})
        except AttributeError:
            cursor.setinputsizes(**{param_name: array.array})

    def list_archive_records(self, memory_type):
        from .archive import list_records

        return list_records(self, memory_type)

    def archive_target_id(self, memory_type, record_id):
        from .archive import target_id

        return target_id(memory_type, record_id)

    def validate_archive_record(self, memory_type, record_id, data):
        from .archive import validate_record

        return validate_record(self, memory_type, record_id, data)

    def store_archive_record(
        self, memory_type, record_id, data, *, replace=False, reembed=False
    ):
        from .archive import store_record

        return store_record(
            self, memory_type, record_id, data, replace=replace, reembed=reembed
        )

    def store(
        self,
        data: Dict[str, Any] = None,
        memory_store_type: MemoryType = None,
        memory_id: str = None,
        memory_unit: Any = None,
    ) -> str:
        """
        Store data in Oracle.

        Parameters:
        -----------
        data : Dict[str, Any], optional
            The document to be stored (legacy parameter)
        memory_store_type : MemoryType, optional
            The type of memory store (legacy parameter)
        memory_id : str, optional
            The memory ID to associate with (new parameter)
        memory_unit : MemoryUnit, optional
            The memory unit object to store (new parameter)

        Returns:
        --------
        str
            The ID of the inserted/updated document
        """
        # Handle new calling style (memory_unit + memory_id)
        if memory_unit is not None:
            # Convert memory_unit to dict
            if isinstance(memory_unit, dict):
                data = memory_unit  # Already a dict, use as-is
            elif hasattr(memory_unit, "model_dump"):
                data = memory_unit.model_dump()
            elif hasattr(memory_unit, "dict"):
                data = memory_unit.dict()
            elif hasattr(memory_unit, "__dict__"):
                data = memory_unit.__dict__
            else:
                # Fallback: try to convert to dict
                data = dict(memory_unit)

            # Add memory_id if provided
            if memory_id:
                data["memory_id"] = memory_id

            # Determine memory_store_type from memory_unit
            if hasattr(memory_unit, "memory_type"):
                memory_store_type = memory_unit.memory_type
            elif "memory_type" in data:
                memory_store_type = data["memory_type"]
            else:
                memory_store_type = MemoryType.CONVERSATION_MEMORY

        # Validate we have required parameters
        if data is None or memory_store_type is None:
            raise ValueError(
                "Either (data, memory_store_type) or (memory_unit) must be provided"
            )

        # ``memory_id`` is part of the public provider contract for both the
        # legacy ``data=`` form and the newer ``memory_unit=`` form.  The
        # latter already copied it above, but the former silently dropped the
        # scope and made scoped vector retrieval return no rows.  Keep an
        # explicitly supplied value in ``data`` authoritative, matching the
        # filesystem provider's compatibility behavior.
        if memory_id is not None and isinstance(data, dict):
            data = dict(data)
            data.setdefault("memory_id", memory_id)

        # Ensure memory_store_type is MemoryType enum
        if isinstance(memory_store_type, str):
            memory_store_type = MemoryType(memory_store_type)

        if memory_store_type == MemoryType.MEMAGENT:
            from ...memagent import MemAgentModel

            agent = MemAgentModel(**data)
            return self.store_memagent(agent)
        elif memory_store_type == MemoryType.PERSONAS:
            return self._store_persona(data)
        elif memory_store_type == MemoryType.TOOLBOX:
            return self._store_toolbox(data)
        elif memory_store_type == MemoryType.SKILLBOX:
            return self._store_skillbox(data)
        elif memory_store_type == MemoryType.CONVERSATION_MEMORY:
            return self._store_conversation_memory(data)
        elif memory_store_type == MemoryType.KNOWLEDGE_BASE:
            return self._store_knowledge_base(data)
        elif memory_store_type == MemoryType.SHORT_TERM_MEMORY:
            return self._store_short_term_memory(data)
        elif memory_store_type == MemoryType.WORKFLOW_MEMORY:
            return self._store_workflow_memory(data)
        elif memory_store_type == MemoryType.SHARED_MEMORY:
            return self._store_shared_memory(data)
        elif memory_store_type == MemoryType.SUMMARIES:
            return self._store_summary(data)
        elif memory_store_type == MemoryType.SEMANTIC_CACHE:
            return self._store_semantic_cache(data)
        elif memory_store_type == MemoryType.ENTITY_MEMORY:
            return self._store_entity_memory(data)
        elif memory_store_type == MemoryType.TOOL_LOG:
            return self._store_tool_log(data)
        elif memory_store_type == MemoryType.PROSPECTS:
            return self._store_prospect(data)
        else:
            raise ValueError(f"Unsupported memory type: {memory_store_type}")

    # ===== BASE-TABLE STORAGE METHODS =====

    def _store_persona(self, data: Dict[str, Any]) -> str:
        """Store persona directly in its base table."""
        persona_id = (
            data.get("persona_id")
            or data.get("personaId")
            or data.get("name")
            or str(uuid.uuid4())
        )
        role_value = data.get("role") or data.get("role_type") or data.get("roleType")
        if hasattr(role_value, "value"):
            role_value = role_value.value

        name = data.get("name", "Unnamed Persona")
        background = data.get("background", "")
        goals = data.get("goals", "")
        persona_text = f"{name}: {background} {goals}".strip()
        embedding = self._generate_embedding_if_needed(
            persona_text, existing_embedding=data.get("embedding")
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            self._upsert_persona_row(
                cursor,
                persona_id=persona_id,
                name=name,
                role_type=role_value,
                background=background,
                memory_id=data.get("memory_id") or data.get("memoryId"),
                agent_id=data.get("agent_id") or data.get("agentId"),
                embedding=embedding,
                traits=data.get("traits"),
                expertise=data.get("expertise"),
                goals=goals,
                version=data.get("version"),
                evolution_history=data.get("evolution_history"),
                guardrails=data.get("guardrails"),
                standing_rules=data.get("standing_rules"),
            )
            conn.commit()

        return persona_id

    def _store_toolbox(self, data: Dict[str, Any]) -> str:
        """Store toolbox entry directly in its base table."""
        tool_id = (
            data.get("tool_id")
            or data.get("toolId")
            or data.get("_id")
            or data.get("name")
            or str(uuid.uuid4())
        )
        # Callers (e.g. Toolbox.register_tool) may hand us a uuid.UUID; oracledb
        # can't bind that type (DPY-3002), so coerce the id to text.
        tool_id = str(tool_id)
        tool_type = (
            data.get("tool_type")
            or data.get("toolType")
            or data.get("type")
            or "function"
        )

        name = data.get("name", "unknown_tool")
        description = data.get("description", "")
        signature = data.get("signature", "")
        docstring = data.get("docstring", "")

        tool_text = f"{name}: {description} {signature} {docstring}".strip()
        embedding = self._generate_embedding_if_needed(
            tool_text, existing_embedding=data.get("embedding")
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            self._upsert_toolbox_row(
                cursor,
                tool_id=tool_id,
                name=name,
                description=description,
                signature=signature,
                docstring=docstring,
                tool_type=tool_type,
                memory_id=data.get("memory_id") or data.get("memoryId"),
                agent_id=data.get("agent_id") or data.get("agentId"),
                embedding=embedding,
                parameters=data.get("parameters"),
                required=data.get("required"),
                input_schema=data.get("input_schema") or data.get("inputSchema"),
                tool_policy=data.get("tool_policy"),
                aliases=data.get("aliases"),
                deprecated_arguments=data.get("deprecated_arguments"),
                queries=data.get("queries"),
                import_reference=data.get("import_reference"),
                user_id=data.get("user_id"),
                origin=data.get("origin"),
            )
            conn.commit()

        return tool_id

    def _store_skillbox(self, data: Dict[str, Any]) -> str:
        """Store skillbox entry directly in its base table."""
        skill_id = (
            data.get("skill_id")
            or data.get("skillId")
            or data.get("_id")
            or str(uuid.uuid4())
        )
        # Callers may hand us a uuid.UUID; oracledb can't bind that type
        # (DPY-3002), so coerce the id to text.
        skill_id = str(skill_id)

        status = data.get("status") or "candidate"
        if hasattr(status, "value"):
            status = status.value
        injection_role = data.get("injection_role") or "user"
        if hasattr(injection_role, "value"):
            injection_role = injection_role.value

        name = data.get("name", "unknown_skill")
        description = data.get("description", "")
        content = data.get("content", "")
        preconditions = data.get("preconditions")
        tools_used = data.get("tools_used")
        queries = data.get("queries")
        source_workflow_ids = data.get("source_workflow_ids")
        baseline = data.get("baseline")
        stats = data.get("stats")
        version = data.get("version")
        agent_id = data.get("agent_id") or data.get("agentId")

        # Skill documents arrive with an applicability embedding computed by
        # the Skill class (name/description/preconditions/queries — never
        # ``content``); prefer it and only embed the same applicability text
        # when it is missing.
        skill_text = " ".join(
            [
                str(name),
                str(description),
                " ".join(str(p) for p in (preconditions or [])),
                " ".join(str(q) for q in (queries or [])),
            ]
        ).strip()
        embedding = self._generate_embedding_if_needed(
            skill_text, existing_embedding=data.get("embedding")
        )

        table_name = self._get_table_name(MemoryType.SKILLBOX)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT id FROM {table_name} WHERE skill_id = :skill_id",
                {"skill_id": skill_id},
            )
            existing = cursor.fetchone()

            common_params: Dict[str, Any] = {
                "skill_id": skill_id,
                "name": name,
                "description": description,
                "content": content,
                "preconditions": json.dumps(self._sanitize_for_json(preconditions))
                if preconditions is not None
                else None,
                "tools_used": json.dumps(self._sanitize_for_json(tools_used))
                if tools_used is not None
                else None,
                "queries": json.dumps(self._sanitize_for_json(queries))
                if queries is not None
                else None,
                "agent_id": agent_id,
                "user_id": data.get("user_id"),
                "source_canonical_hash": data.get("source_canonical_hash"),
                "source_workflow_ids": json.dumps(
                    self._sanitize_for_json(source_workflow_ids)
                )
                if source_workflow_ids is not None
                else None,
                "exemplar_workflow_id": data.get("exemplar_workflow_id"),
                "status": status,
                "injection_role": str(injection_role),
                "version": int(version) if version is not None else 1,
                "promoted_at": self._timestamp_bind(
                    MemoryType.SKILLBOX, "promoted_at", data.get("promoted_at")
                ),
                "demoted_at": self._timestamp_bind(
                    MemoryType.SKILLBOX, "demoted_at", data.get("demoted_at")
                ),
                "demotion_reason": data.get("demotion_reason"),
                "baseline": json.dumps(self._sanitize_for_json(baseline))
                if baseline is not None
                else None,
                "stats": json.dumps(self._sanitize_for_json(stats))
                if stats is not None
                else None,
            }
            if embedding is not None:
                common_params["embedding"] = self._prepare_vector_value(embedding)

            if existing:
                set_parts = [
                    "name = :name",
                    "description = :description",
                    "content = :content",
                    "preconditions = :preconditions",
                    "tools_used = :tools_used",
                    "queries = :queries",
                    "agent_id = :agent_id",
                    "user_id = :user_id",
                    "source_canonical_hash = :source_canonical_hash",
                    "source_workflow_ids = :source_workflow_ids",
                    "exemplar_workflow_id = :exemplar_workflow_id",
                    "status = :status",
                    "injection_role = :injection_role",
                    "version = :version",
                    "promoted_at = :promoted_at",
                    "demoted_at = :demoted_at",
                    "demotion_reason = :demotion_reason",
                    "baseline = :baseline",
                    "stats = :stats",
                    f"updated_at = {UTC_NOW_SQL}",
                ]
                if embedding is not None:
                    set_parts.append("embedding = :embedding")
                cursor.execute(
                    f"UPDATE {table_name} SET {', '.join(set_parts)} "
                    "WHERE skill_id = :skill_id",
                    common_params,
                )
            else:
                cols = [
                    "id",
                    "skill_id",
                    "name",
                    "description",
                    "content",
                    "preconditions",
                    "tools_used",
                    "queries",
                    "agent_id",
                    "user_id",
                    "source_canonical_hash",
                    "source_workflow_ids",
                    "exemplar_workflow_id",
                    "status",
                    "injection_role",
                    "version",
                    "promoted_at",
                    "demoted_at",
                    "demotion_reason",
                    "baseline",
                    "stats",
                ]
                vals = [f":{c}" for c in cols]
                params = dict(common_params)
                params["id"] = uuid.uuid4().bytes
                if embedding is not None:
                    cols.append("embedding")
                    vals.append(":embedding")
                cursor.execute(
                    f"INSERT INTO {table_name} ({', '.join(cols)}) "
                    f"VALUES ({', '.join(vals)})",
                    params,
                )
            conn.commit()

        return skill_id

    def _upsert_persona_row(
        self,
        cursor,
        *,
        persona_id: str,
        name: str,
        role_type: Optional[str],
        background: str,
        memory_id: Optional[str],
        agent_id: Optional[str],
        embedding: Optional[List[float]],
        traits: Any = None,
        expertise: Any = None,
        goals: Any = None,
        version: Any = None,
        evolution_history: Any = None,
        guardrails: Any = None,
        standing_rules: Any = None,
    ) -> None:
        """Insert or update a personas row using an existing cursor."""
        table_name = self._get_table_name(MemoryType.PERSONAS)
        # Evolution state is written only when supplied (a partial persona
        # must not reset a stored version or history) and only to columns
        # the schema has (migration 010 may not have run yet).
        evolution: Dict[str, Any] = {
            "goals": goals
            if goals is None or isinstance(goals, str)
            else json.dumps(self._sanitize_for_json(goals)),
            "version": int(version) if version is not None else None,
            "evolution_history": json.dumps(self._sanitize_for_json(evolution_history))
            if evolution_history is not None
            else None,
            "guardrails": json.dumps(self._sanitize_for_json(list(guardrails)))
            if guardrails is not None
            else None,
            "standing_rules": json.dumps(self._sanitize_for_json(list(standing_rules)))
            if standing_rules is not None
            else None,
        }
        evolution = {
            column: value
            for column, value in evolution.items()
            if value is not None
            and self._memory_type_has_column(MemoryType.PERSONAS, column)
        }
        cursor.execute(
            f"SELECT id FROM {table_name} WHERE persona_id = :persona_id",
            {"persona_id": persona_id},
        )
        existing = cursor.fetchone()

        params: Dict[str, Any] = {
            "persona_id": persona_id,
            "name": name,
            "role_type": role_type,
            "background": background,
            "memory_id": memory_id,
            "agent_id": agent_id,
            "traits": json.dumps(self._sanitize_for_json(traits))
            if traits is not None
            else None,
            "expertise": json.dumps(self._sanitize_for_json(expertise))
            if expertise is not None
            else None,
            **evolution,
        }
        if embedding is not None:
            params["embedding"] = self._prepare_vector_value(embedding)

        if existing:
            set_parts = [
                "name = :name",
                "role_type = :role_type",
                "background = :background",
                # A persona saved on its own (an update, a learned change)
                # carries no agent or memory ID. Writing NULL over the stored
                # ones unlinked it: its agent then loaded with no persona.
                "memory_id = COALESCE(:memory_id, memory_id)",
                "agent_id = COALESCE(:agent_id, agent_id)",
                "traits = :traits",
                "expertise = :expertise",
                *(f"{column} = :{column}" for column in evolution),
                f"updated_at = {UTC_NOW_SQL}",
            ]
            if embedding is not None:
                set_parts.append("embedding = :embedding")
            cursor.execute(
                f"UPDATE {table_name} SET {', '.join(set_parts)} "
                "WHERE persona_id = :persona_id",
                params,
            )
        else:
            cols = [
                "id",
                "persona_id",
                "name",
                "role_type",
                "background",
                "memory_id",
                "agent_id",
                "traits",
                "expertise",
                *evolution,
            ]
            insert_params = dict(params)
            insert_params["id"] = uuid.uuid4().bytes
            if embedding is not None:
                cols.append("embedding")
            vals = [f":{c}" for c in cols]
            cursor.execute(
                f"INSERT INTO {table_name} ({', '.join(cols)}) "
                f"VALUES ({', '.join(vals)})",
                insert_params,
            )

    @staticmethod
    def _normalize_tool_schema(
        parameters: Any, required: Any, input_schema: Any
    ) -> tuple:
        """Return the strict ``(input_schema, parameters)`` pair to persist.

        A full JSON schema handed over as ``parameters`` (``type == "object"``)
        is promoted into ``input_schema`` and its ``properties`` become the
        stored ``parameters``; otherwise a schema is built around the
        parameters. The result always carries ``type``/``properties``/
        ``required`` and forbids additional properties. Every toolbox write
        path goes through here, so ``Toolbox.register_tool`` and
        ``memagent.save()`` persist the same shape.
        """
        if not isinstance(input_schema, dict):
            if isinstance(parameters, dict) and parameters.get("type") == "object":
                input_schema = dict(parameters)
                parameters = input_schema.get("properties", {})
            else:
                input_schema = {
                    "type": "object",
                    "properties": parameters if isinstance(parameters, dict) else {},
                    "required": list(required or []),
                    "additionalProperties": False,
                }
        schema = dict(input_schema)
        schema.setdefault("type", "object")
        schema.setdefault(
            "properties", parameters if isinstance(parameters, dict) else {}
        )
        schema.setdefault("required", list(required or []))
        schema["additionalProperties"] = False
        return schema, parameters

    def _upsert_toolbox_row(
        self,
        cursor,
        *,
        tool_id: str,
        name: str,
        description: str,
        signature: str,
        docstring: str,
        tool_type: str,
        memory_id: Optional[str],
        agent_id: Optional[str],
        embedding: Optional[List[float]],
        parameters: Any = None,
        required: Any = None,
        input_schema: Any = None,
        tool_policy: Any = None,
        aliases: Any = None,
        deprecated_arguments: Any = None,
        queries: Any = None,
        import_reference: Optional[str] = None,
        user_id: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> None:
        """Insert or update one complete, strict toolbox schema."""
        table_name = self._get_table_name(MemoryType.TOOLBOX)
        cursor.execute(
            f"SELECT id FROM {table_name} WHERE tool_id = :tool_id",
            {"tool_id": tool_id},
        )
        existing = cursor.fetchone()

        schema, parameters = self._normalize_tool_schema(
            parameters, required, input_schema
        )
        params: Dict[str, Any] = {
            "tool_id": tool_id,
            "name": name,
            "description": description,
            "signature": signature,
            "docstring": docstring,
            "tool_type": tool_type,
            "memory_id": memory_id,
            "agent_id": agent_id,
            "parameters": json.dumps(self._sanitize_for_json(parameters))
            if parameters is not None
            else None,
            "input_schema": json.dumps(self._sanitize_for_json(schema)),
            "tool_policy": json.dumps(self._sanitize_for_json(tool_policy or {})),
            "aliases": json.dumps(self._sanitize_for_json(aliases or [])),
            "deprecated_arguments": json.dumps(
                self._sanitize_for_json(deprecated_arguments or {})
            ),
            "queries": json.dumps(self._sanitize_for_json(queries or [])),
            "import_reference": import_reference,
            "user_id": user_id,
        }
        # Where the tool comes from: built_in, custom or mcp. Left out of a
        # schema that has no such column yet (migration 018).
        has_origin = self._memory_type_has_column(MemoryType.TOOLBOX, "origin")
        if has_origin:
            params["origin"] = str(origin)[:20] if origin else None
        if embedding is not None:
            # Normalize to array.array so it binds to the VECTOR column (a raw list
            # raises ORA-01484 in thin mode); _prepare_vector_value is the shared helper.
            params["embedding"] = self._prepare_vector_value(embedding)

        if existing:
            set_parts = [
                "name = :name",
                "description = :description",
                "signature = :signature",
                "docstring = :docstring",
                "tool_type = :tool_type",
                "parameters = :parameters",
                "input_schema = :input_schema",
                "tool_policy = :tool_policy",
                "aliases = :aliases",
                "deprecated_arguments = :deprecated_arguments",
                "queries = :queries",
                "import_reference = :import_reference",
                "user_id = :user_id",
                "memory_id = :memory_id",
                "agent_id = :agent_id",
            ]
            if has_origin:
                # A caller that does not say keeps what the row has.
                set_parts.append("origin = COALESCE(:origin, origin)")
            set_parts.append(f"updated_at = {UTC_NOW_SQL}")
            if embedding is not None:
                set_parts.append("embedding = :embedding")
            cursor.execute(
                f"UPDATE {table_name} SET {', '.join(set_parts)} "
                "WHERE tool_id = :tool_id",
                params,
            )
        else:
            cols = [
                "id",
                "tool_id",
                "name",
                "description",
                "signature",
                "docstring",
                "tool_type",
                "parameters",
                "input_schema",
                "tool_policy",
                "aliases",
                "deprecated_arguments",
                "queries",
                "import_reference",
                "user_id",
                "memory_id",
                "agent_id",
            ]
            if has_origin:
                cols.append("origin")
            insert_params = dict(params)
            insert_params["id"] = uuid.uuid4().bytes
            if embedding is not None:
                cols.append("embedding")
            vals = [f":{c}" for c in cols]
            cursor.execute(
                f"INSERT INTO {table_name} ({', '.join(cols)}) "
                f"VALUES ({', '.join(vals)})",
                insert_params,
            )

    def _store_conversation_memory_impl(self, data: Dict[str, Any]) -> str:
        """Store conversation memory directly in the base table."""
        memory_id = data.get("memory_id") or str(uuid.uuid4())
        thread_value = data.get("thread_id") or data.get("conversation_id")
        embedding = self._generate_embedding_if_needed(
            content=data.get("content", ""), existing_embedding=data.get("embedding")
        )
        table_name = self._get_table_name(MemoryType.CONVERSATION_MEMORY)
        has_user_id = self._memory_type_has_column(
            MemoryType.CONVERSATION_MEMORY, "user_id"
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            row_id = uuid.uuid4().bytes

            columns = ["id", "memory_id", "thread_id", "role", "content", "agent_id"]
            placeholders = [
                ":id",
                ":memory_id",
                ":thread_id",
                ":role",
                ":content",
                ":agent_id",
            ]
            bind_vars: Dict[str, Any] = {
                "id": row_id,
                "memory_id": memory_id,
                "thread_id": thread_value,
                "role": data.get("role"),
                "content": data.get("content"),
                "agent_id": data.get("agent_id"),
            }
            if has_user_id:
                columns.append("user_id")
                placeholders.append(":user_id")
                bind_vars["user_id"] = data.get("user_id")
            for column, value in self._existing_retention_binds(
                MemoryType.CONVERSATION_MEMORY, data
            ).items():
                columns.append(column)
                placeholders.append(f":{column}")
                bind_vars[column] = value
            if embedding is not None:
                columns.append("embedding")
                placeholders.append(":embedding")
                bind_vars["embedding"] = embedding

            # The timestamp column's default is the UTC clock.
            sql = (
                f"INSERT INTO {table_name} ("
                + ", ".join(columns)
                + ") VALUES ("
                + ", ".join(placeholders)
                + ")"
            )
            try:
                cursor.execute(sql, bind_vars)
            except Exception as exc:
                error_str = str(exc)
                # Schema drift — if user_id got detected but the actual column
                # vanished between introspection and insert, drop it and retry.
                if (
                    has_user_id
                    and "ORA-00904" in error_str
                    and "USER_ID" in error_str.upper()
                ):
                    self._table_columns_cache.pop(
                        MemoryType.CONVERSATION_MEMORY.value.upper(), None
                    )
                    columns = [c for c in columns if c != "user_id"]
                    placeholders = [p for p in placeholders if p != ":user_id"]
                    bind_vars.pop("user_id", None)
                    sql = (
                        f"INSERT INTO {table_name} ("
                        + ", ".join(columns)
                        + ") VALUES ("
                        + ", ".join(placeholders)
                        + ")"
                    )
                    cursor.execute(sql, bind_vars)
                else:
                    raise
            conn.commit()
            # Return the ROW id (matching MongoDB's inserted_id semantics),
            # not the grouping memory_id. Callers use this as the per-unit
            # handle — e.g. the conversation-embedding backfill updates the
            # row by this id; returning memory_id here made that update
            # match EVERY row in the conversation and overwrite all their
            # embeddings with the last message's vector.
            return str(uuid.UUID(bytes=row_id))

    def _store_conversation_memory(self, data: Dict[str, Any]) -> str:
        """Store conversation memory directly in the base table."""
        return self._store_conversation_memory_impl(data)

    def _insert_base_row(
        self,
        memory_type: MemoryType,
        required_columns: Dict[str, Any],
        optional_columns: Optional[Dict[str, Any]] = None,
        *,
        embedding: Optional[Any] = None,
    ) -> None:
        """Generic helper that writes a row directly to a base table.

        ``required_columns`` always land in the INSERT; entries in
        ``optional_columns`` are dropped when the column does not exist on the
        target table (most commonly ``user_id`` on unmigrated schemas).
        """
        table_name = self._get_table_name(memory_type)
        bind_vars: Dict[str, Any] = dict(required_columns)
        columns = list(required_columns.keys())
        placeholders = [f":{name}" for name in columns]

        optional_columns = optional_columns or {}
        skipped_optional: List[str] = []
        for column, value in optional_columns.items():
            if self._memory_type_has_column(memory_type, column):
                columns.append(column)
                placeholders.append(f":{column}")
                bind_vars[column] = value
            else:
                skipped_optional.append(column)

        if embedding is not None:
            columns.append("embedding")
            placeholders.append(":embedding")
            # Oracle rejects Python lists on plain SQL inserts with
            # ORA-01484 ("arrays can only be bound to PL/SQL statements").
            # Normalize to array.array("f", ...) so it binds as a VECTOR.
            bind_vars["embedding"] = self._prepare_vector_value(embedding)

        sql = (
            f"INSERT INTO {table_name} ("
            + ", ".join(columns)
            + ") VALUES ("
            + ", ".join(placeholders)
            + ")"
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                if embedding is not None:
                    # Hint the driver that :embedding is a VECTOR.
                    self._set_vector_input_size(cursor, "embedding")
                cursor.execute(sql, bind_vars)
            except Exception as exc:
                error_str = str(exc).upper()
                # Schema drift safety net: if the column vanished between
                # introspection and insert, drop it and retry once.
                if "ORA-00904" in error_str and optional_columns:
                    self._table_columns_cache.pop(memory_type.value.upper(), None)
                    retry_optional = {
                        k: v
                        for k, v in optional_columns.items()
                        if k.upper() not in error_str
                    }
                    if retry_optional != optional_columns:
                        return self._insert_base_row(
                            memory_type,
                            required_columns,
                            retry_optional,
                            embedding=embedding,
                        )
                # Re-surface unexpected errors so the caller can log context.
                if skipped_optional:
                    logger.debug(
                        "Insert into %s dropped optional columns %s before failing: %s",
                        table_name,
                        skipped_optional,
                        exc,
                    )
                raise
            conn.commit()

    def _record_metadata(self, memory_type: MemoryType, data: Dict[str, Any]) -> str:
        """The metadata JSON of a knowledge-base or short-term record.

        Callers spread a record's metadata onto its top level (KnowledgeBase,
        the MCP server), so every field without a column of its own
        (source_path, source_sha256, timestamp, caller metadata, ...) is kept
        here, merged over the nested ``metadata``; reads spread it back. A
        column a migration has not added yet keeps its value here too.
        """
        skip = set(_FILTER_COLUMNS.get(memory_type, ())) | _NOT_RECORD_METADATA
        if memory_type in _RETENTION_TYPES:
            skip |= set(_RETENTION_META_KEYS)
        skip -= {
            field.col
            for field in _OPTIONAL_FIELDS.get(memory_type, ())
            if not self._memory_type_has_column(memory_type, field.col)
        }
        nested = data.get("metadata")
        metadata = dict(nested) if isinstance(nested, dict) else {}
        metadata.update(
            (key, value)
            for key, value in data.items()
            if key not in skip and value is not None
        )
        return json.dumps(
            self._sanitize_for_json(metadata),
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

    def _store_knowledge_base(self, data: Dict[str, Any]) -> str:
        """Store knowledge base entry directly in its base table."""
        memory_id = data.get("memory_id") or str(uuid.uuid4())
        supplied_record_id = data.get("id") or data.get("_id")
        try:
            record_id = self._normalize_raw_uuid(supplied_record_id)
        except (ValueError, TypeError, AttributeError):
            record_id = uuid.uuid4().bytes
        embedding = self._generate_embedding_if_needed(
            content=data.get("content", ""), existing_embedding=data.get("embedding")
        )
        # Chunking metadata is optional at the storage layer so an installation
        # that hasn't run migration 002 still ingests cleanly (the extra fields
        # are dropped silently). Run 002_knowledge_base_chunking.sql to enable
        # namespace + per-ingest grouping.
        chunk_index = data.get("chunk_index")
        chunk_count = data.get("chunk_count")
        self._insert_base_row(
            MemoryType.KNOWLEDGE_BASE,
            required_columns={
                "id": record_id,
                "memory_id": memory_id,
                "content": data.get("content"),
                "memory_type": data.get("memory_type"),
                "importance": data.get("importance", 1.0),
                "last_accessed": self._coerce_utc_timestamp_bind(
                    data.get("last_accessed")
                ),
                "access_count": data.get("access_count", 0),
                "agent_id": data.get("agent_id"),
            },
            optional_columns={
                "user_id": data.get("user_id"),
                "knowledge_base_id": data.get("knowledge_base_id"),
                "namespace": data.get("namespace"),
                "chunk_index": int(chunk_index) if chunk_index is not None else None,
                "chunk_count": int(chunk_count) if chunk_count is not None else None,
                "chunking_strategy": data.get("chunking_strategy"),
                "source_id": data.get("source_id"),
                "parent_source_id": data.get("parent_source_id"),
                "linked_source_ids": json.dumps(
                    list(data.get("linked_source_ids") or []), ensure_ascii=False
                ),
                "metadata": self._record_metadata(MemoryType.KNOWLEDGE_BASE, data),
                "status": data.get("status"),
                "superseded_by": data.get("superseded_by"),
                "superseded_at": self._coerce_utc_timestamp_bind(
                    data.get("superseded_at")
                ),
                # importance / access_count are required columns above.
                **self._retention_bind_values(
                    data, exclude=("importance", "access_count")
                ),
            },
            embedding=embedding,
        )
        # ``memory_id`` groups many records. Return the physical row identity,
        # matching the MemoryProvider contract and enabling reliable MCP
        # get/update/delete round trips for a single record.
        return str(uuid.UUID(bytes=record_id))

    def _store_short_term_memory(self, data: Dict[str, Any]) -> str:
        """Store short-term memory directly in its base table."""
        memory_id = data.get("memory_id") or str(uuid.uuid4())
        supplied_record_id = data.get("id") or data.get("_id")
        try:
            record_id = self._normalize_raw_uuid(supplied_record_id)
        except (ValueError, TypeError, AttributeError):
            record_id = uuid.uuid4().bytes
        embedding = self._generate_embedding_if_needed(
            content=data.get("content", ""), existing_embedding=data.get("embedding")
        )
        self._insert_base_row(
            MemoryType.SHORT_TERM_MEMORY,
            required_columns={
                "id": record_id,
                "memory_id": memory_id,
                "content": data.get("content"),
                "memory_type": data.get("memory_type"),
                "ttl": data.get("ttl"),
                "agent_id": data.get("agent_id"),
                "expires_at": self._coerce_utc_timestamp_bind(data.get("expires_at")),
            },
            optional_columns={
                "user_id": data.get("user_id"),
                "metadata": self._record_metadata(MemoryType.SHORT_TERM_MEMORY, data),
            },
            embedding=embedding,
        )
        return str(uuid.UUID(bytes=record_id))

    def _store_workflow_memory(self, data: Dict[str, Any]) -> str:
        """Store workflow memory directly in its base table."""
        workflow_id = data.get("workflow_id") or str(uuid.uuid4())

        # Embed the workflow's *stable identity* (name + description) so it is
        # retrievable by intent via ``retrieve_workflows_by_query`` (which runs a
        # VECTOR_DISTANCE search over this column). We deliberately do NOT embed
        # steps/outcome — those carry volatile, arbitrary tool output.
        embed_text = " ".join(
            str(x) for x in (data.get("name"), data.get("description")) if x
        ).strip()
        embedding = self._generate_embedding_if_needed(
            embed_text, existing_embedding=data.get("embedding")
        )

        step_count = data.get("step_count")
        optional_columns: Dict[str, Any] = {
            "user_id": data.get("user_id"),
            "user_query": data.get("user_query"),
            "canonical_hash": data.get("canonical_hash"),
            "step_count": int(step_count) if step_count is not None else None,
            "promoted_skill_id": data.get("promoted_skill_id"),
        }
        # Structured workflow fields are JSON-constrained CLOB columns. They
        # ride in the same INSERT as the base row: a follow-up UPDATE in a
        # second transaction could fail after the base row was committed,
        # leaving a zero-step workflow whose UNIQUE workflow_id then blocks
        # every retry.
        for column in (
            "steps",
            "outcome",
            "canonical_signature",
            "skills_activated",
            "shadow_evaluations",
            "skills_held_out",
        ):
            value = data.get(column)
            optional_columns[column] = self._ensure_json_text(value) if value else None
        optional_columns["outcome_verified"] = 1 if data.get("outcome_verified") else 0
        if data.get("origin_thread_id") and self._memory_type_has_column(
            MemoryType.WORKFLOW_MEMORY, "origin_thread_id"
        ):
            optional_columns["origin_thread_id"] = str(data["origin_thread_id"])[:255]
        optional_columns.update(self._retention_bind_values(data))

        self._insert_base_row(
            MemoryType.WORKFLOW_MEMORY,
            required_columns={
                "id": uuid.uuid4().bytes,
                "workflow_id": workflow_id,
                "name": data.get("name"),
                "description": data.get("description"),
                "current_step": data.get("current_step", 0),
                "status": data.get("status", "pending"),
                "memory_id": data.get("memory_id"),
                "agent_id": data.get("agent_id"),
            },
            optional_columns=optional_columns,
            embedding=embedding,
        )
        return workflow_id

    def _store_shared_memory(self, data: Dict[str, Any]) -> str:
        """Store shared memory directly to base table."""
        memory_id = data.get("memory_id") or str(uuid.uuid4())
        table_name = self._get_table_name(MemoryType.SHARED_MEMORY)
        immutable = (
            data.get("immutable_trace") is True
            and data.get("record_type") == "observability_trace_bundle"
        )

        # Sanitize content to handle JsonId objects
        content = data.get("content")
        if content is not None:
            if isinstance(content, str):
                # Already a string, use as-is
                pass
            else:
                # Convert to JSON string
                content = self._ensure_json_text(self._sanitize_for_json(content))

        # Use the embedding from data if provided (never auto-generated for
        # shared memory); normalise it for the VECTOR bind.
        embedding = self._prepare_vector_value(data.get("embedding"))

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Check if record exists
            cursor.execute(
                f"SELECT id FROM {table_name} WHERE memory_id = :memory_id",
                {"memory_id": memory_id},
            )
            existing = cursor.fetchone()

            if existing:
                if immutable:
                    return memory_id
                # Update existing record
                update_fields = ["content = :content", f"updated_at = {UTC_NOW_SQL}"]
                params = {"memory_id": memory_id, "content": content}

                if embedding is not None:
                    update_fields.append("embedding = :embedding")
                    params["embedding"] = embedding
                    self._set_vector_input_size(cursor, "embedding")

                if data.get("access_list"):
                    access_list_json = self._ensure_json_text(
                        self._sanitize_for_json(data["access_list"])
                    )
                    update_fields.append("access_list = :access_list")
                    params["access_list"] = access_list_json

                cursor.execute(
                    f"""
                    UPDATE {table_name}
                    SET {', '.join(update_fields)}
                    WHERE memory_id = :memory_id
                """,
                    params,
                )
            else:
                # Insert new record
                id_bytes = (
                    uuid.uuid5(uuid.NAMESPACE_URL, "memorizz:trace:" + memory_id).bytes
                    if immutable
                    else uuid.uuid4().bytes
                )
                insert_fields = [
                    "id",
                    "memory_id",
                    "content",
                    "memory_type",
                    "scope",
                    "owner_agent_id",
                    "created_at",
                    "updated_at",
                ]
                insert_values = [
                    ":id",
                    ":memory_id",
                    ":content",
                    ":memory_type",
                    ":scope",
                    ":owner_agent_id",
                    UTC_NOW_SQL,
                    UTC_NOW_SQL,
                ]
                params = {
                    "id": id_bytes,
                    "memory_id": memory_id,
                    "content": content,
                    "memory_type": data.get(
                        "memory_type", MemoryType.SHARED_MEMORY.value
                    ),
                    "scope": data.get("scope", "global"),
                    "owner_agent_id": data.get("owner_agent_id"),
                }

                if embedding is not None:
                    insert_fields.append("embedding")
                    insert_values.append(":embedding")
                    params["embedding"] = embedding
                    self._set_vector_input_size(cursor, "embedding")

                if data.get("access_list"):
                    access_list_json = self._ensure_json_text(
                        self._sanitize_for_json(data["access_list"])
                    )
                    insert_fields.append("access_list")
                    insert_values.append(":access_list")
                    params["access_list"] = access_list_json

                try:
                    cursor.execute(
                        f"INSERT INTO {table_name} ({', '.join(insert_fields)}) VALUES ({', '.join(insert_values)})",
                        params,
                    )
                except oracledb.IntegrityError as exc:
                    if not immutable or getattr(exc.args[0], "code", None) != 1:
                        raise
                    # Deterministic RAW primary key serializes concurrent retries.
                    conn.rollback()

            conn.commit()

        return memory_id

    def _store_summary(self, data: Dict[str, Any]) -> str:
        """Atomically store a summary, its source links, and compaction markers."""
        summary_id = str(data.get("summary_id") or str(uuid.uuid4()))
        source_message_ids = list(
            data.get("source_message_ids") or data.get("original_memory_ids") or []
        )
        embedding = self._generate_embedding_if_needed(
            content=data.get("content", ""), existing_embedding=data.get("embedding")
        )
        table_name = self._get_table_name(MemoryType.SUMMARIES)
        conversation_table = self._get_table_name(MemoryType.CONVERSATION_MEMORY)
        links_table = self._qualified_table("summary_message_links")
        values: Dict[str, Any] = {
            "id": uuid.uuid4().bytes,
            "summary_id": summary_id,
            "content": data.get("content"),
            "source_message_ids": json.dumps(source_message_ids),
            "summary_type": data.get("summary_type", "general"),
            "memory_id": data.get("memory_id"),
            "agent_id": data.get("agent_id"),
            "user_id": data.get("user_id"),
            "thread_id": data.get("thread_id"),
            # NUMBER columns of epoch seconds; writers also pass datetimes or
            # ISO strings (ORA-01722 when bound as text).
            "period_start": to_epoch(data.get("period_start")),
            "period_end": to_epoch(data.get("period_end")),
            "memory_units_count": data.get(
                "memory_units_count", len(source_message_ids)
            ),
        }
        values.update(self._existing_retention_binds(MemoryType.SUMMARIES, data))
        columns = list(values)
        if embedding is not None:
            columns.append("embedding")
            values["embedding"] = self._prepare_vector_value(embedding)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                if embedding is not None:
                    self._set_vector_input_size(cursor, "embedding")
                cursor.execute(
                    f"INSERT INTO {table_name} ({', '.join(columns)}) "
                    f"VALUES ({', '.join(':' + column for column in columns)})",
                    values,
                )

                for position, message_id in enumerate(source_message_ids):
                    try:
                        raw_message_id = uuid.UUID(str(message_id)).bytes
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid source message ID '{message_id}'"
                        ) from exc
                    predicates = ["id = :message_id", "summary_id IS NULL"]
                    marker_params: Dict[str, Any] = {
                        "message_id": raw_message_id,
                        "summary_id": summary_id,
                    }
                    if data.get("memory_id") is not None:
                        predicates.append("memory_id = :summary_memory_id")
                        marker_params["summary_memory_id"] = data.get("memory_id")
                    if data.get("user_id") is None:
                        predicates.append("user_id IS NULL")
                    else:
                        predicates.append("user_id = :summary_user_id")
                        marker_params["summary_user_id"] = data.get("user_id")
                    cursor.execute(
                        f"UPDATE {conversation_table} SET summary_id = :summary_id "
                        f"WHERE {' AND '.join(predicates)}",
                        marker_params,
                    )
                    if cursor.rowcount != 1:
                        raise ValueError(
                            "Source message was missing, out of scope, or already "
                            f"compacted: {message_id}"
                        )
                    cursor.execute(
                        f"INSERT INTO {links_table} "
                        "(summary_id, message_id, position) "
                        "VALUES (:summary_id, :message_id, :position)",
                        {
                            "summary_id": summary_id,
                            "message_id": raw_message_id,
                            "position": position,
                        },
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        return summary_id

    def store_summary_with_links(self, data: Dict[str, Any]) -> str:
        """Public atomic compaction primitive used by ``MemoryManager``."""
        return self._store_summary(data)

    def _store_semantic_cache(self, data: Dict[str, Any]) -> str:
        """Store semantic cache entry directly in its base table."""
        cache_key = data.get("cache_key") or str(uuid.uuid4())
        embedding = self._generate_embedding_if_needed(
            content=data.get("query_text", ""), existing_embedding=data.get("embedding")
        )
        # The entry's own admission time (SemanticCache sends ``created_at``
        # and epoch ``timestamp``) is what ages it for TTL and per-domain
        # freshness; the insert time would restart that clock.
        created_at = self._coerce_utc_timestamp_bind(
            data.get("created_at")
            if data.get("created_at") is not None
            else data.get("timestamp")
        )
        required: Dict[str, Any] = {
            "id": uuid.uuid4().bytes,
            "cache_key": cache_key,
            "query_text": data.get("query_text"),
            "response": data.get("response"),
            "scope": data.get("scope", "global"),
            "similarity_threshold": data.get("similarity_threshold", 0.8),
            "hit_count": data.get("hit_count", 0),
            "agent_id": data.get("agent_id"),
            "expires_at": self._coerce_utc_timestamp_bind(data.get("expires_at")),
            "created_at": created_at or utc_now_bind(),
        }
        optional: Dict[str, Any] = {
            "memory_id": data.get("memory_id"),
            "session_id": data.get("session_id"),
            "user_id": data.get("user_id"),
            "metadata": self._ensure_json_text(data.get("metadata") or {}),
            "last_accessed": self._coerce_utc_timestamp_bind(data.get("last_accessed")),
        }
        # Cache keys are deterministic per query/scope. Refresh an existing
        # row instead of violating the unique constraint or leaving stale
        # persistent metadata when the same answer is admitted again.
        refresh_payload = {
            **{
                key: value
                for key, value in required.items()
                if key not in {"id", "cache_key"}
                # A refresh without its own admission time keeps the row's.
                and not (key == "created_at" and created_at is None)
            },
            **optional,
            "embedding": embedding,
        }
        if self._update_semantic_cache_by_key(str(cache_key), refresh_payload):
            return str(cache_key)
        try:
            self._insert_base_row(
                MemoryType.SEMANTIC_CACHE,
                required_columns=required,
                optional_columns=optional,
                embedding=embedding,
            )
        except Exception as exc:
            # Another process may have admitted the same deterministic key
            # between the UPDATE and INSERT. Resolve that race as an upsert;
            # all other failures retain their original traceback.
            if "ORA-00001" not in str(
                exc
            ).upper() or not self._update_semantic_cache_by_key(
                str(cache_key), refresh_payload
            ):
                raise
        return cache_key

    def _store_entity_memory(self, data: Dict[str, Any]) -> str:
        """Store entity memory directly in the base table."""
        entity_id = data.get("entity_id") or str(uuid.uuid4())
        record_id = data.get("id") or data.get("_id")
        if record_id:
            try:
                record_id = self._normalize_raw_uuid(record_id)
            except (ValueError, TypeError, AttributeError):
                record_id = uuid.uuid4().bytes
        else:
            record_id = uuid.uuid4().bytes

        attributes = self._ensure_json_text(data.get("attributes"))
        relations = self._ensure_json_text(data.get("relations"))
        metadata = self._ensure_json_text(data.get("metadata"))

        embedding = data.get("embedding")
        if isinstance(embedding, list):
            embedding = array.array("f", embedding)

        params = {
            "id": record_id,
            "entity_id": entity_id,
            "name": data.get("name"),
            "entity_type": data.get("entity_type"),
            "attributes": attributes,
            "relations": relations,
            "metadata": metadata,
            "memory_id": data.get("memory_id"),
            "agent_id": data.get("agent_id"),
            "embedding": embedding,
        }

        table_name = self._get_table_name(MemoryType.ENTITY_MEMORY)
        include_user_id = self._memory_type_has_column(
            MemoryType.ENTITY_MEMORY, "user_id"
        )
        columns = [
            "name",
            "entity_type",
            "attributes",
            "relations",
            "metadata",
            "memory_id",
            "agent_id",
        ]
        if include_user_id:
            params["user_id"] = data.get("user_id")
            columns.append("user_id")
        retention_binds = self._existing_retention_binds(MemoryType.ENTITY_MEMORY, data)
        params.update(retention_binds)
        columns += [*retention_binds, "embedding"]

        # An UPDATE or an INSERT, not one MERGE: a MERGE whose UPDATE branch
        # sets a CLOB from a bind over about 8 KB fails with ORA-03146 in
        # python-oracledb thin, with CLOB input sizes too once the embedding
        # is bound, and the server ends a session after a few such errors.
        update_sql = f"""
            UPDATE {table_name} SET
                {", ".join(f"{column} = :{column}" for column in columns)},
                updated_at = {UTC_NOW_SQL}
            WHERE entity_id = :entity_id
        """
        insert_sql = f"""
            INSERT INTO {table_name} (
                id, entity_id, {", ".join(columns)}, created_at, updated_at
            ) VALUES (
                :id, :entity_id, {", ".join(f":{column}" for column in columns)},
                {UTC_NOW_SQL}, {UTC_NOW_SQL}
            )
        """

        with self._get_connection() as conn:
            cursor = conn.cursor()
            scope_columns = "memory_id, user_id" if include_user_id else "memory_id"
            scope_sql = f"""
                SELECT {scope_columns}
                FROM {table_name}
                WHERE entity_id = :entity_id
                FOR UPDATE
            """

            def _read_and_validate_scope() -> Any:
                cursor.execute(scope_sql, {"entity_id": entity_id})
                scope = cursor.fetchone()
                if not scope:
                    return None
                existing_memory_id = scope[0]
                existing_user_id = scope[1] if include_user_id else None
                memory_scope_changed = existing_memory_id != params.get("memory_id")
                user_scope_changed = include_user_id and existing_user_id != params.get(
                    "user_id"
                )
                if memory_scope_changed or user_scope_changed:
                    raise PermissionError(
                        "Entity ownership mismatch: entity_id already belongs to "
                        "a different memory or user scope"
                    )
                return scope

            exists = _read_and_validate_scope() is not None

            def _write(insert: bool) -> None:
                sql = insert_sql if insert else update_sql

                def binds() -> Dict[str, Any]:
                    if insert:
                        return params
                    return {key: value for key, value in params.items() if key != "id"}

                try:
                    cursor.execute(sql, binds())
                except Exception as write_exc:
                    if params.get(
                        "embedding"
                    ) is not None and self._is_embedding_dimension_mismatch_error(
                        str(write_exc)
                    ):
                        params["embedding"] = None
                        self._handle_embedding_dimension_mismatch(
                            "Entity memory", write_exc
                        )
                        cursor.execute(sql, binds())
                        return
                    raise

            try:
                _write(insert=not exists)
            except Exception as exc:
                if exists or "ORA-00001" not in str(exc).upper():
                    raise
                # A concurrent request may have inserted the same canonical
                # entity after our initial SELECT. Update it only after the
                # winning row is visible and its exact tenant ownership is
                # validated. A collision in another scope raises PermissionError
                # above.
                if not _read_and_validate_scope():
                    raise
                _write(insert=False)
            conn.commit()

        return entity_id

    def _store_tool_log(self, data: Dict[str, Any]) -> str:
        """Store tool log directly in the base table."""
        tool_log_id = data.get("tool_log_id") or str(uuid.uuid4())
        return self._store_tool_log_impl(data, tool_log_id)

    def _store_tool_log_impl(self, data: Dict[str, Any], tool_log_id: str) -> str:
        """Insert directly into the tool_log base table."""
        record_id = uuid.uuid4().bytes
        required: Dict[str, Any] = {
            "id": record_id,
            "tool_log_id": tool_log_id,
            "tool_name": data.get("tool_name", ""),
            "arguments": data.get("arguments", ""),
            "result": data.get("result", ""),
            "success": 1 if data.get("success", True) else 0,
            "error": data.get("error"),
            "outcome": data.get("outcome")
            or ("success" if data.get("success", True) else "error"),
            "outcome_details": json.dumps(
                data.get("outcome_details") or {},
                ensure_ascii=False,
                default=str,
            ),
            "timestamp": self._timestamp_bind(
                MemoryType.TOOL_LOG, "timestamp", data.get("timestamp")
            ),
            "agent_id": data.get("agent_id"),
            "tool_call_id": data.get("tool_call_id", ""),
            "thread_id": data.get("thread_id", ""),
            "memory_id": data.get("memory_id", ""),
        }
        self._insert_base_row(
            MemoryType.TOOL_LOG,
            required_columns=required,
            optional_columns={"user_id": data.get("user_id")},
        )
        return tool_log_id

    def _store_prospect(self, data: Dict[str, Any]) -> str:
        """Upsert a prospect or prospection state row in the prospects table."""
        prospect_id = str(
            data.get("prospect_id") or data.get("id") or data.get("_id") or uuid.uuid4()
        )
        explicit_cols = {
            "id",
            "_id",
            "prospect_id",
            "record_type",
            "agent_id",
            "memory_id",
            "thread_id",
            "user_id",
            "status",
            "outcome",
            "decision",
            "predicted_situation",
            "title",
            "message",
            "seed",
            "proposed_action",
            "source_memory_ids",
            "confidence",
            "score",
            "risk_tier",
            "dedup_key",
            "proposal_id",
            "external",
            "metadata",
            "created_at",
            "updated_at",
            "expires_at",
        }
        metadata = (
            dict(data.get("metadata") or {})
            if isinstance(data.get("metadata"), dict)
            else {}
        )
        for key, value in data.items():
            if key not in explicit_cols:
                metadata[key] = value
        record_id = uuid.uuid4().bytes
        columns = [
            "record_type",
            "agent_id",
            "memory_id",
            "thread_id",
            "user_id",
            "status",
            "outcome",
            "decision",
            "predicted_situation",
            "title",
            "message",
            "seed",
            "proposed_action",
            "source_memory_ids",
            "confidence",
            "score",
            "risk_tier",
            "dedup_key",
            "proposal_id",
            "external",
            "metadata",
            "expires_at",
        ]
        params: Dict[str, Any] = {
            "id": record_id,
            "prospect_id": prospect_id,
            "record_type": str(data.get("record_type") or "prospect"),
            "agent_id": data.get("agent_id"),
            "memory_id": data.get("memory_id"),
            "thread_id": data.get("thread_id"),
            "user_id": data.get("user_id"),
            "status": str(data.get("status") or "proposed"),
            "outcome": data.get("outcome"),
            "decision": data.get("decision"),
            "predicted_situation": data.get("predicted_situation"),
            "title": data.get("title"),
            "message": data.get("message"),
            "seed": self._ensure_json_text(
                self._sanitize_for_json(data.get("seed") or {})
            ),
            "proposed_action": self._ensure_json_text(
                self._sanitize_for_json(data.get("proposed_action") or {})
            ),
            "source_memory_ids": self._ensure_json_text(
                self._sanitize_for_json(data.get("source_memory_ids") or [])
            ),
            "confidence": data.get("confidence"),
            "score": data.get("score"),
            "risk_tier": int(data.get("risk_tier", 1))
            if data.get("risk_tier") is not None
            else 1,
            "dedup_key": data.get("dedup_key"),
            "proposal_id": data.get("proposal_id"),
            "external": 1 if data.get("external") else 0,
            "metadata": self._ensure_json_text(self._sanitize_for_json(metadata)),
            "expires_at": self._timestamp_bind(
                MemoryType.PROSPECTS, "expires_at", data.get("expires_at")
            ),
        }
        table_name = self._get_table_name(MemoryType.PROSPECTS)
        update_sql = f"""
            UPDATE {table_name} SET
                {", ".join(f"{col} = :{col}" for col in columns)},
                updated_at = {UTC_NOW_SQL}
            WHERE prospect_id = :prospect_id
        """
        insert_sql = f"""
            INSERT INTO {table_name} (
                id, prospect_id, {", ".join(columns)}, created_at, updated_at
            ) VALUES (
                :id, :prospect_id, {", ".join(f":{col}" for col in columns)}, {UTC_NOW_SQL}, {UTC_NOW_SQL}
            )
        """
        update_params = {k: v for k, v in params.items() if k != "id"}
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(update_sql, update_params)
            if cursor.rowcount == 0:
                try:
                    cursor.execute(insert_sql, params)
                except oracledb.IntegrityError:
                    cursor.execute(update_sql, update_params)
            conn.commit()
        return prospect_id

    @staticmethod
    def _coerce_utc_timestamp_bind(value: Any, *, naive: str = "utc") -> Any:
        """Bind ``value`` for a plain TIMESTAMP column, as naive UTC.

        Every TIMESTAMP column this provider writes holds UTC wall-clock time
        and is compared against ``SYS_EXTRACT_UTC(SYSTIMESTAMP)``. Datetimes,
        ISO-8601 strings and epoch seconds are accepted (an ISO string must
        not reach the bind: Oracle would parse it with the session NLS
        format, ORA-01843). Aware values are converted to UTC; naive ones are
        taken as UTC, or as local time with ``naive="local"`` for writers
        known to use ``datetime.now()``. Unreadable values bind as NULL.
        """
        return utc_bind(value, naive=naive)

    @classmethod
    def _timestamp_bind(cls, memory_type: MemoryType, column: str, value: Any) -> Any:
        """``_coerce_utc_timestamp_bind`` with the column's naive convention
        (``_NAIVE_LOCAL_COLUMNS``)."""
        local = column in _NAIVE_LOCAL_COLUMNS.get(memory_type, ())
        return cls._coerce_utc_timestamp_bind(value, naive="local" if local else "utc")

    def retrieve_by_query(
        self,
        query: Union[Dict[str, Any], str],
        memory_store_type: MemoryType = None,
        limit: int = 1,
        include_embedding: bool = False,
        memory_id: str = None,
        memory_type: Union[str, MemoryType] = None,
        **kwargs,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Retrieve documents from Oracle by query.

        Parameters:
        -----------
        query : Union[Dict[str, Any], str]
            The query to use for retrieval
        memory_store_type : MemoryType, optional
            The type of memory store (legacy parameter)
        memory_type : Union[str, MemoryType], optional
            The type of memory store (new parameter, takes precedence)
        memory_id : str, optional
            Filter results to specific memory_id
        limit : int
            The maximum number of documents to return
        include_embedding : bool
            Whether to include the embedding field in the results

        Returns:
        --------
        Optional[List[Dict[str, Any]]]
            The retrieved documents, or None if not found
        """
        # Handle new calling style: memory_type takes precedence over memory_store_type
        if memory_type is not None:
            if isinstance(memory_type, str):
                memory_store_type = MemoryType(memory_type)
            else:
                memory_store_type = memory_type

        if memory_store_type is None:
            raise ValueError("Either memory_store_type or memory_type must be provided")

        # Extract user_id up-front so we can apply it consistently across every
        # branch (dict queries, vector search, legacy cache paths, etc.).
        user_id_filter = kwargs.pop("user_id", _UNSET)

        # If memory_id filter is provided, add it to the query
        if memory_id is not None:
            if isinstance(query, dict):
                query = {**query, "memory_id": memory_id}
            else:
                # For string queries (semantic search), store memory_id for filtering
                kwargs["memory_id"] = memory_id

        # Fold user_id into the query/kwargs for downstream helpers that expect
        # the filter as part of the query dict (relational paths) or as an
        # explicit keyword (vector-search paths).
        if user_id_filter is not _UNSET:
            if isinstance(query, dict) and _memory_type_supports_user_id(
                memory_store_type
            ):
                query = {**query, "user_id": user_id_filter}
            kwargs["user_id"] = user_id_filter

        # Handle special cases with vector search
        if memory_store_type == MemoryType.PERSONAS:
            return self.retrieve_persona_by_query(query, limit=limit)
        elif memory_store_type == MemoryType.TOOLBOX:
            return self.retrieve_toolbox_item(
                query,
                limit,
                agent_id=kwargs.get("agent_id", _UNSET),
                user_id=kwargs.get("user_id", _UNSET),
            )
        elif memory_store_type == MemoryType.SKILLBOX:
            return self.retrieve_skillbox_item(
                query,
                limit,
                statuses=kwargs.get("statuses"),
                agent_id=kwargs.get("agent_id", _UNSET),
                user_id=kwargs.get("user_id", _UNSET),
            )
        elif memory_store_type == MemoryType.WORKFLOW_MEMORY:
            return self.retrieve_workflow_by_query(
                query,
                limit,
                user_id=kwargs.get("user_id", _UNSET),
                memory_id=memory_id,
                include_embedding=include_embedding,
            )
        elif memory_store_type == MemoryType.SUMMARIES:
            return self.retrieve_summaries_by_query(
                query,
                limit,
                user_id=kwargs.get("user_id", _UNSET),
                memory_id=memory_id,
                thread_id=kwargs.get("thread_id"),
                include_embedding=include_embedding,
            )
        elif memory_store_type == MemoryType.ENTITY_MEMORY:
            if isinstance(query, dict):
                return self._retrieve_by_filter(
                    query, memory_store_type, limit, include_embedding
                )
            from ...embeddings import get_embedding

            try:
                embedding = embed_as_query(get_embedding, query)
            except Exception as e:
                logger.error(f"Failed to generate embedding for entity query: {e}")
                return []

            return self._vector_search(
                MemoryType.ENTITY_MEMORY,
                embedding,
                limit=limit,
                memory_id=kwargs.get("memory_id"),
                user_id=kwargs.get("user_id", _UNSET),
                include_embedding=include_embedding,
            )
        elif memory_store_type == MemoryType.SEMANTIC_CACHE:
            if isinstance(query, dict):
                # Filter query for loading existing cache entries
                return self._retrieve_by_filter(
                    query, memory_store_type, limit, include_embedding
                )
            else:
                # String query for semantic similarity search
                return self.find_similar_cache_entries(query, limit=limit, **kwargs)
        elif memory_store_type == MemoryType.KNOWLEDGE_BASE:
            # Knowledge-base retrieval is always semantic. Callers either
            # pass a raw string (we embed it here) or a dict carrying a
            # pre-computed ``embedding`` plus optional scalar filters like
            # ``namespace`` or ``limit``. Routing the dict to
            # ``_retrieve_by_filter`` was wrong — it tried to build
            # ``WHERE embedding = :embedding AND limit = :limit`` and
            # Oracle rejected ``limit`` as an unknown column (ORA-00904).
            namespace_filter: Optional[str] = kwargs.get("namespace") or None
            query_embedding = None
            if isinstance(query, dict):
                query_embedding = query.get("embedding")
                namespace_filter = query.get("namespace") or namespace_filter
                # Allow the caller's dict to override the outer limit arg.
                dict_limit = query.get("limit")
                if isinstance(dict_limit, int) and dict_limit > 0:
                    limit = dict_limit
            elif isinstance(query, str) and query.strip():
                from ...embeddings import get_embedding

                try:
                    query_embedding = embed_as_query(get_embedding, query)
                except Exception as exc:
                    logger.error("Failed to embed knowledge_base query: %s", exc)
                    return []

            if query_embedding is None:
                # No embedding to search against — nothing meaningful to return.
                return []

            rows = self._vector_search(
                MemoryType.KNOWLEDGE_BASE,
                query_embedding,
                limit=limit,
                filters=({"namespace": namespace_filter} if namespace_filter else None),
                memory_id=kwargs.get("memory_id"),
                user_id=kwargs.get("user_id", _UNSET),
                knowledge_base_ids=kwargs.get("knowledge_base_ids"),
                include_embedding=include_embedding,
            )
            return rows
        elif memory_store_type == MemoryType.CONVERSATION_MEMORY:
            # Dict → straight filter; string → episodic semantic recall via
            # VECTOR_DISTANCE over per-turn embeddings (rows without an
            # embedding are excluded by the ``embedding IS NOT NULL`` guard
            # in _vector_search, so unmigrated/unbackfilled rows degrade to
            # "no matches" rather than erroring).
            if isinstance(query, dict):
                return self._retrieve_by_filter(
                    query, memory_store_type, limit, include_embedding
                )
            if isinstance(query, str) and query.strip():
                from ...embeddings import get_embedding

                try:
                    query_embedding = embed_as_query(get_embedding, query)
                except Exception as exc:
                    logger.error("Failed to embed conversation_memory query: %s", exc)
                    return []
                return self._vector_search(
                    MemoryType.CONVERSATION_MEMORY,
                    query_embedding,
                    limit=limit,
                    filters=(
                        {"thread_id": str(kwargs["thread_id"])}
                        if kwargs.get("thread_id") is not None
                        else None
                    ),
                    memory_id=kwargs.get("memory_id"),
                    user_id=kwargs.get("user_id", _UNSET),
                    include_embedding=include_embedding,
                )
            return []
        else:
            # Standard query
            if isinstance(query, dict):
                return self._retrieve_by_filter(
                    query, memory_store_type, limit, include_embedding
                )
            else:
                return []

    def _retrieve_by_filter(
        self,
        query: Dict[str, Any],
        memory_store_type: MemoryType,
        limit: int,
        include_embedding: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve documents by filter criteria using base tables."""
        table_name = self._get_table_name(memory_store_type)

        # Filter keys become SQL identifiers, so only known columns of this
        # table may appear; reject anything else before touching the DB.
        allowed_columns = _FILTER_COLUMNS.get(memory_store_type, frozenset())
        for key in query:
            if key == "_id":
                continue
            if key not in allowed_columns:
                raise ValueError(
                    f"Unsupported filter column {key!r} for "
                    f"{memory_store_type.value}"
                )

        # Drop ``user_id`` from the query predicate when the column has not
        # been added yet (unmigrated schemas). Defaults to keeping it so
        # tenant isolation is not silently weakened post-migration.
        query_has_user_id = "user_id" in query
        user_id_col_present = not query_has_user_id or self._memory_type_has_column(
            memory_store_type, "user_id"
        )
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Build WHERE clause from query (using actual column names)
            where_clauses = []
            params = {}

            for key, value in query.items():
                if key == "_id":
                    continue
                if key == "user_id" and not user_id_col_present:
                    # Silently drop user_id predicate on unmigrated schemas.
                    continue
                # Tenant isolation: ``user_id=None`` must match SQL ``IS NULL``,
                # not ``= NULL`` (which silently never matches in Oracle); in
                # an agent-wide store a user also sees the agent's own rows.
                if key == "user_id":
                    predicate, binds = _user_scope_sql(memory_store_type, value, key)
                    where_clauses.append(predicate)
                    params.update(binds)
                    continue
                where_clauses.append(f"{key} = :{key}")
                params[key] = value

            if memory_store_type == MemoryType.SEMANTIC_CACHE:
                # Expired entries are purged lazily; never serve one.
                # expires_at holds UTC, so compare against the UTC clock
                # rather than the session time zone.
                where_clauses.append(
                    f"(expires_at IS NULL OR expires_at > {UTC_NOW_SQL})"
                )

            where_sql = " AND ".join(where_clauses) if where_clauses else "1=1"

            # Semantic-cache rows use the registry projection; the other
            # types keep ``SELECT *`` with the generic LOB-aware mapping.
            fields = None
            if memory_store_type == MemoryType.SEMANTIC_CACHE:
                fields, _order_by = _LIST_SPECS[MemoryType.SEMANTIC_CACHE]
                fields = self._extended_fields(memory_store_type, fields)
            columns = _select_list(fields) if fields is not None else "*"

            sql = f"""
            SELECT {columns}
            FROM {table_name}
            WHERE {where_sql}
            FETCH FIRST :limit ROWS ONLY
            """

            params["limit"] = limit
            cursor.execute(sql, params)

            results = []
            for row in cursor:
                if fields is not None:
                    doc = self._apply_row_fields(fields, row, include_embedding)
                else:
                    doc = self._generic_row_to_dict(
                        cursor, row, memory_store_type, include_embedding
                    )
                results.append(doc)

            return results if results else None

    @staticmethod
    def _flatten_retention_meta(record):
        """Promote ``retention_meta`` keys onto rows read outside the registry.

        Archive-extended tables are read through ``archive.get_record``, which
        returns raw columns; the driver may already have decoded the JSON
        column into a dict. Keep parity with the registry's ``json_flatten``
        projection so callers read ``suppressed_by`` etc. directly.
        """
        if not isinstance(record, dict):
            return record
        meta = record.get("retention_meta")
        if isinstance(meta, (str, bytes)):
            try:
                meta = json.loads(meta)
            except (TypeError, ValueError):
                meta = None
        elif hasattr(meta, "read"):
            try:
                meta = json.loads(meta.read())
            except (TypeError, ValueError):
                meta = None
        if isinstance(meta, dict):
            for key, value in meta.items():
                record.setdefault(key, value)
        return record

    def retrieve_by_id(
        self, id: str, memory_store_type: MemoryType
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve a document from Oracle by ID.

        Parameters:
        -----------
        id : str
            The document ID
        memory_store_type : MemoryType
            The type of memory store

        Returns:
        --------
        Optional[Dict[str, Any]]
            The retrieved document, or None if not found
        """
        # Special handling for MEMAGENT
        if memory_store_type == MemoryType.MEMAGENT:
            return self.retrieve_memagent(id)

        if memory_store_type.value in getattr(self, "_archive_types", set()):
            from .archive import get_record

            record = get_record(self, memory_store_type, id)
            if record is not None or memory_store_type not in _BY_ID_SPECS:
                return self._flatten_retention_meta(record)
            # The archive only knows its own natural ids (semantic_cache
            # rows addressed by cache_key are not among them); fall through
            # to the registry projection instead of reporting a miss.

        # Registry-driven types are addressed by their logical string id
        # (persona_id / tool_id / skill_id / workflow_id / tool_log_id).
        # These need dedicated projections because the generic
        # ``SELECT id, data`` fallback below has no ``data`` column to read
        # — without them, by-id loads silently returned None (workflow
        # skill exemplars and the LLM-facing ``retrieve_tool_log_entry``
        # compact-reference pattern in particular broke).
        spec = _BY_ID_SPECS.get(memory_store_type)
        if spec is not None:
            id_column, fields = spec
            # Match list/vector reads: a by-ID expansion must preserve, e.g.,
            # a chunk's namespace and identity for scope/provenance checks.
            fields = self._extended_fields(memory_store_type, fields)
            bound_id = id
            if id_column == "id":
                try:
                    bound_id = self._normalize_raw_uuid(id)
                except (ValueError, TypeError, AttributeError):
                    return None
            table_name = self._get_table_name(memory_store_type)
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"""
                    SELECT {_select_list(fields)}
                    FROM {table_name}
                    WHERE {id_column} = :{id_column}
                    """,
                    {id_column: bound_id},
                )
                row = cursor.fetchone()
                if row is None and memory_store_type in self._LOGICAL_ID_COLUMNS:
                    try:
                        row_id = uuid.UUID(str(id)).bytes
                    except (ValueError, TypeError):
                        row_id = None
                    if row_id is not None:
                        cursor.execute(
                            f"""
                            SELECT {_select_list(fields)}
                            FROM {table_name}
                            WHERE id = :row_id
                            """,
                            {"row_id": row_id},
                        )
                        row = cursor.fetchone()
                if not row:
                    return None
                return self._apply_row_fields(fields, row)
        if memory_store_type == MemoryType.ENTITY_MEMORY:
            table_name = self._get_table_name(memory_store_type)
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"""
                    SELECT * FROM {table_name}
                    WHERE entity_id = :entity_id
                    """,
                    {"entity_id": id},
                )
                row = cursor.fetchone()
                if row:
                    return self._generic_row_to_dict(
                        cursor, row, memory_store_type, include_embedding=True
                    )
                return None

        # Conversation rows: RAW(16) row id, addressed by canonical uuid str.
        # Previously fell into the generic ``SELECT id, data`` fallback below
        # (no ``data`` column exists) and silently returned None — breaking
        # by-id message reconstruction (summary expansion, tenant checks).
        if memory_store_type == MemoryType.CONVERSATION_MEMORY:
            try:
                row_id = (
                    bytes(id)
                    if isinstance(id, (bytes, bytearray))
                    else uuid.UUID(str(id)).bytes
                )
            except (ValueError, TypeError):
                return None
            table_name = self._get_table_name(memory_store_type)
            fields = _conversation_fields("ts_attr") + self._conversation_scope_fields(
                memory_store_type
            )
            with self._get_connection() as conn:
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        f"""
                        SELECT {_select_list(fields)}
                        FROM {table_name}
                        WHERE id = :id
                        """,
                        {"id": row_id},
                    )
                except Exception as exc:
                    logger.debug("retrieve_by_id(conversation_memory) failed: %s", exc)
                    return None
                row = cursor.fetchone()
                if not row:
                    return None
                return self._apply_row_fields(fields, row)

        # For shared memory, query base table directly
        if memory_store_type == MemoryType.SHARED_MEMORY:
            table_name = self._get_table_name(memory_store_type)
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"""
                    SELECT {_select_list(_SHARED_MEMORY_BY_ID)}
                    FROM {table_name}
                    WHERE memory_id = :memory_id
                    """,
                    {"memory_id": id},
                )
                row = cursor.fetchone()
                if row:
                    return self._apply_row_fields(_SHARED_MEMORY_BY_ID, row)
                return None

        # Generic base-table fallback for memory types without a dedicated
        # branch above. Most tables no longer have a ``data`` JSON column,
        # so this path is deliberately conservative — failures return None
        # rather than raise, and specific memory types should add their own
        # branch above when they need reliable by-id lookup.
        table_name = self._get_table_name(memory_store_type)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                doc_id = uuid.UUID(id).bytes
                cursor.execute(
                    f"SELECT id, data FROM {table_name} WHERE id = :id",
                    {"id": doc_id},
                )
                row = cursor.fetchone()
                if row:
                    doc = self._doc_to_dict(row[1])
                    doc["_id"] = str(uuid.UUID(bytes=row[0]))
                    return doc
            except Exception as exc:
                logger.debug(
                    "retrieve_by_id fallback failed for %s/%s: %s",
                    memory_store_type.value,
                    id,
                    exc,
                )
            return None

    def retrieve_by_name(
        self, name: str, memory_store_type: MemoryType, include_embedding: bool = False
    ) -> Optional[Dict[str, Any]]:
        if memory_store_type not in self.NAME_FILTER_TYPES:
            return None
        table_name = self._get_table_name(memory_store_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute(
                f"""
                SELECT * FROM {table_name}
                WHERE name = :name
                FETCH FIRST 1 ROWS ONLY
                """,
                {"name": name},
            )
            row = cursor.fetchone()
            if not row:
                return None
            return self._generic_row_to_dict(
                cursor, row, memory_store_type, include_embedding
            )

    def delete_observability_bundle(self, record_id, fingerprint):
        from ...observability.index import digest
        from ...observability.normalization import read_payload

        row = self.retrieve_by_id(record_id, MemoryType.SHARED_MEMORY)
        payload = read_payload(row) if row else None
        if (
            not payload
            or payload.get("record_type") != "observability_trace_bundle"
            or digest(payload) != fingerprint
        ):
            return False
        from .binds import bind_clobs

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"DELETE FROM {self._get_table_name(MemoryType.SHARED_MEMORY)} WHERE memory_id = :record_id AND DBMS_LOB.COMPARE(content, :expected) = 0",
                bind_clobs(
                    cursor,
                    {"record_id": record_id, "expected": row["content"]},
                    ("expected",),
                ),
            )
            removed = cursor.rowcount == 1
            conn.commit()
            return removed

    # Rows exposed under a logical string id (``_id``) rather than their
    # RAW(16) row id. ``retrieve_by_id``/``delete_by_id`` try the logical
    # column first and fall back to the physical id when the value is a UUID.
    _LOGICAL_ID_COLUMNS = {
        MemoryType.WORKFLOW_MEMORY: "workflow_id",
        MemoryType.TOOL_LOG: "tool_log_id",
        MemoryType.PROSPECTS: "prospect_id",
        MemoryType.SUMMARIES: "summary_id",
        MemoryType.ENTITY_MEMORY: "entity_id",
        MemoryType.SEMANTIC_CACHE: "cache_key",
    }

    def delete_by_id(self, id: str, memory_store_type: MemoryType) -> bool:
        """Delete a document by ID.

        Returns True only when a row was actually removed.
        """
        table_name = self._get_table_name(memory_store_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()

            logical_column = self._LOGICAL_ID_COLUMNS.get(memory_store_type)
            if logical_column is not None:
                params = {logical_column: str(id)}
                try:
                    params["row_id"] = uuid.UUID(str(id)).bytes
                except (ValueError, TypeError):
                    cursor.execute(
                        f"DELETE FROM {table_name} "
                        f"WHERE {logical_column} = :{logical_column}",
                        params,
                    )
                else:
                    cursor.execute(
                        f"DELETE FROM {table_name} "
                        f"WHERE {logical_column} = :{logical_column} OR id = :row_id",
                        params,
                    )
                conn.commit()
                return cursor.rowcount > 0

            if memory_store_type == MemoryType.SHARED_MEMORY:
                # Shared-memory rows are stored and read by their logical
                # memory_id (store() upserts on it, so it names one row).
                params = {"memory_id": str(id)}
                clause = "memory_id = :memory_id"
                try:
                    params["row_id"] = uuid.UUID(str(id)).bytes
                    clause += " OR id = :row_id"
                except (ValueError, TypeError):
                    pass
                cursor.execute(f"DELETE FROM {table_name} WHERE {clause}", params)
                conn.commit()
                return cursor.rowcount > 0

            if memory_store_type == MemoryType.PERSONAS:
                cursor.execute(
                    f"DELETE FROM {table_name} WHERE persona_id = :persona_id",
                    {"persona_id": id},
                )
                conn.commit()
                return cursor.rowcount > 0

            if memory_store_type == MemoryType.TOOLBOX:
                cursor.execute(
                    f"DELETE FROM {table_name} WHERE tool_id = :tool_id",
                    {"tool_id": id},
                )
                conn.commit()
                return cursor.rowcount > 0

            if memory_store_type == MemoryType.SKILLBOX:
                cursor.execute(
                    f"DELETE FROM {table_name} WHERE skill_id = :skill_id",
                    {"skill_id": id},
                )
                conn.commit()
                return cursor.rowcount > 0

            if memory_store_type == MemoryType.MEMAGENT:
                cursor.execute(
                    f"DELETE FROM {table_name} WHERE agent_id = :agent_id",
                    {"agent_id": id},
                )
                conn.commit()
                return cursor.rowcount > 0

            try:
                doc_id = uuid.UUID(id).bytes
            except (ValueError, Exception):
                return False

            cursor.execute(f"DELETE FROM {table_name} WHERE id = :id", {"id": doc_id})
            conn.commit()

            return cursor.rowcount > 0

    def delete_by_name(self, name: str, memory_store_type: MemoryType) -> bool:
        """Delete a document by name."""
        if memory_store_type not in self.NAME_FILTER_TYPES:
            return False
        table_name = self._get_table_name(memory_store_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute(
                f"DELETE FROM {table_name} WHERE name = :name", {"name": name}
            )
            conn.commit()

            return cursor.rowcount > 0

    def delete_all(self, memory_store_type: MemoryType) -> bool:
        """Delete all documents within a memory store type."""
        table_name = self._get_table_name(memory_store_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute(f"DELETE FROM {table_name}")
            conn.commit()

            return cursor.rowcount > 0

    def touch_many(
        self,
        record_ids: Any,
        memory_store_type: Any,
        *,
        now: Any = None,
    ) -> int:
        """Record a recall of each memory in one UPDATE statement.

        Sets ``last_accessed_at`` and increments ``access_count`` for every
        row whose logical id or RAW row id is in ``record_ids``. ``now``
        defaults to the database clock in UTC (``SYS_EXTRACT_UTC(SYSTIMESTAMP)``,
        the clock of every TIMESTAMP column). Failures are logged, never raised: a recall must
        not fail a turn. Returns the number of rows updated.
        """
        memory_type = (
            memory_store_type
            if isinstance(memory_store_type, MemoryType)
            else MemoryType(memory_store_type)
        )
        if memory_type not in _RETENTION_TYPES or not self._memory_type_has_column(
            memory_type, "last_accessed_at"
        ):
            logger.debug("touch_many: %s has no last_accessed_at column", memory_type)
            return 0
        identifiers = list(
            dict.fromkeys(
                str(record_id).strip() for record_id in (record_ids or []) if record_id
            )
        )
        identifiers = [identifier for identifier in identifiers if identifier]
        if not identifiers:
            return 0

        params: Dict[str, Any] = {}
        if now is None:
            now_sql = UTC_NOW_SQL
        else:
            bound_now = self._coerce_utc_timestamp_bind(now)
            if bound_now is None:
                raise ValueError(
                    "now must be a datetime, ISO-8601 string or epoch seconds"
                )
            now_sql = ":now"
            params["now"] = bound_now

        logical_column = self._LOGICAL_ID_COLUMNS.get(memory_type)
        table_name = self._get_table_name(memory_type)
        touched = 0
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                for start in range(0, len(identifiers), 500):
                    chunk = identifiers[start : start + 500]
                    binds: Dict[str, Any] = dict(params)
                    logical_binds: List[str] = []
                    raw_binds: List[str] = []
                    for index, identifier in enumerate(chunk):
                        if logical_column is not None:
                            logical_binds.append(f":logical_{index}")
                            binds[f"logical_{index}"] = identifier
                        try:
                            raw_id = uuid.UUID(identifier).bytes
                        except (ValueError, TypeError):
                            continue
                        raw_binds.append(f":row_{index}")
                        binds[f"row_{index}"] = raw_id
                    predicates: List[str] = []
                    if logical_binds:
                        predicates.append(
                            f"{logical_column} IN ({', '.join(logical_binds)})"
                        )
                    if raw_binds:
                        predicates.append(f"id IN ({', '.join(raw_binds)})")
                    if not predicates:
                        continue
                    cursor.execute(
                        f"UPDATE {table_name} "
                        f"SET last_accessed_at = {now_sql}, "
                        "access_count = NVL(access_count, 0) + 1 "
                        f"WHERE {' OR '.join(predicates)}",
                        binds,
                    )
                    touched += max(int(cursor.rowcount or 0), 0)
                conn.commit()
            except Exception as exc:
                conn.rollback()
                logger.warning(
                    "touch_many could not update %s rows: %s", memory_type.value, exc
                )
                return 0
        return touched

    # Payload keys promoted onto observability rows (mirrors the base class).
    _OBSERVABILITY_PROMOTED_KEYS = (
        "record_type",
        "application_id",
        "agent_id",
        "run_id",
        "turn_id",
        "root_trace_id",
        "trace_memory_id",
        "thread_id",
        "user_id",
    )

    @staticmethod
    def _observability_json_value(key: str) -> str:
        return f"JSON_VALUE(content, '$.{key}' RETURNING VARCHAR2(512) NULL ON ERROR)"

    @classmethod
    def _observability_memory_expr(cls) -> str:
        jv = cls._observability_json_value
        return f"COALESCE({jv('trace_memory_id')}, {jv('memory_id')}, memory_id)"

    @classmethod
    def _observability_index_specs(cls) -> Dict[str, str]:
        """Index name -> the expressions ``query_observability_records``
        filters on, written exactly as the query writes them (Oracle uses a
        function-based index only for the same expression).

        Without them every observability read (a conversation's trace
        replays, its context history, the memory timeline) parses the JSON
        of every shared-memory row: about 14 seconds for 15,000 rows on a
        small Autonomous Database.
        """
        record_type = cls._observability_json_value("record_type")
        return {
            "idx_shared_obs_memory": (
                f"{record_type}, {cls._observability_memory_expr()}"
            ),
            "idx_shared_obs_agent": (
                f"{record_type}, {cls._observability_json_value('agent_id')}"
            ),
        }

    def _create_observability_indexes(
        self, cursor, conn, catalog: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """Create the observability indexes the schema lacks; returns the
        names created.

        ``ONLINE`` keeps the table writable while an index builds (agents
        keep recording traces); an edition without online builds gets a
        plain build. A failure is logged, never raised: reads still work,
        only slower.
        """
        existing = (catalog or {}).get("indexes")
        if existing is None:
            cursor.execute("SELECT index_name FROM user_indexes")
            existing = {str(row[0]).upper() for row in cursor.fetchall()}
        table = self._get_table_name(MemoryType.SHARED_MEMORY)
        created: List[str] = []
        for name, expressions in self._observability_index_specs().items():
            if name.upper() in existing:
                continue
            statement = f"CREATE INDEX {name} ON {table} ({expressions})"
            for suffix in (" ONLINE", ""):
                try:
                    cursor.execute(statement + suffix)
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    text = str(exc)
                    if any(code in text for code in ("ORA-00955", "ORA-01408")):
                        break  # created meanwhile, or the same columns exist
                    if suffix and "ORA-00439" in text:
                        continue  # no online builds in this edition
                    logger.warning(
                        "Could not create observability index %s (reads stay "
                        "correct, only slower): %s",
                        name,
                        exc,
                    )
                    break
                created.append(name)
                existing.add(name.upper())
                break
        return created

    @staticmethod
    def _encode_observability_cursor(timestamp: Any, row_key: str) -> str:
        payload = json.dumps({"v": 2, "last": [str(timestamp or ""), str(row_key)]})
        return (
            base64.urlsafe_b64encode(payload.encode("utf-8"))
            .decode("ascii")
            .rstrip("=")
        )

    @staticmethod
    def _decode_observability_cursor(cursor: str) -> Any:
        """Return an ``int`` offset or a ``(timestamp, row_key)`` boundary."""
        try:
            padded = cursor + "=" * (-len(cursor) % 4)
            decoded = json.loads(base64.urlsafe_b64decode(padded))
        except Exception as exc:
            raise ValueError("Invalid observability cursor") from exc
        if isinstance(decoded, int) and not isinstance(decoded, bool) and decoded >= 0:
            return decoded  # Older offset cursors remain readable.
        if (
            isinstance(decoded, dict)
            and decoded.get("v") == 2
            and isinstance(decoded.get("last"), list)
            and len(decoded["last"]) == 2
        ):
            timestamp, row_key = decoded["last"]
            row_key = str(row_key)
            try:
                # Base-class cursors carry the dashed uuid string.
                row_key = uuid.UUID(row_key).hex.upper()
            except (ValueError, TypeError, AttributeError):
                row_key = row_key.upper()
            return (str(timestamp or ""), row_key)
        raise ValueError("Invalid observability cursor")

    def observability_row_cursor(self, row: Dict[str, Any]) -> str:
        """Cursor that continues ``query_observability_records`` after ``row``."""
        try:
            row_key = uuid.UUID(str(row.get("_id"))).hex.upper()
        except (ValueError, TypeError, AttributeError):
            row_key = str(row.get("_id") or "")
        return self._encode_observability_cursor(row.get("timestamp"), row_key)

    def query_observability_records(
        self,
        memory_store_type: Any,
        *,
        agent_ids: Optional[List[str]] = None,
        memory_ids: Optional[List[str]] = None,
        thread_id: Optional[str] = None,
        user_id: Any = _ANY_USER,
        application_id: Optional[str] = None,
        record_type: Optional[str] = None,
        tool_name: Optional[str] = None,
        success: Optional[bool] = None,
        event_filters: Optional[Dict[str, Any]] = None,
        start_time: Any = None,
        end_time: Any = None,
        limit: int = 250,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Indexed, cursor-paginated shared-memory observability page.

        Scope predicates (agent / record_type / memory / user / application
        / thread / time window) run as ``JSON_VALUE`` expressions over the
        JSON ``content`` column, newest first with ``FETCH FIRST``, so the
        learning store, memory-evolution timeline and harness evidence never
        scan the whole table. Filters this path cannot express fall back to
        the portable base implementation.
        """
        try:
            kind = (
                memory_store_type
                if isinstance(memory_store_type, MemoryType)
                else MemoryType(memory_store_type)
            )
        except ValueError:
            kind = None
        if (
            kind != MemoryType.SHARED_MEMORY
            or tool_name is not None
            or success is not None
            or event_filters
        ):
            return super().query_observability_records(
                memory_store_type,
                agent_ids=agent_ids,
                memory_ids=memory_ids,
                thread_id=thread_id,
                user_id=user_id,
                application_id=application_id,
                record_type=record_type,
                tool_name=tool_name,
                success=success,
                event_filters=event_filters,
                start_time=start_time,
                end_time=end_time,
                limit=limit,
                cursor=cursor,
            )

        started_at = time.perf_counter()
        safe_limit = max(1, min(int(limit or 250), 1000))
        jv = self._observability_json_value
        timestamp_expr = (
            f"COALESCE({jv('timestamp')}, {jv('started_at')}, "
            # created_at holds UTC; render it like the payloads' ISO stamps.
            "TO_CHAR(created_at, 'YYYY-MM-DD\"T\"HH24:MI:SS.FF6') || '+00:00')"
        )
        agent_expr = jv("agent_id")
        memory_expr = self._observability_memory_expr()

        clauses: List[str] = []
        binds: Dict[str, Any] = {}
        wanted_agents = [str(value) for value in (agent_ids or []) if value]
        wanted_memories = [str(value) for value in (memory_ids or []) if value]
        if wanted_agents or wanted_memories:
            scope_parts: List[str] = []
            if wanted_agents:
                names = []
                for index, value in enumerate(wanted_agents):
                    names.append(f":agent_{index}")
                    binds[f"agent_{index}"] = value
                scope_parts.append(f"{agent_expr} IN ({', '.join(names)})")
            if wanted_memories:
                names = []
                for index, value in enumerate(wanted_memories):
                    names.append(f":scope_memory_{index}")
                    binds[f"scope_memory_{index}"] = value
                scope_parts.append(f"{memory_expr} IN ({', '.join(names)})")
            clauses.append("(" + " OR ".join(scope_parts) + ")")
        if record_type is not None:
            clauses.append(f"{jv('record_type')} = :record_type")
            binds["record_type"] = str(record_type)
        if thread_id is not None:
            clauses.append(
                f"COALESCE({jv('thread_id')}, {jv('conversation_id')}) = :thread_id"
            )
            binds["thread_id"] = str(thread_id)
        if user_id is not _ANY_USER:
            if user_id is None:
                clauses.append(f"{jv('user_id')} IS NULL")
            else:
                clauses.append(f"{jv('user_id')} = :scope_user_id")
                binds["scope_user_id"] = user_id
        if application_id is not None:
            clauses.append(f"{jv('application_id')} = :application_id")
            binds["application_id"] = str(application_id)
        if start_time is not None:
            clauses.append(f"{timestamp_expr} >= :start_time")
            binds["start_time"] = str(start_time)
        if end_time is not None:
            clauses.append(f"{timestamp_expr} <= :end_time")
            binds["end_time"] = str(end_time)

        offset = 0
        boundary = None
        if cursor:
            decoded = self._decode_observability_cursor(cursor)
            if isinstance(decoded, int):
                offset = decoded
            else:
                boundary = decoded

        fields, _order_by = _LIST_SPECS[MemoryType.SHARED_MEMORY]
        # The page never returns vectors; keep the wide column out of the scan.
        fields = tuple(field for field in fields if field.col != "embedding")
        inner = (
            f"SELECT {_select_list(fields)}, {timestamp_expr} AS obs_timestamp, "
            f"RAWTOHEX(id) AS obs_row_key "
            f"FROM {self._get_table_name(MemoryType.SHARED_MEMORY)}"
        )
        if clauses:
            inner += " WHERE " + " AND ".join(clauses)
        sql = f"SELECT * FROM ({inner})"
        if boundary is not None:
            sql += (
                " WHERE (obs_timestamp < :last_timestamp OR "
                "(obs_timestamp = :last_timestamp AND obs_row_key < :last_row_key))"
            )
            binds["last_timestamp"], binds["last_row_key"] = boundary
        sql += " ORDER BY obs_timestamp DESC, obs_row_key DESC"
        if offset:
            sql += " OFFSET :page_offset ROWS"
            binds["page_offset"] = offset
        sql += " FETCH FIRST :page_size ROWS ONLY"
        binds["page_size"] = safe_limit + 1

        with self._get_connection() as conn:
            db_cursor = conn.cursor()
            db_cursor.execute(sql, binds)
            rows = db_cursor.fetchall()

        width = len(fields)
        items: List[Dict[str, Any]] = []
        for row in rows[:safe_limit]:
            doc = self._apply_row_fields(fields, row[:width], include_embedding=False)
            doc["timestamp"] = row[width]
            payload = doc.get("content")
            if isinstance(payload, dict):
                for key in self._OBSERVABILITY_PROMOTED_KEYS:
                    if doc.get(key) is None and payload.get(key) is not None:
                        doc[key] = payload[key]
            items.append(doc)

        has_more = len(rows) > safe_limit
        next_cursor = None
        if has_more and items:
            last = rows[safe_limit - 1]
            next_cursor = self._encode_observability_cursor(
                last[width], last[width + 1]
            )
        return {
            "items": items,
            "next_cursor": next_cursor,
            "has_more": has_more,
            "limit": safe_limit,
            "count": len(items),
            "scanned_count": len(items),
            "elapsed_ms": round((time.perf_counter() - started_at) * 1000, 3),
            "provider": type(self).__name__,
        }

    def purge_expired_semantic_cache(self, now: Any = None) -> int:
        """Delete semantic-cache rows whose ``expires_at`` has passed.

        ``now`` defaults to the database clock in UTC
        (``SYS_EXTRACT_UTC(SYSTIMESTAMP)``), matching how ``expires_at`` is
        stored; a ``datetime``, ISO-8601 string or epoch seconds may be
        supplied instead and is bound as naive UTC. Returns the number of
        rows removed.
        """
        table_name = self._get_table_name(MemoryType.SEMANTIC_CACHE)
        params: Dict[str, Any] = {}
        if now is None:
            boundary = UTC_NOW_SQL
        else:
            bound = self._coerce_utc_timestamp_bind(now)
            if bound is None:
                raise ValueError(
                    "now must be a datetime, ISO-8601 string or epoch seconds"
                )
            boundary = ":now"
            params["now"] = bound

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"DELETE FROM {table_name} "
                f"WHERE expires_at IS NOT NULL AND expires_at < {boundary}",
                params,
            )
            deleted = max(int(cursor.rowcount or 0), 0)
            conn.commit()
        return deleted

    def list_all(
        self,
        memory_store_type: MemoryType,
        include_embedding: bool = False,
        user_id: Any = _UNSET,
    ) -> List[Dict[str, Any]]:
        """List all documents within a memory store type.

        Parameters:
        -----------
        memory_store_type : MemoryType
            Which memory store to enumerate.
        include_embedding : bool
            Whether to keep ``embedding`` fields in the returned dicts.
        user_id : str, optional
            Tenant scope. When provided (including ``None`` for the
            anonymous/legacy scope), results are restricted to rows whose
            stored ``user_id`` matches. When the sentinel default is used no
            ``user_id`` filter is applied (preserves legacy callers).
        """
        table_name = self._get_table_name(memory_store_type)
        base_results = self._list_all_from_table(
            table_name, memory_store_type, include_embedding
        )
        return self._apply_user_id_filter(base_results, memory_store_type, user_id)

    def query_memory_observations(
        self,
        memory_store_type,
        *,
        agent_id=None,
        memory_ids=None,
        user_id=_ANY_USER,
        application_id=None,
        exclude_ids=(),
        limit=200,
    ):
        from ...memory_archive import ID_FIELDS
        from ..base import _observation_matches
        from .archive import _decode, columns

        kind = MemoryType(memory_store_type)
        schema = columns(self, kind)

        def field(key):
            if key in schema:
                return key
            if "archive_extras" in schema:
                return f"JSON_VALUE(archive_extras, '$.{key}' RETURNING VARCHAR2(512) NULL ON ERROR)"
            return "NULL"

        owner = f"COALESCE({field('agent_id')}, {field('owner_agent_id')})"
        namespace = field("memory_id")
        clauses, binds = [], {"page_limit": max(1, min(int(limit), 1000))}
        names = []
        for index, memory_id in enumerate(dict.fromkeys(memory_ids or ())):
            key = "namespace_" + str(index)
            names.append(":" + key)
            binds[key] = memory_id
        namespaces = f"{namespace} IN ({', '.join(names)})" if names else "1 = 0"
        if agent_id:
            clauses.append(f"({owner} = :owner OR ({owner} IS NULL AND {namespaces}))")
            binds["owner"] = str(agent_id)
        elif names:
            clauses.append(namespaces)
        for key, value, enabled in (
            ("user_id", user_id, user_id is not _ANY_USER),
            ("application_id", application_id, application_id is not None),
        ):
            if enabled:
                if value is None:
                    clauses.append(field(key) + " IS NULL")
                else:
                    clauses.append(field(key) + " = :" + key)
                    binds[key] = value
        natural = ID_FIELDS.get(kind)
        exclusions = []
        for index, identifier in enumerate(exclude_ids):
            if not natural:
                try:
                    identifier = uuid.UUID(identifier).hex.upper()
                except ValueError:
                    continue
            key = "exclude_" + str(index)
            exclusions.append(":" + key)
            binds[key] = identifier
        if exclusions:
            selector = natural or "RAWTOHEX(id)"
            clauses.append(f"{selector} NOT IN ({', '.join(exclusions)})")
        selected = ", ".join(key for key in schema if key != "embedding")
        where = " AND ".join(clauses) or "1 = 1"
        with self._get_connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                f"SELECT {selected} FROM {self._get_table_name(kind)} WHERE {where} ORDER BY id FETCH FIRST :page_limit ROWS ONLY",
                binds,
            )
            rows = _decode(self, kind, cursor)
        return [
            row
            for row in rows
            if _observation_matches(
                row,
                agent_id=agent_id,
                memory_ids=memory_ids,
                user_id=user_id,
                application_id=application_id,
                exclude_ids=exclude_ids,
            )
        ]

    def list_tool_logs(
        self,
        memory_id: Optional[str] = None,
        user_id: Any = _UNSET,
        limit: int = 20,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Recent tool-log rows for a memory/thread (most-recent first).

        Native counterpart to the MongoDB provider's indexed query. The
        memory/user/thread predicates and the row limit are pushed into SQL;
        the shared :func:`filter_tool_log_rows` then applies the exact same
        scoping rules to the small page that comes back.
        """
        if MemoryType.TOOL_LOG.value in getattr(self, "_archive_types", set()):
            rows = self.list_all(MemoryType.TOOL_LOG)
        else:
            rows = self._query_tool_logs(
                memory_id=memory_id, user_id=user_id, thread_id=thread_id, limit=limit
            )
        return filter_tool_log_rows(
            rows,
            memory_id=memory_id,
            # The shared filter only knows its own "not supplied" marker.
            user_id=_ANY_USER if user_id is _UNSET else user_id,
            thread_id=thread_id,
            limit=limit,
        )

    def _query_tool_logs(
        self,
        *,
        memory_id: Optional[str],
        user_id: Any,
        thread_id: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Indexed tool_log page, most-recent first, scoped in SQL."""
        fields, _order_by = _LIST_SPECS[MemoryType.TOOL_LOG]
        clauses: List[str] = []
        params: Dict[str, Any] = {}
        if memory_id:
            clauses.append("memory_id = :memory_id")
            params["memory_id"] = memory_id
        if user_id is not _UNSET and self._memory_type_has_column(
            MemoryType.TOOL_LOG, "user_id"
        ):
            if user_id is None:
                clauses.append("user_id IS NULL")
            else:
                clauses.append("user_id = :user_id")
                params["user_id"] = user_id
        if thread_id is not None:
            if thread_id:
                clauses.append("thread_id = :thread_id")
                params["thread_id"] = thread_id
            else:
                # Oracle stores '' as NULL.
                clauses.append("thread_id IS NULL")
        sql = (
            f"SELECT {_select_list(fields)} "
            f"FROM {self._get_table_name(MemoryType.TOOL_LOG)}"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY timestamp DESC"
        try:
            limit_value = int(limit)
        except (TypeError, ValueError):
            limit_value = 0
        if limit_value > 0:
            sql += " FETCH FIRST :limit ROWS ONLY"
            params["limit"] = limit_value
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            return [self._apply_row_fields(fields, row, False) for row in cursor]

    @staticmethod
    def _apply_user_id_filter(
        rows: List[Dict[str, Any]],
        memory_store_type: MemoryType,
        user_id: Any,
    ) -> List[Dict[str, Any]]:
        """Client-side user_id filter. ``_UNSET`` disables filtering.

        Exact in personal stores; in AGENT_WIDE_STORES (toolbox included) a
        user also sees the rows with no user_id.
        """
        if user_id is _UNSET:
            return rows
        if not (
            _memory_type_supports_user_id(memory_store_type)
            or memory_store_type.value in AGENT_WIDE_STORES
        ):
            return rows
        return [
            row
            for row in rows
            if user_scope_matches(row.get("user_id"), user_id, memory_store_type)
        ]

    def _list_all_from_table(
        self,
        table_name: str,
        memory_store_type: MemoryType,
        include_embedding: bool = False,
    ) -> List[Dict[str, Any]]:
        """List all documents from a base table."""
        if memory_store_type.value in getattr(self, "_archive_types", set()):
            from .archive import list_records

            records = list_records(self, memory_store_type)
            if not include_embedding:
                for record in records:
                    record.pop("embedding", None)
            return records
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Registry-driven types: these tables have individual columns,
            # not a generic ``data`` column, so build the projection and the
            # row→dict mapping from the shared field specs.
            spec = _LIST_SPECS.get(memory_store_type)
            if spec is not None:
                fields, order_by = spec
                fields = self._extended_fields(memory_store_type, fields)
                query = f"""
                    SELECT {_select_list(fields)}
                    FROM {table_name}
                """
                if order_by:
                    query += f" ORDER BY {order_by}"
                cursor.execute(query)
                results = []
                for row in cursor:
                    try:
                        results.append(
                            self._apply_row_fields(fields, row, include_embedding)
                        )
                    except Exception as row_error:
                        logger.warning(
                            "Error processing %s row: %s",
                            memory_store_type.value,
                            row_error,
                        )
                        continue
                return results
            if memory_store_type == MemoryType.MEMAGENT:
                # Agents are stored across `agents`, `agent_llm_configs`,
                # `agent_memories`, and `personas`. Reuse ``retrieve_memagent``
                # per row so every agent comes back fully hydrated instead of
                # relying on a (non-existent) ``data`` JSON column.
                try:
                    cursor.execute(f"SELECT agent_id FROM {table_name}")
                    agent_ids = [row[0] for row in cursor.fetchall() if row and row[0]]
                except Exception as exc:
                    logger.error("Failed to list agent_ids from agents table: %s", exc)
                    return []

                results: List[Dict[str, Any]] = []
                for agent_id in agent_ids:
                    try:
                        agent_model = self.retrieve_memagent(agent_id)
                    except Exception as exc:
                        logger.warning(
                            "Failed to hydrate memagent %s: %s", agent_id, exc
                        )
                        continue
                    if agent_model is None:
                        continue
                    doc = (
                        agent_model.model_dump()
                        if hasattr(agent_model, "model_dump")
                        else agent_model.__dict__
                    )
                    if not include_embedding:
                        doc.pop("embedding", None)
                    results.append(doc)
                return results
            else:
                # Unknown memory type — surface rather than swallow.
                try:
                    query = f"SELECT id, data FROM {table_name}"
                    cursor.execute(query)
                    results = []
                    for row in cursor:
                        doc = self._doc_to_dict(row[1], include_embedding)
                        if row[0]:
                            doc["_id"] = str(uuid.UUID(bytes=row[0]))
                        results.append(doc)
                    return results
                except Exception as table_error:
                    logger.error(
                        f"Failed to query base table {table_name}: {table_error}"
                    )
                    return []

    def retrieve_conversation_history_ordered_by_timestamp(
        self,
        memory_id: str,
        include_embedding: bool = False,
        memory_type: Union[str, MemoryType] = None,
        limit: int = None,
        user_id: Any = _UNSET,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve conversation history ordered by timestamp.

        Parameters:
        -----------
        memory_id : str
            The memory ID to retrieve history for
        include_embedding : bool
            Whether to include embeddings
        memory_type : Union[str, MemoryType], optional
            Type of memory (defaults to CONVERSATION_MEMORY)
        limit : int, optional
            Maximum number of entries to return
        user_id : str, optional
            Multi-tenant scope. When provided (including explicit ``None``),
            results are restricted to rows whose stored ``user_id`` matches.
            When left at the sentinel default, no user_id filter is applied
            (legacy behavior).
        thread_id : str, optional
            Exact conversation thread to retrieve. When omitted, rows from
            every thread in the memory scope are returned.
        """
        # Default to CONVERSATION_MEMORY if not specified
        if memory_type is None:
            memory_type = MemoryType.CONVERSATION_MEMORY
        elif isinstance(memory_type, str):
            memory_type = MemoryType(memory_type)

        # Query from base table for proper timestamp ordering
        table_name = self._get_table_name(memory_type)

        # Build an optional user_id predicate. We introspect the column set
        # first so unmigrated schemas (no ``user_id`` yet) are tolerated
        # without noisy retry-on-exception logs.
        params = {"memory_id": memory_id}
        user_clause = ""
        if user_id is not _UNSET and self._memory_type_has_column(
            memory_type, "user_id"
        ):
            if user_id is None:
                user_clause = " AND user_id IS NULL"
            else:
                user_clause = " AND user_id = :user_id_scope"
                params["user_id_scope"] = user_id

        limit_value = 0
        if limit is not None:
            try:
                limit_value = int(limit)
            except (TypeError, ValueError):
                limit_value = 0

        with self._get_connection() as conn:
            cursor = conn.cursor()
            # The VECTOR column is wide; only ship it when asked for.
            trailing_fields = self._conversation_scope_fields(memory_type) + (
                (_EMB_OPT,) if include_embedding else ()
            )

            # Try the current schema first, then tolerate pre-migration
            # deployments that lack user_id and/or still call thread_id
            # conversation_id. Thread filtering stays native in every form.
            attempts = [("thread_id", True)]
            if user_clause:
                attempts.append(("thread_id", False))
            attempts.append(("conversation_id", True))
            if user_clause:
                attempts.append(("conversation_id", False))

            last_error = None
            for thread_column, include_user_scope in attempts:
                attempt_params = {"memory_id": memory_id}
                clauses = ["memory_id = :memory_id"]
                if include_user_scope and user_clause:
                    clauses.append(user_clause.replace(" AND ", "", 1))
                    if "user_id_scope" in params:
                        attempt_params["user_id_scope"] = params["user_id_scope"]
                if thread_id is not None:
                    clauses.append(f"{thread_column} = :thread_id")
                    attempt_params["thread_id"] = str(thread_id)
                fields = _conversation_fields("ts_str", thread_column) + trailing_fields
                select_sql = f"""
                    SELECT {_select_list(fields)}
                    FROM {table_name}
                    WHERE {' AND '.join(clauses)}
                """
                if limit_value > 0:
                    # Keep the most recent ``limit`` rows in the database and
                    # hand them back oldest-first.
                    attempt_params["limit"] = limit_value
                    sql = f"""
                    SELECT * FROM (
                        {select_sql}
                        ORDER BY timestamp DESC
                        FETCH FIRST :limit ROWS ONLY
                    )
                    ORDER BY timestamp
                    """
                else:
                    sql = select_sql + " ORDER BY timestamp"
                try:
                    cursor.execute(sql, attempt_params)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
            if last_error is not None:
                raise last_error

            return [
                self._apply_row_fields(fields, row, include_embedding) for row in cursor
            ]

    def _update_relational_by_id(
        self, id_value: str, data: Dict[str, Any], memory_store_type: MemoryType
    ) -> bool:
        """Update relational tables directly for memory types that avoid DV updates."""
        update_config = {
            MemoryType.CONVERSATION_MEMORY: {
                # Conversation rows are addressed by their RAW(16) row id —
                # "memory_id" here is the conversation GROUPING id shared by
                # every row of a thread, so using it as the WHERE key made
                # any update (embedding backfill, summary marking) rewrite
                # the entire conversation.
                "id_field": "id",
                "id_is_raw_uuid": True,
                "fields": {
                    "thread_id",
                    "role",
                    "content",
                    "timestamp",
                    "agent_id",
                    "summary_id",
                    "embedding",
                },
                "json_fields": set(),
                "timestamp_fields": {"timestamp"},
                "has_updated_at": False,
            },
            MemoryType.KNOWLEDGE_BASE: {
                "id_field": "id",
                "id_is_raw_uuid": True,
                "fields": {
                    "content",
                    "memory_type",
                    "importance",
                    "last_accessed",
                    "access_count",
                    "agent_id",
                    "embedding",
                    "status",
                    "superseded_by",
                    "superseded_at",
                },
                "json_fields": set(),
                "timestamp_fields": {"last_accessed", "superseded_at"},
                # Fields without a column merge into the metadata JSON.
                "metadata_extras": True,
                "has_updated_at": True,
            },
            MemoryType.PERSONAS: {
                "id_field": "persona_id",
                "fields": {
                    "name",
                    "role_type",
                    "background",
                    "traits",
                    "expertise",
                    "memory_id",
                    "agent_id",
                    "user_id",
                    "embedding",
                    "goals",
                    "version",
                    "evolution_history",
                    "guardrails",
                    "standing_rules",
                },
                "json_fields": {
                    "traits",
                    "expertise",
                    "evolution_history",
                    "guardrails",
                    "standing_rules",
                },
                "has_updated_at": True,
                "field_map": {"role": "role_type"},
            },
            MemoryType.SHORT_TERM_MEMORY: {
                "id_field": "id",
                "id_is_raw_uuid": True,
                "fields": {
                    "content",
                    "memory_type",
                    "ttl",
                    "agent_id",
                    "expires_at",
                    "embedding",
                },
                "json_fields": set(),
                "timestamp_fields": {"expires_at"},
                "metadata_extras": True,
                "has_updated_at": False,
            },
            MemoryType.TOOLBOX: {
                "id_field": "tool_id",
                "fields": {
                    "name",
                    "description",
                    "signature",
                    "docstring",
                    "tool_type",
                    "parameters",
                    "input_schema",
                    "tool_policy",
                    "aliases",
                    "deprecated_arguments",
                    "queries",
                    "import_reference",
                    "memory_id",
                    "agent_id",
                    "origin",
                    "embedding",
                },
                "json_fields": {
                    "parameters",
                    "input_schema",
                    "tool_policy",
                    "aliases",
                    "deprecated_arguments",
                    "queries",
                },
                "has_updated_at": True,
                "field_map": {"type": "tool_type"},
            },
            MemoryType.SKILLBOX: {
                "id_field": "skill_id",
                "fields": {
                    "embedding",
                    "status",
                    "injection_role",
                    "version",
                    "promoted_at",
                    "demoted_at",
                    "demotion_reason",
                    "baseline",
                    "stats",
                },
                "json_fields": {"baseline", "stats"},
                "timestamp_fields": {"promoted_at", "demoted_at"},
                "has_updated_at": True,
            },
            MemoryType.WORKFLOW_MEMORY: {
                "id_field": "workflow_id",
                "allow_raw_id": True,
                "fields": {
                    "name",
                    "description",
                    "current_step",
                    "status",
                    "memory_id",
                    "agent_id",
                    "user_query",
                    "steps",
                    "outcome",
                    "canonical_hash",
                    "canonical_signature",
                    "step_count",
                    "promoted_skill_id",
                    "skills_activated",
                    "shadow_evaluations",
                    "outcome_verified",
                    "skills_held_out",
                    "origin_thread_id",
                    "embedding",
                },
                "json_fields": {
                    "steps",
                    "outcome",
                    "canonical_signature",
                    "skills_activated",
                    "shadow_evaluations",
                    "skills_held_out",
                },
                "has_updated_at": True,
            },
            MemoryType.SUMMARIES: {
                "id_field": "summary_id",
                "fields": {
                    "content",
                    "summary_type",
                    "memory_id",
                    "agent_id",
                    "user_id",
                    "source_message_ids",
                    "period_start",
                    "period_end",
                    "memory_units_count",
                    "embedding",
                },
                "json_fields": {"source_message_ids"},
                "epoch_fields": {"period_start", "period_end"},
                "has_updated_at": False,
            },
            MemoryType.ENTITY_MEMORY: {
                "id_field": "entity_id",
                "fields": {
                    "name",
                    "entity_type",
                    "attributes",
                    "relations",
                    "metadata",
                    "memory_id",
                    "agent_id",
                    "embedding",
                },
                "json_fields": {"attributes", "relations", "metadata"},
                "has_updated_at": True,
            },
            MemoryType.SEMANTIC_CACHE: {
                "id_field": "cache_key",
                "fields": {
                    "query_text",
                    "response",
                    "scope",
                    "similarity_threshold",
                    "hit_count",
                    "agent_id",
                    "memory_id",
                    "session_id",
                    "user_id",
                    "expires_at",
                    "metadata",
                    "embedding",
                },
                "json_fields": {"metadata"},
                "has_updated_at": False,
            },
            MemoryType.TOOL_LOG: {
                "id_field": "tool_log_id",
                "fields": {
                    "tool_name",
                    "arguments",
                    "result",
                    "success",
                    "error",
                    "timestamp",
                    "agent_id",
                    "tool_call_id",
                    "thread_id",
                    "memory_id",
                },
                "json_fields": set(),
                "timestamp_fields": {"timestamp"},
                "has_updated_at": False,
            },
            MemoryType.PROSPECTS: {
                "id_field": "prospect_id",
                "fields": {
                    "record_type",
                    "agent_id",
                    "memory_id",
                    "thread_id",
                    "user_id",
                    "status",
                    "outcome",
                    "decision",
                    "predicted_situation",
                    "title",
                    "message",
                    "seed",
                    "proposed_action",
                    "source_memory_ids",
                    "confidence",
                    "score",
                    "risk_tier",
                    "dedup_key",
                    "proposal_id",
                    "external",
                    "metadata",
                    "expires_at",
                },
                "json_fields": {
                    "seed",
                    "proposed_action",
                    "source_memory_ids",
                    "metadata",
                },
                "timestamp_fields": {"expires_at"},
                "has_updated_at": True,
            },
            MemoryType.SHARED_MEMORY: {
                "id_field": "memory_id",
                "fields": {
                    "content",
                    "memory_type",
                    "scope",
                    "owner_agent_id",
                    "access_list",
                    "embedding",
                },
                "json_fields": {"access_list"},
                "has_updated_at": True,
            },
        }

        # ``user_id`` is tenant scope — add it as an allowed field on every
        # memory type that carries the column so callers can update scope
        # during data migrations. ``_maybe_set_user_id`` below checks the
        # actual column presence before emitting the SQL so unmigrated
        # schemas are tolerated.
        for cfg in update_config.values():
            cfg["fields"] = set(cfg["fields"]) | {"user_id"}

        config = update_config.get(memory_store_type)
        if config is None:
            return False

        if not isinstance(data, dict):
            logger.error("Update data must be a dict, got %s", type(data))
            return False

        id_field = config["id_field"]
        allowed_fields = config["fields"]
        json_fields = config["json_fields"]
        timestamp_fields = config.get("timestamp_fields", set())
        field_map = config.get("field_map", {})
        has_updated_at = config["has_updated_at"]

        sanitized_data = self._sanitize_for_json(data)
        if not isinstance(sanitized_data, dict):
            logger.error(
                "Update data is not a dict after sanitization: %s",
                type(sanitized_data),
            )
            return False

        set_clauses = []
        bound_id_value = id_value
        if config.get("id_is_raw_uuid"):
            # RAW(16) primary keys bind as bytes; callers hold the row id in
            # its canonical string form (str(uuid.UUID(bytes=...))).
            try:
                if isinstance(id_value, (bytes, bytearray)):
                    bound_id_value = bytes(id_value)
                else:
                    bound_id_value = uuid.UUID(str(id_value)).bytes
            except (ValueError, AttributeError, TypeError):
                logger.debug(
                    "update_by_id: %r is not a valid row uuid for %s — no-op",
                    id_value,
                    memory_store_type.value,
                )
                return False
        params = {id_field: bound_id_value}
        where_clause = f"{id_field} = :{id_field}"
        if config.get("allow_raw_id"):
            try:
                params["row_id"] = uuid.UUID(str(id_value)).bytes
            except (ValueError, AttributeError, TypeError):
                pass
            else:
                where_clause = f"({where_clause} OR id = :row_id)"
        skip_user_id = "user_id" in sanitized_data and not self._memory_type_has_column(
            memory_store_type, "user_id"
        )
        retention_type = memory_store_type in _RETENTION_TYPES
        if retention_type:
            allowed_fields = (
                set(allowed_fields)
                | set(_RETENTION_COLUMNS)
                | set(_RETENTION_META_KEYS)
            )
        retention_patch: Dict[str, Any] = {}
        # Knowledge-base and short-term records keep their fields without a
        # column in the metadata JSON (as ``store`` does), so an update merges
        # them there; so does a lifecycle field whose column is not added yet.
        metadata_patch: Dict[str, Any] = {}
        metadata_extras = bool(
            config.get("metadata_extras")
        ) and self._memory_type_has_column(memory_store_type, "metadata")
        record_columns = _FILTER_COLUMNS.get(memory_store_type, frozenset())
        optional_columns = {
            field.col for field in _OPTIONAL_FIELDS.get(memory_store_type, ())
        }

        for key, value in sanitized_data.items():
            mapped_key = field_map.get(key, key)
            if mapped_key in ("id", "_id", id_field):
                continue
            if metadata_extras:
                if mapped_key == "metadata":
                    if isinstance(value, dict):
                        metadata_patch = {**value, **metadata_patch}
                    continue
                no_column = (
                    mapped_key not in record_columns
                    and mapped_key not in _NOT_RECORD_METADATA
                    and not (retention_type and mapped_key in _RETENTION_META_KEYS)
                ) or (
                    mapped_key in optional_columns
                    and not self._memory_type_has_column(memory_store_type, mapped_key)
                )
                if no_column:
                    metadata_patch[mapped_key] = value
                    continue
            if mapped_key not in allowed_fields:
                continue
            if mapped_key == "user_id" and skip_user_id:
                # Column not yet added — silently drop to tolerate pre-migration schemas.
                continue
            if retention_type and mapped_key == "retention_meta":
                if isinstance(value, dict):
                    retention_patch = {**value, **retention_patch}
                continue
            if retention_type and mapped_key in _RETENTION_META_KEYS:
                retention_patch[mapped_key] = value
                continue
            if retention_type and mapped_key in _RETENTION_COLUMNS:
                if not self._memory_type_has_column(memory_store_type, mapped_key):
                    continue
                value = self._coerce_retention_value(mapped_key, value)
            if (
                memory_store_type == MemoryType.PERSONAS
                and mapped_key
                in (
                    "goals",
                    "version",
                    "evolution_history",
                    "guardrails",
                    "standing_rules",
                )
                and not self._memory_type_has_column(memory_store_type, mapped_key)
            ):
                # Pre-migration-010 schema: keep the rest of the update.
                continue
            if (
                memory_store_type == MemoryType.WORKFLOW_MEMORY
                and mapped_key
                in ("outcome_verified", "skills_held_out", "origin_thread_id")
                and not self._memory_type_has_column(memory_store_type, mapped_key)
            ):
                # Pre-migration-014 schema: keep the rest of the update.
                continue
            if mapped_key == "outcome_verified":
                value = 1 if value else 0
            if mapped_key in json_fields:
                value = self._ensure_json_text(value)
            elif mapped_key in timestamp_fields:
                # _sanitize_for_json serialized any datetime to an ISO string;
                # TIMESTAMP columns need a real (naive UTC) datetime bind.
                value = self._timestamp_bind(memory_store_type, mapped_key, value)
            elif mapped_key in config.get("epoch_fields", ()):
                value = to_epoch(value)
            elif mapped_key == "content" and not isinstance(value, str):
                value = self._ensure_json_text(value)

            if mapped_key == "embedding":
                value = self._prepare_vector_value(value)
                params["embedding"] = value
                set_clauses.append("embedding = :embedding")
                continue

            params[mapped_key] = value
            set_clauses.append(f"{mapped_key} = :{mapped_key}")

        if retention_patch and self._memory_type_has_column(
            memory_store_type, "retention_meta"
        ):
            # Merge the suppression audit keys into the existing document so
            # an unsuppress keeps the record of who suppressed it and why.
            params["retention_meta"] = json.dumps(
                self._sanitize_for_json(retention_patch), default=str
            )
            set_clauses.append(
                "retention_meta = JSON_MERGEPATCH("
                "COALESCE(retention_meta, TO_CLOB('{}')), :retention_meta RETURNING CLOB)"
            )
        if metadata_patch:
            params["metadata_patch"] = json.dumps(
                self._sanitize_for_json(metadata_patch), ensure_ascii=False, default=str
            )
            set_clauses.append(
                "metadata = JSON_MERGEPATCH("
                "COALESCE(metadata, TO_CLOB('{}')), :metadata_patch RETURNING CLOB)"
            )

        if not set_clauses:
            return False

        if has_updated_at:
            set_clauses.append(f"updated_at = {UTC_NOW_SQL}")

        table_name = self._get_table_name(memory_store_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            if "embedding" in params:
                self._set_vector_input_size(cursor, "embedding")
            cursor.execute(
                f"""
                UPDATE {table_name}
                SET {', '.join(set_clauses)}
                WHERE {where_clause}
                """,
                params,
            )
            conn.commit()
            return cursor.rowcount > 0

    def update_by_id(
        self, id: str, data: Dict[str, Any], memory_store_type: MemoryType
    ) -> bool:
        """Update a document by ID."""
        # For semantic cache and shared memory, update base table directly
        if memory_store_type == MemoryType.SEMANTIC_CACHE:
            return self._update_semantic_cache_by_key(id, data)

        if memory_store_type == MemoryType.SHARED_MEMORY:
            return self._update_shared_memory_by_id(id, data)

        if memory_store_type == MemoryType.MEMAGENT:
            if not isinstance(data, dict):
                return False
            memory_ids = data.get("memory_ids")
            if memory_ids is not None:
                updated = self.update_memagent_memory_ids(id, memory_ids)
                data = {k: v for k, v in data.items() if k != "memory_ids"}
                if not data:
                    return updated

        if memory_store_type in {
            MemoryType.CONVERSATION_MEMORY,
            MemoryType.KNOWLEDGE_BASE,
            MemoryType.PERSONAS,
            MemoryType.SHORT_TERM_MEMORY,
            MemoryType.TOOLBOX,
            MemoryType.SKILLBOX,
            MemoryType.WORKFLOW_MEMORY,
            MemoryType.SUMMARIES,
            MemoryType.ENTITY_MEMORY,
            MemoryType.PROSPECTS,
        }:
            return self._update_relational_by_id(id, data, memory_store_type)

        # Memory types with a dedicated update path are handled above. Every
        # other type falls through here; all of those now use base-table
        # writes via their ``_store_*`` methods, so a generic update_by_id
        # is no longer meaningful. Log and return False so callers see a
        # no-op rather than an exception.
        logger.debug(
            "update_by_id: no relational update path for %s — skipping",
            memory_store_type.value,
        )
        return False

    def compare_and_swap_shared_memory(self, memory_id, expected_content, content):
        table = self._get_table_name(MemoryType.SHARED_MEMORY)
        from .binds import bind_clobs

        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Long JSON as temporary LOBs: python-oracledb 26 refuses this
            # statement (ORA-24816) with a long string under a CLOB input size.
            binds = bind_clobs(
                cursor,
                {
                    "memory_id": memory_id,
                    "expected": expected_content,
                    "content": content,
                },
                ("expected", "content"),
            )
            cursor.execute(
                f"UPDATE {table} SET content = :content, updated_at = {UTC_NOW_SQL} "
                "WHERE memory_id = :memory_id AND "
                "((content IS NULL AND :expected IS NULL) OR DBMS_LOB.COMPARE(content, :expected) = 0)",
                binds,
            )
            updated = cursor.rowcount == 1
            conn.commit()
            return updated

    def _update_shared_memory_by_id(self, memory_id: str, data: Dict[str, Any]) -> bool:
        """Update shared memory entry directly in base table by memory_id."""
        table_name = self._get_table_name(MemoryType.SHARED_MEMORY)
        skipped_keys = ("id", "memory_id", "_id", "updated_at")

        # Keys become SQL identifiers; reject unknown columns before any SQL.
        for key in data:
            if key in skipped_keys:
                continue
            if key not in _SHARED_MEMORY_UPDATABLE:
                raise ValueError(f"Unsupported shared_memory update column {key!r}")

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Build SET clause from data
            set_clauses = [f"updated_at = {UTC_NOW_SQL}"]
            params = {"memory_id": memory_id}

            for key, value in data.items():
                # Skip fields that we handle specially or don't want to update
                if key in skipped_keys:
                    continue

                if key == "content":
                    # Sanitize and convert content to JSON string
                    if value is not None:
                        if isinstance(value, str):
                            params["content"] = value
                        else:
                            params["content"] = self._ensure_json_text(
                                self._sanitize_for_json(value)
                            )
                        set_clauses.append("content = :content")
                elif key == "access_list":
                    # Sanitize and convert access_list to JSON string
                    if value is not None:
                        params["access_list"] = self._ensure_json_text(
                            self._sanitize_for_json(value)
                        )
                        set_clauses.append("access_list = :access_list")
                else:
                    set_clauses.append(f"{key} = :{key}")
                    params[key] = value

            if len(set_clauses) == 1:  # Only updated_at
                return False

            set_sql = ", ".join(set_clauses)

            cursor.execute(
                f"""
                UPDATE {table_name}
                SET {set_sql}
                WHERE memory_id = :memory_id
                """,
                params,
            )
            conn.commit()

            return cursor.rowcount > 0

    def _update_semantic_cache_by_key(
        self, id_value: str, data: Dict[str, Any]
    ) -> bool:
        """Update semantic cache by row UUID or deterministic cache key."""
        table_name = self._get_table_name(MemoryType.SEMANTIC_CACHE)

        allowed = {
            "query_text",
            "response",
            "scope",
            "similarity_threshold",
            "hit_count",
            "agent_id",
            "memory_id",
            "session_id",
            "user_id",
            "expires_at",
            "created_at",
            "last_accessed",
            "metadata",
            "embedding",
        }

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Generated cache keys and physical row IDs are both UUID-shaped;
            # bind both and let the exact row/cache-key predicate resolve it.
            try:
                id_bytes = uuid.UUID(id_value).bytes
            except ValueError:
                id_bytes = None

            set_clauses = []
            params = {"id": id_bytes, "cache_key": str(id_value)}

            for key, value in data.items():
                if key not in allowed:
                    continue
                if key in {
                    "memory_id",
                    "session_id",
                    "user_id",
                    "metadata",
                    "last_accessed",
                } and not self._memory_type_has_column(MemoryType.SEMANTIC_CACHE, key):
                    continue
                if key == "metadata":
                    value = self._ensure_json_text(value or {})
                elif key == "embedding":
                    value = self._prepare_vector_value(value)
                elif key in ("expires_at", "created_at", "last_accessed"):
                    value = self._coerce_utc_timestamp_bind(value)
                set_clauses.append(f"{key} = :{key}")
                params[key] = value

            if not set_clauses:
                return False

            set_sql = ", ".join(set_clauses)
            if "embedding" in params:
                self._set_vector_input_size(cursor, "embedding")
            sql = f"""
                UPDATE {table_name}
                SET {set_sql}
                WHERE id = :id OR cache_key = :cache_key
            """
            try:
                cursor.execute(sql, params)
            except Exception as exc:
                if params.get(
                    "embedding"
                ) is not None and self._is_embedding_dimension_mismatch_error(str(exc)):
                    params["embedding"] = None
                    self._handle_embedding_dimension_mismatch(
                        "Semantic cache update", exc
                    )
                    cursor.execute(sql, params)
                else:
                    raise
            conn.commit()

            return cursor.rowcount > 0

    def recommended_vector_memory_size(self) -> Dict[str, Any]:
        """Estimate a conservative vector-memory budget for indexed rows."""
        dimensions = self.get_vector_schema_dimensions()
        default_dimension = next(iter(dimensions.values())) if dimensions else 256
        row_count = 0
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT NVL(SUM(NVL(num_rows, 0)), 0)
                    FROM user_tables
                    WHERE table_name IN (
                        SELECT DISTINCT table_name
                        FROM user_tab_columns
                        WHERE data_type = 'VECTOR'
                    )
                    """
                )
                row = cursor.fetchone()
                row_count = int((row or [0])[0] or 0)
        except Exception:
            row_count = 0
        # HNSW graph + vectors + build headroom. A 256 MiB floor prevents a
        # misleadingly tiny recommendation on empty development schemas.
        estimated_bytes = max(
            256 * 1024 * 1024,
            int(max(row_count, 1) * default_dimension * 4 * 3.0),
        )
        gib = max(1, (estimated_bytes + (1024**3 - 1)) // 1024**3)
        return {
            "estimated_rows": row_count,
            "dimensions": default_dimension,
            "recommended": f"{gib}G",
            "estimated_bytes": estimated_bytes,
        }

    def preflight(self) -> Dict[str, Any]:
        """Return one structured Oracle readiness and capability report."""
        report: Dict[str, Any] = {
            "ok": True,
            "dsn": self.config.dsn,
            "registered_service": str(self.config.dsn).rsplit("/", 1)[-1],
            "schema": self.config.schema,
            "index_policy": self.config.index_policy,
            "diagnostics": [],
        }
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                def one(sql: str, params: Optional[Dict[str, Any]] = None):
                    cursor.execute(sql, params or {})
                    return cursor.fetchone()

                try:
                    try:
                        product = one(
                            """
                            SELECT product, version, version_full
                            FROM product_component_version
                            WHERE ROWNUM = 1
                            """
                        )
                    except Exception:
                        # Older Oracle releases do not project VERSION_FULL.
                        product = one(
                            """
                            SELECT product, version
                            FROM product_component_version
                            WHERE ROWNUM = 1
                            """
                        )
                    report["database_product"] = product[0] if product else None
                    report["database_version"] = product[1] if product else None
                    report["version_full"] = (
                        str(product[2])
                        if product and len(product) > 2 and product[2]
                        else None
                    )
                except Exception as exc:
                    report["diagnostics"].append(f"database version unavailable: {exc}")

                # PRODUCT_COMPONENT_VERSION may expose only the compatibility
                # version (for example 23.0.0.0.0). VERSION_FULL retains the
                # actual Release Update patch level (for example 23.26.0.0.0).
                if not report.get("version_full"):
                    try:
                        full_version = one("SELECT version_full FROM v$instance")
                        report["version_full"] = (
                            str(full_version[0])
                            if full_version and full_version[0]
                            else None
                        )
                    except Exception as exc:
                        report["version_full"] = report.get("database_version")
                        report["diagnostics"].append(
                            f"full database version unavailable: {exc}"
                        )

                try:
                    pdb = one("SELECT SYS_CONTEXT('USERENV', 'CON_NAME') FROM dual")
                    report["pdb"] = pdb[0] if pdb else None
                    open_state = None
                    if report["pdb"]:
                        try:
                            state = one(
                                "SELECT open_mode FROM v$pdbs WHERE name = :pdb_name",
                                {"pdb_name": report["pdb"]},
                            )
                            open_state = state[0] if state else None
                        except Exception as state_exc:
                            report["diagnostics"].append(
                                f"PDB open mode unavailable: {state_exc}"
                            )
                    report["pdb_open_state"] = open_state or "unknown"
                except Exception as exc:
                    report["pdb"] = None
                    report["pdb_open_state"] = "unknown"
                    report["diagnostics"].append(f"PDB state unavailable: {exc}")

                try:
                    cursor.execute("SELECT privilege FROM session_privs")
                    privileges = sorted(str(row[0]) for row in cursor.fetchall())
                    report["schema_privileges"] = privileges
                    # Oracle does not expose a ``CREATE INDEX`` system
                    # privilege for indexes in the current schema.  A schema
                    # owner with CREATE TABLE and tablespace quota can create
                    # indexes on its own tables, so requiring the nonexistent
                    # privilege made every otherwise healthy preflight fail.
                    required = {"CREATE SESSION", "CREATE TABLE"}
                    report["missing_schema_privileges"] = sorted(
                        required.difference(privileges)
                    )
                except Exception as exc:
                    report["schema_privileges"] = []
                    report["diagnostics"].append(
                        f"schema privileges unavailable: {exc}"
                    )

                try:
                    cursor.execute(
                        "SELECT model_name FROM user_mining_models ORDER BY model_name"
                    )
                    report["database_embedding_models"] = [
                        str(row[0]) for row in cursor.fetchall()
                    ]
                except Exception:
                    report["database_embedding_models"] = []

                try:
                    vector_memory = one(
                        """
                        SELECT value FROM v$parameter
                        WHERE name = 'vector_memory_size'
                        """
                    )
                    report["vector_memory_size"] = (
                        vector_memory[0] if vector_memory else None
                    )
                except Exception as exc:
                    report["vector_memory_size"] = None
                    report["diagnostics"].append(
                        f"VECTOR_MEMORY_SIZE unavailable: {exc}"
                    )

                try:
                    cursor.execute(
                        """
                        SELECT index_name, table_name, status, index_type
                        FROM user_indexes
                        WHERE index_name LIKE 'IDX%VEC%'
                        ORDER BY table_name, index_name
                        """
                    )
                    report["vector_indexes"] = [
                        {
                            "name": row[0],
                            "table": row[1],
                            "status": row[2],
                            "type": row[3],
                        }
                        for row in cursor.fetchall()
                    ]
                except Exception as exc:
                    report["vector_indexes"] = []
                    report["diagnostics"].append(
                        f"vector index status unavailable: {exc}"
                    )
        except Exception as exc:
            report["ok"] = False
            report["diagnostics"].append(f"connection failed: {exc}")
            return report

        try:
            report["vector_dimensions"] = self.get_vector_schema_dimensions()
        except Exception as exc:
            report["vector_dimensions"] = {}
            report["diagnostics"].append(str(exc))
        provider = self._embedding_provider
        report["embedding"] = {
            "configured": provider is not None,
            "provider": type(provider).__name__ if provider is not None else None,
            "model": (
                provider.get_default_model()
                if provider is not None and hasattr(provider, "get_default_model")
                else None
            ),
            "dimensions": (
                provider.get_dimensions()
                if provider is not None and hasattr(provider, "get_dimensions")
                else None
            ),
        }
        embedding_dimensions = report["embedding"].get("dimensions")
        vector_dimensions = dict(report.get("vector_dimensions") or {})
        dimension_mismatches: Dict[str, int] = {}
        if embedding_dimensions is not None:
            try:
                expected_dimensions = int(embedding_dimensions)
                dimension_mismatches = {
                    name: int(dimension)
                    for name, dimension in vector_dimensions.items()
                    if int(dimension) != expected_dimensions
                }
                report["embedding_dimension_compatible"] = not dimension_mismatches
            except (TypeError, ValueError):
                report["embedding_dimension_compatible"] = None
        else:
            report["embedding_dimension_compatible"] = None
        report["embedding_dimension_mismatches"] = dimension_mismatches
        if dimension_mismatches:
            report["ok"] = False
            declared = ", ".join(
                f"{name}={dimension}"
                for name, dimension in sorted(dimension_mismatches.items())
            )
            report["diagnostics"].append(
                "embedding dimension mismatch: configured provider outputs "
                f"{embedding_dimensions}, while Oracle declares {declared}; "
                "align the embedding configuration or migrate the VECTOR columns "
                "before writes"
            )
        report["recommended_vector_memory_size"] = self.recommended_vector_memory_size()
        report["exact_search_fallback"] = True
        report["index_acceleration_available"] = bool(report.get("vector_indexes"))
        if report.get("missing_schema_privileges"):
            report["ok"] = False
        return report

    def set_vector_memory_size(
        self,
        size: str,
        *,
        admin_user: Optional[str] = None,
        admin_password: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Set VECTOR_MEMORY_SIZE when the supplied connection is authorized."""
        normalized = str(size or "").strip().upper()
        if not re.fullmatch(r"[1-9][0-9]*[MG]", normalized):
            raise ValueError("size must use a positive Oracle size such as '1G'")
        owns_connection = bool(admin_user or admin_password)
        if owns_connection and not (admin_user and admin_password):
            raise ValueError("admin_user and admin_password must be supplied together")
        conn = (
            oracledb.connect(
                user=admin_user,
                password=admin_password,
                dsn=self.config.dsn,
            )
            if owns_connection
            else self._get_connection()
        )
        try:
            cursor = conn.cursor()
            cursor.execute(
                f"ALTER SYSTEM SET VECTOR_MEMORY_SIZE = {normalized} SCOPE=SPFILE"
            )
            return {
                "ok": True,
                "value": normalized,
                "restart_required": True,
            }
        finally:
            conn.close()

    def delete_scope(
        self,
        *,
        memory_id: Optional[str] = None,
        user_id: Any = _UNSET,
        agent_ids: Optional[List[str]] = None,
        keep_traces: bool = False,
    ) -> Dict[str, Any]:
        """Transactionally delete all package-owned data in an exact scope.

        Observability records in shared memory are scoped by the turn they
        traced (the memory, user and agent in their JSON). ``keep_traces=True``
        keeps them, and legacy trace bundles in conversation memory, while the
        scope's memories go.
        """
        normalized_agents = sorted(
            {str(value).strip() for value in (agent_ids or []) if str(value).strip()}
        )
        if memory_id is None and user_id is _UNSET and not normalized_agents:
            raise ValueError(
                "delete_scope requires memory_id, user_id, or at least one agent_id"
            )

        table_fields: List[tuple[str, Optional[str], Optional[str], Optional[str]]] = [
            ("conversation_memory", "memory_id", "user_id", "agent_id"),
            ("semantic_cache", "memory_id", "user_id", "agent_id"),
            ("workflow_memory", "memory_id", "user_id", "agent_id"),
            ("tool_log", "memory_id", "user_id", "agent_id"),
            ("prospects", "memory_id", "user_id", "agent_id"),
            ("skillbox", None, "user_id", "agent_id"),
            ("summaries", "memory_id", "user_id", "agent_id"),
            ("entity_memory", "memory_id", "user_id", "agent_id"),
            ("knowledge_base", "memory_id", "user_id", "agent_id"),
            ("short_term_memory", "memory_id", "user_id", "agent_id"),
            ("toolbox", "memory_id", "user_id", "agent_id"),
            ("personas", "memory_id", None, "agent_id"),
            ("shared_memory", "memory_id", None, "owner_agent_id"),
            ("automation_jobs", None, None, "agent_id"),
        ]
        counts: Dict[str, int] = {}
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                if normalized_agents:
                    agent_binds = []
                    automation_params: Dict[str, Any] = {}
                    for index, agent_id in enumerate(normalized_agents):
                        key = f"automation_agent_{index}"
                        agent_binds.append(f":{key}")
                        automation_params[key] = agent_id
                    agent_in = ", ".join(agent_binds)
                    cursor.execute(
                        f"""
                        DELETE FROM {self._qualified_table("automation_deliveries")}
                        WHERE run_id IN (
                            SELECT run_id
                            FROM {self._qualified_table("automation_runs")}
                            WHERE job_id IN (
                                SELECT job_id
                                FROM {self._qualified_table("automation_jobs")}
                                WHERE agent_id IN ({agent_in})
                            )
                        )
                        """,
                        automation_params,
                    )
                    counts["automation_deliveries"] = max(int(cursor.rowcount or 0), 0)
                    cursor.execute(
                        f"""
                        DELETE FROM {self._qualified_table("automation_runs")}
                        WHERE job_id IN (
                            SELECT job_id
                            FROM {self._qualified_table("automation_jobs")}
                            WHERE agent_id IN ({agent_in})
                        )
                        """,
                        automation_params,
                    )
                    counts["automation_runs"] = max(int(cursor.rowcount or 0), 0)

                for table, memory_col, user_col, agent_col in table_fields:
                    cursor.execute(
                        "SELECT COUNT(*) FROM all_tables "
                        "WHERE owner = :owner AND table_name = UPPER(:table_name)",
                        {"owner": self._schema_owner(), "table_name": table},
                    )
                    if not cursor.fetchone()[0]:
                        continue
                    predicates: List[str] = []
                    params: Dict[str, Any] = {}
                    if memory_id is not None and memory_col:
                        predicates.append(f"{memory_col} = :scope_memory_id")
                        params["scope_memory_id"] = memory_id
                    if user_id is not _UNSET and user_col:
                        if user_id is None:
                            predicates.append(f"{user_col} IS NULL")
                        else:
                            predicates.append(f"{user_col} = :scope_user_id")
                            params["scope_user_id"] = user_id
                    if normalized_agents and agent_col:
                        binds = []
                        for index, agent_id in enumerate(normalized_agents):
                            key = f"scope_agent_{index}"
                            binds.append(f":{key}")
                            params[key] = agent_id
                        predicates.append(f"{agent_col} IN ({', '.join(binds)})")
                    if table == "shared_memory":
                        where = self._delete_scope_shared_where(
                            predicates,
                            params,
                            memory_id=memory_id,
                            user_id=user_id,
                            agents=normalized_agents,
                            keep_traces=keep_traces,
                        )
                    else:
                        if (
                            predicates
                            and keep_traces
                            and table == "conversation_memory"
                        ):
                            predicates.append(_KEEP_LEGACY_TRACE_BUNDLES_SQL)
                        where = " AND ".join(predicates)
                    if not where:
                        continue
                    cursor.execute(
                        f"DELETE FROM {self._qualified_table(table)} WHERE {where}",
                        params,
                    )
                    counts[table] = max(int(cursor.rowcount or 0), 0)

                if memory_id is not None:
                    cursor.execute(
                        f"DELETE FROM {self._qualified_table('agent_memories')} "
                        "WHERE memory_id = :scope_memory_id",
                        {"scope_memory_id": memory_id},
                    )
                    counts["agent_memories"] = max(int(cursor.rowcount or 0), 0)

                if normalized_agents:
                    binds = []
                    params = {}
                    for index, agent_id in enumerate(normalized_agents):
                        key = f"delete_agent_{index}"
                        binds.append(f":{key}")
                        params[key] = agent_id
                    cursor.execute(
                        f"DELETE FROM {self._get_table_name(MemoryType.MEMAGENT)} "
                        f"WHERE agent_id IN ({', '.join(binds)})",
                        params,
                    )
                    counts["agents"] = max(int(cursor.rowcount or 0), 0)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return {
            "ok": True,
            "scope": {
                "memory_id": memory_id,
                "user_id": None if user_id is _UNSET else user_id,
                "user_id_supplied": user_id is not _UNSET,
                "agent_ids": normalized_agents,
                "keep_traces": bool(keep_traces),
            },
            "counts": counts,
            "total_deleted": sum(counts.values()),
        }

    def _delete_scope_shared_where(
        self,
        predicates: List[str],
        params: Dict[str, Any],
        *,
        memory_id: Optional[str],
        user_id: Any,
        agents: List[str],
        keep_traces: bool,
    ) -> str:
        """delete_scope's shared_memory predicate.

        Ordinary shared memory keeps the column scope (``memory_id``,
        ``owner_agent_id``). Observability records are matched by the memory,
        user and agent in their JSON, and are left alone with ``keep_traces``.
        Every bind it adds is used in the returned SQL.
        """
        jv = self._observability_json_value
        trace_type = f"{jv('record_type')} LIKE 'observability\\_%' ESCAPE '\\'"
        branches: List[str] = []
        if predicates:
            ordinary = [
                f"COALESCE({jv('record_type')}, ' ') "
                "NOT LIKE 'observability\\_%' ESCAPE '\\'",
                f"COALESCE({jv('record_type')}, ' ') <> 'proactive_state'",
                *predicates,
            ]
            branches.append("(" + " AND ".join(ordinary) + ")")
        if user_id is not _UNSET or agents:
            proactive = [f"{jv('record_type')} = 'proactive_state'"]
            if user_id is not _UNSET:
                if user_id is None:
                    proactive.append(f"{jv('user_id')} IS NULL")
                else:
                    proactive.append(f"{jv('user_id')} = :scope_user_id")
                    params["scope_user_id"] = user_id
            if agents:
                binds = []
                for index, agent_id in enumerate(agents):
                    key = f"scope_agent_{index}"
                    binds.append(f":{key}")
                    params[key] = agent_id
                proactive.append(
                    f"COALESCE({jv('agent_id')}, owner_agent_id) "
                    f"IN ({', '.join(binds)})"
                )
            branches.append("(" + " AND ".join(proactive) + ")")
        if not keep_traces:
            traced = [trace_type]
            if memory_id is not None:
                traced.append(
                    f"COALESCE({jv('trace_memory_id')}, {jv('memory_id')}) "
                    "= :scope_memory_id"
                )
                params["scope_memory_id"] = memory_id
            if user_id is not _UNSET:
                if user_id is None:
                    traced.append(f"{jv('user_id')} IS NULL")
                else:
                    traced.append(f"{jv('user_id')} = :scope_user_id")
                    params["scope_user_id"] = user_id
            if agents:
                binds = []
                for index, agent_id in enumerate(agents):
                    key = f"scope_agent_{index}"
                    binds.append(f":{key}")
                    params[key] = agent_id
                traced.append(
                    f"COALESCE({jv('agent_id')}, owner_agent_id) "
                    f"IN ({', '.join(binds)})"
                )
            branches.append("(" + " AND ".join(traced) + ")")
        return " OR ".join(branches)

    def close(self) -> None:
        """Close the connection pool."""
        pool = getattr(self, "pool", None)
        if pool is None:
            return

        # Explicit provider shutdown owns the pool lifecycle. A non-forced
        # python-oracledb close raises DPY-1005 when LOB-backed results or
        # background work still hold a checked-out connection, which makes
        # notebook/application teardown fail even though no more work is
        # expected from this provider.
        self.pool = None
        pool.close(force=True)
        logger.info("Oracle connection pool closed")

    # ===== VECTOR SEARCH METHODS =====

    def retrieve_persona_by_query(
        self, query: Dict[str, Any], limit: int = 1
    ) -> Optional[List[Dict[str, Any]]]:
        """Retrieve personas using vector search."""
        from ...embeddings import get_embedding

        try:
            embedding = embed_as_query(get_embedding, query)
        except Exception as e:
            logger.error(f"Failed to generate embedding for query: {e}")
            return []

        return self._vector_search(MemoryType.PERSONAS, embedding, limit=limit)

    def retrieve_toolbox_item(
        self,
        query: Dict[str, Any],
        limit: int = 1,
        *,
        agent_id: Any = _UNSET,
        user_id: Any = _UNSET,
    ) -> Optional[List[Dict[str, Any]]]:
        """Retrieve toolbox items using vector search."""
        from ...embeddings import get_embedding

        try:
            embedding = embed_as_query(get_embedding, query)
        except Exception as e:
            logger.error(f"Failed to generate embedding for query: {e}")
            return []

        filters: Dict[str, Any] = {}
        if agent_id is not _UNSET:
            filters["agent_id"] = agent_id
        return self._vector_search(
            MemoryType.TOOLBOX,
            embedding,
            limit=limit,
            filters=filters,
            user_id=user_id,
        )

    def retrieve_skillbox_item(
        self,
        query: Dict[str, Any],
        limit: int = 1,
        *,
        statuses: Optional[List[str]] = None,
        agent_id: Any = _UNSET,
        user_id: Any = _UNSET,
    ) -> Optional[List[Dict[str, Any]]]:
        """Retrieve skillbox items using vector search."""
        from ...embeddings import get_embedding

        try:
            embedding = embed_as_query(get_embedding, query)
        except Exception as e:
            logger.error(
                "Failed to generate a skillbox query embedding (%s)",
                type(e).__name__,
            )
            return []

        filters: Dict[str, Any] = {}
        if statuses:
            # Passive evaluation requests exactly SHADOW. Keep this scalar
            # so Oracle applies it in SQL before FETCH FIRST top-k.
            filters["status"] = list(statuses)[0]
        if agent_id is not _UNSET:
            filters["agent_id"] = agent_id
        return self._vector_search(
            MemoryType.SKILLBOX,
            embedding,
            limit=limit,
            filters=filters,
            user_id=user_id,
        )

    def retrieve_workflow_by_query(
        self,
        query: Dict[str, Any],
        limit: int = 1,
        user_id: Any = _UNSET,
        memory_id: Optional[str] = None,
        include_embedding: bool = False,
    ) -> Optional[List[Dict[str, Any]]]:
        """Retrieve workflows using vector search."""
        from ...embeddings import get_embedding

        try:
            embedding = embed_as_query(get_embedding, query)
        except Exception as e:
            logger.error(f"Failed to generate embedding for query: {e}")
            return []

        return self._vector_search(
            MemoryType.WORKFLOW_MEMORY,
            embedding,
            limit=limit,
            user_id=user_id,
            memory_id=memory_id,
            include_embedding=include_embedding,
        )

    def retrieve_summaries_by_query(
        self,
        query: Dict[str, Any],
        limit: int = 1,
        user_id: Any = _UNSET,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        include_embedding: bool = False,
    ) -> Optional[List[Dict[str, Any]]]:
        """Retrieve summaries using vector search."""
        from ...embeddings import get_embedding

        try:
            embedding = embed_as_query(get_embedding, query)
        except Exception as e:
            logger.error(f"Failed to generate embedding for query: {e}")
            return []

        return self._vector_search(
            MemoryType.SUMMARIES,
            embedding,
            limit=limit,
            user_id=user_id,
            memory_id=memory_id,
            filters={"thread_id": thread_id} if thread_id is not None else None,
            include_embedding=include_embedding,
        )

    def find_similar_cache_entries(
        self, query: str, limit: int = 5, **kwargs
    ) -> List[Dict[str, Any]]:
        """Find semantically similar cache entries using vector search."""
        from ...embeddings import get_embedding

        try:
            embedding = embed_as_query(get_embedding, query)
        except Exception as e:
            logger.error(f"Failed to generate embedding for semantic cache query: {e}")
            return []

        # Extract filters
        filters = {}
        if "agent_id" in kwargs and kwargs["agent_id"] is not None:
            filters["agent_id"] = kwargs["agent_id"]
        if "memory_id" in kwargs and kwargs["memory_id"] is not None:
            filters["memory_id"] = kwargs["memory_id"]
        if "session_id" in kwargs and kwargs["session_id"] is not None:
            filters["session_id"] = kwargs["session_id"]

        # user_id is tracked separately so None (anonymous) is applied as a
        # real IS NULL predicate instead of being dropped with truthy filters.
        user_id = kwargs.get("user_id", _UNSET)

        return self._vector_search(
            MemoryType.SEMANTIC_CACHE,
            embedding,
            limit=limit,
            filters=filters,
            user_id=user_id,
        )

    def upsert_vector(self, namespace, source_id, embedding, *, metadata, scope=None):
        from ..vectors import VECTOR_MARKER, vector_document

        row = vector_document(namespace, source_id, embedding, metadata, scope or {})
        table = self._get_table_name(MemoryType.KNOWLEDGE_BASE)
        params = {
            "id": self._normalize_raw_uuid(row["id"]),
            "memory_id": row["id"],
            "namespace": namespace,
            "source_id": source_id,
            "format": VECTOR_MARKER,
            "metadata": json.dumps(row["metadata"], ensure_ascii=False),
            "embedding": self._prepare_vector_value(row["embedding"]),
        }
        # An UPDATE, then an INSERT, not one MERGE: see _store_entity_memory.
        update_sql = f"""
            UPDATE {table} SET
                embedding = :embedding, metadata = :metadata,
                updated_at = SYS_EXTRACT_UTC(SYSTIMESTAMP)
            WHERE id = :id AND namespace = :namespace
              AND JSON_VALUE(metadata, '$.format') = :format
        """
        update_params = {
            key: params[key]
            for key in ("id", "namespace", "format", "metadata", "embedding")
        }
        with self._get_connection() as connection:
            cursor = connection.cursor()

            def _update() -> bool:
                self._set_vector_input_size(cursor, "embedding")
                cursor.execute(update_sql, update_params)
                return cursor.rowcount == 1

            if not _update():
                try:
                    self._set_vector_input_size(cursor, "embedding")
                    cursor.execute(
                        f"""
                        INSERT INTO {table}
                            (id, memory_id, namespace, source_id, content, memory_type, metadata, embedding)
                        VALUES (:id, :memory_id, :namespace, :source_id, :format, :format, :metadata, :embedding)
                    """,
                        params,
                    )
                except Exception as exc:
                    if "ORA-00001" not in str(exc).upper():
                        raise
                    # The id was taken after the UPDATE, by this vector written
                    # concurrently or by an unrelated document.
                    if not _update():
                        raise ValueError(
                            "Vector identity collides with an unrelated document"
                        ) from exc
            connection.commit()
        return row["id"]

    def delete_vector(self, namespace, source_id):
        from ..vectors import VECTOR_MARKER, vector_id

        table = self._get_table_name(MemoryType.KNOWLEDGE_BASE)
        with self._get_connection() as connection:
            cursor = connection.cursor()
            cursor.execute(
                f"""
                DELETE FROM {table} WHERE id = :id AND namespace = :namespace
                AND JSON_VALUE(metadata, '$.format') = :format
            """,
                {
                    "id": self._normalize_raw_uuid(vector_id(namespace, source_id)),
                    "namespace": namespace,
                    "format": VECTOR_MARKER,
                },
            )
            deleted = cursor.rowcount > 0
            connection.commit()
            return deleted

    def query_vectors(
        self, namespace, embedding, *, limit=10, scope=None, include_embedding=False
    ):
        """Native cosine search with strict JSON scope predicates before top-k.

        Unlike legacy best-effort retrieval, missing columns/index support and
        dimension errors propagate: a composed provider must not claim a miss.
        """
        from ..vectors import (
            VECTOR_MARKER,
            scope_hash,
            validate_scope,
            validate_vector,
            vector_hit,
        )

        vector = validate_vector(embedding)
        filters = validate_scope(scope or {})
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        table = self._get_table_name(MemoryType.KNOWLEDGE_BASE)
        clauses = [
            "namespace = :namespace",
            "embedding IS NOT NULL",
            "JSON_VALUE(metadata, '$.format') = :format",
        ]
        params = {
            "namespace": namespace,
            "format": VECTOR_MARKER,
            "query_vec": array.array("f", vector),
            "limit": limit,
        }
        # JSON paths come only from validate_scope's closed allowlist; values
        # are always bound. Hashed predicates distinguish empty strings from
        # null even on Oracle, whose VARCHAR2 treats empty strings as SQL NULL.
        for index, (key, value) in enumerate(sorted(filters.items())):
            expression = f"JSON_VALUE(metadata, '$.scope_hashes.{key}')"
            values = value if isinstance(value, list) else [value]
            alternatives = []
            for offset, item in enumerate(values):
                bind = f"scope_{index}_{offset}"
                params[bind] = scope_hash(item)
                alternatives.append(f"{expression} = :{bind}")
            clauses.append("(" + " OR ".join(alternatives) + ")")
        sql = f"""
            SELECT metadata, 1 - VECTOR_DISTANCE(embedding, :query_vec, COSINE){', embedding' if include_embedding else ''}
            FROM {table}
            WHERE {' AND '.join(clauses)}
            ORDER BY VECTOR_DISTANCE(embedding, :query_vec, COSINE), id
            FETCH FIRST :limit ROWS ONLY
        """
        with self._get_connection() as connection:
            cursor = connection.cursor()
            cursor.execute(sql, params)
            return [
                vector_hit(
                    {
                        "metadata": self._deserialize_json_field(row[0]),
                        "score": row[1],
                        "embedding": row[2] if include_embedding else None,
                    },
                    include_embedding=include_embedding,
                )
                for row in cursor
            ]

    def _vector_search(
        self,
        memory_type: MemoryType,
        query_embedding: List[float],
        limit: int = 5,
        filters: Dict[str, Any] = None,
        memory_id: str = None,
        user_id: Any = _UNSET,
        knowledge_base_ids: Optional[List[str]] = None,
        include_embedding: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Perform vector similarity search using Oracle's VECTOR_DISTANCE function.

        With ``include_embedding`` each row carries its stored vector. The
        search reads that column anyway, so it costs nothing more; recall
        needs it to drop near-duplicates and to keep what it selects varied
        without embedding the rows again.

        Parameters:
        -----------
        memory_type : MemoryType
            The type of memory store to search
        query_embedding : List[float]
            The query embedding vector
        limit : int
            Maximum number of results to return
        filters : Dict[str, Any]
            Additional filter criteria
        memory_id : str
            Memory ID to filter by
        knowledge_base_ids : List[str], optional
            Knowledge bases attached to the agent. On knowledge_base, rows of
            these knowledge bases are in scope alongside ``memory_id`` rows.

        Returns:
        --------
        List[Dict[str, Any]]
            List of similar documents with scores
        """
        if memory_type in self._vector_search_disabled_for:
            return []

        # Ensure vector index exists (lazy creation)
        if self.config.index_policy == "lazy":
            self._ensure_vector_index(memory_type)

        table_name = self._get_table_name(memory_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()

            filter_clauses = ["embedding IS NOT NULL"]
            if memory_type == MemoryType.SEMANTIC_CACHE:
                # Expired entries are purged lazily; never serve one as a hit.
                filter_clauses.append(
                    f"(expires_at IS NULL OR expires_at > {UTC_NOW_SQL})"
                )
            params = {"limit": limit}
            allowed = _ALLOWED_FILTERS.get(memory_type, frozenset())

            knowledge_scope = (
                list(dict.fromkeys(str(value) for value in knowledge_base_ids if value))
                if knowledge_base_ids
                and memory_type == MemoryType.KNOWLEDGE_BASE
                and self._memory_type_has_column(memory_type, "knowledge_base_id")
                else []
            )
            if knowledge_scope:
                # Ingested chunks carry their knowledge base, not the agent's
                # memory_id: rank inside (attached KBs OR memory_id) in SQL.
                clause = _in_list_sql(
                    "knowledge_base_id", knowledge_scope, "kb", params
                )
                if memory_id:
                    clause = f"({clause} OR memory_id = :memory_id)"
                    params["memory_id"] = memory_id
                filter_clauses.append(clause)
            elif memory_id and "memory_id" in allowed:
                filter_clauses.append("memory_id = :memory_id")
                params["memory_id"] = memory_id

            if filters:
                for key, value in filters.items():
                    if key in allowed:
                        if value is None:
                            filter_clauses.append(f"{key} IS NULL")
                        else:
                            filter_clauses.append(f"{key} = :{key}")
                            params[key] = value

            # Tenant isolation: user_id filter is strict — None becomes IS NULL,
            # not "match everything", to prevent cross-tenant leaks on vector
            # search paths; agent-wide stores add the agent's own rows (no
            # user_id). _UNSET means "no user_id scoping supplied"
            # (legacy callers) — we leave the query unfiltered. Skip entirely
            # when the column doesn't exist yet (pre-migration schemas).
            apply_user_scope = (
                user_id is not _UNSET
                and "user_id" in allowed
                and self._memory_type_has_column(memory_type, "user_id")
            )
            if apply_user_scope:
                predicate, binds = _user_scope_sql(
                    memory_type, user_id, "user_id_scope"
                )
                filter_clauses.append(predicate)
                params.update(binds)

            where_clause = " AND ".join(filter_clauses) if filter_clauses else "1=1"

            params["query_vec"] = array.array("f", query_embedding)

            try:
                fields = _VECTOR_SPECS.get(memory_type)
                if fields is None:
                    logger.warning("Vector search not supported for %s", memory_type)
                    return []
                fields = self._extended_fields(memory_type, fields)
                if include_embedding:
                    fields = tuple(
                        _EMB_OPT if field is _EMB_HIDDEN else field for field in fields
                    )

                approximate = self.config.vector_search_mode == "approximate"
                hint = "/*+ VECTOR_INDEX_TRANSFORM */" if approximate else ""
                fetch_mode = "APPROX" if approximate else "EXACT"
                sql = f"""
                SELECT {hint}
                    {_select_list(fields)}
                FROM {table_name}
                WHERE {where_clause}
                ORDER BY VECTOR_DISTANCE(embedding, :query_vec, COSINE)
                FETCH {fetch_mode} FIRST :limit ROWS ONLY
                """
                if memory_type == MemoryType.CONVERSATION_MEMORY:
                    try:
                        cursor.execute(sql, params)
                    except Exception:
                        # Backward compat: unmigrated schema still has conversation_id
                        sql = sql.replace("thread_id", "conversation_id")
                        cursor.execute(sql, params)
                else:
                    cursor.execute(sql, params)

                return [
                    self._apply_row_fields(
                        fields, row, include_embedding=include_embedding
                    )
                    for row in cursor
                ]
            except Exception as e:
                error_str = str(e)
                if self._is_vector_distance_dimension_mismatch_error(error_str):
                    self._vector_search_disabled_for.add(memory_type)
                    if (
                        memory_type
                        not in self._vector_dimension_mismatch_warning_emitted_for
                    ):
                        self._vector_dimension_mismatch_warning_emitted_for.add(
                            memory_type
                        )
                        dims = self._extract_dimension_pair_from_oracle_vector_error(
                            error_str
                        )
                        if dims:
                            # Our SQL calls VECTOR_DISTANCE(embedding, :query_vec, COSINE)
                            # so Oracle typically reports (stored_embedding_dim, query_dim).
                            stored_dim, query_dim = dims
                            logger.warning(
                                "Vector search dimension mismatch for %s: stored embeddings=%s dims, query vector=%s dims. "
                                "This usually means your embedding model/dimensions changed after the Oracle VECTOR columns were created, "
                                "or the table contains mixed-dimension embeddings. Align your embedding configuration with the schema (or rebuild/re-embed). Error: %s",
                                memory_type.value,
                                stored_dim,
                                query_dim,
                                e,
                            )
                        else:
                            logger.warning(
                                "Vector search dimension mismatch for %s. Align embedding dimensions with the Oracle schema (or rebuild/re-embed). Error: %s",
                                memory_type.value,
                                e,
                            )
                    return []

                if "ORA-00904" in error_str:
                    # Column missing — usually ``USER_ID`` on a schema where
                    # migration 001 has not been applied yet. Invalidate the
                    # column cache for this table and, if the query was
                    # user_id-scoped, retry without that predicate instead of
                    # disabling vector search entirely. Only disable when the
                    # missing column is something we can't gracefully drop.
                    self._table_columns_cache.pop(memory_type.value.upper(), None)
                    upper_err = error_str.upper()
                    if "USER_ID" in upper_err and user_id is not _UNSET:
                        logger.warning(
                            "user_id column not present on %s; retrying vector search without user scope. "
                            "Run migrations/001_add_user_id.sql to enable tenant scoping.",
                            memory_type.value,
                        )
                        return self._vector_search(
                            memory_type,
                            query_embedding,
                            limit=limit,
                            filters=filters,
                            memory_id=memory_id,
                            user_id=_UNSET,
                            knowledge_base_ids=knowledge_base_ids,
                            include_embedding=include_embedding,
                        )
                    self._vector_search_disabled_for.add(memory_type)
                    logger.warning(
                        "Vector search disabled for %s due to missing column: %s",
                        memory_type.value,
                        e,
                    )
                    return []

                logger.error(f"Vector search failed: {e}")
                return []

    # ===== MEMAGENT METHODS =====

    def store_memagent(
        self,
        memagent: "MemAgentModel",
        *,
        generate_embeddings=True,
        sync_tools=True,
        sync_persona=True,
    ) -> str:
        """Store a memagent."""
        memagent_dict = memagent.model_dump()
        agents_table = self._get_table_name(MemoryType.MEMAGENT)
        llm_configs_table = self._qualified_table("agent_llm_configs")
        agent_memories_table = self._qualified_table("agent_memories")
        agent_kb_table = self._qualified_table("agent_knowledge_bases")
        agent_delegates_table = self._qualified_table("agent_delegates")

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Generate or use existing agent_id
            agent_id_str = (
                memagent_dict.get("_id")
                or memagent_dict.get("agent_id")
                or str(uuid.uuid4())
            )
            has_is_favorite_column = self._table_has_column(
                cursor, "agents", "is_favorite"
            )
            has_verbose_column = self._table_has_column(cursor, "agents", "verbose")

            cursor.execute(
                f"SELECT id FROM {agents_table} WHERE agent_id = :agent_id",
                {"agent_id": agent_id_str},
            )
            existing_agent_row = cursor.fetchone()

            agent_embedding = memagent_dict.get("embedding")
            agent_params: Dict[str, Any] = {
                "agent_id": agent_id_str,
                "name": memagent_dict.get("name"),
                "instruction": memagent_dict.get("instruction"),
                "application_mode": memagent_dict.get("application_mode", "assistant"),
                "max_steps": memagent_dict.get("max_steps", 20),
                "tool_access": memagent_dict.get("tool_access", "private"),
                "semantic_cache": 1 if memagent_dict.get("semantic_cache") else 0,
            }
            if has_verbose_column:
                agent_params["verbose"] = 1 if memagent_dict.get("verbose") else 0
            if has_is_favorite_column:
                agent_params["is_favorite"] = (
                    1 if memagent_dict.get("is_favorite") else 0
                )
            if agent_embedding is not None:
                agent_params["embedding"] = agent_embedding

            if existing_agent_row:
                set_parts = [
                    "name = :name",
                    "instruction = :instruction",
                    "application_mode = :application_mode",
                    "max_steps = :max_steps",
                    "tool_access = :tool_access",
                    "semantic_cache = :semantic_cache",
                    f"updated_at = {UTC_NOW_SQL}",
                ]
                if has_verbose_column:
                    set_parts.append("verbose = :verbose")
                if has_is_favorite_column:
                    set_parts.append("is_favorite = :is_favorite")
                if agent_embedding is not None:
                    set_parts.append("embedding = :embedding")
                cursor.execute(
                    f"UPDATE {agents_table} SET {', '.join(set_parts)} "
                    "WHERE agent_id = :agent_id",
                    agent_params,
                )
            else:
                cols = [
                    "id",
                    "agent_id",
                    "name",
                    "instruction",
                    "application_mode",
                    "max_steps",
                    "tool_access",
                    "semantic_cache",
                ]
                insert_params = dict(agent_params)
                insert_params["id"] = uuid.uuid4().bytes
                if has_verbose_column:
                    cols.append("verbose")
                if has_is_favorite_column:
                    cols.append("is_favorite")
                if agent_embedding is not None:
                    cols.append("embedding")
                vals = [f":{c}" for c in cols]
                cursor.execute(
                    f"INSERT INTO {agents_table} ({', '.join(cols)}) "
                    f"VALUES ({', '.join(vals)})",
                    insert_params,
                )

            # Get the internal UUID for foreign key relationships
            cursor.execute(
                f"SELECT id FROM {agents_table} WHERE agent_id = :agent_id",
                {"agent_id": agent_id_str},
            )
            row = cursor.fetchone()
            agent_uuid = row[0] if row else uuid.UUID(agent_id_str).bytes

            # Store persona in the personas base table
            if sync_persona and memagent_dict.get("persona"):
                persona = memagent_dict["persona"]
                persona_dict = (
                    persona.__dict__ if hasattr(persona, "__dict__") else persona
                )
                persona_id_value = persona_dict.get("persona_id") or persona_dict.get(
                    "name", str(uuid.uuid4())
                )
                persona_name = persona_dict.get("name", "Unnamed Persona")
                persona_background = persona_dict.get("background", "")
                persona_goals = persona_dict.get("goals", "")

                persona_text = f"{persona_dict.get('name', '')}: {persona_dict.get('background', '')} {persona_dict.get('goals', '')}"
                embedded_text = {"name": persona_name, "background": persona_background}
                if self._memory_type_has_column(MemoryType.PERSONAS, "goals"):
                    # Goals are embedded too: a goals-only edit must re-embed.
                    embedded_text["goals"] = persona_goals
                persona_embedding = None
                if (
                    generate_embeddings
                    and self._embedding_provider
                    and persona_text.strip()
                    # Same embedded text as the stored row: keep its vector.
                    and not self._stored_embedding_is_current(
                        cursor,
                        self._get_table_name(MemoryType.PERSONAS),
                        "persona_id",
                        persona_id_value,
                        embedded_text,
                    )
                ):
                    try:
                        embedding_result = self._embedding_provider.get_embedding(
                            persona_text
                        )
                        if embedding_result and isinstance(embedding_result, list):
                            persona_embedding = embedding_result
                    except Exception as e:
                        logger.warning(f"Failed to generate embedding for persona: {e}")

                role_raw = persona_dict.get("role")
                if isinstance(role_raw, str):
                    role_type_value = role_raw
                elif hasattr(role_raw, "value"):
                    role_type_value = role_raw.value
                else:
                    role_type_value = "general"

                self._upsert_persona_row(
                    cursor,
                    persona_id=persona_id_value,
                    name=persona_name,
                    role_type=role_type_value,
                    background=persona_background,
                    memory_id=persona_dict.get("memory_id"),
                    agent_id=agent_id_str,
                    embedding=persona_embedding,
                    traits=persona_dict.get("traits"),
                    expertise=persona_dict.get("expertise"),
                    goals=persona_goals,
                    version=persona_dict.get("version"),
                    evolution_history=persona_dict.get("evolution_history"),
                    guardrails=persona_dict.get("guardrails"),
                    standing_rules=persona_dict.get("standing_rules"),
                )
                # An agent has one persona. A replaced one stays in the
                # library but must not load for this agent again.
                cursor.execute(
                    f"UPDATE {self._get_table_name(MemoryType.PERSONAS)} "
                    "SET agent_id = NULL "
                    "WHERE agent_id = :agent_id AND persona_id <> :persona_id",
                    {"agent_id": agent_id_str, "persona_id": persona_id_value},
                )

            # Store tools in the toolbox base table. ``None`` means this save
            # carries no tool list; a list (empty included) is the agent's
            # complete set, so rows for tools no longer listed are removed —
            # retrieve_memagent loads every toolbox row of the agent.
            tools = memagent_dict.get("tools")
            if sync_tools and tools is not None:
                toolbox_table = self._get_table_name(MemoryType.TOOLBOX)
                agent_prefix = f"{agent_id_str}:"
                kept_tool_ids: List[str] = []
                # Rows a Toolbox registered (own ids, often one user's) stay as
                # they are: an "<agent>:<tool>" copy would carry no owner and
                # so be shared with every user of the agent.
                cursor.execute(
                    f"SELECT tool_id, name FROM {toolbox_table} "
                    f"WHERE agent_id = :agent_id AND {_AGENT_TOOL_TYPE_FILTER}",
                    {"agent_id": agent_id_str},
                )
                registered = {
                    str(name): str(row_id)
                    for row_id, name in cursor.fetchall()
                    if name and not str(row_id).startswith(agent_prefix)
                }
                for tool_meta in tools:
                    if tool_meta.get("name") in registered:
                        kept_tool_ids.append(registered[tool_meta["name"]])
                        continue
                    raw_tool_id = str(
                        tool_meta.get("_id") or tool_meta.get("name", str(uuid.uuid4()))
                    )
                    # A reloaded agent's tools already carry their stored id.
                    tool_id = (
                        raw_tool_id
                        if raw_tool_id.startswith(agent_prefix)
                        else f"{agent_prefix}{raw_tool_id}"
                    )
                    # The un-prefixed id is the row Toolbox.register_tool wrote.
                    kept_tool_ids.extend((tool_id, raw_tool_id))
                    tool_name = tool_meta.get("name", "unknown_tool")
                    tool_description = tool_meta.get("description", "")
                    tool_signature = tool_meta.get("signature", "")

                    tool_text = f"{tool_meta.get('name', '')}: {tool_meta.get('description', '')} {tool_meta.get('signature', '')}"
                    tool_embedding = None
                    if (
                        generate_embeddings
                        and self._embedding_provider
                        and tool_text.strip()
                        # Unchanged name/description/signature: keep the vector.
                        and not self._stored_embedding_is_current(
                            cursor,
                            toolbox_table,
                            "tool_id",
                            tool_id,
                            {
                                "name": tool_name,
                                "description": tool_description,
                                "signature": tool_signature,
                            },
                        )
                    ):
                        try:
                            embedding_result = self._embedding_provider.get_embedding(
                                tool_text
                            )
                            if embedding_result and isinstance(embedding_result, list):
                                tool_embedding = embedding_result
                        except Exception as e:
                            logger.warning(
                                f"Failed to generate embedding for tool: {e}"
                            )

                    self._upsert_toolbox_row(
                        cursor,
                        tool_id=tool_id,
                        name=tool_name,
                        description=tool_description,
                        signature=tool_signature,
                        docstring=tool_meta.get("docstring", ""),
                        tool_type=tool_meta.get("type", "function"),
                        memory_id=tool_meta.get("memory_id"),
                        agent_id=agent_id_str,
                        embedding=tool_embedding,
                        parameters=tool_meta.get("parameters"),
                        required=tool_meta.get("required"),
                        input_schema=tool_meta.get("input_schema"),
                        tool_policy=tool_meta.get("tool_policy"),
                        aliases=tool_meta.get("aliases"),
                        deprecated_arguments=tool_meta.get("deprecated_arguments"),
                        queries=tool_meta.get("queries"),
                        import_reference=tool_meta.get("import_reference"),
                        user_id=tool_meta.get("user_id"),
                        origin=tool_meta.get("origin"),
                    )

                # MCP server settings and MCP tool-index rows
                # (NOT_AGENT_TOOLS) are kept by other code, never removed here.
                removal_params: Dict[str, Any] = {"agent_id": agent_id_str}
                removal = ["agent_id = :agent_id", _AGENT_TOOL_TYPE_FILTER]
                if kept_tool_ids:
                    removal.append(
                        _in_list_sql(
                            "tool_id",
                            list(dict.fromkeys(kept_tool_ids)),
                            "kept_tool",
                            removal_params,
                            negate=True,
                        )
                    )
                cursor.execute(
                    f"DELETE FROM {toolbox_table} WHERE {' AND '.join(removal)}",
                    removal_params,
                )

            # Store LLM config in its own table. Every model field without a
            # column of its own, the whole llm_config included, rides in its
            # additional_config JSON (``_memagent_config``).
            llm_config = memagent_dict.get("llm_config") or {}
            additional_cfg = self._memagent_config(
                memagent_dict, has_is_favorite_column
            )

            if llm_config or additional_cfg:
                llm_data = {
                    "agent_id": agent_uuid,
                    # Kept for readers of older rows; loads use the JSON copy,
                    # so nothing here is a default a reload would invent.
                    "provider": llm_config.get("provider") or "unspecified",
                    "model": llm_config.get("model")
                    or llm_config.get("deployment_name")
                    or "unspecified",
                    "temperature": llm_config.get("temperature"),
                    "max_tokens": llm_config.get("max_tokens"),
                    "top_p": llm_config.get("top_p"),
                    "frequency_penalty": llm_config.get("frequency_penalty"),
                    "presence_penalty": llm_config.get("presence_penalty"),
                    "additional_config": json.dumps(additional_cfg, default=str),
                }

                try:
                    cursor.execute(
                        f"""
                        INSERT INTO {llm_configs_table} (agent_id, provider, model, temperature,
                                                       max_tokens, top_p, frequency_penalty,
                                                       presence_penalty, additional_config)
                        VALUES (:agent_id, :provider, :model, :temperature, :max_tokens,
                               :top_p, :frequency_penalty, :presence_penalty, :additional_config)
                    """,
                        llm_data,
                    )
                except Exception as e:
                    if "ORA-00001" in str(e):
                        cursor.execute(
                            f"""
                            UPDATE {llm_configs_table}
                            SET provider = :provider, model = :model, temperature = :temperature,
                                max_tokens = :max_tokens, top_p = :top_p,
                                frequency_penalty = :frequency_penalty,
                                presence_penalty = :presence_penalty,
                                additional_config = :additional_config
                            WHERE agent_id = :agent_id
                        """,
                            llm_data,
                        )

            # Store memory_ids (many-to-many relationship table). ``None`` is
            # "not part of this save"; an empty list detaches every memory
            # (deleting an agent's last conversation).
            if memagent_dict.get("memory_ids") is not None:
                cursor.execute(
                    f"DELETE FROM {agent_memories_table} WHERE agent_id = :agent_id",
                    {"agent_id": agent_uuid},
                )
                for memory_id in dict.fromkeys(memagent_dict["memory_ids"]):
                    cursor.execute(
                        f"""
                        INSERT INTO {agent_memories_table} (agent_id, memory_id)
                        VALUES (:agent_id, :memory_id)
                    """,
                        {"agent_id": agent_uuid, "memory_id": memory_id},
                    )

            # Store knowledge_base_ids (many-to-many via agent_knowledge_bases).
            # Always DELETE first so detach (empty list) actually clears the
            # links — otherwise a None-on-empty short-circuit would leak stale rows.
            kb_ids = memagent_dict.get("knowledge_base_ids") or []
            # Skip gracefully on pre-migration schemas where the table doesn't
            # exist — callers still see the SDK behavior, just not persisted.
            try:
                cursor.execute(
                    f"DELETE FROM {agent_kb_table} WHERE agent_id = :agent_id",
                    {"agent_id": agent_uuid},
                )
                for kb_id in kb_ids:
                    cursor.execute(
                        f"""
                        INSERT INTO {agent_kb_table} (agent_id, knowledge_base_id)
                        VALUES (:agent_id, :knowledge_base_id)
                        """,
                        {"agent_id": agent_uuid, "knowledge_base_id": str(kb_id)},
                    )
            except oracledb.DatabaseError as exc:
                (err,) = exc.args
                if err.code == 942:  # ORA-00942: table does not exist
                    logger.warning(
                        "agent_knowledge_bases table missing — run the updated "
                        "schema_relational.sql (knowledge_base_ids not persisted)"
                    )
                else:
                    raise

            # Public agent IDs differ from agents.id, the RAW foreign key.
            # Resolve saved delegates before replacing links, including detach.
            delegate_uuids = []
            for delegate_id in dict.fromkeys(memagent_dict.get("delegates") or []):
                cursor.execute(
                    f"SELECT id FROM {agents_table} WHERE agent_id = :agent_id",
                    {"agent_id": delegate_id},
                )
                delegate_row = cursor.fetchone()
                if not delegate_row:
                    raise ValueError(
                        f"Delegate agent must be saved first: {delegate_id}"
                    )
                delegate_uuids.append(delegate_row[0])
            cursor.execute(
                f"DELETE FROM {agent_delegates_table} WHERE agent_id = :agent_id",
                {"agent_id": agent_uuid},
            )
            for delegate_uuid in delegate_uuids:
                cursor.execute(
                    f"""
                    INSERT INTO {agent_delegates_table} (agent_id, delegate_agent_id)
                    VALUES (:agent_id, :delegate_agent_id)
                    """,
                    {"agent_id": agent_uuid, "delegate_agent_id": delegate_uuid},
                )

            # Persona traits/expertise and tool parameters were written by
            # ``_upsert_persona_row`` / ``_upsert_toolbox_row`` above; no
            # follow-up UPDATE of the same columns is needed.
            conn.commit()
            return agent_id_str

    def retrieve_tools_for_agent(
        self,
        agent_id: str,
        tool_access: str = "private",
        query: Optional[str] = None,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve tools for an agent based on tool_access mode.

        Args:
            agent_id: The agent's ID
            tool_access: 'private' or 'public'/'global'
            query: Optional query for semantic tool search
            top_k: Number of tools to retrieve (for public/semantic search)

        Returns:
            List of tool metadata dictionaries
        """
        toolbox_table = self._get_table_name(MemoryType.TOOLBOX)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            tools = []

            if tool_access == "private":
                # Retrieve only tools belonging to this agent
                cursor.execute(
                    f"""
                    SELECT {self._tool_select_list(_AGENT_TOOL_FIELDS)}
                    FROM {toolbox_table}
                    WHERE agent_id = :agent_id
                      AND {_AGENT_TOOL_TYPE_FILTER}
                      AND name IS NOT NULL
                    ORDER BY created_at DESC
                """,
                    {"agent_id": agent_id},
                )

                for row in cursor.fetchall():
                    tools.append(self._toolbox_row_to_dict(row))

            elif tool_access in ("public", "global"):
                # If query provided, use vector search for semantic matching
                if query and self._embedding_provider:
                    tools = self._retrieve_tools_by_semantic_search(query, top_k)
                else:
                    # Otherwise, retrieve all tools (or top_k most recent)
                    cursor.execute(
                        f"""
                        SELECT {self._tool_select_list(_AGENT_TOOL_FIELDS)}
                        FROM {toolbox_table}
                        WHERE {_AGENT_TOOL_TYPE_FILTER}
                          AND name IS NOT NULL
                        ORDER BY created_at DESC
                        FETCH FIRST :top_k ROWS ONLY
                    """,
                        {"top_k": int(top_k)},
                    )

                    for row in cursor.fetchall():
                        tools.append(self._toolbox_row_to_dict(row))

            logger.info(
                f"Retrieved {len(tools)} tools for agent {agent_id} (access: {tool_access})"
            )
            return tools

    def _retrieve_tools_by_semantic_search(
        self, query: str, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve tools using vector similarity search.

        Args:
            query: The search query
            top_k: Number of tools to return

        Returns:
            List of tool metadata dictionaries
        """
        try:
            # Generate embedding for the query
            query_embedding = embed_as_query(
                self._embedding_provider.get_embedding, query
            )
            if not query_embedding or not isinstance(query_embedding, list):
                logger.warning("Failed to generate query embedding for tool search")
                return []

            with self._get_connection() as conn:
                cursor = conn.cursor()

                # Use Oracle's VECTOR_DISTANCE for similarity search
                # Convert Python list to array.array for Oracle VECTOR binding
                # Use 'f' (float32) to match the VECTOR column format in Oracle
                query_vec = array.array("f", query_embedding)

                num_tool_cols = len(_AGENT_TOOL_FIELDS)
                cursor.execute(
                    f"""
                    SELECT {self._tool_select_list(_AGENT_TOOL_FIELDS)},
                           VECTOR_DISTANCE(embedding, :query_embedding, COSINE) as distance
                    FROM {self._get_table_name(MemoryType.TOOLBOX)}
                    WHERE embedding IS NOT NULL
                      AND {_AGENT_TOOL_TYPE_FILTER}
                      AND name IS NOT NULL
                    ORDER BY distance
                    FETCH FIRST :top_k ROWS ONLY
                """,
                    {"query_embedding": query_vec, "top_k": int(top_k)},
                )

                tools = []
                for row in cursor.fetchall():
                    # The trailing column is the vector distance.
                    tool_dict = self._toolbox_row_to_dict(row[:num_tool_cols])
                    tool_dict["similarity_distance"] = (
                        float(row[num_tool_cols])
                        if row[num_tool_cols] is not None
                        else None
                    )
                    tools.append(tool_dict)

                logger.info(
                    f"Found {len(tools)} tools via semantic search for query: {query[:50]}..."
                )
                return tools

        except Exception as e:
            logger.error(f"Semantic tool search failed: {e}")
            return []

    def _stored_embedding_is_current(
        self,
        cursor: Any,
        table_name: str,
        id_column: str,
        id_value: str,
        expected: Dict[str, Any],
    ) -> bool:
        """True when the row already holds an embedding for unchanged text.

        ``expected`` maps column name to the text about to be embedded. One
        indexed SELECT is far cheaper than an embedding call, so
        ``store_memagent`` uses this to skip re-embedding on every save.
        """
        try:
            cursor.execute(
                f"SELECT {', '.join(expected)}, "
                "CASE WHEN embedding IS NULL THEN 0 ELSE 1 END "
                f"FROM {table_name} WHERE {id_column} = :id_value",
                {"id_value": id_value},
            )
            row = cursor.fetchone()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Could not compare stored embedding text: %s", exc)
            return False
        if not row or not row[-1]:
            return False
        return all(
            (self._read_lob_value(stored) or "") == (value or "")
            for stored, value in zip(row, expected.values())
        )

    def _toolbox_row_to_dict(self, row: tuple) -> Dict[str, Any]:
        """Convert a toolbox table row (``_AGENT_TOOL_FIELDS`` projection)
        to an agent-facing tool dictionary."""
        return self._apply_row_fields(_AGENT_TOOL_FIELDS, row)

    def delete_memagent(self, agent_id: str, cascade: bool = False) -> bool:
        """Delete a memagent from the memory provider.

        With ``cascade`` the rows of the agent's memory_ids go too
        (``delete_memory_units``), except memory_ids another agent still
        lists: they are shared on purpose (multi-agent orchestration,
        ``download_memory``), and a delegate's cascade must not wipe its root
        agent's memory.
        """
        if cascade:
            memagent = self.retrieve_memagent(agent_id)
            if memagent is None:
                raise ValueError(f"MemAgent with id {agent_id} not found")

            for memory_id in dict.fromkeys(memagent.memory_ids or []):
                self.delete_memory_units(memory_id, agent_id=agent_id)
            try:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        f"DELETE FROM {self._get_table_name(MemoryType.PROSPECTS)} "
                        "WHERE agent_id = :agent_id",
                        {"agent_id": str(agent_id)},
                    )
                    conn.commit()
            except Exception as exc:
                logger.debug(
                    "Prospects for %s were not removed on cascade: %s",
                    agent_id,
                    exc,
                )
            try:
                jv = self._observability_json_value
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        f"DELETE FROM {self._get_table_name(MemoryType.SHARED_MEMORY)} "
                        f"WHERE {jv('record_type')} = 'proactive_state' "
                        f"AND COALESCE({jv('agent_id')}, owner_agent_id) = :agent_id",
                        {"agent_id": str(agent_id)},
                    )
                    conn.commit()
            except Exception as exc:
                logger.debug(
                    "Proactive records for %s were not removed on cascade: %s",
                    agent_id,
                    exc,
                )

        return self.delete_by_id(agent_id, MemoryType.MEMAGENT)

    def _memory_id_held_by_other_agent(self, memory_id: str, agent_id: str) -> bool:
        """Whether an agent other than ``agent_id`` lists ``memory_id``: one
        indexed query over agent_memories instead of hydrating every agent."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                SELECT COUNT(*)
                FROM {self._qualified_table("agent_memories")} link
                JOIN {self._get_table_name(MemoryType.MEMAGENT)} owner
                  ON owner.id = link.agent_id
                WHERE link.memory_id = :memory_id
                  AND owner.agent_id <> :agent_id
                """,
                {"memory_id": str(memory_id), "agent_id": str(agent_id)},
            )
            row = cursor.fetchone()
        return bool(row and row[0])

    def clear_semantic_cache(
        self,
        agent_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> int:
        """Delete semantic-cache entries in one scoped DELETE (each ``None``
        means any). Returns the number of entries deleted."""
        clauses: List[str] = []
        params: Dict[str, Any] = {}
        for column, value in (
            ("agent_id", agent_id or None),
            ("memory_id", memory_id or None),
            ("user_id", user_id),
            ("session_id", session_id),
        ):
            if value is None:
                continue
            if column != "agent_id" and not self._memory_type_has_column(
                MemoryType.SEMANTIC_CACHE, column
            ):
                return 0  # No row can carry a value the table has no column for.
            clauses.append(f"{column} = :{column}")
            params[column] = value
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"DELETE FROM {self._get_table_name(MemoryType.SEMANTIC_CACHE)}"
                + (f" WHERE {' AND '.join(clauses)}" if clauses else ""),
                params,
            )
            deleted = max(int(cursor.rowcount or 0), 0)
            conn.commit()
        return deleted

    def update_memagent_memory_ids(self, agent_id: str, memory_ids: List[str]) -> bool:
        """Update the memory_ids of a memagent."""
        agents_table = self._get_table_name(MemoryType.MEMAGENT)
        agent_memories_table = self._qualified_table("agent_memories")
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"SELECT id FROM {agents_table} WHERE agent_id = :agent_id",
                    {"agent_id": agent_id},
                )
                row = cursor.fetchone()
                if not row:
                    logger.error(
                        "Cannot update memory_ids for unknown agent_id=%s", agent_id
                    )
                    return False

                agent_uuid = row[0]
                cursor.execute(
                    f"DELETE FROM {agent_memories_table} WHERE agent_id = :agent_id",
                    {"agent_id": agent_uuid},
                )

                for memory_id in memory_ids:
                    cursor.execute(
                        f"""
                        INSERT INTO {agent_memories_table} (agent_id, memory_id)
                        VALUES (:agent_id, :memory_id)
                    """,
                        {"agent_id": agent_uuid, "memory_id": memory_id},
                    )

                conn.commit()
                return True
        except Exception as exc:
            logger.error(
                "Failed to update memagent memory_ids for %s: %s", agent_id, exc
            )
            return False

    def delete_memagent_memory_ids(self, agent_id: str) -> bool:
        """Delete the memory_ids of a memagent."""
        return self.update_by_id(agent_id, {"memory_ids": []}, MemoryType.MEMAGENT)

    def list_memagents(self) -> List["MemAgentModel"]:
        """List all memagents in the Oracle database.

        Rebuilt through the same mapping as ``retrieve_memagent``
        (``_memagent_document``), so a listed agent carries its llm_config,
        MCP servers, policies and every other stored field.
        """
        documents = self.list_all(MemoryType.MEMAGENT)
        configs: Dict[str, Dict[str, Any]] = {}
        llm_columns: Dict[str, Dict[str, Any]] = {}
        delegates_by_agent: Dict[str, List[str]] = {}

        if documents:
            try:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    llm_select = ", ".join(
                        f"c.{column}" for column in _LLM_CONFIG_COLUMNS
                    )
                    cursor.execute(
                        f"""
                        SELECT a.agent_id, {llm_select}, c.additional_config
                        FROM {self._get_table_name(MemoryType.MEMAGENT)} a
                        LEFT JOIN {self._qualified_table("agent_llm_configs")} c
                          ON c.agent_id = a.id
                        """
                    )
                    for row in cursor.fetchall():
                        agent_key = row[0]
                        cfg = self._deserialize_json_field(row[-1]) or {}
                        if isinstance(cfg, dict):
                            configs[agent_key] = cfg
                        if row[1] is not None:
                            llm_columns[agent_key] = dict(
                                zip(_LLM_CONFIG_COLUMNS, row[1:-1])
                            )
                    agents_table = self._get_table_name(MemoryType.MEMAGENT)
                    cursor.execute(
                        f"""
                        SELECT parent.agent_id, delegate.agent_id
                        FROM {self._qualified_table("agent_delegates")} link
                        JOIN {agents_table} parent ON parent.id = link.agent_id
                        JOIN {agents_table} delegate
                          ON delegate.id = link.delegate_agent_id
                        ORDER BY link.created_at, delegate.agent_id
                        """
                    )
                    for parent_id, delegate_id in cursor.fetchall():
                        delegates_by_agent.setdefault(parent_id, []).append(delegate_id)
            except Exception:
                configs, llm_columns = {}, {}

        agents = []
        for doc in documents:
            # Use agent_id from the document, fall back to _id if not present
            agent_id = doc.get("agent_id") or str(doc.get("_id"))
            base = {**doc, "agent_id": agent_id}
            if not base.get("delegates"):
                base["delegates"] = delegates_by_agent.get(agent_id) or None
            agents.append(
                self._memagent_model(
                    self._memagent_document(
                        base, configs.get(agent_id), llm_columns.get(agent_id)
                    )
                )
            )
        return agents

    def _memagent_config(
        self, memagent_dict: Dict[str, Any], has_is_favorite_column: bool
    ) -> Dict[str, Any]:
        """The additional_config JSON stored for one agent: every model field
        without a column (``_MEMAGENT_NATIVE_FIELDS``) and the whole
        ``llm_config``, which is kept even when empty so a reload never
        rebuilds one from the fixed columns' defaults."""
        config: Dict[str, Any] = {}
        for field in MemAgentModel.model_fields:
            if field in _MEMAGENT_NATIVE_FIELDS:
                continue
            value = memagent_dict.get(field)
            if isinstance(value, str):
                value = value.strip()
            if field != "llm_config" and value in (None, "", {}, []):
                continue
            config[field] = self._sanitize_for_json(value)
        if not has_is_favorite_column:
            config["is_favorite"] = bool(memagent_dict.get("is_favorite", False))
        return config

    @staticmethod
    def _memagent_document(
        base: Dict[str, Any],
        config: Optional[Dict[str, Any]],
        llm_columns: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """One stored agent as a MemAgentModel document.

        ``base`` holds what the agents columns and link tables say (its
        non-None values win), ``config`` the additional_config JSON and
        ``llm_columns`` that row's fixed LLM columns, used only for rows
        saved before the JSON kept the whole llm_config. The one mapping
        behind ``retrieve_memagent`` and ``list_memagents``.
        """
        config = dict(config or {})
        fields = MemAgentModel.model_fields
        if "llm_config" in config:
            llm_config = config.pop("llm_config")
        elif llm_columns:
            # Older rows: the fixed columns, plus the JSON keys that are not
            # agent fields (provider options merged in by older releases).
            llm_config = dict(llm_columns)
            llm_config["additional_config"] = {
                key: value for key, value in config.items() if key not in fields
            }
        else:
            llm_config = None
        document = {
            key: value
            for key, value in config.items()
            if key in fields and key != "model"
        }
        document["llm_config"] = llm_config
        document.update(
            {key: value for key, value in base.items() if value is not None}
        )
        return document

    @staticmethod
    def _memagent_model(document: Dict[str, Any]) -> "MemAgentModel":
        """``MemAgentModel.from_document`` that also accepts a loaded Persona."""
        document = dict(document)
        persona = document.pop("persona", None)
        agent = MemAgentModel.from_document(document)
        if persona:
            # from_dict keeps stored goals/background from being merged with
            # role defaults again; an already loaded Persona is kept as is.
            agent.persona = (
                persona if isinstance(persona, Persona) else Persona.from_dict(persona)
            )
        return agent

    def supports_entity_memory(self) -> bool:
        """Oracle provider fully supports entity memory operations."""
        return True

    def migrate_entity_memory_user_scope(self, *, memory_id: str, user_id: str) -> int:
        """Atomically adopt anonymous entity rows in one Oracle scope."""
        if not self._memory_type_has_column(MemoryType.ENTITY_MEMORY, "user_id"):
            raise RuntimeError(
                "Oracle entity migration requires migrations/001_add_user_id.sql"
            )
        table_name = self._get_table_name(MemoryType.ENTITY_MEMORY)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                UPDATE {table_name}
                SET user_id = :user_id,
                    updated_at = {UTC_NOW_SQL}
                WHERE memory_id = :memory_id
                  AND user_id IS NULL
                """,
                {"memory_id": str(memory_id), "user_id": str(user_id)},
            )
            migrated = int(cursor.rowcount or 0)
            conn.commit()
        return migrated

    def retrieve_memagent(self, agent_id: str) -> "MemAgentModel":
        """Retrieve a memagent."""
        agents_table = self._get_table_name(MemoryType.MEMAGENT)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            has_is_favorite_column = self._table_has_column(
                cursor, "agents", "is_favorite"
            )

            # Query directly from the base table
            if has_is_favorite_column:
                cursor.execute(
                    f"""
                    SELECT id, agent_id, name, instruction, application_mode, max_steps,
                           tool_access, semantic_cache, is_favorite, verbose, embedding, created_at, updated_at
                    FROM {agents_table}
                    WHERE agent_id = :agent_id
                """,
                    {"agent_id": agent_id},
                )
            else:
                cursor.execute(
                    f"""
                    SELECT id, agent_id, name, instruction, application_mode, max_steps,
                           tool_access, semantic_cache, verbose, embedding, created_at, updated_at
                    FROM {agents_table}
                    WHERE agent_id = :agent_id
                """,
                    {"agent_id": agent_id},
                )

            row = cursor.fetchone()
            if not row:
                return None

            # Build agent JSON from row
            # Handle CLOB fields - they return LOB objects that need to be read
            agent_uuid = row[0]
            instruction = row[3]
            if hasattr(instruction, "read"):
                instruction = instruction.read()

            agent_json = {
                "agentId": row[1],
                "name": row[2],
                "instruction": instruction,
                "applicationMode": row[4],
                "maxSteps": row[5],
                "toolAccess": row[6],
                "semanticCache": row[7],
                "isFavorite": row[8] if has_is_favorite_column else 0,
                "verbose": row[9] if has_is_favorite_column else row[8],
                "embedding": row[10] if has_is_favorite_column else row[9],
                "createdAt": (
                    row[11].isoformat() if has_is_favorite_column and row[11] else None
                )
                or (
                    row[10].isoformat()
                    if not has_is_favorite_column and row[10]
                    else None
                ),
                "updatedAt": (
                    row[12].isoformat() if has_is_favorite_column and row[12] else None
                )
                or (
                    row[11].isoformat()
                    if not has_is_favorite_column and row[11]
                    else None
                ),
            }

            # Query LLM config (in its own table): the additional_config JSON
            # holds the agent's other fields and its whole llm_config.
            stored_config: Dict[str, Any] = {}
            llm_columns: Optional[Dict[str, Any]] = None
            if agent_uuid:
                cursor.execute(
                    f"""
                    SELECT {", ".join(_LLM_CONFIG_COLUMNS)}, additional_config
                    FROM {self._qualified_table("agent_llm_configs")}
                    WHERE agent_id = :agent_id
                """,
                    {"agent_id": agent_uuid},
                )
                llm_row = cursor.fetchone()
                if llm_row:
                    llm_columns = dict(zip(_LLM_CONFIG_COLUMNS, llm_row[:-1]))
                    parsed = self._deserialize_json_field(llm_row[-1])
                    stored_config = parsed if isinstance(parsed, dict) else {}

                # Query memory_ids
                cursor.execute(
                    f"""
                    SELECT memory_id FROM {self._qualified_table("agent_memories")}
                    WHERE agent_id = :agent_id
                    ORDER BY created_at
                """,
                    {"agent_id": agent_uuid},
                )
                memory_ids = [row[0] for row in cursor.fetchall()]

                cursor.execute(
                    f"""
                    SELECT delegate.agent_id
                    FROM {self._qualified_table("agent_delegates")} link
                    JOIN {agents_table} delegate ON delegate.id = link.delegate_agent_id
                    WHERE link.agent_id = :agent_id
                    ORDER BY link.created_at, delegate.agent_id
                    """,
                    {"agent_id": agent_uuid},
                )
                delegate_ids = [row[0] for row in cursor.fetchall()]

                # Query knowledge_base_ids (tolerate missing table on pre-
                # migration schemas — returns empty list, not an error).
                try:
                    cursor.execute(
                        f"""
                        SELECT knowledge_base_id
                        FROM {self._qualified_table("agent_knowledge_bases")}
                        WHERE agent_id = :agent_id
                        ORDER BY created_at
                        """,
                        {"agent_id": agent_uuid},
                    )
                    knowledge_base_ids = [row[0] for row in cursor.fetchall()]
                except oracledb.DatabaseError as exc:
                    (err,) = exc.args
                    if err.code == 942:  # ORA-00942: table does not exist
                        knowledge_base_ids = []
                    else:
                        raise
            else:
                memory_ids = []
                knowledge_base_ids = []
                delegate_ids = []

            # Query persona separately from personas table
            persona = None
            evolution_fields = self._optional_fields(MemoryType.PERSONAS)
            cursor.execute(
                f"""
                SELECT persona_id, name, role_type, background, memory_id, traits, expertise,
                       {_select_list(evolution_fields)}
                FROM {self._get_table_name(MemoryType.PERSONAS)}
                WHERE agent_id = :agent_id
                ORDER BY updated_at DESC NULLS LAST
            """,
                {"agent_id": agent_id},
            )
            persona_row = cursor.fetchone()

            if persona_row:
                from ...long_term.semantic.persona.persona import Persona

                # Preserve custom role strings (such as workshop personas) while
                # normalizing known RoleType enum values.
                role_type_str = str(persona_row[2] or "").strip()
                role_value = role_type_str or RoleType.GENERAL.value
                for role_enum in RoleType:
                    if role_enum.value.lower() == role_value.lower():
                        role_value = role_enum.value
                        break

                traits = self._deserialize_json_field(persona_row[5])
                expertise = self._deserialize_json_field(persona_row[6])

                background_text = self._read_lob_value(persona_row[3]) or ""
                stored_persona = {
                    "name": persona_row[1],
                    "role": role_value,
                    "background": background_text,
                    "persona_id": persona_row[0],
                    # goals / version / evolution_history; rows saved before
                    # migration 010 load with empty goals and version 1.
                    **self._apply_row_fields(evolution_fields, persona_row[7:]),
                }
                if MemoryType.PERSONAS.value in getattr(self, "_archive_types", set()):
                    stored_persona.update(
                        self.retrieve_by_id(persona_row[0], MemoryType.PERSONAS) or {}
                    )
                # Loading persisted configuration is a read, never a request
                # to merge defaults or call an embedding service.
                persona = Persona.from_dict(stored_persona)
                if traits:
                    persona.traits = traits
                if expertise:
                    persona.expertise = expertise

            # Query tools separately from toolbox table
            tool_access = agent_json.get("toolAccess", "private")
            tools = None

            if tool_access == "private":
                cursor.execute(
                    f"""
                    SELECT {self._tool_select_list(_MEMAGENT_TOOL_FIELDS)}
                    FROM {self._get_table_name(MemoryType.TOOLBOX)}
                    WHERE agent_id = :agent_id
                      AND {_AGENT_TOOL_TYPE_FILTER}
                      AND name IS NOT NULL
                """,
                    {"agent_id": agent_id},
                )
                tool_rows = cursor.fetchall()

                if tool_rows:
                    tools = [
                        self._apply_row_fields(_MEMAGENT_TOOL_FIELDS, tool_row)
                        for tool_row in tool_rows
                    ]
            elif tool_access in ("public", "global"):
                # For public tools, load from all available tools
                tools = self.retrieve_tools_for_agent(
                    agent_id=agent_id, tool_access=tool_access, query=None, top_k=50
                )

            memagent = self._memagent_model(
                self._memagent_document(
                    {
                        "agent_id": agent_json.get("agentId"),
                        "name": agent_json.get("name"),
                        "instruction": agent_json.get("instruction"),
                        "application_mode": agent_json.get("applicationMode"),
                        "max_steps": agent_json.get("maxSteps"),
                        "tool_access": tool_access,
                        "semantic_cache": bool(agent_json.get("semanticCache")),
                        "is_favorite": bool(agent_json.get("isFavorite"))
                        if has_is_favorite_column
                        else None,
                        "memory_ids": memory_ids,
                        "knowledge_base_ids": knowledge_base_ids or None,
                        "delegates": delegate_ids or None,
                        "tools": tools or None,
                        "persona": persona,
                    },
                    stored_config,
                    llm_columns,
                )
            )

            return memagent

    # Tables that do not have a memory_id column (semantic_cache has one:
    # migration 001; _store_semantic_cache writes it).
    _TYPES_WITHOUT_MEMORY_ID = frozenset({MemoryType.MEMAGENT})

    def _delete_memory_units_by_memory_id(
        self, memory_id: str, memory_type: MemoryType
    ):
        """Delete all memory units associated with a memory_id."""
        if memory_type in self._TYPES_WITHOUT_MEMORY_ID:
            return

        table_name = self._get_table_name(memory_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    f"DELETE FROM {table_name} WHERE memory_id = :memory_id",
                    {"memory_id": memory_id},
                )
                conn.commit()
            except Exception as exc:
                conn.rollback()
                if "ORA-00904" in str(exc):
                    logger.debug(
                        "Skipping cleanup for %s: memory_id column not present",
                        memory_type.value,
                    )
                else:
                    raise
