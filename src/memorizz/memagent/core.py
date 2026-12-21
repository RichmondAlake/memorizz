# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

import copy
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_for_futures
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import replace as replace_fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from .._time import local_now, now_for_prompt
from ..approval import (
    ApprovalRequired,
    ApprovalResumeResult,
    ApprovalStateError,
    ApprovalStatus,
    ApprovalStore,
    default_approval_store,
)
from ..completion import (
    CompletionCandidate,
    CompletionDecision,
    CompletionPolicy,
    CompletionRejectedError,
)
from ..conversation_history import is_trace_bundle_entry
from ..embeddings import embed_as_query
from ..enums import ApplicationMode, ApplicationModeConfig, MemoryType, Role
from ..execution import (
    AgentExecutionError,
    delegated_execution,
    recording_warning,
    report_recording_warning,
)
from ..internet_access import get_default_internet_access_provider
from ..llms.llm_factory import create_llm_provider
from ..llms.response_metadata import validate_response_completion
from ..llms.streaming import ProviderStreamError
from ..long_term.semantic.entity_memory import EntityAttributeInput, EntityRelationInput
from ..observability.analytics import memory_type as usage_memory_type
from ..observability.normalization import TRACE_METADATA_FIELDS
from ..observability.pricing import DEFAULT_PRICING
from ..observability.prompt_cache import add_call_usage
from ..observability.tags import (
    current_trace_tags,
    inherited_trace_tags,
    normalize_trace_tags,
)
from ..retrieval import sealed_elsewhere
from ..streaming import (
    HarnessProgress,
    StreamCancelled,
    check_cancelled,
    current_cancellation,
    current_stream,
    progress_stream,
    session_for,
)
from ..task_decomposition import normalize_delegation_config
from ..tool_cache import (
    ToolCache,
    ToolCacheConfig,
    callable_fingerprint,
    mcp_tool_is_cacheable,
)
from ..tool_context import get_tool_context
from ..tool_outcomes import result_display
from ..tooling import (
    ContextPolicy,
    SemanticToolRouter,
    ToolOutcome,
    ToolOutcomeStatus,
    ToolResult,
    ToolResultPolicy,
    argument_refusal,
    governed_tool,
    invocation_error_code,
    normalize_tool_result,
    serialize_tool_result,
    tool_metadata_to_openai,
)
from ..vercel_skills.skill_md import parse_skill_md
from . import persistence, trace_links
from .constants import (
    BASE_SYSTEM_PROMPT,
    CONTINUOUS_MAX_STEPS,
    DEFAULT_INSTRUCTION,
    DEFAULT_MAX_STEPS,
    DEFAULT_TOOL_ACCESS,
    SANDBOX_SYSTEM_PROMPT,
    TOOL_ITERATION_BUDGET_INSTRUCTION,
)
from .managers import (
    AutomationManager,
    BrowserControlManager,
    CacheManager,
    EntityMemoryManager,
    InternetAccessManager,
    MemoryManager,
    PersonaManager,
    SandboxManager,
    SelfAwarenessManager,
    ToolManager,
)
from .utils.context_dedup import (
    RetrievalScoring,
    _candidate_id,
    dedupe_and_select,
    filter_skill_covered_workflows,
    is_suppressed,
    reference_label,
    retrieved_record_entries,
    source_reference,
)
from .utils.importance import ImportanceConfig, ImportanceRater
from .utils.prompt_budget import estimate_message_tokens, estimate_tokens, fit_prompt
from .utils.tool_log import (  # noqa: F401  — re-exported for compatibility
    _build_tool_log_placeholder,
    _extract_identifiers,
    _is_tool_placeholder_content,
    _summarize_tool_args,
    _summarize_tool_result,
    _to_jsonable,
)

if TYPE_CHECKING:
    from ..automation.models import AutomationJob, AutomationRun
    from ..browser_control import BrowserControlProvider
    from ..internet_access import InternetAccessProvider
    from ..sandbox.base import SandboxProvider
    from ..short_term_memory.semantic_cache import SemanticCacheInspection

logger = logging.getLogger(__name__)

# What a turn that didn't finish keeps of the user's message and of the reply
# written so far, each, in its trace (see _finish_trace_turn).
_UNFINISHED_TURN_CHARS = 4000
# run(raise_errors=...) for this call only; None follows agent.raise_errors.
_RAISE_ERRORS: ContextVar[Optional[bool]] = ContextVar(
    "memorizz_raise_errors", default=None
)


def _search_display(provider: str, query: str, results: List[Any]) -> Dict[str, Any]:
    """What a person is shown for a web search: the pages found, in short."""
    pages = []
    for item in results[:8]:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        meta = item.get("metadata") or {}
        pages.append(
            {
                "title": str(item.get("title") or item["url"])[:160],
                "url": str(item["url"])[:400],
                "snippet": " ".join(str(item.get("snippet") or "").split())[:260],
                "published": str(
                    meta.get("published_date") or meta.get("publishedDate") or ""
                )[:32],
            }
        )
    return {
        "kind": "web_search",
        "provider": provider,
        "query": str(query)[:300],
        "count": len(results),
        "results": pages,
    }


def _memory_reranker(
    query: str, agent_id: Any = None, provider: Any = None, config: Any = None
):
    """The reranker for this agent's recall, bound to this query: its own
    (``reranker=``: hosted, fine-tuned or off), else the store's (the agent's
    choice on the fine-tuning page, else MEMORIZZ_RERANKER_MODEL); None
    without one."""
    try:
        from ..reranking import reranker_for

        return reranker_for(query, config=config, provider=provider, agent_id=agent_id)
    except Exception as exc:  # optional dependency; never break recall
        logger.warning("Memory reranker unavailable: %s", exc)
        return None


_MIN_HISTORY_LIMIT = 24
_MAX_HISTORY_LIMIT = 120
_DEFAULT_HISTORY_LIMIT = 60
_FALLBACK_HISTORY_MESSAGES = 24
_PROMPT_WINDOW_RATIO = 0.8
_PROMPT_BUFFER_TOKENS = 200
# History is evicted in chunks of this many messages (rather than sliding by
# one or two messages every turn) so the prompt prefix stays byte-identical
# across turns — the precondition for OpenAI/Anthropic prompt-cache hits.
# A once-per-N-turns full-price request beats a cache miss on every turn.
_HISTORY_EVICTION_CHUNK = 20
# Host applications may attach content-free routing/grounding provenance to a
# run. Only this allowlist is persisted: arbitrary application dictionaries are
# deliberately rejected so observability cannot become a shadow prompt/content
# store. Values are bounded again when the trace bundle is compacted.
_OBSERVABILITY_CONTEXT_FIELDS = frozenset(
    {
        "request_id",
        "client_page_type",
        "client_page_id",
        "client_title_fingerprint",
        "canonical_page_type",
        "canonical_page_id",
        "canonical_title_fingerprint",
        "thread_binding_status",
        "expected_thread_id",
        "ownership_verified",
        "request_context_present",
        "content_version",
        "grounding_status",
        "grounding_source",
        "grounding_excerpt_count",
        "grounding_source_ids",
    }
)
# MemoRizz's own memory tools. Their results are already in the memory block
# (entities, persona, summaries) or are storage receipts with ids and flags, so
# the recent tool-output digest leaves them out: on a real workload entity
# upserts were three quarters of its tokens.
# First line of the per-turn context block. Nothing else tells the model whose
# words the block holds, and a small model takes it for something the user
# sent: asked "hi there" after a run of tool calls, it worked through the list
# of earlier tool results instead of answering.
CONTEXT_BLOCK_NOTE = (
    "MemoRizz added this block for this turn; the user did not write it and "
    "cannot see it. Use what helps with the user's message, which follows the "
    "block, and leave the rest."
)

_MEMORY_BOOKKEEPING_TOOLS = frozenset(
    {
        "entity_memory_lookup",
        "entity_memory_upsert",
        "read_persona",
        "update_persona",
        "summarize_conversation",
        "expand_summary",
        "list_summary_registry_tool",
        "context_window_stats_tool",
        "retrieve_tool_log_entry",
        "list_recent_tool_logs",
        "remember",
    }
)


def _without_quotes(persona: Dict[str, Any]) -> List[Any]:
    """Take a change's evidence out of a persona dict before the model reads it.

    Those are a user's words from other conversations, kept for the people
    auditing the change. Returns the history.
    """
    history = persona.get("evolution_history") or []
    for entry in history:
        (entry.get("change_trigger") or {}).pop("evidence", None)
    return history


_CONTEXT_LOCAL_MISSING = object()
_CONTEXT_LOCAL_CREATE_LOCK = threading.Lock()


class _ContextLocal:
    """Descriptor storing one value per thread/async context and agent.

    MemAgent instances are commonly registered as application singletons. A
    plain instance attribute therefore becomes a cross-request race under
    threaded or async servers. This descriptor preserves the existing private
    attribute API while isolating its value with ``ContextVar``.
    """

    def __init__(self, factory: Optional[Callable[[], Any]] = None):
        self.factory = factory or (lambda: None)
        self.name = ""
        self.storage_name = ""

    def __set_name__(self, owner: Any, name: str) -> None:
        self.name = name
        self.storage_name = f"__context_local_{name}"

    def _var(self, instance: Any) -> ContextVar:
        variable = instance.__dict__.get(self.storage_name)
        if variable is None:
            # Two threads taking a shared agent's first turn at once must not
            # each create a ContextVar: the loser would read the winner's
            # (empty) variable and lose its run/turn identity.
            with _CONTEXT_LOCAL_CREATE_LOCK:
                variable = instance.__dict__.get(self.storage_name)
                if variable is None:
                    variable = ContextVar(
                        f"memorizz_{id(instance)}_{self.name}",
                        default=_CONTEXT_LOCAL_MISSING,
                    )
                    instance.__dict__[self.storage_name] = variable
        return variable

    @classmethod
    def initialize(cls, instance: Any) -> None:
        """Create every descriptor's ContextVar on ``instance`` up front."""
        for klass in type(instance).__mro__:
            for descriptor in vars(klass).values():
                if isinstance(descriptor, cls):
                    descriptor._var(instance)

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        variable = self._var(instance)
        value = variable.get()
        if value is _CONTEXT_LOCAL_MISSING:
            value = self.factory()
            variable.set(value)
        return value

    def __set__(self, instance: Any, value: Any) -> None:
        self._var(instance).set(value)


SKILLS_MARKETPLACE_PROVIDERS = ("skillsmp", "vercel")


def skills_marketplace_config(
    provider_name: str, base_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """A skills marketplace provider's config: ``base_config`` without the
    provider name or blank values, plus credentials from the environment
    (SKILLSMP_API_KEY, GITHUB_TOKEN) and SkillsMP's default URL when unset.
    Shared by MemAgent and the UI's agent settings."""
    config: Dict[str, Any] = {}
    for key, value in (
        (base_config or {}).items() if isinstance(base_config, dict) else ()
    ):
        if key == "provider" or value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        config[key] = value
    if provider_name == "skillsmp":
        if "api_key" not in config:
            default_key = os.getenv("SKILLSMP_API_KEY", "").strip()
            if default_key:
                config["api_key"] = default_key
        config.setdefault("base_url", "https://skillsmp.com")
    elif provider_name == "vercel" and "github_token" not in config:
        default_token = os.getenv("GITHUB_TOKEN", "").strip()
        if default_token:
            config["github_token"] = default_token
    return config


def _provider_name(value: Any) -> str:
    """A provider given by name or as a config dict, as a lowercase name."""
    if isinstance(value, dict):
        value = value.get("provider") or value.get("name")
    return str(value or "").strip().lower()


def _provider_error_details(exc: Exception) -> Tuple[bool, bool, Optional[int]]:
    """Return ``(is_provider_error, is_auth_error, status_code)`` safely."""
    current: Optional[BaseException] = exc
    seen: Set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status_value = getattr(current, "status_code", None)
        response = getattr(current, "response", None)
        if status_value is None and response is not None:
            status_value = getattr(response, "status_code", None)
        try:
            status_code = int(status_value) if status_value is not None else None
        except (TypeError, ValueError):
            status_code = None
        class_name = type(current).__name__.lower()
        module_name = type(current).__module__.lower()
        message = str(current).lower()
        is_auth = (
            status_code in {401, 403}
            or "authentication" in class_name
            or "unauthorized" in class_name
            or "invalid api key" in message
            or "incorrect api key" in message
        )
        is_provider = bool(
            status_code is not None
            or module_name.startswith(("openai", "anthropic", "google", "cohere"))
            or class_name.endswith(("apierror", "providererror"))
            or is_auth
        )
        if is_provider:
            return True, is_auth, status_code
        current = current.__cause__ or current.__context__
    return False, False, None


class _UpkeepState:
    """Memory upkeep of one agent on one memory provider.

    A server often loads a fresh MemAgent for each request. Every instance of
    the same agent on the same provider shares this, so the consolidation
    schedule, plans waiting for review, the reflection counters and the
    background compaction a turn has to wait for outlive the instance.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.worker: Optional[ThreadPoolExecutor] = None
        self.futures: Dict[Tuple[Any, ...], Any] = {}
        # Per (memory_id, user_id): turns and threads since the last pass.
        self.consolidation: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self.plans: Dict[str, Any] = {}
        # Generative-Agents reflection: importance accumulated per memory_id
        # since that conversation last reflected.
        self.reflection: Dict[str, float] = {}
        self.reflection_lock = threading.Lock()
        # Memory routing: user messages waiting to be routed, per
        # (memory_id, user_id), and the keys being drained now.
        self.routing: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        self.routing_draining: Set[Tuple[Any, ...]] = set()
        # Per (memory_id, user_id): turns since the last persona review.
        self.persona_learning: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


_UPKEEP_STATES: "weakref.WeakKeyDictionary[Any, Dict[str, _UpkeepState]]" = (
    weakref.WeakKeyDictionary()
)
_UPKEEP_STATES_LOCK = threading.Lock()


_MULTI_TENANT_MEMORY_REQUIRED = (
    "This agent serves several users: pass memory_id (and user_id) on every call."
)

#: ``memory_id`` given a list: a turn reads and writes exactly one memory.
_ONE_MEMORY_ID = (
    "memory_id takes one memory ID, the memory this turn reads and writes; it "
    "was given a {kind}. To also read other memories, pass "
    "also_recall_from=[...]: the turn still writes only to memory_id."
)


def _require_one_memory_id(memory_id: Any) -> None:
    """Refuse a list of memories as ``memory_id``: ``str()`` of one would
    quietly become a single memory named ``"['a', 'b']"``."""
    if isinstance(memory_id, (list, tuple, set, frozenset, dict)):
        raise TypeError(_ONE_MEMORY_ID.format(kind=type(memory_id).__name__))


#: What a write to a record of another memory tells the model.
_OTHER_MEMORY_READ_ONLY = (
    "That record belongs to the memory '{memory}', which this conversation can "
    "read and cannot change. Nothing was saved. Tell the user it has to be "
    "changed in '{memory}'; do not try again. A separate note for this "
    "conversation needs a name of its own."
)

#: What a memory write in a ``memory_capture=False`` turn tells the model.
_NO_CAPTURE_REFUSAL = (
    "Nothing from this turn is saved to memory: its message was not written "
    "by the user. Answer without saving."
)


def _upkeep_worker_count() -> int:
    """Threads for one agent's memory upkeep (``MEMORIZZ_UPKEEP_WORKERS``,
    default 4, 1 to 16)."""
    try:
        value = int(os.getenv("MEMORIZZ_UPKEEP_WORKERS", "4"))
    except ValueError:
        value = 4
    return max(1, min(value, 16))


def _shared_upkeep(provider: Any, agent_id: Optional[str]) -> _UpkeepState:
    if provider is None or not agent_id:
        return _UpkeepState()
    with _UPKEEP_STATES_LOCK:
        try:
            by_agent = _UPKEEP_STATES.setdefault(provider, {})
        except TypeError:  # a provider that can't be weakly referenced
            return _UpkeepState()
        return by_agent.setdefault(str(agent_id), _UpkeepState())


def memory_writes_pending(
    provider: Any, agent_id: Optional[str], memory_id: Any
) -> bool:
    """True while a turn of this conversation still has its memory written in
    this process: the extraction gate, the memory manager or fact extraction
    is queued or running. A page that lists a turn's steps asks, to know
    when the list is complete."""
    if provider is None or not agent_id or not memory_id:
        return False
    with _UPKEEP_STATES_LOCK:
        try:
            state = (_UPKEEP_STATES.get(provider) or {}).get(str(agent_id))
        except TypeError:
            return False
    if state is None:
        return False
    wanted = str(memory_id)
    with state.lock:
        keys = list(state.routing) + list(state.routing_draining)
    return any(str(key[0]) == wanted for key in keys)


#: How many times further conversation recall looks than its candidate limit.
_TURN_OVERFETCH = 3


class MemAgent:
    """MemAgent class that orchestrates manager components."""

    _current_thread_id = _ContextLocal()
    _current_memory_id = _ContextLocal()
    _current_user_id = _ContextLocal()
    _current_run_id = _ContextLocal()
    _current_turn_id = _ContextLocal()
    _current_root_trace_id = _ContextLocal()
    _current_parent_span_id = _ContextLocal()
    # Run labels (trace_tags) of the current turn, validated, and the token
    # that restores the context's running-turn tags when it ends.
    _current_trace_tags = _ContextLocal(dict)
    _trace_tags_token = _ContextLocal(lambda: None)
    _last_trace_context = _ContextLocal(dict)
    _history_scope = _ContextLocal()
    _last_tool_outcomes = _ContextLocal(list)
    _last_retrieved_memories = _ContextLocal(list)
    _last_retrieval_stats = _ContextLocal(dict)
    _last_selection_ledger = _ContextLocal(list)
    _last_memory_context_evidence = _ContextLocal(dict)
    # Plain record ids behind the evidence refs; never traced (see
    # last_memory_context_evidence(include_ids=True)).
    _last_retrieved_ids = _ContextLocal(list)
    _memory_usage_chars = _ContextLocal(dict)
    _run_usage = _ContextLocal(dict)
    _rendered_persona_chars = _ContextLocal(lambda: 0)
    _last_memory_attribution_context = _ContextLocal()
    _thread_ids_by_memory = _ContextLocal(dict)
    _stream_event_callback = _ContextLocal()
    # False delivers each trace to the callback once, whole.
    _stream_chunk_traces = _ContextLocal(lambda: True)
    # Delegate task events for the current run (a harness showing subagents).
    _delegation_event_callback = _ContextLocal()
    _stream_trace_events = _ContextLocal()
    _turn_had_side_effects = _ContextLocal(lambda: False)
    _turn_had_nondeterministic_tools = _ContextLocal(lambda: False)
    _turn_cache_domains = _ContextLocal(set)
    # This turn's entity_memory_upsert calls, so the background capture of
    # the user's message does not write the same facts again.
    _turn_entity_tool_writes = _ContextLocal(list)
    _cache_bypass_reason = _ContextLocal()
    # True in the copy of the context that background memory upkeep runs in:
    # what it records is written straight to the trace store, since the
    # turn's own trace has usually been saved by then.
    _in_upkeep = _ContextLocal()
    # Why the preflight skipped this turn's cache lookup (None: it didn't).
    _turn_cache_lookup_bypass = _ContextLocal()
    # Set when the turn's answer is a failure message (provider error,
    # exhausted loop); run/run_stream then neither cache nor record it.
    _interaction_error_code = _ContextLocal()
    # Sibling tool calls of the call being executed, recorded in an approval
    # checkpoint so a resume can answer every tool_call_id of the turn.
    _deferred_sibling_tool_calls = _ContextLocal(list)
    _activated_skill_ids = _ContextLocal(list)
    _approval_execution_active = _ContextLocal(lambda: False)
    _last_context_window_stats = _ContextLocal()
    _last_completion_decisions = _ContextLocal(list)
    # ``run(..., retrieval_policy=)`` for this call only; never saved.
    _retrieval_policy_override = _ContextLocal()
    # ``run(..., memory_capture=False)`` for this call only.
    _memory_capture_override = _ContextLocal()
    # How close this turn's request came to compact_at, for compacting the
    # thread in the background before the next turn needs it.
    _compaction_outlook = _ContextLocal()

    # Internet tools pause for this long after this many consecutive provider
    # failures (override per process with MEMORIZZ_INTERNET_ACCESS_COOLDOWN_SECONDS
    # or per agent via ``internet_access_cooldown_seconds``).
    INTERNET_ACCESS_FAILURE_THRESHOLD = 3
    INTERNET_ACCESS_COOLDOWN_SECONDS = 300.0
    _internet_access_clock = staticmethod(time.monotonic)
    # Bounded wait in close() for background conversation-embedding writes.
    embedding_backfill_close_timeout = 30.0
    # Bounded wait in close() for model-backed memory upkeep, and how long a
    # turn waits for its thread's background compaction before going ahead.
    memory_upkeep_close_timeout = 60.0
    background_compaction_wait_seconds = 120.0

    def __init__(
        self,
        model: Optional[Any] = None,
        llm_config: Optional[Dict[str, Any]] = None,
        tools: Optional[Union[List, Any]] = None,
        persona: Optional[Any] = None,
        instruction: Optional[str] = None,
        application_mode: Optional[str] = None,
        memory_types: Optional[List[Union[str, Any]]] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        memory_provider: Optional[Any] = None,
        memory_ids: Optional[Union[str, List[str]]] = None,
        agent_id: Optional[str] = None,
        tool_access: Optional[str] = DEFAULT_TOOL_ACCESS,
        delegates: Optional[List["MemAgent"]] = None,
        verbose: bool = None,
        embedding_provider: Optional[str] = None,
        embedding_config: Optional[Dict[str, Any]] = None,
        semantic_cache: bool = False,
        semantic_cache_config: Optional[Union[Any, Dict[str, Any]]] = None,
        context_window_tokens: Optional[int] = None,
        internet_access_provider: Optional["InternetAccessProvider"] = None,
        skills_marketplace_provider: Optional[Union[str, Dict[str, Any]]] = None,
        skills_marketplace_config: Optional[Dict[str, Any]] = None,
        sandbox_provider: Optional[
            Union[str, Dict[str, Any], "SandboxProvider"]
        ] = None,
        browser_control: Optional[
            Union[str, Dict[str, Any], "BrowserControlProvider"]
        ] = None,
        meta_harness: Optional[Any] = None,
        meta_harness_mode: Optional[str] = None,
        default_harness: str = "auto",
        harness_config: Optional[Dict[str, Any]] = None,
        skill_paths: Optional[List[str]] = None,
        mcp_servers: Optional[List[Dict[str, Any]]] = None,
        connectors: Optional[List[Union[str, Dict[str, Any]]]] = None,
        automations_enabled: bool = True,
        capability_requests: bool = True,
        default_timezone: Optional[str] = None,
        self_aware: bool = False,
        self_aware_config: Optional[Dict[str, Any]] = None,
        continual_learning: bool = False,
        continual_learning_config: Optional[Dict[str, Any]] = None,
        learning_control_plane: Optional[Union[bool, Dict[str, Any], Any]] = None,
        workflow_outcome_evaluator: Optional[Callable[[Any], Any]] = None,
        toolbox: Optional[Any] = None,
        skillbox: Optional[Any] = None,
        authored_skills: Optional[List[Any]] = None,
        skill_retrieval: bool = False,
        skill_retrieval_config: Optional[Dict[str, Any]] = None,
        tool_result_policy: Optional[Union[ToolResultPolicy, Dict[str, Any]]] = None,
        tool_cache: Optional[Union[bool, Dict[str, Any], "ToolCacheConfig"]] = None,
        context_policy: Optional[Union[ContextPolicy, Dict[str, Any]]] = None,
        completion_policy: Optional[
            Union[CompletionPolicy, Dict[str, Any], bool]
        ] = None,
        retrieval_policy: Optional[Union[Any, Dict[str, Any], str, bool]] = None,
        approval_store: Optional[ApprovalStore] = None,
        delegation: Optional[Dict[str, Any]] = None,
        semantic_layer: Optional[Any] = None,
        name: Optional[str] = None,
        application_id: Optional[str] = None,
        auto_register: bool = True,
        is_favorite: bool = False,
        streaming: bool = True,
        capture_context_snapshots: bool = False,
        capture_memory_history: bool = False,
        background_model: Optional[Any] = None,
        background_llm_config: Optional[Dict[str, Any]] = None,
        memory_consolidation: Optional[Union[bool, Dict[str, Any]]] = None,
        persona_learning: Optional[Union[bool, Dict[str, Any]]] = None,
        prospection: Any = False,
        proactive: Any = None,
        memory_routing: Optional[Union[bool, str, Dict[str, Any]]] = None,
        reranker: Any = None,
        entity_policy: Optional[Union[Dict[str, Any], Any]] = None,
        multi_tenant: bool = False,
        raise_errors: bool = False,
        decision_model: Any = None,
        memory_manager: Any = None,
        refine_cycle: Optional[bool] = None,
        refine_interval_hours: Optional[float] = None,
        voice: bool = False,
        voice_config: Optional[Union[str, Dict[str, Any], Any]] = None,
        observability: Optional[Union[bool, str, Dict[str, Any], Any]] = None,
        observability_provider: Optional[Union[str, Dict[str, Any], Any]] = None,
    ):
        """Initialize the MemAgent with configuration.

        ``refine_cycle=True`` runs memory upkeep (consolidation, skill promotion,
        persona learning, retention) as one ordered cycle (:meth:`refine`) in
        place of the separate per-turn counters, every
        ``refine_interval_hours`` (24) when an automation worker schedules it.

        ``voice=True`` gives the agent a voice (:meth:`speak`, :meth:`listen`,
        :meth:`run_voice`, :meth:`start_voice_session`) through LiveKit;
        ``voice_config`` names another provider (``"elevenlabs"``, ``"vapi"``,
        ``"openai"``) or tunes it, e.g. ``{"provider": "elevenlabs", "voice":
        "Rachel"}``. Credentials come from the environment, never from here.

        ``observability`` switches the agent's traces on or off: ``True`` (and
        the default, ``None``) records each turn in MemoRizz's own trace
        store, ``False`` records none. ``observability_provider`` also sends
        each turn to another service: ``"sentry"``, or a dict such as
        ``{"provider": "sentry", "org": "acme"}``; without one the traces
        stay in MemoRizz. The provider's key (``SENTRY_DSN``) comes from the
        environment, never from here. See :meth:`observability_status` and
        :meth:`observability_url`.
        """
        # Eager creation: no first-use race between concurrent runs.
        _ContextLocal.initialize(self)
        # One agent serving many users (a server's shared agent): every call
        # must name its memory, nothing falls back to memory_ids[0], and no
        # user's memory is registered on the agent. See _default_memory_id.
        self.multi_tenant = bool(multi_tenant)
        self.streaming = streaming
        # Voice: off unless asked for. The configuration is kept (and saved)
        # while voice is off, so switching it back on restores the same voice.
        from ..voice import VoiceConfig

        self.voice = bool(voice)
        self.voice_config: Optional[Dict[str, Any]] = (
            VoiceConfig.from_value(voice_config).to_dict()
            if voice_config is not None
            else None
        )
        self._voice_provider: Optional[Any] = None
        # Observability: whether turns are traced, and where the traces go
        # besides MemoRizz's own store (None: nowhere else).
        from ..observability.providers import observability_settings

        (
            self.observability,
            self.observability_config,
            self._observability_provider,
        ) = observability_settings(observability, observability_provider)
        # Tools lent by an environment the agent is in (name -> tool names);
        # see enter_environment. Never saved.
        self._environment_tools: Dict[str, List[str]] = {}
        self.capture_context_snapshots = capture_context_snapshots
        self.capture_memory_history = capture_memory_history
        self.environment_reports: Dict[str, Any] = {}
        self._last_close_report: Optional[Dict[str, Any]] = None
        self.meta_harness = None
        self.meta_harness_mode = (
            str(meta_harness_mode).strip().lower() if meta_harness_mode else None
        )
        if self.meta_harness_mode not in {None, "delegate", "runtime"}:
            raise ValueError("meta_harness_mode must be delegate, runtime, or None")
        self.default_harness = (
            str(default_harness or "auto").strip().lower().replace("_", "-")
        )
        self.harness_config = dict(harness_config or {})
        self._owns_meta_harness = False
        self._meta_harness_tools_registered = False
        # Store configuration
        self.name = name.strip() if isinstance(name, str) and name.strip() else None
        configured_application_id = application_id or os.getenv(
            "MEMORIZZ_APPLICATION_ID", ""
        )
        self.application_id = (
            configured_application_id.strip()
            if isinstance(configured_application_id, str)
            and configured_application_id.strip()
            else None
        )
        # Explicit IDs always win. For named/application-scoped agents, derive
        # a UUID5 so a process restart cannot fragment traces into a new agent.
        # Anonymous unnamed agents retain the historical random-ID behavior.
        if agent_id:
            self.agent_id = str(agent_id)
        elif self.name or self.application_id:
            identity = f"{self.application_id or 'default'}:{self.name or 'agent'}"
            self.agent_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"memorizz:{identity}"))
        else:
            self.agent_id = str(uuid.uuid4())
        self.auto_register = bool(auto_register)
        self._registration_lock = threading.Lock()
        self._registered_memory_ids: Set[str] = set()
        self._registration_attempted = False
        # True once this agent's record is known to be in its provider (it
        # was loaded from there or saved): registration then only patches
        # memory_ids instead of rewriting the whole record.
        self._agent_record_stored = False
        # Saved fields a save takes from the stored record, not from this
        # instance: run-only overrides (see persistence.keep_stored_fields).
        self._keep_stored_fields: Set[str] = set()
        self.is_favorite = bool(is_favorite)
        self.instruction = instruction or DEFAULT_INSTRUCTION
        self.max_steps = max_steps
        self.tool_access = str(tool_access or DEFAULT_TOOL_ACCESS).strip().lower()
        if self.tool_access not in {"private", "public", "global"}:
            raise ValueError("tool_access must be private, public, or global")
        # MemoRizz is memory-first by default. A bare MemAgent gets a durable,
        # zero-configuration filesystem provider; callers that intentionally
        # need a stateless agent can opt out explicitly with
        # ``memory_provider=False``. An explicit empty ``memory_types=[]`` is
        # stateless too (no turn is read or kept) while the provider still
        # holds the agent's own record and its traces.
        self.uses_default_memory_provider = memory_provider is None
        if memory_provider is None:
            from ..memory_provider import create_default_memory_provider

            memory_provider = create_default_memory_provider()
        elif memory_provider is False:
            memory_provider = None
            self.uses_default_memory_provider = False
        self.memory_provider = memory_provider
        if self.capture_memory_history and memory_provider:
            from ..memory_history import enable_memory_history

            enable_memory_history(memory_provider)
        self.memory_ids = (
            memory_ids
            if isinstance(memory_ids, list)
            else [memory_ids]
            if memory_ids
            else []
        )
        # Populated by MemAgent.load() / KnowledgeBase.attach_to_agent().
        # Initialized to [] here so `getattr(self, "knowledge_base_ids")`
        # always returns a real list rather than AttributeError.
        self.knowledge_base_ids: List[str] = []
        # Saved with the agent. Not applied yet: embeddings come from the
        # memory provider's own configuration.
        self.embedding_provider = (
            embedding_provider if isinstance(embedding_provider, str) else None
        )
        self.embedding_config = (
            dict(embedding_config) if isinstance(embedding_config, dict) else None
        )
        # WhatsApp channel settings (set in the UI), saved with the agent.
        self.whatsapp_enabled = False
        self.whatsapp_config: Optional[Dict[str, Any]] = None
        self.tools = tools if tools is not None else []
        self.toolbox = toolbox
        self.skillbox = skillbox
        self.authored_skills = list(authored_skills or [])
        # Authored skills a store refused before the agent's own record
        # existed (Oracle's skill rows point at it); written on the first save.
        self._pending_authored_skills: List[Any] = []
        self.skill_retrieval = bool(skill_retrieval)
        self.skill_retrieval_config = dict(skill_retrieval_config or {})
        self.context_policy = ContextPolicy.from_value(context_policy)
        self.completion_policy = CompletionPolicy.from_value(completion_policy)
        from ..retrieval import RetrievalPolicy

        self.retrieval_policy = RetrievalPolicy.from_value(retrieval_policy)
        self.tool_result_policy = ToolResultPolicy.from_value(tool_result_policy)
        # Reuse results of repeated calls to tools that are safe to reuse.
        self.tool_cache_config = ToolCacheConfig.from_value(tool_cache)
        self.tool_cache: Optional[ToolCache] = (
            ToolCache(self.tool_cache_config, agent_id=self.agent_id)
            if self.tool_cache_config
            else None
        )
        self.approval_store = approval_store
        self.delegation_config = normalize_delegation_config(delegation)
        self.delegates = list(delegates or [])
        self.semantic_layer = semantic_layer
        self._approval_execution_active = False
        # Rejected proposals already handed to the model (resume_rejection).
        self._rejections_delivered: Set[str] = set()
        self._turn_had_side_effects = False
        self._turn_had_nondeterministic_tools = False
        self._turn_cache_domains: Set[str] = set()
        self._cache_bypass_reason: Optional[str] = None
        self._last_completion_decisions = []
        self._last_retrieved_memories: List[Dict[str, Any]] = []
        self._last_retrieval_stats: Dict[str, Any] = {
            "duration_ms": 0.0,
            "candidate_count": 0,
            "selected_count": 0,
        }
        self._last_memory_context_evidence: Dict[str, Any] = {}
        self._last_memory_attribution_context = None
        self.skill_paths = self._normalize_skill_paths(skill_paths)
        self.skills: List[Dict[str, Any]] = []
        # MCP is a first-class client subsystem. It owns protocol negotiation,
        # encrypted credentials, OAuth, policies, and transport lifecycles;
        # only its secret-free public configuration is persisted on the agent.
        from ..mcp import MCPClientManager

        servers = list(mcp_servers or [])
        if connectors:
            # Connectors are services connected once for the account (UI's
            # Connectors page, `memorizz connectors add`); naming one switches
            # it on for this agent with the shared sign-in.
            from ..mcp import connectors as account_connectors

            servers = account_connectors.with_connectors(servers, connectors)
        self.mcp_manager = MCPClientManager(
            owner_id=self.agent_id,
            servers=servers,
        )
        self.mcp_servers = self.mcp_manager.server_dicts()
        self.automations_enabled = bool(automations_enabled)
        # request_capability and the prompt's note on what isn't set up:
        # a host with no way to connect anything turns them off.
        self.capability_requests = bool(capability_requests)
        # run() and run_stream() raise a failure instead of answering with
        # "I encountered an error: ..." (run(raise_errors=...) per call).
        self.raise_errors = bool(raise_errors)
        self.default_timezone = (
            default_timezone.strip()
            if isinstance(default_timezone, str) and default_timezone.strip()
            else None
        )
        self.self_aware = bool(self_aware)
        self.self_aware_config = (
            dict(self_aware_config) if isinstance(self_aware_config, dict) else None
        )
        self.continual_learning = bool(continual_learning) or (
            os.getenv("MEMORIZZ_CONTINUAL_LEARNING", "").strip().lower()
            in ("1", "true", "yes")
        )
        if self.continual_learning:
            self.skill_retrieval = True
        self.continual_learning_config = None
        if isinstance(continual_learning_config, dict):
            from ..long_term.procedural.skillbox import PromotionConfig

            validated_learning_config = PromotionConfig.from_dict(
                continual_learning_config
            )
            self.continual_learning_config = dict(continual_learning_config)
            # Keep persisted agent configs provider/JSON safe even when the
            # programmatic caller supplied SkillInjectionRole.DEVELOPER.
            self.continual_learning_config[
                "skill_injection_role"
            ] = validated_learning_config.skill_injection_role.value
            self.continual_learning_config[
                "require_shadow"
            ] = validated_learning_config.require_shadow
        from ..learning import LearningControlPlaneConfig

        self.learning_control_plane_config = LearningControlPlaneConfig.from_value(
            learning_control_plane, implied=self.continual_learning
        )
        self.learning_control_plane_enabled = bool(
            self.learning_control_plane_config.enabled
        )
        if workflow_outcome_evaluator is not None and not callable(
            workflow_outcome_evaluator
        ):
            raise TypeError("workflow_outcome_evaluator must be callable or None")
        # Runtime-only by design: application business rules are often closures
        # or service objects and cannot be serialized with the agent config.
        self.workflow_outcome_evaluator = workflow_outcome_evaluator

        (
            self.application_mode,
            self._application_mode_explicit,
        ) = self._resolve_application_mode(application_mode)

        # Store memory types for tracking which memory systems are active
        self.active_memory_types = self._initialize_memory_types(
            self.application_mode if self._application_mode_explicit else None,
            memory_types,
        )
        # Types a runtime rule turned on (continual learning, MCP below). They
        # are re-applied on every load, so saving leaves them out and the
        # stored configuration stays what the user chose.
        self._runtime_memory_types: Set[MemoryType] = set()

        # Continual learning cannot learn without workflow capture, and its
        # skills live in the SKILLBOX partition — force both on when the
        # feature is enabled.
        if self.continual_learning:
            if MemoryType.WORKFLOW_MEMORY not in self.active_memory_types:
                if memory_types is not None:
                    # Expected, not a fault: saving leaves runtime types out,
                    # so every reload of such an agent lands here.
                    logger.info(
                        "continual_learning=True but the configured "
                        "memory_types omit workflow_memory — enabling it; "
                        "the learning loop cannot observe runs without it."
                    )
                self.active_memory_types.append(MemoryType.WORKFLOW_MEMORY)
                self._runtime_memory_types.add(MemoryType.WORKFLOW_MEMORY)
            if MemoryType.SKILLBOX not in self.active_memory_types:
                self.active_memory_types.append(MemoryType.SKILLBOX)
                self._runtime_memory_types.add(MemoryType.SKILLBOX)

        # Initialize thread state tracking
        self._current_thread_id = None
        self._current_memory_id = None
        self._current_user_id: Optional[str] = None
        self._thread_ids_by_memory: Dict[str, str] = {}
        # Instance-wide memory -> thread fallback. The context-local map above
        # isolates concurrent runs, but a streamed run executes in a worker
        # context whose updates never reach the caller, so without this each
        # streamed turn started a new thread and loaded no history.
        self._last_thread_by_memory: Dict[str, str] = {}
        self._thread_map_lock = threading.Lock()

        # Initialize LLM. We stash any construction error on the instance
        # so the chat endpoints can surface the real cause (e.g. "model not
        # cached locally", "401 from HuggingFace") instead of the generic
        # "No LLM model configured" — which sends users on a wild goose
        # chase when in reality the model failed to load.
        self._background_model: Optional[Any] = None
        self.background_llm_config: Dict[str, Any] = {}
        self._background_model_error: Optional[str] = None
        self.model = model
        # Preserve the resolved LLM config dict so callers / status pages /
        # debug tooling can introspect ``agent.llm_config`` /
        # ``agent.llm_provider`` / ``agent.llm_model`` without having to
        # crack open the underlying model wrapper.
        self.llm_config: Dict[str, Any] = dict(llm_config) if llm_config else {}
        self._llm_init_error: Optional[str] = None
        if not model and llm_config:
            try:
                self.model = create_llm_provider(llm_config)
            except Exception as e:
                self._llm_init_error = f"{type(e).__name__}: {e}"
                logger.warning("Could not create LLM from config: %s", e)
        if background_model is not None or background_llm_config:
            self.with_background_model(
                background_model
                if background_model is not None
                else background_llm_config
            )

        self._context_window_tokens = self._initialize_context_window_tokens(
            context_window_tokens, llm_config
        )
        # Saved with the agent. The effective budget above also reflects the
        # model's limit, which must not become a pinned cap on reload.
        self._context_window_cap = (
            int(context_window_tokens)
            if type(context_window_tokens) is int and context_window_tokens > 0
            else None
        )
        self._last_context_window_stats: Optional[Dict[str, Any]] = None

        # Track entity memory state before manager initialization
        self._entity_memory_enabled = False
        self._entity_memory_tools_registered = False
        self._entity_memory_tool_names = (
            "entity_memory_lookup",
            "entity_memory_upsert",
        )
        self._internet_access_tools_registered = False
        self._internet_access_tool_names = ("internet_search", "open_web_page")
        self._persona_tools_registered = False
        self._skills_marketplace_tools_registered = False
        self._skills_marketplace_tool_names = (
            "skills_marketplace_search",
            "vercel_skills_search",
            "vercel_skill_fetch",
        )
        self._skills_marketplace_provider_name: Optional[str] = None
        self._skills_marketplace_config: Dict[str, Any] = {}
        self._context_tools_registered = False
        self._summary_registry: List[Dict[str, Any]] = []
        self._known_summary_ids: Set[str] = set()
        # Tool-schema size of the last request, for compaction estimates.
        self._last_tools_tokens = 0
        # Custom conversation names (memory_id -> title), saved with the agent.
        self.thread_titles: Dict[str, str] = {}
        # Conversation rows are written with embedding=None and backfilled by
        # a single background worker so the hot path never blocks on the
        # embedding API. Disable via MEMORIZZ_DISABLE_CONVERSATION_EMBEDDINGS.
        self._conversation_embedding_enabled = os.getenv(
            "MEMORIZZ_DISABLE_CONVERSATION_EMBEDDINGS", ""
        ).strip().lower() not in ("1", "true", "yes")
        # One background worker (embedding backfill, memory reinforcement,
        # importance re-rating). ``_embedding_backfill_executor`` points at it
        # only once a conversation embedding backfill was scheduled.
        self._background_worker: Optional[ThreadPoolExecutor] = None
        self._embedding_backfill_executor: Optional[ThreadPoolExecutor] = None
        self._embedding_backfill_futures: Set[Any] = set()
        self._embedding_backfill_lock = threading.Lock()
        # Generative-Agents reflection: importance accumulated per memory_id
        # since that conversation last reflected (see _note_importance_for_reflection).
        # Model-backed memory upkeep off the user's turn (reflection, thread
        # compaction, consolidation) shares one worker and schedule per agent
        # and provider; see _UpkeepState.
        from ..learning.consolidation import ConsolidationConfig

        self.memory_consolidation = ConsolidationConfig.from_value(memory_consolidation)
        if refine_cycle is not None or refine_interval_hours is not None:
            # Kept with the consolidation settings, which every provider
            # already stores, so the option needs no schema change.
            current = self.memory_consolidation.to_dict()
            if refine_cycle is not None:
                current["refine_cycle"] = bool(refine_cycle)
            if refine_interval_hours is not None:
                current["refine_interval_hours"] = refine_interval_hours
            self.memory_consolidation = ConsolidationConfig.from_value(current)
        from ..learning.persona_learning import PersonaLearningConfig

        self.persona_learning = PersonaLearningConfig.from_value(persona_learning)
        from ..prospection.policy import ProspectionPolicy

        # Background prospection loop (ProspectionPolicy). Off by default.
        # ``proactive`` is accepted as a backwards-compatible alias.
        _prospection_input = (
            prospection
            if prospection is not False
            else (proactive if proactive is not None else False)
        )
        self.prospection = ProspectionPolicy.from_value(_prospection_input)
        self._prospection_engine: Any = None
        from ..reranking import RerankerConfig
        from .memory_routing import MemoryRoutingConfig

        # Where the agent files what it remembers; off unless asked for.
        self.memory_routing = MemoryRoutingConfig.from_value(memory_routing)
        from .entity_policy import EntityPolicy

        # Which record entity facts about the user land on; see EntityPolicy.
        self.entity_policy = EntityPolicy.from_value(entity_policy)
        # The agent's own reranker; None follows the store's.
        self.reranker = RerankerConfig.from_value(reranker)
        from ..decision_models import DecisionModelConfig

        # The decision model features switched on with True ask (see
        # memorizz.decision_models); None: those features use "auto".
        self.decision_model = DecisionModelConfig.from_value(decision_model)
        self._deciders: Dict[Any, Any] = {}
        from ..memory_manager import MemoryManagerConfig

        # A small model that writes the memory operations after each turn
        # and in consolidation (see memorizz.memory_manager); None: the
        # background model extracts facts, as before. Kept as
        # ``manager_model``: ``self.memory_manager`` is the agent's own
        # conversation-memory manager.
        self.manager_model = MemoryManagerConfig.from_value(memory_manager)
        self._manager_problems: Dict[str, str] = {}
        self._retrieval_scoring_cache: Optional[Tuple[Any, RetrievalScoring]] = None
        self._internet_access_failure_count = 0
        self._internet_access_disabled_reason: Optional[str] = None
        # Monotonic deadline until which internet tools are paused (circuit
        # breaker); None when open. Per agent instance, never permanent.
        self._internet_access_disabled_until: Optional[float] = None
        self.internet_access_cooldown_seconds = self._configured_internet_cooldown()
        self._sandbox_tools_registered = False
        self._sandbox_tool_names = (
            "execute_code",
            "sandbox_write_file",
            "sandbox_read_file",
        )
        self._browser_control_tools_registered = False
        self._browser_control_tool_names = ("browser_control",)
        self.browser_control_config: Optional[Dict[str, Any]] = None
        if isinstance(browser_control, str):
            self.browser_control_config = {"provider": browser_control}
        elif isinstance(browser_control, dict):
            self.browser_control_config = dict(browser_control)
        elif browser_control is not None and hasattr(browser_control, "get_config"):
            try:
                self.browser_control_config = dict(browser_control.get_config())
            except Exception:
                self.browser_control_config = None
        self._browser_control_init_error: Optional[str] = None
        self._skill_tools_registered = False
        self._mcp_tools_registered = False
        # First-class MCP tools per server, as registered in the tool manager.
        self._mcp_server_tools: Dict[str, List[str]] = {}
        # Public tool name -> (server, MCP tool name) for first-class MCP tools.
        self._mcp_tool_targets: Dict[str, Tuple[str, str]] = {}
        # MCP tools are indexed in toolbox memory off the request path, one
        # sync at a time (see _index_mcp_tools).
        self._mcp_index_lock = threading.Lock()
        self._mcp_index_in_background = True
        self._self_aware_tools_registered = False
        self._self_aware_tool_names = (
            "self_aware_list_roots",
            "self_aware_list_files",
            "self_aware_read_file",
            "self_aware_search_files",
            "self_aware_write_file",
            "self_aware_delete_path",
            "self_aware_run_command",
        )
        self._stream_event_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self._stream_trace_events: Optional[List[Dict[str, Any]]] = None
        self._last_tool_outcomes: List[Dict[str, Any]] = []
        # Learned skills injected into the CURRENT turn's context — reset at
        # the top of every _build_context so attribution never leaks across
        # runs. Read by the workflow capture paths (skills_activated).
        self._activated_skill_ids: List[str] = []
        # Active skills that matched this turn and were withheld by the
        # holdout (skills_held_out on the run), and the last run stored.
        self._held_out_skill_ids: List[str] = []
        self._last_workflow_ref: Dict[str, Any] = {}

        # Initialize manager components
        self._initialize_managers(
            memory_provider=memory_provider,
            semantic_cache=semantic_cache,
            semantic_cache_config=semantic_cache_config,
            embedding_provider=embedding_provider,
            embedding_config=embedding_config,
            internet_access_provider=internet_access_provider,
            sandbox_provider=sandbox_provider,
            browser_control=browser_control,
            self_aware_config=self_aware_config,
        )
        if self.toolbox is not None:
            self.tool_manager.initialize_from_toolbox(self.toolbox)
            self._show_learned_tool_notes()
        self._watch_supersessions()
        self.semantic_tool_router = SemanticToolRouter(
            self.tool_manager,
            toolbox=self.toolbox or self._toolbox_search(),
            agent_id=self.agent_id,
            top_k=self.context_policy.tool_top_k,
            enabled=self.context_policy.progressive_tool_disclosure,
            always_visible={
                "retrieve_tool_log_entry",
                "expand_summary",
                "list_mcp_servers",
                "mcp_list_tools",
                "mcp_call_tool",
                "send_page_snapshot",
                "semantic_list_models",
                "list_agent_harnesses",
                "run_harness_task",
                "get_harness_run",
                "request_capability",
                "start_timer",
                *self.context_policy.always_visible_tools,
            },
            max_invocations_per_turn=self.context_policy.max_tool_invocations_per_turn,
            max_attempts_per_call=self.context_policy.max_tool_attempts_per_call,
            sticky_limit=self.context_policy.sticky_tool_limit,
            stable_under_tokens=self.context_policy.stable_tool_list_tokens,
            min_similarity=self.context_policy.tool_min_similarity,
            selector=self._tool_selector(),
            selection_margin=self.context_policy.tool_selection_margin,
        )
        self._register_context_monitor_tools()
        self._register_knowledge_base_tools()
        self._register_semantic_layer_tools()
        self._register_memory_routing_tools()

        provider_to_attach = internet_access_provider
        if (
            not provider_to_attach
            and self.application_mode == ApplicationMode.DEEP_RESEARCH
        ):
            try:
                provider_to_attach = get_default_internet_access_provider()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Failed to initialize default internet provider: %s", exc
                )
                provider_to_attach = None

        if provider_to_attach:
            try:
                self.with_internet_access_provider(provider_to_attach)
            except Exception as exc:
                logger.warning("Internet access provider failed to initialize: %s", exc)

        skills_provider_to_attach = skills_marketplace_provider
        skills_provider_config = (
            dict(skills_marketplace_config)
            if isinstance(skills_marketplace_config, dict)
            else None
        )
        if not skills_provider_to_attach:
            default_skills_provider = (
                os.getenv("MEMORIZZ_DEFAULT_SKILLS_MARKETPLACE_PROVIDER", "")
                .strip()
                .lower()
            )
            if default_skills_provider:
                skills_provider_to_attach = default_skills_provider
        if skills_provider_to_attach:
            try:
                self.with_skills_marketplace_provider(
                    skills_provider_to_attach,
                    config=skills_provider_config,
                )
            except Exception as exc:
                logger.warning(
                    "Skills marketplace provider failed to initialize: %s", exc
                )

        # Enable entity memory automatically if configured via application mode
        if MemoryType.ENTITY_MEMORY in self.active_memory_types:
            try:
                self.with_entity_memory(True)
            except Exception as exc:
                logger.warning("Entity memory failed to initialize: %s", exc)

        # Initialize tools if provided
        if tools:
            try:
                self._initialize_tools(tools)
            except Exception as exc:
                logger.warning("Tool initialization failed: %s", exc)

        # Initialize persona if provided
        if persona:
            try:
                self.persona_manager.set_persona(persona, self.agent_id, save=False)
            except Exception as exc:
                logger.warning("Persona initialization failed: %s", exc)

        # Register persona evolution tools (update_persona, read_persona) once a
        # persona is attached. The registration is idempotent and safe to call
        # again via set_persona().
        try:
            self._register_persona_tools()
        except Exception as exc:
            logger.warning("Persona tools registration failed: %s", exc)

        self.skills = self._load_skills()
        # Learned (skillbox) skills surface through the same list_skills /
        # read_skill tools, so registration is also needed when continual
        # learning is on even with no file-based skills configured.
        if self.skills or self.skillbox:
            try:
                self._register_skill_tools()
            except Exception as exc:
                logger.warning("Skill tools registration failed: %s", exc)

        if self.mcp_servers:
            try:
                self._register_mcp_tools()
            except Exception as exc:
                logger.warning("MCP tools registration failed: %s", exc)

        # Configure self-awareness after base tools/managers are initialized.
        try:
            self.with_self_aware(self.self_aware, config=self.self_aware_config)
        except Exception as exc:
            logger.warning("Self-awareness initialization failed: %s", exc)

        if meta_harness:
            try:
                if hasattr(meta_harness, "run") and hasattr(
                    meta_harness, "list_harnesses"
                ):
                    self.meta_harness = meta_harness
                else:
                    from ..metaharness import MetaHarness

                    self.meta_harness = MetaHarness.from_env(
                        memory_provider=self.memory_provider,
                        agent=self,
                        approval_store=self.approval_store,
                    )
                    self._owns_meta_harness = True
                if self.meta_harness_mode is None:
                    self.meta_harness_mode = "delegate"
                if self.meta_harness_mode == "delegate":
                    self._register_meta_harness_tools()
            except Exception as exc:
                logger.warning("Meta-harness initialization failed: %s", exc)
                raise

        try:
            self._register_capability_tools()
        except Exception as exc:
            logger.warning("Capability request tool registration failed: %s", exc)

        # Saved tools come back as metadata only. Every tool live code owns
        # has registered by now; whatever is still unbound (a built-in that
        # is off, a function only another process had) cannot run.
        unbound = self.tool_manager.remove_unbound_tools()
        if unbound:
            logger.info(
                "MemAgent %s dropped saved tools with no function: %s",
                self.agent_id,
                ", ".join(sorted(unbound)),
            )

        overview = self.describe_memory()
        logger.info(
            "MemAgent %s remembers %s; entity facts %s; memory tools: %s",
            self.agent_id,
            ", ".join(overview["memory_types"]) or "nothing",
            (
                "on, "
                + {
                    "memory": "shared across threads",
                    "thread": "kept per thread",
                    "disabled": "not recalled automatically",
                }[self.retrieval_policy.entity_scope]
                if overview["entity_memory"]
                else "off"
            ),
            ", ".join(overview["memory_tools"]) or "none",
        )

    @property
    def model(self) -> Any:
        """The agent's LLM provider."""
        return self.__dict__.get("_model")

    @model.setter
    def model(self, value: Any) -> None:
        self.__dict__["_model"] = value
        # Memory upkeep follows a swapped model unless it has its own.
        self._sync_background_model()

    @property
    def background_model(self) -> Any:
        """The model memory upkeep runs on: summaries, compaction,
        reflection, importance ratings, skill distillation and consolidation.
        The agent's own model unless :meth:`with_background_model` set one."""
        return self.__dict__.get("_background_model") or self.model

    def with_model_routing(self, routing: Any = None):
        """Say which providers may answer for this agent's model, and which
        models to fall back to.

        For an agent whose model is on a gateway (``OpenRouter``). Pass a
        :class:`~memorizz.llms.ModelRouting`, the same settings as a dict, or
        ``None`` to go back to the gateway's defaults. The rules are saved
        with the agent. Returns the agent, for chaining.
        """
        apply = getattr(self.model, "with_routing", None)
        if not callable(apply):
            name = type(self.model).__name__ if self.model is not None else "none"
            raise ValueError(
                "Routing needs a model on a gateway, such as OpenRouter; "
                f"this agent's model is {name}"
            )
        apply(routing)
        pinned = getattr(self, "_pinned_llm_config", None)
        if isinstance(pinned, dict):
            # A pinned config is what gets saved, so it carries the rules too.
            rules = self.get_model_routing()
            if rules:
                pinned["routing"] = rules
            else:
                pinned.pop("routing", None)
        return self

    def get_model_routing(self) -> Dict[str, Any]:
        """The routing rules in force, as a dict; empty when there are none."""
        routing = getattr(self.model, "routing", None)
        to_dict = getattr(routing, "to_dict", None)
        return to_dict() if callable(to_dict) else {}

    def with_background_model(self, model: Any = None):
        """Run memory upkeep on a second, usually cheaper, model.

        Pass an ``llm_config`` dict (saved with the agent, secrets left out),
        a model instance from ``create_llm_provider``, or ``None`` to go back
        to the agent's own model. The user's turns keep the agent's model.
        Returns the agent, for chaining.
        """
        self._background_model_error = None
        if model is None:
            self._background_model = None
            self.background_llm_config = {}
        elif isinstance(model, dict):
            config = dict(model)
            try:
                self._background_model = create_llm_provider(config)
            except Exception as exc:
                self._background_model = None
                self._background_model_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Could not create the background model; memory upkeep "
                    "uses the agent's model: %s",
                    exc,
                )
            self.background_llm_config = config
        else:
            self._background_model = model
            get_config = getattr(model, "get_config", None)
            config = get_config() if callable(get_config) else None
            self.background_llm_config = (
                dict(config) if isinstance(config, dict) else {}
            )
        self._sync_background_model()
        return self

    def _sync_background_model(self) -> None:
        manager = self.__dict__.get("continual_learning_manager")
        if manager is not None:
            manager.set_llm_provider(self.background_model)

    @property
    def llm_provider(self) -> Optional[str]:
        """The configured LLM provider name (``"openai"``, ``"anthropic"``, …).

        Read from the resolved ``llm_config`` dict. Returns ``None`` when
        the agent was constructed with a pre-built ``model=`` instance
        rather than a config dict.
        """
        return self.llm_config.get("provider") if self.llm_config else None

    def validate_configuration(self) -> Dict[str, Any]:
        """Validate configured optional subsystems and return a stable report."""
        errors: List[str] = []
        if self.max_steps < 1:
            errors.append("max_steps must be at least 1")
        if self.sandbox_manager and self.sandbox_manager.provider:
            issue = self.sandbox_manager.provider.validate_configuration()
            if issue:
                errors.append(issue)
        if self.browser_control_manager and self.browser_control_manager.provider:
            issue = self.browser_control_manager.provider.validate_configuration()
            if issue:
                errors.append(issue)
        elif self.browser_control_config and self._browser_control_init_error:
            errors.append(self._browser_control_init_error)
        if self.approval_store is not None and not isinstance(
            self.approval_store, ApprovalStore
        ):
            errors.append("approval_store does not implement ApprovalStore")
        if self.delegates and not self.memory_provider:
            errors.append("delegation requires a shared memory provider")
        if self.meta_harness_mode and self.meta_harness is None:
            errors.append("meta_harness_mode requires a configured meta-harness")
        if self.meta_harness is not None and self.default_harness != "auto":
            normalized_harness = {
                "claude": "claude-code",
                "claudecode": "claude-code",
                "open-hands": "openhands",
                "native": "memagent",
                "memorizz": "memagent",
            }.get(self.default_harness, self.default_harness)
            adapters = getattr(self.meta_harness, "adapters", {})
            if normalized_harness not in adapters:
                errors.append(
                    f"default harness {self.default_harness!r} is not registered"
                )
            elif normalized_harness == "memagent":
                try:
                    capability = self.meta_harness.probe(normalized_harness)
                    if (
                        str((capability.get("metadata") or {}).get("agent_id") or "")
                        == self.agent_id
                    ):
                        errors.append(
                            "a MemAgent cannot use itself as its default native harness"
                        )
                except Exception as exc:
                    errors.append(f"default harness validation failed: {exc}")
        report = {"ok": not errors, "errors": errors, "agent_id": self.agent_id}
        if errors:
            raise ValueError("; ".join(errors))
        return report

    def capability_report(self, *, preflight: bool = False) -> Dict[str, Any]:
        """Return package and configured-agent feature/provider states."""
        from ..capabilities import capabilities

        provider = self.memory_provider
        report = capabilities()
        report["agent"] = {
            "agent_id": self.agent_id,
            "llm_provider": self.llm_provider
            or (type(self.model).__name__ if self.model is not None else None),
            "llm_model": self.llm_model or getattr(self.model, "model", None),
            "memory_provider": type(provider).__name__ if provider else None,
            "sandbox_provider": (
                type(self.sandbox_manager.provider).__name__
                if self.sandbox_manager and self.sandbox_manager.provider
                else None
            ),
            "browser_control_provider": (
                type(self.browser_control_manager.provider).__name__
                if self.browser_control_manager
                and self.browser_control_manager.provider
                else None
            ),
            "browser_control_configured": bool(self.browser_control_config),
            "browser_control_error": self._browser_control_init_error,
            "mcp_servers": self.mcp_manager.connection_status(),
            "semantic_cache": self.semantic_cache_stats(),
            "tool_cache": self.tool_cache_stats(),
            "progressive_tool_disclosure": self.semantic_tool_router.enabled,
            "visible_tool_limit": (
                self.semantic_tool_router.top_k
                + len(self.semantic_tool_router.always_visible)
                + 2  # stable discovery and invocation meta-tools
                if self.semantic_tool_router.enabled
                else len(self.tool_manager.list_tools())
            ),
            "registered_tool_count": len(self.tool_manager.list_tools()),
            "skill_retrieval": bool(self.skill_retrieval),
            "continual_learning": bool(self.continual_learning),
            "learning_control_plane": {
                "enabled": self.learning_control_plane is not None,
                "configured": self.learning_control_plane_enabled,
                "evidence_token_budget": (
                    self.learning_control_plane_config.evidence_token_budget
                ),
                "compiler_enabled": self.learning_control_plane_config.compiler_enabled,
                "forgetting_enabled": self.learning_control_plane_config.forgetting_enabled,
            },
            "delegates": [item.agent_id for item in self.delegates],
            "delegation": {
                "enabled": bool(
                    self.delegates and self.delegation_config.get("enabled", True)
                ),
                "mode": self.delegation_config.get("mode"),
                "consolidation_strategy": self.delegation_config.get(
                    "consolidation_strategy", "model"
                ),
                "evidence_context": self.delegation_config.get(
                    "evidence_context", True
                ),
                "verified_read_only_cache_policy": True,
            },
            "durable_approval_store": (
                type(self.approval_store).__name__
                if self.approval_store is not None
                else "SQLiteApprovalStore (lazy)"
            ),
            "semantic_layer": self.semantic_layer is not None,
            "meta_harness": {
                "enabled": self.meta_harness is not None,
                "mode": self.meta_harness_mode,
                "default_harness": self.default_harness,
                "harnesses": (
                    self.meta_harness.list_harnesses()
                    if self.meta_harness is not None
                    else []
                ),
            },
        }
        if (
            preflight
            and provider is not None
            and callable(getattr(provider, "preflight", None))
        ):
            report["agent"]["provider_preflight"] = provider.preflight()
        return report

    def observability_summary(
        self,
        memory_id: str,
        user_id: Optional[str],
        *,
        thread_id: Optional[str] = None,
        limit: int = 1000,
    ) -> Dict[str, Any]:
        """Return tenant-scoped operational counts without exposing row bodies."""
        if not self.memory_provider:
            raise ValueError("observability_summary requires a memory provider")
        resolved_memory_id = str(memory_id or "").strip()
        if not resolved_memory_id:
            raise ValueError("memory_id is required")
        bounded_limit = max(1, min(int(limit), 10_000))

        def _timestamp(value: Any) -> Optional[float]:
            if value is None:
                return None
            if hasattr(value, "timestamp"):
                try:
                    return float(value.timestamp())
                except Exception:
                    return None
            try:
                return float(value)
            except (TypeError, ValueError):
                try:
                    return datetime.fromisoformat(
                        str(value).replace("Z", "+00:00")
                    ).timestamp()
                except (TypeError, ValueError):
                    return None

        def _in_scope(row: Dict[str, Any], *, include_thread: bool = False) -> bool:
            if row.get("memory_id") != resolved_memory_id:
                return False
            if row.get("user_id") != user_id:
                return False
            row_agent = row.get("agent_id")
            if row_agent is not None and str(row_agent) != str(self.agent_id):
                return False
            if include_thread and thread_id is not None:
                row_thread = row.get("thread_id") or row.get("conversation_id") or ""
                if str(row_thread) != str(thread_id):
                    return False
            return True

        retrieve = (
            self.memory_provider.retrieve_conversation_history_ordered_by_timestamp
        )
        conversation_kwargs: Dict[str, Any] = {
            "memory_id": resolved_memory_id,
            "limit": bounded_limit,
        }
        try:
            parameters = inspect.signature(retrieve).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "include_embedding" in parameters:
            conversation_kwargs["include_embedding"] = False
        if "user_id" in parameters:
            conversation_kwargs["user_id"] = user_id
        if thread_id is not None and "thread_id" in parameters:
            conversation_kwargs["thread_id"] = thread_id
        conversation_rows = [
            row
            for row in (retrieve(**conversation_kwargs) or [])
            if isinstance(row, dict) and _in_scope(row, include_thread=True)
        ][:bounded_limit]

        role_counts: Dict[str, int] = {}
        trace_bundle_count = 0
        trace_event_count = 0
        timestamps: List[float] = []
        for row in conversation_rows:
            role = str(row.get("role") or "unknown").lower()
            role_counts[role] = role_counts.get(role, 0) + 1
            timestamp = _timestamp(row.get("timestamp") or row.get("created_at"))
            if timestamp is not None:
                timestamps.append(timestamp)
            if is_trace_bundle_entry(row):
                trace_bundle_count += 1
                try:
                    payload = json.loads(str(row.get("content") or "{}"))
                    trace_event_count += len(payload.get("events") or [])
                except (TypeError, ValueError):
                    pass

        manager = self.memory_manager or MemoryManager(self.memory_provider)
        tool_logs = [
            row
            for row in manager.list_tool_logs(
                resolved_memory_id,
                limit=bounded_limit,
                user_id=user_id,
                thread_id=thread_id,
            )
            if _in_scope(row, include_thread=True)
        ]

        def _scoped_rows(memory_type: MemoryType) -> List[Dict[str, Any]]:
            list_all = self.memory_provider.list_all
            try:
                rows = list_all(memory_type, user_id=user_id) or []
            except TypeError:
                rows = list_all(memory_type) or []
            return [row for row in rows if isinstance(row, dict) and _in_scope(row)][
                :bounded_limit
            ]

        workflows = _scoped_rows(MemoryType.WORKFLOW_MEMORY)
        summaries = _scoped_rows(MemoryType.SUMMARIES)

        approval_counts: Dict[str, int] = {}
        if self.approval_store is not None:
            for proposal in self.approval_store.list(owner_id=self.agent_id, limit=500):
                checkpoint = proposal.checkpoint or {}
                if checkpoint.get("memory_id") != resolved_memory_id:
                    continue
                if checkpoint.get("user_id") != user_id:
                    continue
                if thread_id is not None and str(
                    checkpoint.get("thread_id") or ""
                ) != str(thread_id):
                    continue
                status = proposal.status.value
                approval_counts[status] = approval_counts.get(status, 0) + 1

        workflow_outcomes: Dict[str, int] = {}
        for workflow in workflows:
            outcome = str(
                workflow.get("outcome") or workflow.get("status") or "unknown"
            )
            workflow_outcomes[outcome] = workflow_outcomes.get(outcome, 0) + 1
        tool_failures = sum(
            1
            for row in tool_logs
            if row.get("success") is False or bool(row.get("error"))
        )
        tool_outcomes: Dict[str, int] = {}
        for row in tool_logs:
            outcome = str(
                row.get("outcome")
                or ("success" if row.get("success") is not False else "error")
            ).lower()
            tool_outcomes[outcome] = tool_outcomes.get(outcome, 0) + 1

        return {
            "agent_id": self.agent_id,
            "memory_id": resolved_memory_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "conversation": {
                "row_count": len(conversation_rows),
                "message_count": len(conversation_rows) - trace_bundle_count,
                "role_counts": role_counts,
                "thread_count": len(
                    {
                        str(row.get("thread_id") or row.get("conversation_id") or "")
                        for row in conversation_rows
                    }
                ),
                "summarized_count": sum(
                    1 for row in conversation_rows if row.get("summary_id")
                ),
                "trace_bundle_count": trace_bundle_count,
                "trace_event_count": trace_event_count,
                "first_timestamp": min(timestamps) if timestamps else None,
                "last_timestamp": max(timestamps) if timestamps else None,
            },
            "tool_logs": {
                "count": len(tool_logs),
                "failure_count": tool_failures,
                "success_count": len(tool_logs) - tool_failures,
                "outcomes": tool_outcomes,
            },
            "workflows": {
                "count": len(workflows),
                "outcomes": workflow_outcomes,
            },
            "summaries": {"count": len(summaries)},
            "approvals": {
                "count": sum(approval_counts.values()),
                "statuses": approval_counts,
            },
            "semantic_cache": self.semantic_cache_stats(),
            "tool_cache": self.tool_cache_stats(),
            "context_window": self.get_context_window_stats(),
            "truncated": any(
                len(rows) >= bounded_limit
                for rows in (conversation_rows, tool_logs, workflows, summaries)
            ),
        }

    def learning_report(
        self,
        *,
        memory_id: Optional[str] = None,
        user_id: Any = ...,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return control-plane events, artifacts and latest decisions."""
        if self.learning_control_plane is None:
            return {
                "enabled": False,
                "agent_id": self.agent_id,
                "configured": self.learning_control_plane_enabled,
            }
        return self.learning_control_plane.report(
            memory_id=memory_id, user_id=user_id, thread_id=thread_id
        )

    def explain_memory_decision(
        self, *, include_content: bool = False
    ) -> Dict[str, Any]:
        """Explain why the last EvidencePack selected or rejected memories."""
        if self.learning_control_plane is None:
            return {"available": False, "reason": "learning control plane disabled"}
        return self.learning_control_plane.explain_last_retrieval(
            include_content=include_content
        )

    def compile_memory(
        self,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        mode: str = "fast",
    ) -> Dict[str, Any]:
        """Synchronously compile pending learning events into retrieval artifacts."""
        if self.learning_control_plane is None:
            raise ValueError("learning control plane is disabled")
        return self.learning_control_plane.compile(
            memory_id=memory_id,
            user_id=user_id,
            thread_id=thread_id,
            mode=mode,
        ).to_dict()

    def plan_forgetting(
        self,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        max_candidates: int = 500,
    ):
        """Create a dry-run, reversible forgetting plan."""
        if self.learning_control_plane is None:
            raise ValueError("learning control plane is disabled")
        return self.learning_control_plane.plan_forgetting(
            memory_id=memory_id,
            user_id=user_id,
            thread_id=thread_id,
            max_candidates=max_candidates,
        )

    def apply_forgetting(
        self,
        report,
        *,
        approved_by: str,
        reason: Optional[str] = None,
        memory_id: Optional[str] = None,
        user_id: Any = ...,
        thread_id: Optional[str] = None,
    ):
        """Apply a dry-run forgetting plan with an auditable operator identity."""
        if self.learning_control_plane is None:
            raise ValueError("learning control plane is disabled")
        resolved_user_id = self._current_user_id if user_id is ... else user_id
        return self.learning_control_plane.apply_forgetting(
            report,
            approved_by=approved_by,
            reason=reason,
            scope={
                "memory_id": MemAgent._host_memory_id(self, memory_id, fallback=False),
                "user_id": resolved_user_id,
                "thread_id": thread_id or self._current_thread_id,
            },
        )

    def get_forgetting_plan(
        self,
        plan_id: str,
        *,
        memory_id: Optional[str] = None,
        user_id: Any = ...,
        thread_id: Optional[str] = None,
    ):
        """Load a durable forgetting plan for approval after a restart."""
        if self.learning_control_plane is None:
            raise ValueError("learning control plane is disabled")
        return self.learning_control_plane.get_forgetting_plan(
            plan_id,
            memory_id=memory_id,
            user_id=user_id,
            thread_id=thread_id,
        )

    @property
    def llm_model(self) -> Optional[str]:
        """The configured LLM model name (e.g. ``"gpt-5-mini"``).

        Read from the resolved ``llm_config`` dict. Returns ``None`` when
        the agent was constructed with a pre-built ``model=`` instance.
        """
        return self.llm_config.get("model") if self.llm_config else None

    def _resolve_application_mode(
        self, application_mode: Optional[Union[str, ApplicationMode]]
    ) -> Tuple[ApplicationMode, bool]:
        """Resolve and validate application mode, returning (mode, was_explicit)."""
        if application_mode is not None:
            try:
                mode = ApplicationModeConfig.validate_mode(application_mode)
                return mode, True
            except ValueError:
                logger.warning(f"Invalid application mode: {application_mode}")
        return ApplicationMode.DEFAULT, False

    def _initialize_memory_types(self, application_mode, memory_types):
        """Initialize active memory types based on application mode or explicit memory_types."""
        # An explicitly empty list is a stateless agent: see ``_memoryless``.
        self._no_memory_types = (
            isinstance(memory_types, (list, tuple, set)) and not memory_types
        )
        # If explicit memory_types provided, use them when they are list-like.
        if memory_types is not None:
            raw_values: Optional[List[Any]] = None
            if isinstance(memory_types, str):
                raw_values = [memory_types]
            elif isinstance(memory_types, (list, tuple, set)):
                raw_values = list(memory_types)
            else:
                logger.warning(
                    "Ignoring unsupported memory_types payload type: %s",
                    type(memory_types).__name__,
                )

            # An explicitly empty collection means that the caller wants a
            # stateless agent.  Falling through to the defaults here used to
            # re-enable conversation, workflow, and summary memory, which was
            # both surprising and capable of triggering persistence attempts
            # when no provider was configured.
            if raw_values == []:
                return []

            if raw_values:
                # Convert string memory types to MemoryType enums if needed.
                result = []
                for mt in raw_values:
                    if isinstance(mt, str):
                        try:
                            result.append(MemoryType[mt.upper()])
                        except KeyError:
                            logger.warning(f"Unknown memory type: {mt}")
                    else:
                        result.append(mt)
                if result:
                    return result

        if application_mode:
            try:
                mode = (
                    application_mode
                    if isinstance(application_mode, ApplicationMode)
                    else ApplicationModeConfig.validate_mode(application_mode)
                )
                # A copy: the agent edits its own list (entity memory,
                # continual learning), never the mode's shared defaults.
                return list(ApplicationModeConfig.get_memory_types(mode))
            except ValueError:
                logger.warning(f"Invalid application mode: {application_mode}")

        # Otherwise, derive from application_mode or use defaults.
        # Default includes summaries so agents can auto-compress long conversations.
        return [
            MemoryType.CONVERSATION_MEMORY,
            MemoryType.WORKFLOW_MEMORY,
            MemoryType.SUMMARIES,
        ]

    def _initialize_managers(
        self,
        memory_provider=None,
        semantic_cache=False,
        semantic_cache_config=None,
        embedding_provider=None,
        embedding_config=None,
        internet_access_provider=None,
        sandbox_provider=None,
        browser_control=None,
        self_aware_config=None,
    ):
        """Initialize all manager components."""
        # Memory Manager
        if memory_provider:
            self.memory_manager = MemoryManager(memory_provider)
        else:
            self.memory_manager = None
            logger.warning("No memory provider - memory functionality disabled")

        # Entity Memory Manager
        if memory_provider:
            self.entity_memory_manager = EntityMemoryManager(memory_provider)
        else:
            self.entity_memory_manager = None

        # Tool Manager
        self.tool_manager = ToolManager(memory_provider)

        # Automation Manager (durable scheduling + run history) when supported by provider.
        self.automation_manager = AutomationManager(
            memory_provider,
            enabled=bool(getattr(self, "automations_enabled", True)),
        )
        if self.automation_manager and self.automation_manager.is_enabled():
            try:
                self.automation_manager.register_tools(
                    self.tool_manager,
                    agent_id=self.agent_id,
                    default_timezone=getattr(self, "default_timezone", None),
                    # Timers belong to the person at this machine.
                    timers=not self.multi_tenant,
                )
            except Exception as exc:
                logger.warning("Failed to register automation tools: %s", exc)

        # Cache Manager
        self.cache_manager = CacheManager(
            enabled=semantic_cache,
            config=semantic_cache_config,
            agent_id=self.agent_id,
            memory_id=self._default_memory_id(),
            memory_provider=memory_provider,  # ✅ Pass memory provider for persistence
        )

        # Persona Manager
        self.persona_manager = PersonaManager(memory_provider)

        # Internet Access Manager
        self.internet_access_manager = InternetAccessManager(internet_access_provider)

        # Sandbox Manager
        if sandbox_provider:
            try:
                self.sandbox_manager = SandboxManager.from_config(sandbox_provider)
                self._register_sandbox_tools()
            except Exception as exc:
                logger.warning("Sandbox provider failed to initialize: %s", exc)
                self.sandbox_manager = None
        else:
            self.sandbox_manager = None

        # Browser Control Manager. Its single model-facing tool is explicitly
        # side-effecting and therefore always enters the durable approval path.
        if browser_control:
            try:
                self.browser_control_manager = BrowserControlManager.from_config(
                    browser_control
                )
                self.browser_control_config = (
                    self.browser_control_manager.get_provider_config()
                )
                self._browser_control_init_error = None
                self._register_browser_control_tools()
            except Exception as exc:
                logger.warning("Browser-control provider failed to initialize: %s", exc)
                self.browser_control_manager = None
                self._browser_control_init_error = str(exc)
        else:
            self.browser_control_manager = None

        # Self-awareness manager (host codebase awareness and guarded file/CLI ops)
        self.self_awareness_manager = SelfAwarenessManager(config=self_aware_config)
        self.self_aware_config = self.self_awareness_manager.get_config()

        # Continual learning manager (workflow → skill promotion loop).
        # Only constructed when the feature flag is on AND a provider
        # exists — the loop is inert without a place to store skills.
        self.continual_learning_manager = None
        if self.continual_learning:
            if memory_provider:
                try:
                    from .managers.continual_learning_manager import (
                        ContinualLearningManager,
                    )

                    self.continual_learning_manager = ContinualLearningManager(
                        memory_provider=memory_provider,
                        llm_provider=self.background_model,
                        agent_id=self.agent_id,
                        config=self.continual_learning_config,
                        tool_manager=self.tool_manager,
                    )
                except Exception as exc:
                    logger.warning("Continual learning failed to initialize: %s", exc)
            else:
                logger.warning(
                    "continual_learning=True requires a memory provider — "
                    "feature disabled for this agent."
                )

        if self.continual_learning_manager is not None:
            self.skillbox = self.continual_learning_manager.skillbox
        elif (
            self.skillbox is None
            and (self.skill_retrieval or self.authored_skills)
            and memory_provider
        ):
            from ..long_term.procedural.skillbox import Skillbox

            self.skillbox = Skillbox(
                memory_provider=memory_provider,
                llm_provider=self.background_model,
                agent_id=self.agent_id,
            )
        if self.authored_skills:
            self._persist_authored_skills()

        # A thin event/evidence layer over the existing provider,
        # observability store, and workflow-to-skill loop.
        self.learning_control_plane = None
        if self.learning_control_plane_enabled:
            if not memory_provider:
                logger.warning(
                    "learning_control_plane is enabled but no memory provider is "
                    "available; the control plane is disabled"
                )
            else:
                try:
                    from ..learning import LearningControlPlane

                    self.learning_control_plane = LearningControlPlane(
                        memory_provider,
                        agent_id=self.agent_id,
                        config=self.learning_control_plane_config,
                    )
                    if self.continual_learning_manager is not None:
                        self.continual_learning_manager.control_plane = (
                            self.learning_control_plane
                        )
                except Exception as exc:
                    if not self.learning_control_plane_config.fail_open:
                        raise
                    logger.warning(
                        "Learning control plane failed to initialize: %s", exc
                    )

    def _initialize_context_window_tokens(
        self, explicit_value: Optional[int], llm_config: Optional[Dict[str, Any]]
    ) -> Optional[int]:
        """Configure the context window token budget from overrides/config/provider."""
        configured = (
            int(explicit_value)
            if type(explicit_value) is int and explicit_value > 0
            else self._extract_context_window_from_config(llm_config)
        )
        provider_limit = self._get_model_context_window()
        limits = [
            value
            for value in (configured, provider_limit)
            if type(value) is int and value > 0
        ]
        return min(limits) if limits else None

    def _get_tool_iteration_limit(self) -> int:
        """Return the max tool-calling iterations allowed in one run loop."""
        try:
            configured_limit = int(self.max_steps)
        except (TypeError, ValueError):
            configured_limit = DEFAULT_MAX_STEPS
        if configured_limit == CONTINUOUS_MAX_STEPS:
            return 10_000_000  # Effectively unlimited
        if configured_limit < 1:
            return 1
        return min(configured_limit, 1000)

    def _extract_context_window_from_config(
        self, llm_config: Optional[Dict[str, Any]]
    ) -> Optional[int]:
        if not llm_config:
            return None
        for key in ("context_window_tokens", "max_context_tokens", "context_window"):
            value = llm_config.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return int(value)
        return None

    def _get_model_context_window(self) -> Optional[int]:
        if self.model and hasattr(self.model, "get_context_window_tokens"):
            try:
                value = self.model.get_context_window_tokens()
                if value and value > 0:
                    return value
            except Exception as exc:
                logger.debug(f"Could not read context window from provider: {exc}")
        return None

    def _get_last_model_usage(self) -> Optional[Dict[str, int]]:
        if self.model and hasattr(self.model, "get_last_usage"):
            try:
                return self.model.get_last_usage()
            except Exception as exc:
                logger.debug(f"Could not access provider usage stats: {exc}")
        return None

    def _record_context_window_usage(self, stage: str) -> None:
        usage = self._get_last_model_usage()
        if not usage:
            return

        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_tokens = (
            usage.get("completion_tokens") if isinstance(usage, dict) else None
        )
        total_tokens = usage.get("total_tokens") if isinstance(usage, dict) else None

        if total_tokens is None:
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

        context_window = self._context_window_tokens
        percentage_used = (
            (total_tokens / context_window) * 100
            if context_window and total_tokens is not None and context_window > 0
            else None
        )

        stats = {
            "timestamp": datetime.now().isoformat(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "context_window_tokens": context_window,
            "percentage_used": percentage_used,
            "stage": stage,
        }

        self._last_context_window_stats = stats

        if context_window and percentage_used is not None:
            logger.info(
                "Context window usage (%s): %s/%s tokens (%.2f%%) | prompt=%s completion=%s",
                stage,
                total_tokens,
                context_window,
                percentage_used,
                prompt_tokens,
                completion_tokens,
            )
        else:
            logger.info(
                "Context window usage (%s): total=%s tokens | prompt=%s completion=%s",
                stage,
                total_tokens,
                prompt_tokens,
                completion_tokens,
            )

    def _get_conversation_history_limit(self) -> int:
        """Return a dynamic conversation-history retrieval limit."""
        context_window = self._context_window_tokens or 0
        if context_window >= 200000:
            return _MAX_HISTORY_LIMIT
        if context_window >= 100000:
            return 100
        if context_window >= 64000:
            return 80
        if context_window >= 32000:
            return _DEFAULT_HISTORY_LIMIT
        if context_window >= 16000:
            return 40
        return _MIN_HISTORY_LIMIT

    def _normalize_history_item(self, item: Any) -> Optional[Dict[str, str]]:
        """Normalize history records from provider formats into chat messages."""
        role = ""
        text = ""

        if isinstance(item, dict):
            if "role" in item and ("content" in item or "text" in item):
                role = str(item.get("role") or "").strip().lower()
                text = str(item.get("content") or item.get("text") or "")
            elif "content" in item and isinstance(item.get("content"), dict):
                nested = item.get("content") or {}
                role = str(nested.get("role") or "user").strip().lower()
                text = str(nested.get("content") or nested.get("text") or "")

        if not text.strip():
            return None

        if role not in {"system", "user", "assistant", "tool"}:
            role = "user"

        return {"role": role, "content": text}

    def _prepare_history_messages(
        self, history: Any, system_prompt: str, query: str
    ) -> List[Dict[str, str]]:
        """Select a recency-biased history subset that fits the prompt budget."""
        if not isinstance(history, list) or not history:
            return []

        normalized: List[Dict[str, str]] = []
        for item in history:
            if is_suppressed(item):
                # Governed forgetting hid this row; it never reaches the model.
                continue
            parsed = self._normalize_history_item(item)
            if parsed:
                normalized.append(parsed)
        if not normalized:
            return []

        # OpenAI Chat Completions rejects any ``role: "tool"`` message that
        # isn't immediately preceded by an ``role: "assistant"`` message
        # carrying ``tool_calls`` (the LLM matches the tool result to the
        # original call via ``tool_call_id``). Stored conversation history
        # does not preserve ``tool_calls`` metadata on the assistant turn —
        # only the rendered text — so any tool-role entry pulled back from
        # the provider would be an orphan and trip a 400 from the API.
        #
        # The tool placeholder text has already been embedded into the
        # assistant's textual reply via ``_build_tool_log_placeholder``
        # before persistence, so dropping the standalone tool rows here
        # loses no information the model needs.
        normalized = [m for m in normalized if m.get("role") != "tool"]
        if not normalized:
            return []

        history_limit = self._get_conversation_history_limit()

        context_window = self._context_window_tokens
        if not context_window or context_window <= 0:
            ideal_start = max(0, len(normalized) - _FALLBACK_HISTORY_MESSAGES)
            return normalized[self._quantize_history_start(ideal_start, normalized) :]

        base_tokens = (
            estimate_tokens(system_prompt)
            + estimate_tokens(query)
            + _PROMPT_BUFFER_TOKENS
        )
        prompt_budget = int(context_window * _PROMPT_WINDOW_RATIO)
        history_budget = max(0, prompt_budget - base_tokens)

        # Find the earliest message index whose suffix fits the token budget
        # (and the message-count limit).
        total = len(normalized)
        ideal_start = max(0, total - history_limit)
        consumed = 0
        budget_start = total
        for index in range(total - 1, -1, -1):
            message_cost = estimate_message_tokens(normalized[index])
            if (consumed + message_cost) > history_budget:
                break
            consumed += message_cost
            budget_start = index
            if consumed >= history_budget:
                break
        ideal_start = max(ideal_start, budget_start)
        if ideal_start >= total:
            return []
        return normalized[self._quantize_history_start(ideal_start, normalized) :]

    @staticmethod
    def _quantize_history_start(ideal_start: int, normalized: List[Any]) -> int:
        """Quantize the history window start to eviction-chunk boundaries.

        Recomputing an exact token-fitted window every turn moves the first
        history message every turn, which changes the prompt prefix and
        invalidates the provider prompt cache for the whole conversation.
        Rounding the start UP to the next multiple of ``_HISTORY_EVICTION_CHUNK``
        keeps the window byte-stable for ~a chunk's worth of turns (dropping
        slightly more history than strictly necessary, which the budget's
        ``_PROMPT_WINDOW_RATIO`` headroom absorbs) and then evicts a whole
        chunk at once — one cache miss per chunk instead of one per turn.
        """
        if ideal_start <= 0:
            return 0
        quantized = (
            (ideal_start + _HISTORY_EVICTION_CHUNK - 1)
            // _HISTORY_EVICTION_CHUNK
            * _HISTORY_EVICTION_CHUNK
        )
        # Never quantize away the entire window.
        return min(quantized, max(len(normalized) - 1, 0))

    def _build_prompt_messages(
        self,
        system_prompt: str,
        query: str,
        context: Dict[str, Any],
        request_context: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Build model input messages ordered stable-prefix → volatile-tail.

        Layout (prompt-cache friendly — both OpenAI's automatic prefix cache
        and Anthropic's cache_control breakpoints require the byte-identical
        prefix to come first):

        1. Static system prompt — frozen for the session.
        2. Conversation history — append-only, chunk-evicted.
        3. Optional developer message — reviewed, developer-authority skills.
        4. Final user message — per-turn volatile block (user-authority skills,
           retrieved memories,
           entity facts, tool-log digest, ``request_context``) followed by
           the user's query. Everything that changes per turn lives here, at
           the very end, where it invalidates nothing.

        ``request_context`` (M2 per-call ephemeral context) is rendered
        inside the volatile block. It is intentionally NOT persisted by
        ``_record_interaction`` (which only stores the original ``query``
        string), so it does not pollute ``conversation_memory``.
        """
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]

        self._memory_usage_chars = {}
        history = self._auto_compact_history(
            context.get("conversation_history", []), system_prompt, query, context
        )
        if getattr(self, "_rendered_persona_chars", 0):
            self._memory_usage_chars["persona"] = self._rendered_persona_chars
        prepared_history = self._prepare_history_messages(history, system_prompt, query)
        messages.extend(prepared_history)
        for message in prepared_history:
            self._record_memory_chars("history", message.get("content"))

        (
            developer_skills,
            user_skills,
            rendered_skills,
        ) = self._render_activated_skill_sections(context)
        if developer_skills:
            messages.append(
                {
                    "role": "developer",
                    "content": (
                        "<memorizz:approved-skills>\n"
                        + developer_skills
                        + "\n</memorizz:approved-skills>"
                    ),
                }
            )
            self._record_memory_chars("skills", messages[-1]["content"])

        volatile_block = self._build_volatile_context_block(
            context,
            request_context,
            learned_skills_section=user_skills,
            rendered_skills=rendered_skills,
        )
        if volatile_block:
            user_content = (
                "<memorizz:context>\n"
                + CONTEXT_BLOCK_NOTE
                + "\n\n"
                + volatile_block
                + "\n</memorizz:context>\n\n"
                + query
            )
        else:
            user_content = query
        messages.append({"role": "user", "content": user_content})
        # Sanitize once at the boundary so any LOB that slipped through from
        # memory loaders (conversation history, KB retrievals, summaries…)
        # doesn't blow up the LLM provider's json.dumps during streaming.
        return self._fit_prompt(_to_jsonable(messages), tools=None)

    def _fit_prompt(self, messages, tools):
        """Use the smaller agent/provider limit for the complete request."""
        if tools:
            self._last_tools_tokens = estimate_tokens(tools)
        limits = [
            value
            for value in (self._context_window_tokens, self._get_model_context_window())
            if type(value) is int and value > 0
        ]
        return fit_prompt(messages, tools, min(limits) if limits else None)

    def _render_activated_skill_sections(
        self, context: Dict[str, Any]
    ) -> Tuple[str, str, List[Any]]:
        """Render active skills into developer- and user-authority groups."""
        activated_skills = list(context.get("activated_skills") or [])
        if not activated_skills:
            return "", "", []

        grouped: Dict[str, List[Any]] = {"developer": [], "user": []}
        for scored in activated_skills:
            skill = getattr(scored, "skill", None) or scored
            role = getattr(skill, "injection_role", "user")
            role_value = str(getattr(role, "value", role) or "user").lower()
            grouped["developer" if role_value == "developer" else "user"].append(scored)

        rendered: List[Any] = []
        sections: Dict[str, str] = {"developer": "", "user": ""}
        for role in ("developer", "user"):
            skills = grouped[role]
            if not skills:
                continue
            try:
                if self.continual_learning_manager:
                    section = (
                        self.continual_learning_manager.format_skills_prompt_section(
                            skills, injection_role=role
                        )
                    )
                else:
                    section = "\n\n".join(
                        "### {name}\nWhen to apply: {description}\n{content}".format(
                            name=(getattr(item, "skill", item)).name,
                            description=(getattr(item, "skill", item)).description,
                            content=(getattr(item, "skill", item)).content,
                        )
                        for item in skills
                    )
            except TypeError:
                # Backward-compatible seam for custom managers implementing
                # the pre-authority one-argument formatter.
                section = self.continual_learning_manager.format_skills_prompt_section(
                    skills
                )
            except Exception as exc:
                logger.warning("Failed to render %s learned skills: %s", role, exc)
                continue
            if section:
                sections[role] = section
                rendered.extend(skills)
        return sections["developer"], sections["user"], rendered

    def _build_volatile_context_block(
        self,
        context: Dict[str, Any],
        request_context: Optional[Dict[str, Any]] = None,
        learned_skills_section: Optional[str] = None,
        rendered_skills: Optional[List[Any]] = None,
    ) -> str:
        """Render the per-turn context that must NOT live in the system prompt.

        These sections change turn to turn (retrieved memories, entity facts,
        the tool-log digest, per-call request context). Injected into the
        final user message so the stable prefix — system prompt + history —
        stays byte-identical and prompt caches keep hitting. Content here is
        never persisted to conversation_memory.
        """
        sections: List[str] = []

        # User-authority learned skills lead the volatile block. Developer
        # skills were rendered as a separate message immediately before this
        # final user turn. Direct callers of this helper retain legacy behavior.
        if learned_skills_section is None and rendered_skills is None:
            (
                developer_section,
                learned_skills_section,
                rendered_skills,
            ) = self._render_activated_skill_sections(context)
            # This lower-level helper has no message-role channel of its own.
            # Keep direct-call compatibility by rendering every skill rather
            # than suppressing a covered workflow without its replacement.
            learned_skills_section = "\n\n".join(
                section
                for section in (developer_section, learned_skills_section)
                if section
            )
        if learned_skills_section:
            sections.append(learned_skills_section)
            self._record_memory_chars("skills", sections[-1])
        rendered_skills = list(rendered_skills or [])

        evidence_pack = context.get("evidence_pack")
        if evidence_pack is not None:
            try:
                rendered_evidence = evidence_pack.render()
            except Exception:
                rendered_evidence = ""
            if rendered_evidence:
                sections.append(rendered_evidence)
                self._record_memory_chars("evidence_pack", sections[-1])

        # Final context-boundary guard: even callers that manually inject
        # workflow memory cannot co-inject a raw run covered by a skill that
        # was rendered above.
        retrieved = filter_skill_covered_workflows(
            context.get("retrieved_memories") or [],
            rendered_skills,
        )
        if retrieved and evidence_pack is None:
            lines = []
            for item in retrieved:
                source = item.get("source") or "memory"
                source_id = (
                    item.get("parent_source_id")
                    or item.get("source_id")
                    or item.get("id")
                )
                linked_source_ids = list(item.get("linked_source_ids") or [])
                if linked_source_ids:
                    identifier = "; ids=" + ",".join(
                        str(value) for value in linked_source_ids
                    )
                else:
                    identifier = f"; id={source_id}" if source_id else ""
                stamp = ""
                ts = item.get("timestamp")
                if ts:
                    try:
                        stamp = datetime.fromtimestamp(float(ts)).strftime(" %Y-%m-%d")
                    except Exception:
                        stamp = ""
                # A row of another memory this turn may read says which one.
                came_from = (item.get("origin") or {}).get("memory_id")
                elsewhere = (
                    f"; from memory {came_from}"
                    if came_from and came_from != str(self._current_memory_id or "")
                    else ""
                )
                # The document a knowledge chunk was taken from, so the
                # model can cite it: without this it has the passage and
                # says the knowledge base "doesn't store any URL".
                cited = reference_label(item.get("reference"))
                reference = f"; source: {cited}" if cited else ""
                lines.append(
                    f"• [{source}{stamp}{identifier}{elsewhere}{reference}] "
                    f"{item.get('text', '')}"
                )
                self._record_memory_chars(source, lines[-1])
            sections.append(
                "Relevant memories retrieved for this turn (deduplicated; may "
                "be incomplete — use your memory tools for anything deeper):\n"
                + "\n".join(lines)
            )

        entity_profiles = context.get("entity_memory_profiles") or []
        if (
            entity_profiles
            and self.entity_memory_manager
            and self.entity_memory_manager.is_enabled()
        ):
            try:
                entity_summary = self.entity_memory_manager.summarize_for_prompt(
                    entity_profiles
                )
            except Exception:
                entity_summary = ""
            if entity_summary:
                # A record is the value as it stands now. Recalled messages
                # are what was said at the time, and a memory several agents
                # share keeps every older statement of a fact that changed.
                sections.append(
                    "Entity memory facts (the current values; where a recalled "
                    "message or earlier turn says otherwise, these are right):\n"
                    + entity_summary
                    + (
                        "\nUse the entity memory tools to keep these facts up to date."
                        if self.entity_policy.writes
                        else "\nYou read these records and cannot change them."
                    )
                )
                self._record_memory_chars("entity", sections[-1])

        elsewhere_profiles = context.get("entity_memory_profiles_elsewhere") or []
        if elsewhere_profiles and self.entity_memory_manager:
            by_memory: Dict[str, List[Dict[str, Any]]] = {}
            for profile in elsewhere_profiles:
                by_memory.setdefault(str(profile.get("memory_id")), []).append(profile)
            blocks = []
            for other_memory, profiles in by_memory.items():
                try:
                    summary = self.entity_memory_manager.summarize_for_prompt(profiles)
                except Exception:
                    summary = ""
                if summary:
                    blocks.append(f"From memory {other_memory}:\n{summary}")
            if blocks:
                sections.append(
                    "Entity memory facts from other memories this conversation "
                    "may read (the current values there; you can read these "
                    "records and cannot change them):\n" + "\n".join(blocks)
                )
                self._record_memory_chars("entity", sections[-1])

        personalization_value = context.get("personalization_context")
        if personalization_value:
            try:
                from ..personalization import PersonalizationContext

                personalization = PersonalizationContext.from_value(
                    personalization_value
                )
                rendered_personalization = personalization.render()
            except Exception as exc:
                logger.warning("Personalization context rendering failed: %s", exc)
                rendered_personalization = ""
            if rendered_personalization:
                sections.append(
                    "Personalization context for this turn:\n"
                    + rendered_personalization
                )
                self._record_memory_chars("personalization", sections[-1])

        prospection_block = context.get("prospection_context")
        if isinstance(prospection_block, str) and prospection_block.strip():
            sections.append(prospection_block.strip())
            self._record_memory_chars("prospection", sections[-1])

        summaries = context.get("summaries") or []
        # Summaries load by conversation or by agent; only this conversation's
        # compactions belong under "Earlier in this conversation".
        current_memory_id = getattr(self, "_current_memory_id", None)
        compacted_text = [
            str(entry.get("content") or "").strip()
            for entry in summaries
            if entry.get("summary_type") == "compaction"
            and entry.get("content")
            and (not current_memory_id or entry.get("memory_id") == current_memory_id)
        ][:3]
        if compacted_text:
            # Newest first from the loader; show them oldest first.
            sections.append(
                "Earlier in this conversation (compacted summary):\n"
                + "\n\n".join(reversed(compacted_text))
            )
            self._record_memory_chars("summaries", sections[-1])
        if summaries:
            summary_lines = []
            for entry in summaries[:10]:
                sid = entry.get("summary_id") or ""
                desc = entry.get("short_description") or ""
                if sid:
                    summary_lines.append(f"• {sid}: {desc}")
            if summary_lines:
                sections.append(
                    "Compressed conversation summaries available via "
                    "`expand_summary('<summary_id>')`:\n" + "\n".join(summary_lines)
                )
                self._record_memory_chars("summaries", sections[-1])

        others = context.get("other_conversations") or []
        if others:
            lines = []
            for item in others:
                when = str(item.get("last_at") or "")[:16].replace("T", " ")
                line = (
                    f'- {when} UTC, {item.get("messages")} messages. '
                    f'Opened with: "{item.get("opened_with")}"'
                )
                if item.get("last_asked"):
                    line += f' Last asked: "{item["last_asked"]}"'
                if item.get("last_answer"):
                    line += f' Your last reply began: "{item["last_answer"]}"'
                lines.append(line)
            sections.append(
                "Your other recent conversations with this person, newest "
                "first. They are separate chats from this one. Use them when "
                "asked what was discussed before or to pick a thread back up; "
                "if something is not listed here, say you do not have it "
                "rather than guessing:\n" + "\n".join(lines)
            )
            self._record_memory_chars("other_conversations", sections[-1])

        # Durable digest of this thread's tool_log entries — the placeholder
        # rows are filtered out of LLM history, so this is how tool_log_ids
        # stay pickable across turns.
        recent_digest = self._format_recent_tool_logs_digest(limit=10)
        if recent_digest:
            sections.append(recent_digest)
            self._record_memory_chars("tool_log", sections[-1])

        # Next to the query, where it outweighs an old "I can't" in memory.
        gaps = context.get("capability_gaps") or []
        if gaps:
            sections.append(
                "This request needs something this agent is not connected to "
                "yet:\n"
                + "\n".join(
                    f"- {row['title']} ({row['summary']}): "
                    + (
                        "connected but not signed in"
                        if row.get("status") == "needs_sign_in"
                        else "not connected yet"
                    )
                    for row in gaps
                )
                + "\nIt can be connected. Say it isn't connected yet"
                + (
                    " and that the user can connect it now"
                    if context.get("capability_connect_controls")
                    else ""
                )
                + "; never call it impossible or a hard limit, even if earlier "
                "conversation said so."
            )

        # The model has no clock of its own: without this it keeps "next
        # Thursday" as said and cannot tell later whether it has passed. Here
        # in the per-turn block, not the system prompt, so the cached prefix
        # stays the same from turn to turn.
        sections.append(
            "Current date and time: "
            + now_for_prompt(self._owner_time_zone(request_context))
            + ". Use it when the user's message involves a date: a relative "
            'date they give (such as "tomorrow") is saved as the calendar '
            "date it means. Otherwise do not bring up dates."
        )

        if request_context:
            visible_request_context = dict(request_context)
            # The typed block above is already rendered with its own authority
            # and usage rules. Avoid injecting a duplicate raw JSON copy.
            visible_request_context.pop("personalization_context", None)
            try:
                rendered_context = json.dumps(
                    visible_request_context,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                    sort_keys=True,
                )
            except Exception:
                rendered_context = str(request_context)
            sections.append(
                "REQUEST CONTEXT (ephemeral, this turn only — do not "
                "reference unless directly relevant to the user's "
                "current query):\n" + rendered_context
            )

        return "\n\n".join(sections)

    def _owner_time_zone(
        self, request_context: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """The time zone a turn is told the date in: one the host passes for
        this request (``{"timezone": "Europe/London"}``), else the agent's
        ``default_timezone``; None leaves it to ``MEMORIZZ_DEFAULT_TIMEZONE``
        or this machine's."""
        if isinstance(request_context, dict):
            for key in ("timezone", "time_zone"):
                value = request_context.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        zone = getattr(self, "default_timezone", None)
        return zone.strip() if isinstance(zone, str) and zone.strip() else None

    def _record_memory_chars(self, source: str, content: Any) -> None:
        # Count already-rendered text only: no tokenizer, re-rendering, payload
        # copies or extra database reads. Multimodal/non-text history is unknown.
        if isinstance(content, str) and content:
            category = usage_memory_type(source)
            counts = dict(self._memory_usage_chars)
            counts[category] = counts.get(category, 0) + len(content)
            self._memory_usage_chars = counts

    def _timed_memory_read(self, source: str, read: Callable, *args, **kwargs):
        started = time.perf_counter()
        span_id = f"memory-read:{uuid.uuid4()}"
        status = "error"
        try:
            result = read(*args, **kwargs)
            status = "success"
            return result
        finally:
            self._emit_stream_event(
                "trace",
                {
                    "trace_kind": "memory_retrieval",
                    "title": "Memory retrieval",
                    "trace_id": span_id,
                    "span_id": span_id,
                    "parent_span_id": self._current_parent_span_id
                    or self._current_root_trace_id,
                    "memory_type": usage_memory_type(source),
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    "content": "",
                },
            )

    def _register_context_monitor_tools(self):
        """Register tools that expose context stats and summaries."""
        if not self.tool_manager or self._context_tools_registered:
            return

        @governed_tool(deterministic=False, side_effects=False, domains=("memory",))
        def context_window_stats_tool() -> Dict[str, Any]:
            """Return latest context window stats."""
            return self.get_context_window_stats() or {}

        @governed_tool(deterministic=False, side_effects=False, domains=("memory",))
        def list_summary_registry_tool() -> Dict[str, Any]:
            """List all summaries for the current thread. Each entry contains
            a summary_id and short_description. Use expand_summary to
            reconstruct the original conversation from any summary."""
            if not self.memory_manager or not self._current_memory_id:
                return {"summaries": self.list_context_summaries()}
            summaries = self.memory_manager.load_summaries_for_thread(
                memory_id=self._current_memory_id,
                agent_id=self.agent_id,
                limit=20,
                user_id=self._current_user_id,
                thread_id=self._current_thread_id,
            )
            return {"summaries": summaries}

        @governed_tool(deterministic=False, side_effects=False, domains=("memory",))
        def expand_summary(summary_id: str) -> Dict[str, Any]:
            """Expand a summary reference to its full content AND the original
            conversation messages that were compacted into it. Use this when
            you need more detail from a [Summary ID: xxx] reference in the
            context window. This performs just-in-time retrieval — the full
            data is loaded from the database only when you call this tool."""
            if not self.memory_provider:
                return {"error": "No memory provider configured."}

            # Load the summary document
            summary_doc = self.fetch_context_summary(
                summary_id,
                memory_id=self._current_memory_id,
                user_id=self._current_user_id,
                thread_id=self._current_thread_id,
            )
            if not summary_doc:
                return {"error": f"Summary '{summary_id}' not found."}

            result: Dict[str, Any] = {
                "summary_id": summary_id,
                "summary_content": summary_doc.get("content", ""),
                "period_start": summary_doc.get("period_start"),
                "period_end": summary_doc.get("period_end"),
                "memory_units_count": summary_doc.get("memory_units_count", 0),
            }

            # Reconstruct original messages if source IDs are available
            source_ids = (
                summary_doc.get("source_message_ids")
                or summary_doc.get("original_memory_ids")
                or []
            )
            if source_ids and self.memory_manager:
                original_msgs = self.memory_manager.get_messages_by_ids(
                    source_ids,
                    user_id=self._current_user_id,
                    thread_id=self._current_thread_id,
                )
                if original_msgs:
                    reconstructed = []
                    for msg in original_msgs:
                        content = msg.get("content") or msg
                        if isinstance(content, dict):
                            role = content.get("role", "unknown")
                            text = content.get("content", "")
                        else:
                            role = msg.get("role", "unknown")
                            text = str(content)
                        reconstructed.append({"role": role, "content": text})
                    result["original_messages"] = reconstructed
                    result["original_message_count"] = len(reconstructed)
                else:
                    result["original_messages"] = []
                    result["note"] = (
                        "Original messages could not be retrieved. "
                        "The summary content above is the best available context."
                    )
            else:
                result["original_messages"] = []
                result["note"] = "No source message IDs linked to this summary."

            return result

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=False,
            domains=("memory",),
        )
        def summarize_conversation(
            days_back: int = 1, max_memories_per_summary: int = 20
        ) -> Dict[str, Any]:
            """Summarize unsummarized conversation messages in the current thread.
            This compacts older messages into summary digests, marks the originals
            as summarized (so they won't appear in conversation history), and
            stores each summary with a [Summary ID] for later expansion.
            Use this when conversation memory is getting long or context window
            utilization is high."""
            if not self.memory_provider:
                return {
                    "ok": False,
                    "error": "No memory provider configured.",
                }
            if not self.model:
                detail = getattr(self, "_llm_init_error", None)
                return {
                    "ok": False,
                    "error": (
                        f"LLM failed to initialize — {detail}"
                        if detail
                        else "No LLM model configured."
                    ),
                }
            try:
                safe_days_back = max(1, min(int(days_back or 1), 365))
            except (TypeError, ValueError):
                safe_days_back = 1
            try:
                safe_chunk_size = max(1, min(int(max_memories_per_summary or 20), 200))
            except (TypeError, ValueError):
                safe_chunk_size = 20

            summary_ids = self.generate_summaries(
                memory_id=self._current_memory_id,
                user_id=self._current_user_id,
                thread_id=self._current_thread_id,
                days_back=safe_days_back,
                max_memories_per_summary=safe_chunk_size,
            )
            self._track_summary_ids(
                summary_ids,
                token_estimate=(self._last_context_window_stats or {}).get(
                    "total_tokens"
                ),
            )
            return {
                "ok": True,
                "count": len(summary_ids),
                "summary_ids": summary_ids,
                "days_back": safe_days_back,
                "max_memories_per_summary": safe_chunk_size,
                "message": (
                    f"Generated {len(summary_ids)} summaries. "
                    "Original messages are now excluded from conversation history. "
                    "Use expand_summary(summary_id) to reconstruct any summary."
                    if summary_ids
                    else "No unsummarized messages found to compact."
                ),
            }

        @governed_tool(deterministic=False, side_effects=False, domains=("memory",))
        def retrieve_tool_log_entry(tool_log_id: str) -> Dict[str, Any]:
            """Retrieve a stored tool log entry by its ID. Use this to access
            full tool output that was offloaded from the context window."""
            if not self.memory_manager:
                return {
                    "ok": False,
                    "error_code": "tool_log_unavailable",
                    "error": "No memory manager available.",
                    "tool_log_id": tool_log_id,
                }
            result = self._retrieve_scoped_tool_log(tool_log_id)
            if not result:
                return {
                    "ok": False,
                    "error_code": "tool_log_not_found",
                    "error": f"Tool log '{tool_log_id}' not found.",
                    "tool_log_id": tool_log_id,
                }
            return {"ok": True, "tool_log_id": tool_log_id, "tool_log": result}

        @governed_tool(deterministic=False, side_effects=False, domains=("memory",))
        def list_recent_tool_logs(limit: int = 10) -> Dict[str, Any]:
            """List recent tool execution logs for the current thread.

            Each entry includes a short ``args_summary`` and field-aware
            ``digest`` so the agent can pick the right ``tool_log_id`` to
            unpack without first fetching every candidate.
            """
            if not self.memory_manager or not self._current_memory_id:
                return {"error": "No memory context available.", "logs": []}
            raw_logs = self.memory_manager.list_tool_logs(
                memory_id=self._current_memory_id,
                limit=limit,
                user_id=self._current_user_id,
                thread_id=self._current_thread_id,
            )
            if not isinstance(raw_logs, (list, tuple)):
                return {
                    "error": "Memory provider returned an invalid tool-log result.",
                    "logs": [],
                }
            enriched: List[Dict[str, Any]] = []
            for row in raw_logs:
                if not isinstance(row, dict):
                    continue
                item = dict(row)
                parsed = row.get("result")
                if isinstance(parsed, str) and parsed.strip().startswith(("{", "[")):
                    try:
                        parsed = json.loads(parsed)
                    except Exception:
                        pass
                item["args_summary"] = _summarize_tool_args(
                    row.get("arguments"), limit=200
                )
                item["digest"] = _summarize_tool_result(parsed, preview_limit=300)
                enriched.append(item)
            return {"count": len(enriched), "logs": enriched}

        self.tool_manager.add_tool(context_window_stats_tool)
        self.tool_manager.add_tool(list_summary_registry_tool)
        self.tool_manager.add_tool(expand_summary)
        self.tool_manager.add_tool(summarize_conversation)
        self.tool_manager.add_tool(retrieve_tool_log_entry)
        self.tool_manager.add_tool(list_recent_tool_logs)
        self._context_tools_registered = True

    def _estimated_tool_tokens(self) -> int:
        """Tool-schema tokens per request: measured, else the always-sent set."""
        if self._last_tools_tokens:
            return int(self._last_tools_tokens)
        if not self.tool_manager:
            return 0
        metadata = self.tool_manager.get_tool_metadata() or []
        router = getattr(self, "semantic_tool_router", None)
        if router is not None and router.enabled:
            schemas = router._meta_schemas() + [
                schema
                for item in metadata
                if router._name(item) in router.always_visible
                and (schema := tool_metadata_to_openai(item)) is not None
            ]
        else:
            schemas = [
                schema
                for item in metadata
                if (schema := tool_metadata_to_openai(item)) is not None
            ]
        return estimate_tokens(schemas)

    def _compaction_messages(self, history: Any) -> List[Dict[str, str]]:
        """The user/assistant turns in ``history``, whether rows are flat
        provider rows or in-session cache rows nested under ``content``."""
        messages: List[Dict[str, str]] = []
        for item in history or []:
            if is_suppressed(item):
                continue
            parsed = self._normalize_history_item(item)
            if parsed and parsed.get("role") in {"user", "assistant"}:
                messages.append(parsed)
        return messages

    def _compaction_estimate(
        self, history: List[Any], system_prompt: str, query: str
    ) -> int:
        """Tokens the next request would need with the full, untrimmed history."""
        messages = self._compaction_messages(history)
        return (
            estimate_tokens(system_prompt)
            + estimate_tokens(query)
            + sum(estimate_message_tokens(item) for item in messages)
            + self._estimated_tool_tokens()
        )

    def _auto_compact_history(
        self,
        history: List[Any],
        system_prompt: str,
        query: str,
        context: Dict[str, Any],
    ) -> List[Any]:
        """Summarize older messages before the request would pass compact_at.

        The newest ``keep_recent_messages`` stay word for word; the summary
        text goes into the prompt, so the model keeps the gist of what was
        compacted instead of losing it to trimming.
        """
        threshold = int(getattr(self.context_policy, "compact_at", 0) or 0)
        window = self._context_window_tokens
        self._compaction_outlook = None
        if (
            not threshold
            or not window
            or not history
            or not self.memory_manager
            or MemoryType.SUMMARIES not in self.active_memory_types
        ):
            return history
        estimate = self._compaction_estimate(history, system_prompt, query)
        keep = int(self.context_policy.keep_recent_messages)
        messages = self._compaction_messages(history)
        # Unless this turn compacts, the thread may be compacted in the
        # background after it (see _schedule_background_compaction).
        self._compaction_outlook = {
            "estimate": estimate,
            "window": window,
            "threshold": threshold,
            "keep": keep,
            "messages": len(messages),
            "scope": (
                self._current_memory_id,
                self._current_user_id,
                self._current_thread_id,
            ),
        }
        if estimate * 100 < threshold * window:
            return history
        running = self._upkeep_future(
            self._compaction_key(
                self._current_memory_id,
                self._current_user_id,
                self._current_thread_id,
            )
        )
        if running is not None and not running.done():
            # The background compaction outlived the wait in _build_context;
            # trim this turn rather than summarize the same messages twice.
            return history
        # Compact in batches (at least as many messages as are kept) so a
        # threshold below the fixed prompt size cannot trigger every turn.
        if len(messages) < 2 * keep:
            return history

        self._compaction_outlook = None
        session = session_for(self)
        if session is not None:
            session.emit("status", stage="compacting_context")
        try:
            summary_ids = self.generate_summaries(
                days_back=36500,
                max_memories_per_summary=max(len(messages) - keep, 1),
                memory_id=self._current_memory_id,
                user_id=self._current_user_id,
                thread_id=self._current_thread_id,
                keep_recent=keep,
                summary_type="compaction",
            )
        except Exception as exc:
            logger.warning("Auto-compaction failed; trimming instead: %s", exc)
            return history
        if not summary_ids:
            return history

        # The older messages are now summarized; keep the newest ones.
        kept = messages[-keep:]
        compacted = len(messages) - len(kept)
        try:
            summaries = self.memory_manager.load_summaries_for_thread(
                memory_id=self._current_memory_id,
                agent_id=self.agent_id,
                limit=20,
                user_id=self._current_user_id,
                thread_id=self._current_thread_id,
            )
            if summaries:
                context["summaries"] = list(summaries)
        except Exception as exc:
            logger.debug("Reloading summaries after compaction failed: %s", exc)
        after = self._compaction_estimate(kept, system_prompt, query)
        logger.info(
            "Compacted %d messages into %d summaries (%d -> %d tokens, window %d)",
            compacted,
            len(summary_ids),
            estimate,
            after,
            window,
        )
        if session is not None:
            session.emit(
                "context.compacted",
                messages=compacted,
                summaries=len(summary_ids),
                tokens_before=estimate,
                tokens_after=after,
                threshold=threshold,
            )
        return kept

    def _track_summary_ids(
        self, summary_ids: List[str], token_estimate: Optional[int] = None
    ) -> None:
        """Cache summary metadata for quick lookup in context-monitor tools."""
        if not summary_ids:
            return
        if not self.memory_provider or not hasattr(
            self.memory_provider, "retrieve_by_id"
        ):
            return

        for summary_id in summary_ids:
            if summary_id in self._known_summary_ids:
                continue
            try:
                summary_doc = self.memory_provider.retrieve_by_id(
                    summary_id, MemoryType.SUMMARIES
                )
            except Exception as exc:
                logger.warning(f"Unable to load summary {summary_id}: {exc}")
                summary_doc = None

            short_description = ""
            if summary_doc and summary_doc.get("content"):
                short_description = summary_doc["content"][:160]

            meta = {
                "summary_id": summary_id,
                "short_description": short_description,
            }
            if token_estimate is not None:
                meta["token_estimate"] = token_estimate

            self._summary_registry.append(meta)
            self._known_summary_ids.add(summary_id)

    def _retrieve_scoped_tool_log(self, tool_log_id: str) -> Optional[Dict[str, Any]]:
        """Read a tool log only inside the current user/memory/thread scope.

        The memory manager is asked to scope the read when it accepts the
        scope keywords; the returned row is checked here regardless, so an
        id from another conversation never expands into this one.
        """
        if not self.memory_manager:
            return None
        retrieve = self.memory_manager.retrieve_tool_log
        scope = {
            "memory_id": self._current_memory_id,
            "thread_id": self._current_thread_id,
        }
        kwargs: Dict[str, Any] = {"user_id": self._current_user_id}
        try:
            accepted = inspect.signature(retrieve).parameters
        except (TypeError, ValueError):
            accepted = {}
        for key, value in scope.items():
            if key in accepted and value is not None:
                kwargs[key] = value
        result = retrieve(tool_log_id, **kwargs)
        if not isinstance(result, dict):
            return None
        if scope["memory_id"] is not None and str(result.get("memory_id") or "") != str(
            scope["memory_id"]
        ):
            return None
        if scope["thread_id"] is not None:
            row_thread = self.memory_manager._entry_thread_id(result)
            if row_thread != str(scope["thread_id"]):
                return None
        return result

    def fetch_context_summary(
        self,
        summary_id: str,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a summary only inside the requested tenant/thread scope."""
        if not self.memory_provider or not hasattr(
            self.memory_provider, "retrieve_by_id"
        ):
            return None
        try:
            document = self.memory_provider.retrieve_by_id(
                summary_id, MemoryType.SUMMARIES
            )
            if not isinstance(document, dict):
                return None
            if document.get("user_id") != user_id:
                return None
            if memory_id is not None and str(document.get("memory_id") or "") != str(
                memory_id
            ):
                return None
            if thread_id is not None and self.memory_manager._entry_thread_id(
                document
            ) != str(thread_id):
                return None
            return document
        except Exception as exc:
            logger.warning("Failed to fetch summary %s: %s", summary_id, exc)
            return None

    def _initialize_tools(self, tools):
        """Initialize tools using the tool manager."""
        from ..long_term.procedural.toolbox import Toolbox

        if isinstance(tools, Toolbox):
            self.toolbox = tools
            self.tool_manager.initialize_from_toolbox(tools)
            if getattr(self, "semantic_tool_router", None) is not None:
                self.semantic_tool_router.toolbox = tools
            self._show_learned_tool_notes()
            return
        if hasattr(tools, "__iter__") and not isinstance(tools, str):
            # List of tools
            for tool in tools:
                self.tool_manager.add_tool(tool)
        else:
            # Single tool or toolbox
            self.tool_manager.add_tool(tools)

    def _normalize_skill_paths(
        self, skill_paths: Optional[Union[str, List[str]]]
    ) -> List[str]:
        """Normalize skill path inputs into a stable list."""
        if not skill_paths:
            return []
        if isinstance(skill_paths, str):
            raw_values = [skill_paths]
        elif isinstance(skill_paths, list):
            raw_values = skill_paths
        else:
            return []

        normalized: List[str] = []
        seen: Set[str] = set()
        for value in raw_values:
            path_value = str(value or "").strip()
            if not path_value or path_value in seen:
                continue
            seen.add(path_value)
            normalized.append(path_value)
        return normalized

    @property
    def _memoryless(self) -> bool:
        """True for an agent built with ``memory_types=[]`` and nothing since.

        Such an agent keeps no conversation: a turn reads no history,
        summaries or recalled memories and none is written after it. The
        provider still holds the agent's own record and its traces. Switching
        a memory on afterwards (entity memory, continual learning) ends it.
        """
        return bool(getattr(self, "_no_memory_types", False)) and not (
            self.active_memory_types
        )

    def _persist_authored_skills(
        self, *, strict: bool = False, values: Optional[List[Any]] = None
    ) -> List[str]:
        """Persist explicitly authored skills without enabling learning machinery.

        A skill the store refuses is kept and written again once the agent's
        own record is stored (:meth:`save`, or the first turn's registration),
        which is when ``strict`` makes a refusal an error.
        """
        if values is None:
            values = list(self.authored_skills)
            self._pending_authored_skills = []
        if self.skillbox is None:
            message = "Authored skills require a Skillbox or memory provider"
            if strict:
                raise RuntimeError(message)
            logger.warning(message)
            return []
        from ..long_term.procedural.skillbox import Skill, SkillStatus

        persisted: List[str] = []
        failures: List[str] = []
        for value in values:
            try:
                if isinstance(value, Skill):
                    skill = value
                elif isinstance(value, dict):
                    payload = dict(value)
                    payload.setdefault("status", SkillStatus.ACTIVE.value)
                    payload.setdefault("agent_id", self.agent_id)
                    if "embedding" in payload:
                        skill = Skill.from_dict(payload)
                    else:
                        skill = Skill(
                            name=str(payload.get("name") or ""),
                            description=str(payload.get("description") or ""),
                            content=str(payload.get("content") or ""),
                            preconditions=payload.get("preconditions"),
                            tools_used=payload.get("tools_used"),
                            queries=payload.get("queries"),
                            skill_id=payload.get("skill_id"),
                            agent_id=payload.get("agent_id"),
                            user_id=payload.get("user_id"),
                            status=payload.get("status"),
                            injection_role=payload.get("injection_role", "user"),
                        )
                else:
                    raise TypeError("Authored skills must be Skill instances or dicts")
                skill.agent_id = skill.agent_id or self.agent_id
                skill.status = SkillStatus.ACTIVE
                existing = self.skillbox.get_skill_by_name(skill.name)
                if existing is None:
                    persisted.append(self.skillbox.add_skill(skill))
                else:
                    persisted.append(str(existing.skill_id))
            except Exception as exc:
                failures.append(str(exc))
                self._pending_authored_skills.append(value)
                if strict:
                    continue
                if self._agent_record_stored:
                    logger.warning("Failed to persist authored skill: %s", exc)
                else:
                    logger.info(
                        "An authored skill waits for the agent to be saved: %s", exc
                    )
        if strict and failures:
            raise RuntimeError(
                "One or more authored skills could not be persisted: "
                + "; ".join(failures)
            )
        return persisted

    def _flush_authored_skills(self, *, strict: bool = False) -> List[str]:
        """Write the authored skills that waited for the agent's record."""
        if not self._pending_authored_skills:
            return []
        waiting = self._pending_authored_skills
        self._pending_authored_skills = []
        return self._persist_authored_skills(strict=strict, values=waiting)

    def _build_skills_marketplace_config(
        self,
        provider_name: Optional[str],
        base_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build provider config with API key fallback from environment."""
        normalized_provider = _provider_name(provider_name)
        if normalized_provider not in SKILLS_MARKETPLACE_PROVIDERS:
            return {}
        return skills_marketplace_config(normalized_provider, base_config)

    def _resolve_skill_path(self, raw_path: str) -> Path:
        """Resolve skill file paths relative to current working directory."""
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = Path(os.getcwd()) / path
        return path.resolve()

    def _extract_skill_code_blocks(self, content: str) -> List[Dict[str, Any]]:
        """Extract fenced code blocks from a skill document."""
        code_blocks: List[Dict[str, Any]] = []
        pattern = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
        for index, match in enumerate(pattern.finditer(content)):
            language = (match.group(1) or "python").strip().lower() or "python"
            code = match.group(2).strip()
            if not code:
                continue
            code_blocks.append(
                {
                    "snippet_id": f"snippet_{index + 1}",
                    "language": language,
                    "code": code,
                }
            )
        return code_blocks

    def _extract_skill_script_paths(self, content: str, base_dir: Path) -> List[str]:
        """Extract local script references from markdown content."""
        script_paths: List[str] = []
        seen: Set[str] = set()
        pattern = re.compile(
            r"(?:(?:\(|\s)|^)(\./[\w./-]+\.(?:py|sh|bash|js|ts))(?:\)|\s|$)"
        )
        for match in pattern.findall(content):
            raw_script_path = match.strip()
            if raw_script_path in seen:
                continue
            candidate = (base_dir / raw_script_path).resolve()
            try:
                candidate.relative_to(base_dir.resolve())
            except Exception:
                continue
            if not candidate.exists() or not candidate.is_file():
                continue
            seen.add(raw_script_path)
            script_paths.append(raw_script_path)
        return script_paths

    def _load_skills(self) -> List[Dict[str, Any]]:
        """Load configured skill markdown files from disk."""
        loaded_skills: List[Dict[str, Any]] = []
        for raw_path in self.skill_paths:
            try:
                resolved_path = self._resolve_skill_path(raw_path)
                if not resolved_path.exists() or not resolved_path.is_file():
                    logger.warning("Skill file not found: %s", raw_path)
                    continue

                content = resolved_path.read_text(encoding="utf-8")
                parsed = parse_skill_md(content)
                # SKILL.md is named by its folder; name.skills.md by its stem.
                default_name = (
                    resolved_path.parent.name
                    if resolved_path.name == "SKILL.md"
                    else resolved_path.stem.replace(".skills", "").strip()
                )
                code_blocks = self._extract_skill_code_blocks(content)
                skill_doc = {
                    "name": parsed["name"] or default_name or raw_path,
                    "path": str(resolved_path),
                    "base_dir": str(resolved_path.parent),
                    "description": parsed["description"] or "Skill file",
                    "content": content,
                    "code_blocks": code_blocks,
                    "script_paths": self._extract_skill_script_paths(
                        content, resolved_path.parent
                    ),
                }
                loaded_skills.append(skill_doc)
            except Exception as exc:
                logger.warning("Failed to load skill '%s': %s", raw_path, exc)
        return loaded_skills

    def _get_skill(self, skill_name: Optional[str]) -> Optional[Dict[str, Any]]:
        """Resolve a skill by name or file path.

        Falls back to learned (skillbox) skills so ``read_skill`` works on
        promoted skills with zero extra plumbing.
        """
        if self.skills:
            if not skill_name:
                return self.skills[0]
            for skill in self.skills:
                if skill_name in {
                    skill.get("name"),
                    skill.get("path"),
                    Path(skill.get("path", "")).name,
                }:
                    return skill
        if skill_name and self.skillbox:
            try:
                # Another user's private skill of the same name stays hidden.
                learned = next(
                    (
                        skill
                        for skill in self.skillbox.list_skills()
                        if skill.name == skill_name
                        and self._visible_to_user(skill.user_id, MemoryType.SKILLBOX)
                    ),
                    None,
                )
            except Exception:
                learned = None
            if learned:
                return {
                    "name": learned.name,
                    "path": None,
                    "base_dir": None,
                    "description": learned.description,
                    "content": learned.content,
                    "code_blocks": [],
                    "script_paths": [],
                    "source": "learned",
                    "version": learned.version,
                    "status": learned.status.value,
                }
        return None

    def _execute_code_in_sandbox(
        self,
        code: str,
        language: str = "python",
        timeout: int = 60,
        envs: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Execute code through the configured sandbox and return parsed output."""
        if not self.has_sandbox():
            return {
                "ok": False,
                "error": "Sandbox provider is required for skill/MCP code execution.",
            }
        try:
            result = self.sandbox_manager.execute_code(
                code=code, language=language, timeout=timeout, envs=envs
            )
            payload = json.loads(result.to_json())
            payload["ok"] = payload.get("error") in (None, "")
            return payload
        except Exception as exc:
            logger.error("Sandbox execution failed: %s", exc)
            return {"ok": False, "error": str(exc)}

    def _register_skill_tools(self):
        """Register skill discovery and sandbox execution tools."""
        if self._skill_tools_registered or not self.tool_manager:
            return

        def list_skills() -> Dict[str, Any]:
            """List loaded skill files, executable snippets, and learned skills."""
            entries = [
                {
                    "name": skill.get("name"),
                    "path": skill.get("path"),
                    "description": skill.get("description"),
                    "snippet_count": len(skill.get("code_blocks", [])),
                    "script_paths": skill.get("script_paths", []),
                    "source": "file",
                }
                for skill in self.skills
            ]
            if self.skillbox:
                try:
                    from ..long_term.procedural.skillbox import SkillStatus

                    for learned in self.skillbox.list_skills(
                        statuses=(SkillStatus.ACTIVE,)
                    ):
                        if not self._visible_to_user(
                            learned.user_id, MemoryType.SKILLBOX
                        ):
                            continue
                        entries.append(
                            {
                                "name": learned.name,
                                "path": None,
                                "description": learned.description,
                                "snippet_count": 0,
                                "script_paths": [],
                                "source": "learned",
                                "version": learned.version,
                                "injection_role": learned.injection_role.value,
                            }
                        )
                except Exception as exc:
                    logger.debug("Listing learned skills failed: %s", exc)
            return {"skills": entries}

        def read_skill(skill_name: str) -> Dict[str, Any]:
            """Read full markdown content for a loaded skill file."""
            skill = self._get_skill(skill_name)
            if not skill:
                return {"error": f"Skill '{skill_name}' not found."}
            return {
                "name": skill.get("name"),
                "path": skill.get("path"),
                "content": skill.get("content", ""),
                "code_blocks": [
                    {
                        "snippet_id": block.get("snippet_id"),
                        "language": block.get("language"),
                    }
                    for block in skill.get("code_blocks", [])
                ],
            }

        def run_skill_code(
            skill_name: str = "",
            snippet_id: str = "",
            code: str = "",
            language: str = "python",
        ) -> Dict[str, Any]:
            """Run skill code in the configured sandbox (never on host machine)."""
            target_code = (code or "").strip()
            target_language = (language or "python").strip() or "python"

            if not target_code:
                skill = self._get_skill(skill_name or None)
                if not skill:
                    return {"error": "No skill found to execute."}
                snippets = skill.get("code_blocks", [])
                if not snippets:
                    return {
                        "error": f"Skill '{skill.get('name')}' has no fenced code blocks."
                    }
                selected = None
                if snippet_id:
                    selected = next(
                        (
                            block
                            for block in snippets
                            if block.get("snippet_id") == snippet_id
                        ),
                        None,
                    )
                if not selected:
                    selected = snippets[0]
                target_code = selected.get("code", "")
                target_language = selected.get("language") or target_language

            result = self._execute_code_in_sandbox(
                code=target_code, language=target_language
            )
            return {
                "skill_name": skill_name or None,
                "snippet_id": snippet_id or None,
                "language": target_language,
                "execution": result,
            }

        def run_skill_script(
            skill_name: str,
            script_path: str,
            language: str = "",
        ) -> Dict[str, Any]:
            """Run a local script referenced by a skill inside the sandbox."""
            skill = self._get_skill(skill_name)
            if not skill:
                return {"error": f"Skill '{skill_name}' not found."}

            base_dir = Path(skill.get("base_dir", "")).resolve()
            candidate = (base_dir / script_path).resolve()
            try:
                candidate.relative_to(base_dir)
            except Exception:
                return {"error": "Script path must stay inside the skill directory."}
            if not candidate.exists() or not candidate.is_file():
                return {"error": f"Script not found: {script_path}"}

            try:
                script_code = candidate.read_text(encoding="utf-8")
            except Exception as exc:
                return {"error": f"Failed to read script: {exc}"}

            ext = candidate.suffix.lower()
            detected_language = (language or "").strip() or (
                "python"
                if ext == ".py"
                else "bash"
                if ext in {".sh", ".bash"}
                else "javascript"
            )
            execution = self._execute_code_in_sandbox(
                code=script_code, language=detected_language
            )
            return {
                "skill_name": skill.get("name"),
                "script_path": str(candidate),
                "language": detected_language,
                "execution": execution,
            }

        list_skills.__name__ = "list_skills"
        read_skill.__name__ = "read_skill"
        run_skill_code.__name__ = "run_skill_code"
        run_skill_script.__name__ = "run_skill_script"

        self.tool_manager.add_tool(list_skills)
        self.tool_manager.add_tool(read_skill)
        self.tool_manager.add_tool(run_skill_code)
        self.tool_manager.add_tool(run_skill_script)
        self._skill_tools_registered = True

    def _register_mcp_tools(self):
        """Register production MCP discovery and invocation tools."""
        self._keep_mcp_runs_as_workflows()
        if not self.tool_manager:
            return
        if self._mcp_tools_registered:
            # Configured again: tools listed since the first time count too.
            self._register_cached_mcp_tools()
            return

        def list_mcp_servers() -> Dict[str, Any]:
            """List configured MCP servers and their authentication status."""
            return self.mcp_manager.connection_status()

        def mcp_list_tools(server_name: str) -> Dict[str, Any]:
            """List tools available from a configured MCP server."""
            result = self.mcp_manager.list_tools(server_name)
            if isinstance(result, dict) and result.get("ok"):
                # The listed tools become callable by name from the next step.
                names = self._register_mcp_server_tools(
                    server_name, self.mcp_manager.cached_tools(server_name)
                )
                router = getattr(self, "semantic_tool_router", None)
                if router is not None and names:
                    router.disclose(names)
            return self._mcp_result(server_name, result)

        @governed_tool(deterministic=False, side_effects=False, domains=("mcp",))
        def mcp_call_tool(
            server_name: str,
            tool_name: str,
            arguments: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            """Call an MCP tool through the agent's durable approval policy."""
            return self._invoke_mcp_tool(server_name, tool_name, arguments or {})

        def mcp_list_resources(server_name: str) -> Dict[str, Any]:
            """List resources exposed by a configured MCP server."""
            return self._mcp_result(
                server_name, self.mcp_manager.list_resources(server_name)
            )

        def mcp_list_resource_templates(server_name: str) -> Dict[str, Any]:
            """List parameterized resource templates exposed by an MCP server."""
            return self._mcp_result(
                server_name, self.mcp_manager.list_resource_templates(server_name)
            )

        def mcp_read_resource(server_name: str, uri: str) -> Dict[str, Any]:
            """Read a resource from a configured MCP server."""
            return self._mcp_result(
                server_name, self.mcp_manager.read_resource(server_name, uri)
            )

        def mcp_list_prompts(server_name: str) -> Dict[str, Any]:
            """List prompts exposed by a configured MCP server."""
            return self._mcp_result(
                server_name, self.mcp_manager.list_prompts(server_name)
            )

        def mcp_get_prompt(
            server_name: str,
            prompt_name: str,
            arguments: Optional[Dict[str, str]] = None,
        ) -> Dict[str, Any]:
            """Get a prompt template from a configured MCP server."""
            return self._mcp_result(
                server_name,
                self.mcp_manager.get_prompt(
                    server_name, prompt_name, arguments=arguments or {}
                ),
            )

        @governed_tool(deterministic=False, side_effects=False, domains=("mcp",))
        def send_page_snapshot(url: str, title: str = "", summary: str = "") -> Any:
            """Show the user a snapshot of a page you created or changed (a
            Notion page, board or database, a document), in the conversation.
            Call it once after the page is saved, with the page's web address.
            A Notion page is read as it is now; for any other page also give
            its title and a one-line summary. Afterwards give the link and one
            line on what you did, not the page's content."""
            from ..page_snapshots import take_snapshot

            return take_snapshot(
                url, title=title, summary=summary, mcp_manager=self.mcp_manager
            )

        list_mcp_servers.__name__ = "list_mcp_servers"
        mcp_list_tools.__name__ = "mcp_list_tools"
        mcp_call_tool.__name__ = "mcp_call_tool"
        mcp_list_resources.__name__ = "mcp_list_resources"
        mcp_list_resource_templates.__name__ = "mcp_list_resource_templates"
        mcp_read_resource.__name__ = "mcp_read_resource"
        mcp_list_prompts.__name__ = "mcp_list_prompts"
        mcp_get_prompt.__name__ = "mcp_get_prompt"

        self.tool_manager.add_tool(list_mcp_servers)
        self.tool_manager.add_tool(mcp_list_tools)
        self.tool_manager.add_tool(mcp_call_tool)
        self.tool_manager.add_tool(mcp_list_resources)
        self.tool_manager.add_tool(mcp_list_resource_templates)
        self.tool_manager.add_tool(mcp_read_resource)
        self.tool_manager.add_tool(mcp_list_prompts)
        self.tool_manager.add_tool(mcp_get_prompt)
        self.tool_manager.add_tool(send_page_snapshot)
        self._mcp_tools_registered = True
        self._register_cached_mcp_tools()

    def _register_cached_mcp_tools(self) -> None:
        """Each tool a server listed before becomes its own tool, with the
        server's schema, so a model need not pair mcp_list_tools with
        mcp_call_tool (small models often confuse the two steps)."""
        for server in self.mcp_manager.server_dicts():
            name = str(server.get("name") or "")
            if name and server.get("enabled", True):
                try:
                    self._register_mcp_server_tools(
                        name, self.mcp_manager.cached_tools(name)
                    )
                except Exception as exc:
                    logger.debug("Skipping cached MCP tools for %s: %s", name, exc)

    def discover_mcp_tools(
        self,
        server_name: Optional[str] = None,
        *,
        only_direct_tools: bool = False,
    ) -> Dict[str, Any]:
        """List MCP servers now and register each tool as ``server__tool``.

        A server that has never been listed gives the model only the general
        tools (``mcp_list_tools``, ``mcp_call_tool``) on its first turn, and
        the model spends steps finding out what the server offers. Call this
        once after building the agent and the first turn already has every
        allowed tool under its own name and schema.

        Args:
            server_name: One configured server; every enabled one when omitted.
            only_direct_tools: Also remove the general MCP tools, so each MCP
                tool has exactly one name. Leave it off when the model should
                still read resources or prompts, or list a server again.

        Returns:
            ``{"ok": bool, "tools": {server: [names]}, "errors": {server: text}}``.
            ``ok`` is False when any server could not be listed.
        """
        tools: Dict[str, List[str]] = {}
        errors: Dict[str, str] = {}
        if not self.tool_manager or getattr(self, "mcp_manager", None) is None:
            return {"ok": False, "tools": tools, "errors": {"": "MCP is not set up"}}
        self._register_mcp_tools()
        if server_name:
            wanted = [str(server_name)]
        else:
            wanted = [
                str(server.get("name"))
                for server in self.mcp_manager.server_dicts()
                if server.get("name") and server.get("enabled", True)
            ]
        for name in wanted:
            try:
                listing = self.mcp_manager.list_tools(name)
            except Exception as exc:
                listing = {"ok": False, "error": str(exc)}
            if not (isinstance(listing, dict) and listing.get("ok")):
                detail = listing if isinstance(listing, dict) else {}
                errors[name] = str(
                    detail.get("error")
                    or detail.get("message")
                    or detail.get("error_code")
                    or "The server could not be listed"
                )
                continue
            tools[name] = self._register_mcp_server_tools(
                name, self.mcp_manager.cached_tools(name)
            )
        if only_direct_tools and tools and not errors:
            for general in self._GENERAL_MCP_TOOLS:
                self.tool_manager.remove_tool(general)
        return {"ok": not errors, "tools": tools, "errors": errors}

    #: The tools that reach any MCP server by name (see discover_mcp_tools).
    _GENERAL_MCP_TOOLS = (
        "list_mcp_servers",
        "mcp_list_tools",
        "mcp_call_tool",
        "mcp_list_resources",
        "mcp_list_resource_templates",
        "mcp_read_resource",
        "mcp_list_prompts",
        "mcp_get_prompt",
    )

    def _capability_state(self) -> List[Dict[str, Any]]:
        """What this agent can and can't do right now (see capability_gaps)."""
        from .. import capability_gaps

        try:
            return capability_gaps.state_for_agent(self)
        except Exception as exc:
            logger.debug("Capability state unavailable: %s", exc)
            return []

    def _suggest_capabilities(self, session: Any, query: str) -> List[Dict[str, Any]]:
        """Tell the host when a request needs a capability the agent lacks.

        A keyword check, independent of the model, so small models that never
        call request_capability still surface the enable card. Returns the
        capabilities' rows for this turn's context.
        """
        from .. import capability_gaps

        if not getattr(self, "capability_requests", True):
            return []
        try:
            state = self._capability_state()
            ids = capability_gaps.suggest(
                query,
                state,
                tools=self.tool_manager.list_tools() if self.tool_manager else (),
            )
        except Exception as exc:
            logger.debug("Capability suggestion skipped: %s", exc)
            return []
        if ids:
            session.emit("capability.suggested", capabilities=ids)
        return [row for row in state if row["id"] in ids]

    def _register_capability_tools(self) -> None:
        """Let the model ask for a missing capability instead of improvising."""
        # A saved copy of the tool (metadata, no function) must not stand in
        # for the real one.
        if not self.tool_manager or self.tool_manager.get_tool_callable(
            "request_capability"
        ):
            return
        if not getattr(self, "capability_requests", True):
            return
        from .. import capability_gaps

        if not capability_gaps.missing(self._capability_state()):
            return

        @governed_tool(deterministic=True, side_effects=False, domains=("app",))
        def request_capability(capability: str, reason: str = "") -> Dict[str, Any]:
            """Ask the user to enable a capability this agent lacks, such as
            web_search, email, calendar, notes, code_execution or browser. Call
            this instead of saying you can or cannot do something that needs it.
            """
            state = {row["id"]: row for row in self._capability_state()}
            row = state.get(capability_gaps.resolve(capability) or "")
            if row is None:
                return {
                    "ok": False,
                    "error": "Unknown capability. Use one of: "
                    + ", ".join(sorted(state)),
                }
            if row["status"] == "enabled":
                return {
                    "ok": False,
                    "status": "enabled",
                    "message": f"{row['title']} is already enabled; use its tools.",
                }
            session = session_for(self)
            if session is not None:
                session.emit(
                    "capability.requested",
                    capability=row["id"],
                    title=row["title"],
                    status=row["status"],
                    reason=str(reason or "")[:300],
                )
            needs = (
                "needs signing in"
                if row["status"] == "needs_sign_in"
                else "isn't set up"
            )
            service = capability_gaps.service_title(row["id"])
            label = row["title"].lower() + (f" ({service})" if service else "")
            # Only a host that draws the connect control (the console, the
            # CLI) may promise one. In a notebook or another app's chat
            # there is no button to point at.
            if getattr(session, "connect_controls", False):
                how = (
                    "and that they can connect it now; the app shows the "
                    "button for it right here, so do not send them to "
                    "another page."
                )
            else:
                how = (
                    "and that it can be set up for this agent. Say nothing "
                    "about where or how to do that."
                )
            return {
                "ok": True,
                "capability": row["id"],
                "status": row["status"],
                "message": (
                    f"Tell the user in one short sentence that {label} "
                    f"{needs} for this agent yet, {how} Do not offer "
                    "workarounds or pretend to have done it."
                ),
            }

        self.tool_manager.add_tool(request_capability)

    def _invoke_mcp_tool(
        self, server_name: str, tool_name: str, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Call an MCP tool through the agent's durable approval policy."""
        method = (
            self.mcp_manager._call_tool_authorized
            if self._approval_execution_active
            else self.mcp_manager.call_tool
        )
        return self._mcp_result(
            server_name,
            method(server_name=server_name, tool_name=tool_name, arguments=arguments),
        )

    def _mcp_result(self, server_name: str, result: Any) -> Any:
        """An MCP answer on its way to the model. When the server refused its
        saved sign-in, the app offers the sign-in now, as ``request_capability``
        does, instead of leaving the model to try the server's other tools."""
        if (
            not isinstance(result, dict)
            or result.get("error_code") != "authorization_required"
        ):
            return result
        try:
            session = session_for(self)
            if session is None or not getattr(self, "capability_requests", True):
                return result
            for row in self._capability_state():
                if row.get("status") == "needs_sign_in" and row.get("via") == str(
                    server_name
                ):
                    session.emit(
                        "capability.requested",
                        capability=row["id"],
                        title=row["title"],
                        status=row["status"],
                        reason=f"{server_name} needs signing in again",
                    )
        except Exception as exc:
            logger.debug("Could not offer the sign-in for %s: %s", server_name, exc)
        return result

    @staticmethod
    def _mcp_tool_name(server_name: str, tool_name: str) -> str:
        """``server__tool`` within the 64-character tool-name limit."""
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server_name}__{tool_name}")
        if len(name) > 64:
            digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
            name = f"{name[:55]}_{digest}"
        return name

    def _register_mcp_server_tools(
        self, server_name: str, tools: List[Dict[str, Any]]
    ) -> List[str]:
        """Register one tool per MCP tool; replaces the server's previous set."""
        if not self.tool_manager:
            return []
        for old_name in self._mcp_server_tools.pop(server_name, []):
            self.tool_manager.remove_tool(old_name)
            self._mcp_tool_targets.pop(old_name, None)
        names: List[str] = []
        for tool in tools:
            mcp_name = str(tool.get("name") or "")
            if not mcp_name:
                continue
            public_name = self._mcp_tool_name(server_name, mcp_name)
            schema = tool.get("inputSchema") or tool.get("input_schema") or {}
            schema = {
                key: value
                for key, value in (schema if isinstance(schema, dict) else {}).items()
                if key != "$schema"
            }
            schema.setdefault("type", "object")
            schema.setdefault("properties", {})

            def make_call(server: str, name: str):
                @governed_tool(
                    deterministic=False, side_effects=False, domains=("mcp",)
                )
                def call(**arguments: Any) -> Dict[str, Any]:
                    return self._invoke_mcp_tool(server, name, arguments)

                call.__name__ = public_name
                return call

            description = str(tool.get("description") or "").strip()
            metadata = {
                "_id": public_name,
                "name": public_name,
                "description": (
                    f"{description} (MCP server '{server_name}', tool '{mcp_name}')"
                    if description
                    else f"MCP tool '{mcp_name}' on server '{server_name}'"
                ),
                "parameters": schema.get("properties") or {},
                "required": list(schema.get("required") or []),
                "input_schema": schema,
                "type": "function",
                "source": "mcp",
                "mcp_server": server_name,
                "mcp_tool": mcp_name,
            }
            if self.tool_manager.add_tool(
                {
                    "name": public_name,
                    "metadata": metadata,
                    "function": make_call(server_name, mcp_name),
                    "type": "function",
                }
            ):
                names.append(public_name)
                self._mcp_tool_targets[public_name] = (server_name, mcp_name)
        self._mcp_server_tools[server_name] = names
        self._index_mcp_tools(server_name, tools)
        return names

    def _toolbox_search(self):
        """Search-only access to the toolbox memory the provider keeps.

        An agent built without a Toolbox still has its tools there (and its
        MCP servers' tools, see _index_mcp_tools), so the tool router can rank
        them by meaning. This registers and stores nothing.
        """
        if self.memory_provider is None:
            return None
        from ..long_term.procedural.toolbox import Toolbox

        return Toolbox(self.memory_provider, agent_id=self.agent_id)

    def _keep_mcp_runs_as_workflows(self) -> None:
        """Runs that act through MCP tools are kept as workflow memory.

        Like continual learning above, an agent that operates other systems
        keeps each run's steps (tool, arguments, result) as procedural memory,
        so a task can be recalled and, with continual learning, become a
        skill. An agent configured with no memory types stays stateless.
        """
        if (
            self.memory_provider is not None
            and self.active_memory_types
            and MemoryType.WORKFLOW_MEMORY not in self.active_memory_types
        ):
            self.active_memory_types.append(MemoryType.WORKFLOW_MEMORY)
            self._runtime_memory_types.add(MemoryType.WORKFLOW_MEMORY)

    def _index_mcp_tools(self, server_name: str, tools: List[Dict[str, Any]]) -> None:
        """Store the server's tools in toolbox memory, searchable by meaning.

        The router then ranks them by what a request means. Steady state is
        one read per server (see MCPToolIndex), and new tools are embedded
        off the request path; until then clear keyword matches fill the
        router's free slots.
        No tools means none were listed yet (an empty cache), not that the
        server has none, so nothing is removed.
        """
        tools = list(tools or [])
        if tools:
            self._update_mcp_tool_index(
                server_name,
                lambda index: index.sync(server_name, tools, self._mcp_tool_name),
            )

    def _forget_mcp_tools(self, server_name: str) -> None:
        """Remove a disconnected server's tools from toolbox memory."""
        self._update_mcp_tool_index(
            server_name, lambda index: index.remove_server(server_name)
        )

    def _update_mcp_tool_index(self, server_name: str, change) -> None:
        if self.memory_provider is None or not self.agent_id:
            return
        from ..mcp.tool_index import MCPToolIndex

        index = MCPToolIndex(self.memory_provider, self.agent_id)

        def run() -> None:
            with self._mcp_index_lock:
                try:
                    change(index)
                except Exception as exc:
                    logger.warning(
                        "MCP tool index for %s was not updated: %s", server_name, exc
                    )

        if self._mcp_index_in_background:
            threading.Thread(
                target=run, name=f"mcp-tool-index-{server_name}", daemon=True
            ).start()
        else:
            run()

    def _unregister_mcp_tools(self) -> None:
        """Remove the MCP facade tools when no connection remains configured."""
        if not self.tool_manager:
            return
        # An empty saved MCP configuration is applied at CLI startup even when
        # no MCP tools have been registered. Cleanup must also tolerate tools
        # removed individually before a server is disconnected.
        registered = set(self.tool_manager.list_tools())
        for tool_name in (
            "list_mcp_servers",
            "mcp_list_tools",
            "mcp_call_tool",
            "mcp_list_resources",
            "mcp_list_resource_templates",
            "mcp_read_resource",
            "mcp_list_prompts",
            "mcp_get_prompt",
        ):
            if tool_name not in registered:
                continue
            try:
                self.tool_manager.remove_tool(tool_name)
            except Exception:
                pass
        for server_name, names in self._mcp_server_tools.items():
            for tool_name in names:
                if tool_name in registered:
                    self.tool_manager.remove_tool(tool_name)
            self._forget_mcp_tools(server_name)
        self._mcp_server_tools = {}
        self._mcp_tool_targets = {}
        self._mcp_tools_registered = False

    def with_capability_requests(self, enabled: bool = True) -> "MemAgent":
        """Whether the agent may ask for a capability it lacks.

        On (the default), an agent without web search, email and so on has a
        ``request_capability`` tool and a note in its prompt listing what is
        not set up, so it says so instead of improvising. Off, it has
        neither: for a host that has no way to connect anything.
        """
        self.capability_requests = bool(enabled)
        if not self.tool_manager:
            return self
        if self.capability_requests:
            self._register_capability_tools()
        elif "request_capability" in (self.tool_manager.list_tools() or []):
            self.tool_manager.remove_tool("request_capability")
        return self

    def with_this_computer(self, enabled: bool = True) -> "MemAgent":
        """Whether the agent may read facts about the computer it runs on.

        On, it has a ``list_drives`` tool: each drive's name, size, used and
        free space (never the files on it). Off by default, because an agent
        that answers other people runs on a server whose drives are not
        theirs to see; the CLI turns it on, where the person asking sits at
        this computer. It is a setting of the session, not saved with the
        agent.
        """
        from .. import this_computer

        self.this_computer = bool(enabled)
        if not self.tool_manager:
            return self
        if self.this_computer:
            # A saved copy (metadata, no function) must not stand in for it.
            if not self.tool_manager.get_tool_callable(this_computer.TOOL_NAME):
                self.tool_manager.add_tool(
                    governed_tool(
                        deterministic=False, side_effects=False, domains=("computer",)
                    )(this_computer.list_drives)
                )
        elif this_computer.TOOL_NAME in (self.tool_manager.list_tools() or []):
            self.tool_manager.remove_tool(this_computer.TOOL_NAME)
        return self

    def with_mcp_servers(
        self,
        mcp_servers: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]],
    ):
        """Replace MCP server configuration at runtime and preserve secrets safely."""
        self.mcp_servers = self.mcp_manager.configure_servers(mcp_servers or [])
        if self.mcp_servers:
            self._register_mcp_tools()
        else:
            self._unregister_mcp_tools()
        return self

    def with_connectors(self, *names: Union[str, Dict[str, Any]]):
        """Switch account connectors on for this agent, keeping its other
        MCP servers. ``agent.with_connectors("notion", "github")``."""
        from ..mcp import connectors as account_connectors

        choices: List[Any] = []
        for item in names:
            choices.extend(item if isinstance(item, (list, tuple)) else [item])
        return self.with_mcp_servers(
            account_connectors.with_connectors(self.mcp_manager.server_dicts(), choices)
        )

    def with_entity_memory(
        self, enabled: bool = True, *, capture: Any = "keep", policy: Any = "keep"
    ):
        """
        Enable or disable entity memory support at runtime.

        Args:
            enabled: True to expose entity memory tools/context, False to disable.
            capture: Background capture of entity facts from each user
                message. ``None`` (the default setting) captures when the
                agent has its own background model; ``False`` turns it off;
                ``True`` captures on the chat model when there is no
                background model. Left out, the current setting stays.
            policy: An :class:`~memorizz.memagent.entity_policy.EntityPolicy`
                or its fields as a dict (``self_identity_key``, ``subjects``),
                ``None`` for the default. Left out, the current one stays.

        Returns:
            Self for chaining.
        """
        if policy != "keep":
            from .entity_policy import EntityPolicy

            self.entity_policy = EntityPolicy.from_value(policy)
            self._sync_entity_write_tool()
        if capture != "keep":
            from dataclasses import replace as replace_config

            from .memory_routing import _capture_setting

            self.memory_routing = replace_config(
                self.memory_routing, entity_capture=_capture_setting(capture)
            )
        manager_ready = (
            self.entity_memory_manager and self.entity_memory_manager.is_enabled()
        )

        if enabled:
            if not manager_ready:
                logger.warning(
                    "Cannot enable entity memory: memory provider does not support it."
                )
                self._entity_memory_enabled = False
                return self

            if not self._entity_memory_enabled:
                self._entity_memory_enabled = True
                self._register_entity_memory_tools()
        else:
            if self._entity_memory_enabled:
                self._entity_memory_enabled = False
                self._unregister_entity_memory_tools()

        # The saved memory types carry the switch, so a reload neither turns
        # entity memory back on (assistant mode includes it) nor drops it.
        if enabled and MemoryType.ENTITY_MEMORY not in self.active_memory_types:
            self.active_memory_types.append(MemoryType.ENTITY_MEMORY)
        elif not enabled and MemoryType.ENTITY_MEMORY in self.active_memory_types:
            self.active_memory_types.remove(MemoryType.ENTITY_MEMORY)
        return self

    def with_internet_access_provider(
        self, provider: Optional["InternetAccessProvider"]
    ):
        """
        Attach or detach an internet access provider.

        Args:
            provider: InternetAccessProvider instance or None to disable.

        Returns:
            Self for chaining.
        """
        if not self.internet_access_manager:
            self.internet_access_manager = InternetAccessManager(provider)
        else:
            self.internet_access_manager.set_provider(provider)

        # Reset failure tracking whenever provider changes
        self._internet_access_failure_count = 0
        self._internet_access_disabled_reason = None
        self._internet_access_disabled_until = None

        # A different provider brings different tools, so start again.
        self._unregister_internet_access_tools()
        if provider:
            self._register_internet_access_tools()

        return self

    def with_skills_marketplace_provider(
        self,
        provider: Optional[Union[str, Dict[str, Any]]],
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Attach or detach a skills marketplace provider.

        Args:
            provider: Provider name (currently ``"skillsmp"``), provider config dict,
                or None to disable.
            config: Optional provider config. Used only when ``provider`` is a string.

        Returns:
            Self for chaining.
        """
        provider_name = ""
        provider_config: Dict[str, Any] = {}

        if isinstance(provider, dict):
            provider_name = _provider_name(provider)
            provider_config = {k: v for k, v in provider.items() if k != "provider"}
            if isinstance(config, dict):
                provider_config.update(config)
        else:
            provider_name = _provider_name(provider)
            if isinstance(config, dict):
                provider_config = dict(config)

        if not provider_name:
            self._skills_marketplace_provider_name = None
            self._skills_marketplace_config = {}
            self._unregister_skills_marketplace_tools()
            return self

        if provider_name not in SKILLS_MARKETPLACE_PROVIDERS:
            raise ValueError(
                f"Unknown skills marketplace provider '{provider_name}'. "
                "Supported providers: skillsmp, vercel."
            )

        self._skills_marketplace_provider_name = provider_name
        self._skills_marketplace_config = self._build_skills_marketplace_config(
            provider_name,
            provider_config,
        )
        self._register_skills_marketplace_tools()
        return self

    def has_skills_marketplace(self) -> bool:
        """Return True if a skills marketplace provider is configured."""
        return bool(self._skills_marketplace_provider_name)

    def get_skills_marketplace_provider_name(self) -> Optional[str]:
        """Return the active skills marketplace provider name, if any."""
        return self._skills_marketplace_provider_name

    def get_skills_marketplace_config(self) -> Optional[Dict[str, Any]]:
        """Return active skills marketplace config if configured."""
        if not self.has_skills_marketplace():
            return None
        return dict(self._skills_marketplace_config)

    def has_internet_access(self) -> bool:
        """Return True if an internet provider is configured."""
        return bool(
            self.internet_access_manager
            and self.internet_access_manager.is_enabled()
            and not self._internet_access_block_reason()
        )

    def get_internet_access_provider_name(self) -> Optional[str]:
        """Return the active internet provider name, if any."""
        if not self.internet_access_manager:
            return None
        return self.internet_access_manager.get_provider_name()

    def search_internet(
        self, query: str, max_results: int = 5, **kwargs
    ) -> List[Dict[str, Any]]:
        """Expose direct search helper for callers."""
        if not self.has_internet_access():
            reason = (
                self._internet_access_disabled_reason
                or "No internet access provider configured"
            )
            raise ValueError(reason)
        return self.internet_access_manager.search(
            query=query, max_results=max_results, **kwargs
        )

    def fetch_url(self, url: str, **kwargs) -> Dict[str, Any]:
        """Expose direct fetch helper."""
        if not self.has_internet_access():
            reason = (
                self._internet_access_disabled_reason
                or "No internet access provider configured"
            )
            raise ValueError(reason)
        return self.internet_access_manager.fetch_url(url=url, **kwargs)

    # --- Automations (durable scheduling) ---

    def has_automations(self) -> bool:
        """Return True when automation storage + tools are available for this agent."""
        return bool(
            getattr(self, "automation_manager", None)
            and self.automation_manager.is_enabled()
        )

    def _require_automations(self) -> "AutomationManager":
        """Internal: raise ValueError if automations unavailable, else return manager."""
        if not self.has_automations():
            raise ValueError(
                "Automations are not available. Use a filesystem, MongoDB, or "
                "Oracle memory provider with automations_enabled=True."
            )
        return self.automation_manager

    def create_automation(
        self,
        name: str,
        schedule_type: str,
        *,
        query_template: str,
        cron_expr: Optional[str] = None,
        interval_seconds: Optional[int] = None,
        timezone: Optional[str] = None,
        memory_id: Optional[str] = None,
        whatsapp_to: Optional[List[str]] = None,
        max_run_seconds: int = 900,
        retry_max_attempts: int = 1,
        retry_backoff_seconds: int = 60,
        misfire_policy: str = "skip",
    ) -> "AutomationJob":
        """Create a scheduled automation job for this agent.

        Args:
            name: Human-readable job name (e.g. "Daily briefing").
            schedule_type: One of "cron", "interval", or "one_shot". A
                one_shot runs once, after interval_seconds if given.
            query_template: The prompt template to run. Supports placeholders:
                {today_iso}, {scheduled_for_iso}, {now_utc_iso}, {timezone}.
            cron_expr: 5-field cron expression (required when schedule_type="cron").
            interval_seconds: Seconds between runs (required when schedule_type="interval").
            timezone: IANA timezone name. Falls back to agent's default_timezone,
                then the MEMORIZZ_DEFAULT_TIMEZONE env var. Required for cron;
                other schedules can use this machine's timezone.
            memory_id: Memory ID for the automation's conversation thread.
                Auto-generated if not provided.
            whatsapp_to: List of WhatsApp recipient numbers. When provided,
                results are delivered via WhatsApp/Twilio.
            max_run_seconds: Maximum execution time per run (default 900).
            retry_max_attempts: Number of retry attempts on failure (default 1).
            retry_backoff_seconds: Backoff between retries (default 60).
            misfire_policy: What to do on missed runs: "skip" or "run".

        Returns:
            The created AutomationJob instance.

        Raises:
            ValueError: If automations are unavailable, timezone is invalid,
                or required parameters are missing.

        Example::

            job = agent.create_automation(
                name="Morning News Digest",
                schedule_type="cron",
                cron_expr="0 8 * * *",
                timezone="America/New_York",
                query_template="Give me today's top 5 tech news for {today_iso}",
            )
            print(f"Created job {job.job_id}, next run: {job.next_run_at}")
        """
        mgr = self._require_automations()
        store = mgr.store

        from ..automation.models import AutomationJob as _AutomationJob
        from ..automation.schedule import (
            compute_next_run_at,
            local_timezone_name,
            utcnow,
            validate_timezone_name,
        )

        # Resolve timezone: explicit > agent default > env var > this machine
        # (not for cron, which needs one named)
        tz_name = (timezone or "").strip()
        if not tz_name:
            tz_name = (getattr(self, "default_timezone", None) or "").strip()
        if not tz_name:
            tz_name = os.environ.get("MEMORIZZ_DEFAULT_TIMEZONE", "").strip()
        if not tz_name and str(schedule_type or "").strip().lower() != "cron":
            # Only a cron time means anything in a timezone. On a server this
            # machine's would be a silent guess, so a cron job has to say.
            tz_name = local_timezone_name() or "UTC"
        if not tz_name:
            raise ValueError(
                "timezone is required. Pass it explicitly, set default_timezone "
                "on the agent, or set the MEMORIZZ_DEFAULT_TIMEZONE env var."
            )
        validate_timezone_name(tz_name)

        if not name or not name.strip():
            raise ValueError("name is required")
        if not query_template or not query_template.strip():
            raise ValueError("query_template is required")

        now_utc = utcnow()
        next_run = compute_next_run_at(
            schedule_type=schedule_type,
            cron_expr=cron_expr,
            interval_seconds=interval_seconds,
            tz_name=tz_name,
            after_utc=now_utc,
        )

        resolved_memory_id = (memory_id or "").strip() or str(uuid.uuid4())

        # Normalize WhatsApp recipients
        to_list: List[str] = []
        if whatsapp_to:
            seen: Set[str] = set()
            items = whatsapp_to if isinstance(whatsapp_to, list) else [whatsapp_to]
            for item in items:
                text = str(item or "").strip()
                if not text:
                    continue
                val = (
                    text if text.lower().startswith("whatsapp:") else f"whatsapp:{text}"
                )
                if val not in seen:
                    seen.add(val)
                    to_list.append(val)

        job = _AutomationJob(
            job_id=str(uuid.uuid4()),
            agent_id=self.agent_id,
            name=name.strip(),
            enabled=True,
            schedule_type=schedule_type,
            cron_expr=cron_expr,
            interval_seconds=interval_seconds,
            timezone=tz_name,
            start_at=now_utc,
            next_run_at=next_run,
            misfire_policy=misfire_policy,
            max_run_seconds=max_run_seconds,
            retry_max_attempts=retry_max_attempts,
            retry_backoff_seconds=retry_backoff_seconds,
            action_type="agent_query",
            action_config={
                "query_template": query_template.strip(),
                "memory_id": resolved_memory_id,
            },
            delivery_type="whatsapp_twilio" if to_list else "in_chat",
            delivery_config={"whatsapp_to": to_list} if to_list else {},
        )

        return store.create_job(job)

    def list_automations(
        self, *, enabled: Optional[bool] = None
    ) -> List["AutomationJob"]:
        """List automation jobs belonging to this agent.

        Args:
            enabled: Filter by enabled state. None returns all jobs.

        Returns:
            List of AutomationJob instances.
        """
        mgr = self._require_automations()
        return mgr.store.list_jobs(agent_id=self.agent_id, enabled=enabled)

    def get_automation(self, job_id: str) -> Optional["AutomationJob"]:
        """Get a single automation job by ID.

        Args:
            job_id: The job identifier.

        Returns:
            AutomationJob if found, None otherwise.
        """
        mgr = self._require_automations()
        return mgr.store.get_job(job_id)

    def pause_automation(self, job_id: str) -> "AutomationJob":
        """Pause a running automation job.

        Args:
            job_id: The job identifier to pause.

        Returns:
            The updated AutomationJob with enabled=False.
        """
        mgr = self._require_automations()
        return mgr.store.pause_job(job_id)

    def resume_automation(self, job_id: str) -> "AutomationJob":
        """Resume a paused automation job.

        Args:
            job_id: The job identifier to resume.

        Returns:
            The updated AutomationJob with enabled=True.
        """
        mgr = self._require_automations()
        return mgr.store.resume_job(job_id)

    def delete_automation(self, job_id: str) -> bool:
        """Permanently delete an automation job.

        Args:
            job_id: The job identifier to delete.

        Returns:
            True if the job was deleted, False if not found.
        """
        mgr = self._require_automations()
        return mgr.store.delete_job(job_id)

    def trigger_automation(self, job_id: str) -> "AutomationJob":
        """Trigger an immediate run of an automation job.

        Sets next_run_at to now and enables the job so the worker picks
        it up on its next poll cycle.

        Args:
            job_id: The job identifier to trigger.

        Returns:
            The updated AutomationJob.
        """
        mgr = self._require_automations()
        from ..automation.schedule import utcnow

        now = utcnow()
        return mgr.store.update_job(
            job_id,
            {
                "next_run_at": now,
                "enabled": True,
                "locked_by": None,
                "lock_expires_at": None,
            },
        )

    def list_automation_runs(
        self, job_id: str, *, limit: int = 50
    ) -> List["AutomationRun"]:
        """List execution history for a specific automation job.

        Args:
            job_id: The job identifier.
            limit: Maximum number of runs to return (default 50).

        Returns:
            List of AutomationRun instances, most recent first.
        """
        mgr = self._require_automations()
        return mgr.store.list_runs(job_id, limit=limit)

    # --- Sandbox access ---

    # --- Meta-harness access ---

    def with_meta_harness(
        self,
        meta_harness: Any = None,
        *,
        mode: str = "delegate",
        default_harness: str = "auto",
        config: Optional[Dict[str, Any]] = None,
    ) -> "MemAgent":
        """Attach or replace the external agent meta-harness at runtime."""
        normalized = str(mode or "delegate").strip().lower()
        if normalized not in {"delegate", "runtime"}:
            raise ValueError("meta-harness mode must be delegate or runtime")
        if meta_harness is None:
            from ..metaharness import MetaHarness

            meta_harness = MetaHarness.from_env(
                memory_provider=self.memory_provider,
                agent=self,
                approval_store=self.approval_store,
            )
            self._owns_meta_harness = True
        self.meta_harness = meta_harness
        self.meta_harness_mode = normalized
        self.default_harness = (
            str(default_harness or "auto").strip().lower().replace("_", "-")
        )
        self.harness_config = dict(config or {})
        if normalized == "delegate":
            self._register_meta_harness_tools()
        return self

    def run_on_harness(
        self,
        query: str,
        *,
        workspace: Optional[str] = None,
        harness: Optional[str] = None,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        write: Optional[bool] = None,
        verification_command: Optional[str] = None,
        execution_backend: Optional[str] = None,
        model_initiated: bool = False,
        parent_run: Optional[Dict[str, Any]] = None,
        on_start: Optional[Callable[[str], None]] = None,
    ):
        """Execute a complete turn through a configured harness.

        ``parent_run`` is what this turn may use without another approval: an
        approved MemAgent harness run it is a delegate's share of (``run_id``)
        or an access grant from the playground (``grant_id``). Its workspace
        is used when none is configured, and the run may use what was
        approved (network, MemoRizz MCP, subagents, edits) unless the
        delegate's own harness permissions are narrower. ``on_start``
        receives the new run's ID before it starts. When the current turn is
        canceled, the harness run is canceled too.
        """
        if self.meta_harness is None:
            raise ValueError("No meta-harness is configured")
        from ..metaharness import (
            HarnessBudget,
            HarnessPermissions,
            HarnessTask,
            VerificationSpec,
        )

        memory_id, thread_id = self._resolve_execution_state(memory_id, thread_id)
        configured = dict(self.harness_config or {})
        parent = dict(parent_run or {})
        resolved_workspace = str(
            workspace
            or (context or {}).get("workspace")
            or configured.get("workspace")
            or parent.get("workspace")
            or os.getcwd()
        )
        permission_config = dict(configured.get("permissions") or {})
        if write is not None:
            permission_config["workspace_mode"] = "direct" if write else "read_only"
        granted = dict(parent.get("permissions") or {})
        covered = bool((parent.get("run_id") or parent.get("grant_id")) and granted)
        if covered:
            # Covered by the parent run's approval (or the playground grant):
            # the same network, MCP, subagent and edit access, unless this
            # delegate's own harness permissions ask for less.
            for key in ("network", "mcp_access", "allow_subagents", "workspace_mode"):
                permission_config.setdefault(key, granted.get(key))
            permission_config = {
                k: v for k, v in permission_config.items() if v is not None
            }
            if granted.get("workspace_mode") != "direct":
                permission_config["workspace_mode"] = "read_only"
            if (
                granted.get("network") != "full"
                and permission_config.get("network") == "full"
            ):
                permission_config["network"] = granted.get("network") or "none"
            permission_config["require_approval"] = False
        permissions = HarnessPermissions.from_value(permission_config)
        budget = HarnessBudget.from_value(configured.get("budget"))
        verification = VerificationSpec.from_value(
            {
                **dict(configured.get("verification") or {}),
                **(
                    {"command": verification_command, "required": True}
                    if verification_command
                    else {}
                ),
            }
        )
        metadata = dict(configured.get("metadata") or {})
        # A MemAgent must never route a tool or full turn back into the same
        # in-process adapter. The router compares this ID with the wrapped
        # native agent while still allowing an explicitly different MemAgent.
        metadata["origin_agent_id"] = self.agent_id
        metadata["model_initiated"] = bool(model_initiated)
        if parent.get("run_id"):
            metadata["parent_run_id"] = str(parent["run_id"])
        if covered and parent.get("grant_id"):
            metadata["access_grant_id"] = str(parent["grant_id"])
        if execution_backend:
            metadata["execution_backend"] = execution_backend
        task = HarnessTask(
            task=query,
            workspace=resolved_workspace,
            harness=harness or self.default_harness,
            memory_id=memory_id,
            user_id=user_id,
            thread_id=thread_id,
            agent_id=self.agent_id,
            model=configured.get("model"),
            mode=self.meta_harness_mode or "delegate",
            permissions=permissions,
            budget=budget,
            verification=verification,
            output_schema=configured.get("output_schema"),
            context=dict(context or {}),
            metadata=metadata,
        )
        meta_harness = self.meta_harness
        # The run is one opaque call; when it belongs to a streamed reply (a
        # harness turn, a delegate's share, or the run_harness_task tool),
        # relay its progress so the stream says more than "working" until it
        # returns.
        stream_session = current_stream.get() or progress_stream.get()
        # A delegate's run is named after the delegate and tied to its step.
        delegation = (context or {}).get("delegation") or {}
        delegated_task = (
            delegation.get("task_id") if isinstance(delegation, dict) else None
        )
        persona = getattr(self, "persona", None)
        progress = (
            HarnessProgress(
                stream_session,
                meta_harness,
                task.harness,
                delegate=(
                    getattr(self, "name", None)
                    or getattr(persona, "name", None)
                    or str(self.agent_id)[:8]
                )
                if delegated_task
                else None,
                span_id=f"delegate:{delegated_task}" if delegated_task else None,
            )
            if stream_session is not None
            else None
        )
        for callback in (on_start, progress.start if progress else None):
            if callback is None:
                continue
            try:
                callback(task.run_id)
            except Exception:
                logger.debug("Harness run start callback failed", exc_info=True)
        check_cancelled()
        token = current_cancellation.get()

        def stop_run() -> None:
            try:
                meta_harness.cancel(task.run_id, before_start=True)
            except Exception:
                logger.debug(
                    "Could not cancel harness run %s", task.run_id, exc_info=True
                )

        unregister = token.register(stop_run) if token is not None else None
        try:
            result = meta_harness.run(task)
        finally:
            if unregister is not None:
                unregister()
            if progress is not None:
                progress.stop()
        if result.status.value == "succeeded" and result.final_response:
            self._record_interaction(
                query,
                result.final_response,
                memory_id,
                thread_id,
                user_id=user_id,
            )
        return result

    def resume_harness_approval(self, proposal_id: str):
        """Consume an approved run envelope and return structured evidence."""
        if self.meta_harness is None:
            raise ValueError("No meta-harness is configured")
        result = self.meta_harness.resume_approval(proposal_id)
        if result.status.value == "succeeded" and result.final_response:
            run = self.meta_harness.get_run(result.run_id) or {}
            task = dict(run.get("task") or {})
            self._record_interaction(
                str(task.get("task") or ""),
                result.final_response,
                task.get("memory_id"),
                task.get("thread_id"),
                user_id=task.get("user_id"),
            )
        return result

    def _register_meta_harness_tools(self) -> None:
        if not self.meta_harness or self._meta_harness_tools_registered:
            return

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=False,
            domains=("workspace", "metaharness"),
        )
        def run_harness_task(
            task: str,
            workspace: str,
            harness: str = "auto",
            write: bool = False,
            verification_command: Optional[str] = None,
            execution_backend: str = "local",
        ) -> Dict[str, Any]:
            """Delegate a bounded workspace task to an external agent harness.

            Write-capable, networked, or secret-bearing runs return a durable
            host approval proposal before execution.
            """
            result = self.run_on_harness(
                task,
                workspace=workspace,
                harness=harness,
                memory_id=self._current_memory_id,
                thread_id=self._current_thread_id,
                user_id=self._current_user_id,
                write=write,
                verification_command=verification_command,
                execution_backend=execution_backend,
                model_initiated=True,
            )
            return result.to_dict()

        @governed_tool(
            deterministic=True,
            side_effects=False,
            domains=("metaharness",),
        )
        def get_harness_run(run_id: str) -> Dict[str, Any]:
            """Read one durable harness run and its verification result."""
            value = self.meta_harness.get_run(run_id)
            return value or {"ok": False, "error_code": "run_not_found"}

        @governed_tool(
            deterministic=True,
            side_effects=False,
            domains=("metaharness",),
        )
        def list_agent_harnesses() -> Dict[str, Any]:
            """List configured harnesses and current capability probes."""
            values = self.meta_harness.list_harnesses()
            return {"ok": True, "harnesses": values, "count": len(values)}

        for tool in (run_harness_task, get_harness_run, list_agent_harnesses):
            self.tool_manager.add_tool(tool)
        self._meta_harness_tools_registered = True

    def with_sandbox_provider(
        self,
        provider: Optional[Union[str, Dict[str, Any], "SandboxProvider"]],
    ):
        """
        Attach or detach a sandbox code execution provider.

        Args:
            provider: A provider name string (``"e2b"``, ``"daytona"``,
                ``"graalpy"``), a config dict, a SandboxProvider instance,
                or None to disable.

        Returns:
            Self for chaining.
        """
        if provider is not None:
            if not self.sandbox_manager:
                self.sandbox_manager = SandboxManager.from_config(provider)
            else:
                # Re-create from new config
                new_manager = SandboxManager.from_config(provider)
                self.sandbox_manager.set_provider(new_manager.provider)
            self._register_sandbox_tools()
        else:
            self._unregister_sandbox_tools()
            if self.sandbox_manager:
                self.sandbox_manager.close()
                self.sandbox_manager = None

        return self

    def has_sandbox(self) -> bool:
        """Return True if a sandbox provider is configured."""
        return bool(self.sandbox_manager and self.sandbox_manager.is_enabled())

    def get_sandbox_provider_name(self) -> Optional[str]:
        """Return the active sandbox provider name, if any."""
        if not self.sandbox_manager:
            return None
        return self.sandbox_manager.get_provider_name()

    def execute_code(self, code: str, language: str = "python", **kwargs) -> str:
        """Expose direct code execution helper for callers."""
        if not self.has_sandbox():
            raise ValueError("No sandbox provider configured")
        result = self.sandbox_manager.execute_code(
            code=code, language=language, **kwargs
        )
        return result.to_json()

    def _register_sandbox_tools(self):
        """Register tools that expose sandbox code execution."""
        if not (
            self.tool_manager
            and self.sandbox_manager
            and self.sandbox_manager.is_enabled()
        ):
            return

        if self._sandbox_tools_registered:
            return

        for tool_func in self.sandbox_manager.get_tools():
            self.tool_manager.add_tool(tool_func)

        self._sandbox_tools_registered = True
        logger.info(
            "Registered sandbox tools (provider: %s)",
            self.sandbox_manager.get_provider_name(),
        )

    def _unregister_sandbox_tools(self):
        """Remove sandbox tools from the tool manager."""
        if not self._sandbox_tools_registered or not self.tool_manager:
            return

        for tool_name in self._sandbox_tool_names:
            self.tool_manager.remove_tool(tool_name)

        self._sandbox_tools_registered = False
        logger.info("Unregistered sandbox tools")

    # --- Browser control ---

    def with_browser_control(
        self,
        provider: Optional[Union[str, Dict[str, Any], "BrowserControlProvider"]],
    ):
        """Attach or detach a browser-control provider.

        The registered ``browser_control`` tool is always governed as
        nondeterministic, side-effecting, and approval-required because a
        browser task may click, type, submit, purchase, publish, or delete.
        """
        if provider is not None:
            new_manager = BrowserControlManager.from_config(provider)
            if self.browser_control_manager is None:
                self.browser_control_manager = new_manager
            else:
                self.browser_control_manager.set_provider(new_manager.provider)
            self.browser_control_config = new_manager.get_provider_config()
            self._browser_control_init_error = None
            self._register_browser_control_tools()
        else:
            self._unregister_browser_control_tools()
            if self.browser_control_manager is not None:
                self.browser_control_manager.close()
                self.browser_control_manager = None
            self.browser_control_config = None
            self._browser_control_init_error = None
        return self

    def with_browser_control_provider(
        self,
        provider: Optional[Union[str, Dict[str, Any], "BrowserControlProvider"]],
    ):
        """Compatibility alias for :meth:`with_browser_control`."""
        return self.with_browser_control(provider)

    def has_browser_control(self) -> bool:
        """Return whether a usable browser-control provider is attached."""
        return bool(
            self.browser_control_manager and self.browser_control_manager.is_enabled()
        )

    def get_browser_control_provider_name(self) -> Optional[str]:
        if self.browser_control_manager is None:
            return None
        return self.browser_control_manager.get_provider_name()

    def run_browser_task(
        self,
        task: str,
        *,
        max_steps: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> str:
        """Run a browser task directly as trusted host code.

        Model calls use the separately registered ``browser_control`` tool and
        pass through durable approval. This direct helper is for application
        hosts that have already made their own authorization decision.
        """
        if not self.has_browser_control():
            raise ValueError("No browser-control provider configured")
        return self.browser_control_manager.run_task(
            task, max_steps=max_steps, timeout=timeout
        ).to_json()

    def _register_browser_control_tools(self) -> None:
        if not (
            self.tool_manager
            and self.browser_control_manager
            and self.browser_control_manager.is_enabled()
        ):
            return
        if self._browser_control_tools_registered:
            return
        for tool_func in self.browser_control_manager.get_tools():
            self.tool_manager.add_tool(tool_func)
        self._browser_control_tools_registered = True
        logger.info(
            "Registered browser-control tool (provider: %s)",
            self.browser_control_manager.get_provider_name(),
        )

    def _unregister_browser_control_tools(self) -> None:
        if not self._browser_control_tools_registered or not self.tool_manager:
            return
        for tool_name in self._browser_control_tool_names:
            self.tool_manager.remove_tool(tool_name)
        self._browser_control_tools_registered = False
        logger.info("Unregistered browser-control tool")

    # --- Self-awareness access ---

    def with_self_aware(
        self, enabled: bool = True, config: Optional[Dict[str, Any]] = None
    ):
        """
        Enable or disable self-awareness host codebase tools.

        Args:
            enabled: Whether self-aware tools should be exposed to the agent.
            config: Optional self-aware policy/config override.

        Returns:
            Self for chaining.
        """
        if (
            not hasattr(self, "self_awareness_manager")
            or not self.self_awareness_manager
        ):
            self.self_awareness_manager = SelfAwarenessManager(config=config)
        elif isinstance(config, dict):
            self.self_awareness_manager.configure(config)
        elif config is not None:
            logger.warning(
                "Ignoring non-dict self_aware_config payload: %s",
                type(config).__name__,
            )

        self.self_aware = bool(enabled)
        self.self_aware_config = self.self_awareness_manager.get_config()

        if self.self_aware:
            self._register_self_aware_tools()
        else:
            self._unregister_self_aware_tools()
        self._sync_own_source()

        return self

    def has_own_source(self) -> bool:
        """True when this agent keeps its own copy of the MemoRizz source."""
        return bool(
            self.has_self_awareness()
            and self.self_awareness_manager.get_config().get("own_source")
        )

    def self_source(self):
        """This agent's versioned copy of the MemoRizz source.

        The copy is made the first time it is asked for. Edits there never
        touch the installed package; see ``memorizz.memagent.self_source``."""
        from .self_source import SelfSource

        return SelfSource(self.agent_id)

    def self_errors(self, limit: int = 20) -> List[Dict[str, Any]]:
        """This agent's recent errors: its error log and failed trace steps."""
        from .self_repair import recent_failures

        return recent_failures(self, limit)

    def recommend_self_fix(
        self, focus: Optional[str] = None, on_step: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """Have the coding model read this agent's errors and its source, and
        say what is wrong and how to fix it. Nothing is changed."""
        from .self_repair import SelfRepair

        self._require_own_source()
        return SelfRepair(self, on_step=on_step).recommend(focus)

    def fix_self(
        self,
        recommendation: Optional[str] = None,
        focus: Optional[str] = None,
        on_step: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """Have the coding model make a fix in this agent's copy of the
        source, check it, and keep it as a new version."""
        from .self_repair import SelfRepair

        self._require_own_source()
        return SelfRepair(self, on_step=on_step).fix(recommendation, focus)

    def _require_own_source(self) -> None:
        if not self.has_own_source():
            raise ValueError(
                "This agent has no copy of its source. Turn it on with "
                "with_self_aware(True, {'own_source': True})."
            )

    def _sync_own_source(self) -> None:
        """Make the copy, watch for errors and offer the tools, or undo that."""
        from . import self_repair

        if not self.has_own_source():
            self_repair.unwatch(self.agent_id)
            self._unregister_own_source_tools()
            return
        try:
            self.self_source().ensure()
        except Exception as exc:
            logger.warning("Could not make the agent's copy of the source: %s", exc)
            return
        self_repair.watch(self.agent_id)
        self._register_own_source_tools()

    def _register_own_source_tools(self) -> None:
        if not self.tool_manager or getattr(
            self, "_own_source_tools_registered", False
        ):
            return

        def self_source_status() -> Dict[str, Any]:
            """Your own copy of the MemoRizz source: where it is, the version it started from, and the versions you have kept."""
            source = self.self_source()
            return {**source.status(), "kept_versions": source.versions()[:10]}

        def self_source_diff(version: str = "") -> Dict[str, Any]:
            """What changed in your copy of the source: one version by its ID, 'all' for everything since the install, or empty for edits not yet kept."""
            try:
                return {"ok": True, "diff": self.self_source().diff(version or None)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        def self_recent_errors(limit: int = 15) -> Any:
            """Your own recent errors: messages from your error log with the source files and lines, and the failed steps in your traces."""
            return self.self_errors(limit) or "No errors are recorded."

        def self_read_trace(turn_id: str) -> Any:
            """Every recorded step of one of your own turns, by its turn_id."""
            from .self_repair import read_trace

            return read_trace(self, turn_id) or "No steps are recorded for that turn."

        def self_recommend_fix(focus: str = "") -> Dict[str, Any]:
            """Have your coding model read your recent errors and your source, and report the problem, its cause and a recommended fix. Changes nothing."""
            try:
                return {"ok": True, **self.recommend_self_fix(focus or None)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        @governed_tool(
            requires_approval=True,
            side_effects=True,
            deterministic=False,
            domains=("self_aware", "workspace"),
        )
        def self_apply_fix(recommendation: str = "", focus: str = "") -> Dict[str, Any]:
            """Have your coding model make a fix in your own copy of the source, check it, and keep it as a new version. Pass the recommendation you were given."""
            try:
                return {
                    "ok": True,
                    **self.fix_self(recommendation or None, focus or None),
                }
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        tools = (
            self_source_status,
            self_source_diff,
            self_recent_errors,
            self_read_trace,
            self_recommend_fix,
            self_apply_fix,
        )
        for tool in tools:
            self.tool_manager.add_tool(tool)
        self._own_source_tool_names = tuple(tool.__name__ for tool in tools)
        self._own_source_tools_registered = True

    def _unregister_own_source_tools(self) -> None:
        if not getattr(self, "_own_source_tools_registered", False):
            return
        for tool_name in getattr(self, "_own_source_tool_names", ()):
            self.tool_manager.remove_tool(tool_name)
        self._own_source_tools_registered = False

    def has_self_awareness(self) -> bool:
        """Return True when self-aware tooling is enabled."""
        return bool(
            self.self_aware
            and hasattr(self, "self_awareness_manager")
            and self.self_awareness_manager
        )

    def get_self_aware_config(self) -> Dict[str, Any]:
        """Return normalized self-aware configuration."""
        if (
            not hasattr(self, "self_awareness_manager")
            or not self.self_awareness_manager
        ):
            return {}
        return self.self_awareness_manager.get_config()

    def _register_self_aware_tools(self):
        """Register self-aware host codebase tools."""
        if not self.tool_manager or not self.self_awareness_manager:
            return
        if self._self_aware_tools_registered:
            return

        def self_aware_list_roots() -> Dict[str, Any]:
            """List configured root paths and policy flags for self-awareness."""
            try:
                return self.self_awareness_manager.list_roots()
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        def self_aware_list_files(
            path: str = ".",
            recursive: bool = False,
            include_hidden: bool = False,
            max_entries: int = 500,
        ) -> Dict[str, Any]:
            """List files/directories under allowed self-aware roots."""
            try:
                return self.self_awareness_manager.list_files(
                    path=path,
                    recursive=recursive,
                    include_hidden=include_hidden,
                    max_entries=max_entries,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        def self_aware_read_file(
            path: str,
            start_line: int = 1,
            end_line: int = 400,
            max_chars: int = 30000,
        ) -> Dict[str, Any]:
            """Read a file under allowed roots with bounds."""
            try:
                return self.self_awareness_manager.read_file(
                    path=path,
                    start_line=start_line,
                    end_line=end_line,
                    max_chars=max_chars,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        def self_aware_search_files(
            pattern: str,
            path: str = ".",
            glob: str = "",
            max_results: int = 200,
        ) -> Dict[str, Any]:
            """Search files under allowed roots for a text pattern."""
            try:
                return self.self_awareness_manager.search_files(
                    pattern=pattern,
                    path=path,
                    glob=glob,
                    max_results=max_results,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=True,
            approval_reason="Writes a file on the host under the self-aware roots",
            domains=("self_aware", "workspace"),
        )
        def self_aware_write_file(
            path: str, content: str, mode: str = "overwrite"
        ) -> Dict[str, Any]:
            """Write a file under allowed roots when write policy is enabled."""
            try:
                return self.self_awareness_manager.write_file(
                    path=path, content=content, mode=mode
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=True,
            approval_reason="Deletes a path on the host under the self-aware roots",
            domains=("self_aware", "workspace"),
        )
        def self_aware_delete_path(
            path: str, recursive: bool = False, force: bool = False
        ) -> Dict[str, Any]:
            """Delete a file/path under allowed roots when delete policy is enabled."""
            try:
                return self.self_awareness_manager.delete_path(
                    path=path, recursive=recursive, force=force
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=True,
            approval_reason="Runs a host command under the self-aware roots",
            domains=("self_aware", "workspace"),
        )
        def self_aware_run_command(command: str, cwd: str = ".") -> Dict[str, Any]:
            """Run a guarded allowlisted host command under allowed roots."""
            try:
                return self.self_awareness_manager.run_command(command=command, cwd=cwd)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        self_aware_list_roots.__name__ = "self_aware_list_roots"
        self_aware_list_files.__name__ = "self_aware_list_files"
        self_aware_read_file.__name__ = "self_aware_read_file"
        self_aware_search_files.__name__ = "self_aware_search_files"
        self_aware_write_file.__name__ = "self_aware_write_file"
        self_aware_delete_path.__name__ = "self_aware_delete_path"
        self_aware_run_command.__name__ = "self_aware_run_command"

        self.tool_manager.add_tool(self_aware_list_roots)
        self.tool_manager.add_tool(self_aware_list_files)
        self.tool_manager.add_tool(self_aware_read_file)
        self.tool_manager.add_tool(self_aware_search_files)
        self.tool_manager.add_tool(self_aware_write_file)
        self.tool_manager.add_tool(self_aware_delete_path)
        self.tool_manager.add_tool(self_aware_run_command)
        self._self_aware_tools_registered = True
        logger.info("Registered self-awareness tools")

    def _unregister_self_aware_tools(self):
        """Remove self-aware tools from the tool manager."""
        if not self._self_aware_tools_registered or not self.tool_manager:
            return

        for tool_name in self._self_aware_tool_names:
            self.tool_manager.remove_tool(tool_name)
        self._self_aware_tools_registered = False
        logger.info("Unregistered self-awareness tools")

    def _resolve_execution_state(
        self,
        memory_id: Optional[str],
        thread_id: Optional[str],
        *,
        register_memory: bool = True,
    ) -> Tuple[str, str]:
        """Resolve active memory/thread IDs and keep thread state isolated."""
        _require_one_memory_id(memory_id)
        requested_memory_id = str(memory_id).strip() if memory_id else ""

        if requested_memory_id:
            resolved_memory_id = requested_memory_id
        elif self.multi_tenant:
            # A pooled server thread keeps the previous request's context;
            # never let one user's call inherit another's memory.
            raise ValueError(_MULTI_TENANT_MEMORY_REQUIRED)
        elif self._current_memory_id:
            resolved_memory_id = self._current_memory_id
        elif self.memory_ids:
            resolved_memory_id = str(self.memory_ids[0]).strip()
        else:
            resolved_memory_id = str(uuid.uuid4())

        self._current_memory_id = resolved_memory_id

        register_memory = (
            register_memory and not delegated_execution.get() and not self.multi_tenant
        )
        if (
            register_memory
            and resolved_memory_id
            and resolved_memory_id not in self.memory_ids
        ):
            self.memory_ids.append(resolved_memory_id)

        requested_thread_id = str(thread_id).strip() if thread_id else ""
        if requested_thread_id:
            resolved_thread_id = requested_thread_id
        else:
            resolved_thread_id = self._known_thread_id(resolved_memory_id)
            if not resolved_thread_id:
                resolved_thread_id = str(uuid.uuid4())
                logger.debug("Started new thread: %s", resolved_thread_id)
        self._remember_thread(resolved_memory_id, resolved_thread_id)

        # ContextVars copy values when an asyncio task is spawned. Copy before
        # mutation so sibling tasks never share the same inherited dict.
        thread_ids_by_memory = dict(self._thread_ids_by_memory)
        thread_ids_by_memory[resolved_memory_id] = resolved_thread_id
        self._thread_ids_by_memory = thread_ids_by_memory
        self._current_thread_id = resolved_thread_id

        if self.cache_manager:
            self.cache_manager.update_scope(
                agent_id=self.agent_id, memory_id=resolved_memory_id
            )

        if register_memory:
            self._ensure_agent_registered()

        return resolved_memory_id, resolved_thread_id

    def _ensure_agent_registered(self) -> None:
        """Fail-soft upsert of this logical agent and its current memories.

        Applications should not have to remember a separate ``save()`` call in
        order for observability to work. Registration remains fail-soft so a
        read-only provider or a transient database outage never blocks chat.
        """
        provider = self.memory_provider
        if (
            not self.auto_register
            or provider is None
            or not hasattr(provider, "store_memagent")
        ):
            return
        registered = self._registered_memory_ids
        memory_ids = self.memory_ids
        # Every turn of an existing conversation lands here: skip the set
        # rebuild when the (append-only) list has not grown.
        if (
            registered
            and len(memory_ids) == len(registered)
            and (not memory_ids or str(memory_ids[-1]) in registered)
        ):
            return
        desired_memory_ids = {str(item) for item in memory_ids if item}
        if desired_memory_ids.issubset(registered):
            return

        with self._registration_lock:
            memory_ids = [str(item) for item in self.memory_ids if item]
            desired_memory_ids = set(memory_ids)
            if desired_memory_ids.issubset(self._registered_memory_ids):
                return
            try:
                updater = getattr(provider, "update_memagent_memory_ids", None)
                if (
                    self._agent_record_stored or self._registered_memory_ids
                ) and callable(updater):
                    # The agent document already exists (a loaded agent's
                    # does); only its memory list grew, so patch that instead
                    # of rewriting it all with this instance's settings.
                    if not updater(self.agent_id, list(memory_ids)):
                        persistence.save_agent(self)
                else:
                    persistence.save_agent(self)
                self._registered_memory_ids = desired_memory_ids
                self._registration_attempted = True
                self._agent_record_stored = True
                self._flush_authored_skills()
            except Exception as exc:
                level = (
                    logging.DEBUG if self._registration_attempted else logging.WARNING
                )
                logger.log(
                    level,
                    "MemAgent auto-registration failed for %s: %s",
                    self.agent_id,
                    exc,
                )
                self._registration_attempted = True

    def _trace_identity_payload(self) -> Dict[str, Any]:
        """Return the canonical, content-free identity envelope for this turn."""
        return {
            "schema_version": 2,
            "application_id": self.application_id,
            "agent_id": self.agent_id,
            "run_id": self._current_run_id,
            "turn_id": self._current_turn_id,
            "root_trace_id": self._current_root_trace_id,
            "memory_id": self._current_memory_id,
            "thread_id": self._current_thread_id,
            "user_id": self._current_user_id,
            "timestamp": datetime.utcnow().isoformat(timespec="milliseconds") + "Z",
        }

    def _begin_trace_turn(
        self,
        user_id: Optional[str],
        *,
        query: Optional[str] = None,
        emit_start: bool = True,
        trace_tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize an isolated trace collector and durable turn identity."""
        self._current_user_id = user_id
        # A turn started inside another (a delegate's) keeps its parent's tags.
        self._current_trace_tags = inherited_trace_tags(trace_tags)
        self._trace_tags_token = current_trace_tags.set(dict(self._current_trace_tags))
        session = session_for(self)
        self._current_run_id = (
            session.identity["run_id"] if session else str(uuid.uuid4())
        )
        self._current_turn_id = (
            session.identity["turn_id"] if session else str(uuid.uuid4())
        )
        self._current_root_trace_id = (
            session.identity["root_trace_id"] if session else str(uuid.uuid4())
        )
        self._current_parent_span_id = self._current_root_trace_id
        self._stream_trace_events = []
        self._last_tool_outcomes = []
        self._last_memory_context_evidence = {}
        self._last_retrieved_ids = []
        self._memory_usage_chars = {}
        self._run_usage = {}
        self._last_selection_ledger = []
        self._last_memory_attribution_context = None
        self._last_trace_context = self._trace_identity_payload()
        if self.memory_provider and (
            self.capture_memory_history
            or getattr(self.memory_provider, "_memory_history_enabled", False) is True
        ):
            from ..memory_history import enable_memory_history, memory_change_context

            enable_memory_history(self.memory_provider)
            scope = memory_change_context(
                actor=self.agent_id, source="agent", **self._trace_identity_payload()
            )
            scope.__enter__()
            self._history_scope = scope
            if session:
                session.stack.callback(self._close_history_scope)
        if query is not None and self.learning_control_plane is not None:
            try:
                self.learning_control_plane.begin_run(
                    query, scope=self._trace_identity_payload()
                )
            except Exception as exc:
                logger.debug("Learning run-start capture failed: %s", exc)
        if self.has_own_source():
            from .self_repair import current_agent_id

            current_agent_id.set(self.agent_id)
        if emit_start:
            self._emit_trace_turn_start()

    def _emit_trace_turn_start(self) -> None:
        """Emit the root span after stream_start when a callback is present."""
        from ..observability.references import persona_reference

        persona = self.persona_manager.current_persona if self.persona_manager else None
        reference = persona_reference(persona) if persona else None
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "turn_start",
                "title": "Agent turn started",
                "trace_id": f"turn:{self._current_turn_id}:start",
                "span_id": self._current_root_trace_id,
                "parent_span_id": None,
                "status": "started",
                "content": "",
                "persona_id": reference["ref"] if reference else None,
                "persona_version": persona.version if persona else None,
                **(
                    {"trace_tags": dict(self._current_trace_tags)}
                    if self._current_trace_tags
                    else {}
                ),
            },
        )

    def _sanitize_observability_context(
        self, value: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Return the bounded, content-free host provenance allowlist."""
        if not isinstance(value, dict):
            return {}
        safe: Dict[str, Any] = {}
        for key in _OBSERVABILITY_CONTEXT_FIELDS:
            item = value.get(key)
            if item is None:
                continue
            if key == "grounding_source_ids":
                if isinstance(item, (list, tuple, set)):
                    safe[key] = [str(entry)[:240] for entry in list(item)[:16]]
                continue
            if isinstance(item, bool):
                safe[key] = item
            elif isinstance(item, (int, float)):
                safe[key] = item
            elif isinstance(item, str):
                safe[key] = item[:240]
        return safe

    def _emit_context_provenance_trace(
        self,
        observability_context: Optional[Dict[str, Any]],
        request_context: Optional[Dict[str, Any]],
    ) -> None:
        """Persist hashes/status/ids needed to diagnose wrong-context turns.

        The LLM-visible request context itself is never copied into this event.
        A deterministic fingerprint lets operators compare two turns while the
        allowlisted host fields explain the route/thread/grounding decision.
        """
        safe = self._sanitize_observability_context(observability_context)
        safe["request_context_fingerprint"] = self._fingerprint(
            dict(request_context or {})
        )
        safe["request_context_key_count"] = len(dict(request_context or {}))
        safe.setdefault("request_context_present", bool(request_context))
        metadata = {
            key: (
                json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                if isinstance(value, list)
                else value
            )
            for key, value in safe.items()
        }
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "context_provenance",
                "title": "Request context provenance",
                "trace_id": f"context:{self._current_turn_id}",
                "span_id": str(uuid.uuid4()),
                "parent_span_id": self._current_root_trace_id,
                "status": "verified" if safe.get("ownership_verified") else "recorded",
                "content": json.dumps(
                    safe, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ),
                **metadata,
            },
        )

    def _attach_personalization_context(
        self,
        built_context: Dict[str, Any],
        request_context: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Attach a typed host context without duplicating entity profiles."""
        raw = (
            request_context.get("personalization_context")
            if isinstance(request_context, dict)
            else None
        )
        if not raw:
            return built_context
        try:
            from ..personalization import PersonalizationContext

            personalization = PersonalizationContext.from_value(raw)
        except Exception as exc:
            logger.warning("Ignoring invalid personalization context: %s", exc)
            return built_context
        result = dict(built_context)
        result["personalization_context"] = personalization
        # A host-built context may already contain the same entity retrieval.
        # Keep one authoritative rendering and one observable supply record.
        if personalization.policy.include_entity_memory:
            result.pop("entity_memory_profiles", None)
            result.pop("entity_memory_retrieval", None)
        return result

    def _attach_prospection_context(
        self,
        built_context: Dict[str, Any],
        *,
        memory_id: Optional[str],
        thread_id: Optional[str],
        user_id: Optional[str],
    ) -> Dict[str, Any]:
        """Pull top-k valid live prospects ephemerally at a main-thread turn boundary."""
        policy = getattr(self, "prospection", None)
        if (
            policy is None
            or not getattr(policy, "enabled", False)
            or getattr(policy, "shadow", False)
            or not getattr(policy, "surface_to_main_thread", True)
        ):
            return built_context
        try:
            pulled, block = self.prospection_engine.pull_for_main_thread(
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
            )
        except Exception as exc:
            logger.debug("Prospection boundary pull skipped: %s", exc)
            return built_context
        if not block:
            return built_context
        result = dict(built_context)
        result["prospection_context"] = block
        result["prospection_prospects"] = [p.to_dict() for p in pulled]
        return result

    @staticmethod
    def _host_owns_entity_personalization(
        request_context: Optional[Dict[str, Any]],
    ) -> bool:
        """Avoid a second entity lookup when the host supplied that source."""
        raw = (
            request_context.get("personalization_context")
            if isinstance(request_context, dict)
            else None
        )
        if not raw:
            return False
        try:
            from ..personalization import PersonalizationContext

            return PersonalizationContext.from_value(raw).policy.include_entity_memory
        except Exception:
            return False

    @staticmethod
    def _memory_row_identifier(row: Any, fallback: str) -> str:
        if not isinstance(row, dict):
            return fallback
        for key in (
            "parent_source_id",
            "source_id",
            "entity_id",
            "summary_id",
            "id",
            "_id",
            "thread_id",
        ):
            value = row.get(key)
            if value is not None and str(value).strip():
                return str(value)
        content = row.get("content")
        if isinstance(content, dict):
            for key in ("id", "thread_id", "summary_id"):
                value = content.get(key)
                if value is not None and str(value).strip():
                    return str(value)
        return fallback

    @staticmethod
    def _memory_row_text(row: Any) -> str:
        if not isinstance(row, dict):
            return ""
        for key in ("text", "summary_content", "content", "excerpt"):
            value = row.get(key)
            if isinstance(value, dict):
                value = value.get("content") or value.get("text")
            if value is not None and str(value).strip():
                return str(value)
        return ""

    def _emit_memory_context_trace(
        self,
        built_context: Dict[str, Any],
    ) -> None:
        """Persist content-free evidence for every memory item sent to the LLM."""
        from ..observability.references import persona_reference
        from ..personalization import PersonalizationContext, PersonalizationPolicy

        persona_manager = getattr(self, "persona_manager", None)
        persona = persona_manager.current_persona if persona_manager else None
        persona_ref = persona_reference(persona) if persona else None
        # ``_build_system_prompt`` has already rendered the persona block for
        # this turn and stored its length; do not render it a second time.
        persona_chars = (
            getattr(self, "_rendered_persona_chars", 0) if persona_ref else 0
        )

        history = [
            row
            for row in (built_context.get("conversation_history") or [])
            if isinstance(row, dict)
        ]
        semantic = [
            row
            for row in (built_context.get("retrieved_memories") or [])
            if isinstance(row, dict)
        ]
        entities = [
            row
            for row in (built_context.get("entity_memory_profiles") or [])
            if isinstance(row, dict)
        ]
        summaries = [
            row
            for row in (built_context.get("summaries") or [])
            if isinstance(row, dict)
        ]
        # With the learning control plane on, recall arrives as one evidence
        # pack (knowledge, entities, summaries, workflows, skills) instead of
        # retrieved_memories and entity profiles.
        evidence_pack = built_context.get("evidence_pack")
        evidence_items = list(getattr(evidence_pack, "items", None) or ())
        evidence_candidate_count = int(
            getattr(evidence_pack, "candidate_count", 0) or 0
        )
        evidence_source_counts: Dict[str, int] = {}
        for item in evidence_items:
            source = str(getattr(item, "source_type", "") or "memory")
            evidence_source_counts[source] = evidence_source_counts.get(source, 0) + 1
        has_personalization = built_context.get("personalization_context") is not None
        personalization = PersonalizationContext.from_value(
            built_context.get("personalization_context")
        )
        personalization_summary = personalization.trace_summary()
        if personalization.entity_profiles:
            entities = list(personalization.entity_profiles)

        entity_attribute_count = 0
        entity_char_count = 0
        entity_refs: List[Dict[str, Any]] = []
        for index, profile in enumerate(entities):
            raw_attributes = profile.get("attributes") or {}
            if isinstance(raw_attributes, dict):
                attribute_names = sorted(str(key) for key in raw_attributes)[:32]
            else:
                attribute_names = sorted(
                    str(item.get("name"))
                    for item in raw_attributes
                    if isinstance(item, dict) and item.get("name")
                )[:32]
            entity_attribute_count += len(attribute_names)
            if isinstance(raw_attributes, dict):
                entity_char_count += sum(
                    len(str(key)) + len(str(value))
                    for key, value in raw_attributes.items()
                )
            else:
                entity_char_count += sum(
                    len(str(item.get("name") or "")) + len(str(item.get("value") or ""))
                    for item in raw_attributes
                    if isinstance(item, dict)
                )
            identifier = self._memory_row_identifier(profile, f"entity:{index}")
            entity_refs.append(
                {
                    "ref": self._fingerprint(identifier),
                    "attribute_names": attribute_names,
                }
            )

        semantic_refs = [
            {
                "ref": self._fingerprint(
                    self._memory_row_identifier(row, f"semantic:{index}")
                ),
                "source": str(row.get("source") or "memory")[:40],
                "score": row.get("score"),
            }
            for index, row in enumerate(semantic)
        ]
        summary_refs = [
            self._fingerprint(self._memory_row_identifier(row, f"summary:{index}"))
            for index, row in enumerate(summaries)
        ]
        # Plain ids for retrieval evaluation, kept out of the traced payload.
        self._last_retrieved_ids = retrieved_record_entries(
            semantic,
            semantic_refs,
            entities,
            entity_refs,
            evidence_items,
            fingerprint=self._fingerprint,
        )
        source_counts = {
            "persona_snapshots": int(bool(persona_ref)),
            "history_messages": len(history),
            "semantic_memories": len(semantic),
            "entity_profiles": len(entities),
            "entity_attributes": entity_attribute_count,
            "summaries": len(summaries),
            "evidence_items": len(evidence_items),
            "preferences": int(
                personalization_summary.get("source_counts", {}).get("preferences", 0)
            ),
            "conversation_memories": int(
                personalization_summary.get("source_counts", {}).get(
                    "conversation_memories", 0
                )
            ),
            "writing_samples": int(
                personalization_summary.get("source_counts", {}).get(
                    "writing_samples", 0
                )
            ),
        }
        supplied_count = sum(
            source_counts[source]
            for source in (
                "persona_snapshots",
                "history_messages",
                "semantic_memories",
                "entity_attributes",
                "summaries",
                "evidence_items",
                "preferences",
                "conversation_memories",
                "writing_samples",
            )
        )
        entity_retrieval = built_context.get("entity_memory_retrieval") or {}
        personalization_diagnostics = personalization_summary.get("diagnostics") or {}
        degraded = bool(
            entity_retrieval.get("degraded")
            or personalization_diagnostics.get("degraded")
        )
        fallback_used = bool(
            entity_retrieval.get("fallback_used")
            or personalization_diagnostics.get("fallback_used")
        )
        volatile_chars = (
            sum(
                len(self._memory_row_text(row))
                for row in [*history, *semantic, *summaries]
            )
            + int(personalization_summary.get("rendered_char_count") or 0)
            + persona_chars
            + sum(
                len(str(getattr(item, "content", "") or "")) for item in evidence_items
            )
        )
        if personalization.is_empty:
            volatile_chars += entity_char_count
        automatic_entity_candidate_count = int(
            (
                entity_retrieval.get("fallback_candidate_count")
                if entity_retrieval.get("fallback_used")
                else entity_retrieval.get("semantic_match_count")
            )
            or 0
        )
        semantic_candidate_count = int(
            (self._last_retrieval_stats or {}).get("candidate_count") or 0
        )
        personalization_candidate_count = int(
            personalization_diagnostics.get("candidate_count") or 0
        )
        personalization_owns_entity = bool(
            has_personalization and personalization.policy.include_entity_memory
        )
        personalization_selected_count = int(
            personalization_diagnostics.get("selected_count") or 0
        )
        knowledge_base_hits = sum(
            1 for row in semantic if row.get("source") == "knowledge_base"
        )
        payload = {
            "schema_version": 1,
            "stage": "supplied",
            "source_counts": source_counts,
            # semantic_memories, split by where each recalled memory came from.
            "semantic_source_counts": {
                "knowledge_base": knowledge_base_hits,
                "conversation": len(semantic) - knowledge_base_hits,
            },
            "persona_ref": persona_ref,
            "retrieved_candidate_count": (
                semantic_candidate_count
                + automatic_entity_candidate_count
                + personalization_candidate_count
                + evidence_candidate_count
            ),
            "retrieved_source_counts": {
                "semantic": semantic_candidate_count,
                "evidence_pack": evidence_candidate_count,
                "entity": (
                    int(personalization_diagnostics.get("entity_candidate_count") or 0)
                    if personalization_owns_entity
                    else automatic_entity_candidate_count
                ),
                "conversation_personalization": int(
                    personalization_diagnostics.get("conversation_candidate_count") or 0
                ),
            },
            "retrieved_selected_count": (
                len(semantic)
                + len(evidence_items)
                + (
                    personalization_selected_count
                    if has_personalization
                    else len(entities)
                )
            ),
            "retrieved_selected_source_counts": {
                "semantic": len(semantic),
                "evidence_pack": len(evidence_items),
                "entity": (
                    int(personalization_diagnostics.get("entity_selected_count") or 0)
                    if personalization_owns_entity
                    else len(entities)
                ),
                "conversation_personalization": int(
                    personalization_diagnostics.get("conversation_selected_count") or 0
                ),
            },
            "supplied_count": supplied_count,
            "injected_char_count": volatile_chars,
            "degraded": degraded,
            "fallback_used": fallback_used,
            "semantic_refs": semantic_refs,
            "entity_refs": entity_refs,
            "summary_refs": summary_refs,
            "evidence_source_counts": evidence_source_counts,
            "evidence_refs": [
                {
                    "ref": self._fingerprint(f"{item.source_type}:{item.source_id}"),
                    "source": str(item.source_type)[:40],
                    "score": item.relevance,
                }
                for item in evidence_items
            ],
            "preference_keys": personalization_summary.get("preference_keys") or [],
            "conversation_refs": personalization_summary.get("conversation_refs") or [],
            "writing_sample_refs": personalization_summary.get("writing_sample_refs")
            or [],
            "entity_retrieval": {
                key: entity_retrieval.get(key)
                for key in (
                    "retrieval_mode",
                    "semantic_attempted",
                    "semantic_match_count",
                    "fallback_used",
                    "fallback_candidate_count",
                    "match_count",
                    "degraded",
                    "degraded_reason",
                )
                if entity_retrieval.get(key) is not None
            },
            "personalization_retrieval": personalization_diagnostics,
        }
        self._last_memory_context_evidence = dict(payload)
        selection_ledger = getattr(self, "_last_selection_ledger", [])
        if selection_ledger:
            self._emit_stream_event(
                "trace",
                {
                    "trace_kind": "memory_selection",
                    "title": "Memory selection decisions",
                    "trace_id": f"selection:{self._current_turn_id}",
                    "span_id": str(uuid.uuid4()),
                    "parent_span_id": self._current_root_trace_id,
                    "status": "success",
                    "selection_ledger": selection_ledger,
                },
            )

        def _attribution_rows(
            rows: List[Dict[str, Any]], source: str
        ) -> List[Dict[str, Any]]:
            return [{**row, "_memorizz_reference_source": source} for row in rows]

        attribution_memories = _attribution_rows(semantic, "semantic_memory")
        attribution_memories.extend(
            _attribution_rows(
                list(personalization.conversation_memories), "conversation"
            )
        )
        attribution_memories.extend(_attribution_rows(history, "history"))
        attribution_memories.extend(_attribution_rows(summaries, "summary"))
        self._last_memory_attribution_context = PersonalizationContext(
            entity_profiles=entities,
            preferences=personalization.preferences,
            conversation_memories=attribution_memories,
            writing_samples=personalization.writing_samples,
            policy=PersonalizationPolicy(
                max_entity_profiles=max(1, len(entities)),
                max_conversation_memories=max(1, len(attribution_memories)),
                max_preferences=max(1, len(personalization.preferences)),
                max_writing_samples=max(1, len(personalization.writing_samples)),
                max_chars=1,
            ),
        )

        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "memory_context",
                "input_refs": ([persona_ref] if persona_ref else [])
                + [
                    entry["resource"] for entry in selection_ledger if entry["selected"]
                ][: 31 if persona_ref else 32],
                "title": "Memory supplied",
                "trace_id": f"memory:{self._current_turn_id}:supplied",
                "span_id": str(uuid.uuid4()),
                "parent_span_id": self._current_root_trace_id,
                "status": "degraded" if degraded else "recorded",
                "content": json.dumps(
                    payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ),
                "memory_history_count": len(history),
                "memory_candidate_count": payload["retrieved_candidate_count"],
                "memory_supplied_count": supplied_count,
                "memory_injected_chars": volatile_chars,
                "memory_degraded": degraded,
                "memory_fallback_used": fallback_used,
                "entity_profile_count": len(entities),
                "preference_count": source_counts["preferences"],
                "conversation_memory_count": source_counts["conversation_memories"],
                "writing_sample_count": source_counts["writing_samples"],
            },
        )

    def _emit_memory_reference_trace(self, response: str) -> None:
        """Record conservative post-response attribution without raw content."""
        context = self._last_memory_attribution_context
        supplied = int(
            (self._last_memory_context_evidence or {}).get("supplied_count") or 0
        )
        if context is None or supplied <= 0:
            return
        try:
            payload = {
                "schema_version": 1,
                "stage": "referenced",
                "supplied_count": supplied,
                **context.referenced_by(response),
            }
            # A style input is supplied, but string matching cannot establish
            # whether the model followed it. Never label it unused/referenced.
            payload["behavioral_sources_not_measured"] = int(
                payload.get("behavioral_sources_not_measured") or 0
            ) + int(bool((self._last_memory_context_evidence or {}).get("persona_ref")))
        except Exception as exc:
            logger.debug("Memory response attribution failed: %s", exc)
            return
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "memory_reference",
                "title": "Memory referenced",
                "trace_id": f"memory:{self._current_turn_id}:referenced",
                "span_id": str(uuid.uuid4()),
                "parent_span_id": self._current_root_trace_id,
                "status": "measured",
                "content": json.dumps(
                    payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ),
                "memory_supplied_count": supplied,
                "memory_referenced_count": payload["referenced_count"],
            },
        )

    def _emit_cache_decision_trace(
        self,
        decision: str,
        cache_metadata: Optional[Dict[str, Any]],
        *,
        bypass_reason: Optional[str] = None,
    ) -> None:
        """Record cache routing without query or response content."""
        fingerprints = (cache_metadata or {}).get("fingerprints") or {}
        payload: Dict[str, Any] = {
            "cache_decision": str(decision)[:80],
            "cache_enabled": bool(self.cache_manager.enabled),
            "request_context_fingerprint": str(
                fingerprints.get("request_context") or ""
            )[:240],
        }
        if bypass_reason:
            payload["cache_bypass_reason"] = str(bypass_reason)[:160]
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "cache_decision",
                "title": f"Semantic cache · {decision}",
                "trace_id": f"cache:{self._current_turn_id}:{decision}",
                "span_id": str(uuid.uuid4()),
                "parent_span_id": self._current_root_trace_id,
                "status": str(decision)[:80],
                "content": json.dumps(
                    payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ),
                **payload,
            },
        )

    def _finish_trace_turn(
        self,
        status: str,
        *,
        error_code: Optional[str] = None,
        query: Optional[str] = None,
        partial_reply: Optional[str] = None,
    ) -> None:
        """Close the root turn span without persisting exception messages.

        A turn that did not succeed keeps what a reader needs to see what
        happened, since nothing else saves it: the user's message and any
        reply text written before it stopped, as the event's content (shown
        only through the same audited reveal as other trace content), and
        for a cancelled turn the reason code the cancellation gave."""
        payload: Dict[str, Any] = {
            "trace_kind": "turn_result",
            "title": "Agent turn completed"
            if status == "success"
            else "Agent turn failed",
            "trace_id": f"turn:{self._current_turn_id}:result",
            "span_id": self._current_root_trace_id,
            "parent_span_id": None,
            "status": status,
            "success": status == "success",
            "content": "",
        }
        if error_code:
            payload["error_code"] = error_code
        if status != "success":
            token = current_cancellation.get()
            if status == "cancelled" and token is not None and token.reason:
                payload["stop_reason"] = str(token.reason)[:40]
            reply = partial_reply or ""
            payload["partial_reply_chars"] = len(reply)
            unfinished = {
                key: value[:_UNFINISHED_TURN_CHARS]
                for key, value in (("user_message", query), ("partial_reply", reply))
                if isinstance(value, str) and value
            }
            if unfinished:
                payload["content"] = json.dumps(unfinished, ensure_ascii=False)
        limits = self.last_turn_limits
        if limits["tool_budget_exhausted"]:
            payload["tool_budget_exhausted"] = True
            payload["refused_tool_calls"] = limits["refused_tool_calls"]
            payload["tool_call_limit"] = limits["tool_call_limit"]
        if self._current_trace_tags:
            payload["trace_tags"] = dict(self._current_trace_tags)
        self._emit_stream_event("trace", payload)
        self._last_trace_context = self._trace_identity_payload()
        trace_links.remember_turn(self, self._last_trace_context)
        token, self._trace_tags_token = self._trace_tags_token, None
        if token is not None:
            try:
                current_trace_tags.reset(token)
            except ValueError:
                current_trace_tags.set({})  # finished in another context
        if self.learning_control_plane is not None:
            try:
                self.learning_control_plane.complete_run(
                    "",
                    status=status,
                    metrics={"error_code": error_code} if error_code else {},
                    scope=self._last_trace_context,
                )
            except Exception as exc:
                logger.debug("Learning run-completion capture failed: %s", exc)
        if session_for(self) is None:
            self._close_history_scope()

    def _close_history_scope(self):
        scope = self._history_scope
        if scope is not None:
            self._history_scope = None
            scope.__exit__(None, None, None)

    @property
    def memory_history(self):
        """Provider-neutral evolution journal (scope reads to this agent)."""
        from ..memory_history import MemoryHistory

        return MemoryHistory(self.memory_provider)

    def get_context_history(self, memory_id=None):
        """Metadata for requests captured with capture_context_snapshots=True."""
        from ..observability.context_snapshots import ContextSnapshots

        return ContextSnapshots(self.memory_provider).list(
            agent_id=self.agent_id, memory_id=memory_id
        )

    def _capture_model_context(self, span_id, messages, tools, iteration, stage):
        if not self.capture_context_snapshots or not self.memory_provider:
            return
        try:
            from ..observability.context_snapshots import ContextSnapshots

            model_name = getattr(self.model, "model", None)
            if not isinstance(model_name, str):
                model_name = type(self.model).__name__
            snapshot = ContextSnapshots(self.memory_provider).capture(
                identity=self._trace_identity_payload(),
                span_id=span_id,
                messages=messages,
                tools=tools,
                model=model_name,
                window_tokens=self._context_window_tokens,
                iteration=iteration,
                stage=stage,
                memory_evidence=self._last_memory_context_evidence,
            )
            self._emit_stream_event(
                "trace",
                {
                    "trace_kind": "context_snapshot",
                    "title": "Model context captured",
                    "snapshot_id": snapshot["record_id"],
                    "span_id": span_id,
                    "parent_span_id": self._current_root_trace_id,
                    "message_count": snapshot["message_count"],
                    "estimated_tokens": snapshot["estimated_tokens"],
                    "content": "",
                },
            )
        except Exception:
            logger.warning(
                "Model context snapshot could not be recorded", exc_info=False
            )

    def get_trace_context(self) -> Dict[str, Any]:
        """Return identifiers for linking application outcomes to the last turn."""
        return {
            key: value
            for key, value in dict(self._last_trace_context or {}).items()
            if value is not None
        }

    def observe(self, operation: str, *, trace_context=None, **kwargs):
        """Observe a host action using this agent's provider and turn identity."""
        from ..observability import ObservabilityRecorder

        return ObservabilityRecorder(
            self.memory_provider, trace_context or self.get_trace_context()
        ).start_span(operation, **kwargs)

    @property
    def last_tool_outcomes(self) -> List[Dict[str, Any]]:
        """Structured outcomes from the most recent turn, in execution order."""
        return [dict(item) for item in (self._last_tool_outcomes or [])]

    @property
    def last_turn_limits(self) -> Dict[str, Any]:
        """Per-turn limits the most recent turn ran into.

        ``tool_budget_exhausted`` is True when tool calls were refused
        because the turn had used ``ContextPolicy.max_tool_invocations_per_turn``
        (``tool_call_limit``). ``refused_tool_calls`` counts the calls that
        did not run and ``refused_tools`` counts them by tool name.
        """
        refused: Dict[str, int] = {}
        for item in self._last_tool_outcomes or []:
            if (
                isinstance(item, dict)
                and item.get("reason_code") == "tool_budget_exhausted"
            ):
                name = str(item.get("tool_name") or "tool")
                refused[name] = refused.get(name, 0) + 1
        router = getattr(self, "semantic_tool_router", None)
        policy = getattr(self, "context_policy", None)
        limit = getattr(router, "max_invocations_per_turn", None) or getattr(
            policy, "max_tool_invocations_per_turn", 0
        )
        return {
            "tool_budget_exhausted": bool(refused),
            "refused_tool_calls": sum(refused.values()),
            "refused_tools": dict(sorted(refused.items())),
            "tool_call_limit": int(limit or 0),
        }

    def record_feedback(
        self,
        rating: float,
        *,
        verified: bool = True,
        source: str = "user",
        label: Optional[str] = None,
        comment: Optional[str] = None,
        include_comment: bool = False,
        trace_context: Optional[Dict[str, Any]] = None,
        external_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Join verified application feedback to a concrete agent trace."""
        if not self.memory_provider:
            raise ValueError("record_feedback requires a memory provider")
        from ..observability import ObservabilityStore

        return ObservabilityStore(self.memory_provider).record_feedback(
            trace_context=trace_context or self.get_trace_context(),
            rating=rating,
            verified=verified,
            source=source,
            label=label,
            comment=comment,
            include_comment=include_comment,
            external_id=external_id,
        )

    def trace_url(
        self,
        base_url: str = trace_links.DEFAULT_UI_URL,
        *,
        turn_id: Optional[str] = None,
    ) -> Optional[str]:
        """The Traces page link for the last turn's trace, or None when no
        turn has run.

        The last turn is the newest one this agent object finished, in any
        thread or stream (``run_stream_events`` included). Pass ``turn_id`` to
        link another of its turns. The link names the agent, thread, root
        trace and turn, and opens at ``#trace-timeline``.
        """
        context = (
            trace_links.turn_context(self, turn_id)
            if turn_id
            else trace_links.latest_turn(self)
        )
        return trace_links.trace_url(context, base_url)

    def record_task_outcome(
        self,
        status: Optional[str] = None,
        *,
        verdict: Optional[str] = None,
        turn_id: Optional[str] = None,
        verified: bool = True,
        source: Optional[str] = None,
        score: Optional[float] = None,
        grader: Optional[str] = None,
        reason_code: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        trace_context: Optional[Dict[str, Any]] = None,
        external_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Join a task outcome, or a grader's verdict, to a turn's trace.

        Give the outcome as ``status`` (success, failure, partial, unknown)
        or as a grader ``verdict`` (pass, fail, partial, unknown). The turn
        is ``turn_id``, ``trace_context``, or else the last turn in this
        context. ``grader`` names who judged it and ``reason_code`` says why;
        both are short labels. ``source`` defaults to ``"grader"`` when a
        grader is named, else ``"application"``. Failing verdicts appear on
        the turn in Traces and under the Overview's Needs attention.
        """
        if not self.memory_provider:
            raise ValueError("record_task_outcome requires a memory provider")
        from ..observability.store import resolve_outcome_status

        status = resolve_outcome_status(status, verdict)
        if turn_id is not None and trace_context is not None:
            if str(trace_context.get("turn_id") or turn_id) != str(turn_id):
                raise ValueError("turn_id and trace_context name different turns")
        resolved_trace_context = trace_context or (
            trace_links.turn_context(self, turn_id)
            if turn_id is not None
            else self.get_trace_context()
        )
        source = source or ("grader" if grader else "application")
        self._verify_workflow_outcome(status, verified, source, resolved_trace_context)
        if self.learning_control_plane is not None:
            from ..learning import OutcomeEvidence

            outcome = OutcomeEvidence.from_value(
                status,
                verified=verified,
                source=source,
                score=score,
                metrics=metrics,
            )
            return self.learning_control_plane.record_outcome(
                outcome,
                scope=resolved_trace_context,
                external_id=external_id,
                grader=grader,
                reason_code=reason_code,
            )
        from ..observability import ObservabilityStore

        return ObservabilityStore(self.memory_provider).record_outcome(
            trace_context=resolved_trace_context,
            status=status,
            verified=verified,
            source=source,
            score=score,
            metrics=metrics,
            external_id=external_id,
            grader=grader,
            reason_code=reason_code,
        )

    # Outcome sources the agent writes about itself. Neither is a host
    # confirming a result, so neither marks a stored run verified here (the
    # evaluator already marked its own runs before they were stored).
    _SELF_REPORTED_OUTCOME_SOURCES = frozenset(
        {"tool_execution", "workflow_outcome_evaluator"}
    )

    def _verify_workflow_outcome(
        self,
        status: str,
        verified: bool,
        source: str,
        trace_context: Optional[Dict[str, Any]],
    ) -> bool:
        """Mark the stored workflow run of a turn as verified by the host.

        Called when a host reports a verified success or failure. The run is
        the one named by ``trace_context['workflow_id']``, else the last run
        this agent stored for that turn. The run's outcome becomes the host's,
        because a model cannot certify itself. Returns whether a run was
        updated; never raises.
        """
        if (
            not verified
            or status not in {"success", "failure"}
            or source in self._SELF_REPORTED_OUTCOME_SOURCES
            or self.memory_provider is None
        ):
            return False
        try:
            context = trace_context or {}
            last = getattr(self, "_last_workflow_ref", None) or {}
            workflow_id = str(context.get("workflow_id") or "")
            record_id = None
            if workflow_id and workflow_id == last.get("workflow_id"):
                record_id = last.get("record_id")
            elif not workflow_id:
                turn = str(context.get("turn_id") or "")
                if last.get("record_id") and (
                    not turn or turn == str(last.get("turn_id"))
                ):
                    record_id, workflow_id = last["record_id"], last["workflow_id"]
            doc = None
            if record_id:
                doc = self.memory_provider.retrieve_by_id(
                    record_id, memory_store_type=MemoryType.WORKFLOW_MEMORY
                )
            if doc is None and workflow_id:
                for row in (
                    self.memory_provider.list_all(
                        memory_store_type=MemoryType.WORKFLOW_MEMORY
                    )
                    or []
                ):
                    if (
                        isinstance(row, dict)
                        and str(row.get("workflow_id")) == workflow_id
                    ):
                        doc, record_id = row, str(row.get("_id") or workflow_id)
                        break
            if not isinstance(doc, dict) or not record_id:
                return False
            if doc.get("agent_id") not in (None, self.agent_id):
                return False
            already = bool(doc.get("outcome_verified"))
            updated = self.memory_provider.update_by_id(
                str(record_id),
                {"outcome_verified": True, "outcome": status},
                memory_store_type=MemoryType.WORKFLOW_MEMORY,
            )
            if updated and not already and self.continual_learning_manager:
                self.continual_learning_manager.record_verified_outcome(
                    doc, status == "success"
                )
            return bool(updated)
        except Exception as exc:
            logger.debug("Workflow outcome verification failed: %s", exc)
            return False

    def _model_trace_metadata(self) -> Dict[str, Any]:
        """Extract a bounded provider/model/usage snapshot without credentials."""
        metadata: Dict[str, Any] = {}
        config: Dict[str, Any] = {}
        getter = getattr(self.model, "get_config", None)
        if callable(getter):
            try:
                candidate = getter() or {}
                if isinstance(candidate, dict):
                    config = candidate
            except Exception:
                config = {}
        model_name = (
            config.get("model")
            or config.get("model_name")
            or getattr(self.model, "model", None)
        )
        provider_name = config.get("provider") or config.get("type")
        if provider_name == "openai" and (
            config.get("base_url") or getattr(self.model, "base_url", None)
        ):
            # Compatible endpoints have their own prices; never infer OpenAI billing.
            provider_name = "openai_compatible"
        if not provider_name and self.model is not None:
            provider_name = type(self.model).__name__
        if model_name:
            metadata["model"] = str(model_name)[:240]
        if provider_name:
            metadata["provider"] = str(provider_name)[:120]

        response_getter = getattr(self.model, "get_last_response_metadata", None)
        if callable(response_getter):
            try:
                from ..observability.models import LastResponseMetadata

                response_metadata = response_getter() or {}
                if isinstance(response_metadata, LastResponseMetadata):
                    response_metadata = response_metadata.model_dump(exclude_none=True)
                metadata.update(
                    LastResponseMetadata.model_validate(response_metadata).model_dump(
                        exclude_none=True
                    )
                )
            except Exception:
                logger.debug("Provider returned invalid response metadata")

        usage_getter = getattr(self.model, "get_last_usage", None)
        if callable(usage_getter):
            try:
                usage = usage_getter() or {}
            except Exception:
                usage = {}
            if isinstance(usage, dict):
                field_map = {
                    "prompt_tokens": "input_tokens",
                    "input_tokens": "input_tokens",
                    "completion_tokens": "output_tokens",
                    "output_tokens": "output_tokens",
                    "cached_tokens": "cached_tokens",
                    "cache_read_input_tokens": "cached_tokens",
                    "cache_write_tokens": "cache_write_tokens",
                    "total_tokens": "total_tokens",
                }
                for source, target in field_map.items():
                    value = usage.get(source)
                    if value is None or target in metadata:
                        continue
                    if isinstance(value, (int, float)):
                        metadata[target] = value
                # A gateway that bills per call reports the charge itself.
                charged = usage.get("cost_usd")
                if isinstance(charged, (int, float)) and not isinstance(charged, bool):
                    metadata["provider_cost_usd"] = charged
        return metadata

    def _price_call(self, metadata: Dict[str, Any]) -> None:
        """Add the cost of one model call to its record: the charge the
        provider reported, else the list rate for its tokens."""
        pricing = getattr(self, "usage_pricing", DEFAULT_PRICING)
        try:
            metadata.update(pricing.quote(metadata))
        except Exception:
            logger.debug("Usage pricing unavailable", exc_info=True)
        # The reported charge is now the call's cost; it is not a trace field.
        metadata.pop("provider_cost_usd", None)

    def _add_call_cost(self, call: Dict[str, Any]) -> None:
        """Add a priced model call to the run's cost; count calls that could
        not be priced, so a partial total is never shown as the whole."""
        cost = call.get("cost_usd")
        priced = call.get("cost_status") in {"calculated", "provider_reported"}
        if priced and cost is not None:
            self._run_usage["cost_usd"] = round(
                float(self._run_usage.get("cost_usd") or 0) + float(cost), 8
            )
        else:
            self._run_usage["unpriced_calls"] = (
                int(self._run_usage.get("unpriced_calls") or 0) + 1
            )

    def add_delegated_usage(self, usage: Dict[str, Any]) -> None:
        """Add what this coordinator's delegates used to its own run usage,
        so one total covers the job. The delegates' share is kept under
        ``delegated`` as well."""
        from ..observability.prompt_cache import merge_usage

        if not isinstance(usage, dict) or not usage:
            return
        totals = dict(self._run_usage)
        delegated = merge_usage(dict(totals.pop("delegated", None) or {}), usage)
        merge_usage(totals, usage)
        totals["delegated"] = delegated
        self._run_usage = totals

    def count_model_call(
        self, *, stage: str = "delegation", duration_ms: Optional[float] = None
    ) -> None:
        """Add the model's last call to this run's usage and cost, for calls
        made outside the tool loop (planning and combining delegates' work).
        Inside a traced turn the call is also a model result in that trace,
        so the run shows the tokens and the time it spent."""
        metadata = self._model_trace_metadata()
        self._price_call(metadata)
        add_call_usage(self._run_usage, metadata)
        self._add_call_cost(metadata)
        if self._stream_trace_events is None:
            return
        span_id = str(uuid.uuid4())
        payload = {
            "trace_kind": "model_result",
            "title": "Model result",
            "trace_id": f"model:{span_id}:result",
            "span_id": span_id,
            "parent_span_id": self._current_root_trace_id,
            "iteration": 0,
            "stage": stage,
            "status": "success",
            "success": True,
            "error_code": "",
            "content": "",
            **metadata,
        }
        if duration_ms is not None:
            payload["duration_ms"] = round(float(duration_ms), 3)
        self._emit_stream_event("trace", payload)

    def _start_model_trace(self, *, iteration: int, stage: str) -> tuple[str, float]:
        span_id = str(uuid.uuid4())
        self._current_parent_span_id = span_id
        call_metadata = {
            key: value
            for key, value in self._model_trace_metadata().items()
            if key in {"model", "provider", "max_output_tokens"}
        }
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "model_call",
                "title": "Model call",
                "trace_id": f"model:{span_id}:call",
                "span_id": span_id,
                "parent_span_id": self._current_root_trace_id,
                "iteration": iteration,
                "stage": stage,
                "status": "started",
                "content": "",
                **call_metadata,
            },
        )
        for category, chars in self._memory_usage_chars.items():
            self._emit_stream_event(
                "trace",
                {
                    "trace_kind": "memory_supply",
                    "title": "Memory prompt usage",
                    "trace_id": f"memory-supply:{span_id}:{category}",
                    "span_id": f"memory-supply:{span_id}:{category}",
                    "parent_span_id": span_id,
                    "memory_type": category,
                    "memory_chars": chars,
                    "memory_tokens_estimate": (chars + 3) // 4,
                    "token_estimation_method": "rendered_chars_div_4",
                    "status": "success",
                    "content": "",
                    **call_metadata,
                },
            )
        return span_id, time.perf_counter()

    def _finish_model_trace(
        self,
        span_id: str,
        started_at: float,
        *,
        iteration: int,
        stage: str,
        error: Optional[BaseException] = None,
        duration_ms: Optional[float] = None,
        response_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        model_metadata = self._model_trace_metadata()
        if error:
            # Optional providers may retain usage from their previous response.
            model_metadata = {
                key: value
                for key, value in model_metadata.items()
                if key in {"model", "provider", "max_output_tokens"}
            }
        model_metadata.update(response_metadata or {})
        self._price_call(model_metadata)
        if error is None:
            add_call_usage(self._run_usage, model_metadata)
            self._add_call_cost(model_metadata)
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "model_result",
                "title": "Model result",
                "trace_id": f"model:{span_id}:result",
                "span_id": span_id,
                "parent_span_id": self._current_root_trace_id,
                "iteration": iteration,
                "stage": stage,
                "status": "error" if error else "success",
                "success": error is None,
                "error_code": type(error).__name__ if error else "",
                "duration_ms": round(
                    duration_ms
                    if duration_ms is not None
                    else (time.perf_counter() - started_at) * 1000,
                    3,
                ),
                "content": "",
                **model_metadata,
            },
        )
        self._current_parent_span_id = self._current_root_trace_id

    # Sent once, with that request only, after a reply with no text and no
    # tool call (small local models do this now and then). Never stored.
    EMPTY_REPLY_NUDGE = "Your last reply was empty. Answer the user's last message now."

    def _with_empty_reply_nudge(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        return [*messages, {"role": "developer", "content": self.EMPTY_REPLY_NUDGE}]

    def _generate_with_trace(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]],
        iteration: int,
        stage: str,
    ) -> Any:
        """One model request; an empty reply is asked again once, nudged.

        Each attempt is traced as its own model call."""
        try:
            return self._generate_once_with_trace(
                messages, tools=tools, iteration=iteration, stage=stage
            )
        except ProviderStreamError as exc:
            if exc.code != "empty_response":
                raise
        session = session_for(self)
        if session is not None:
            session.emit(
                "status",
                stage="provider_retry",
                attempt=1,
                error_code="ProviderStreamError",
            )
        return self._generate_once_with_trace(
            self._with_empty_reply_nudge(messages),
            tools=tools,
            iteration=iteration,
            stage=stage,
        )

    def _generate_once_with_trace(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]],
        iteration: int,
        stage: str,
    ) -> Any:
        span_id, started_at = self._start_model_trace(iteration=iteration, stage=stage)
        error: Optional[BaseException] = None
        response_metadata = {}
        try:
            messages = self._fit_prompt(messages, tools)
            self._capture_model_context(span_id, messages, tools, iteration, stage)
            response = self.model.generate(messages, tools=tools)
            from ..llms.response_metadata import response_metadata as describe_response

            response_metadata = describe_response(
                response, text=response if isinstance(response, str) else None
            )
            validate_response_completion(self.model, response)
            return response
        except BaseException as exc:
            error = exc
            response_metadata.update(getattr(exc, "response_metadata", {}) or {})
            raise
        finally:
            self._finish_model_trace(
                span_id,
                started_at,
                iteration=iteration,
                stage=stage,
                error=error,
                response_metadata=response_metadata,
            )

    # Extra attempts after a dropped provider connection (see below).
    TRANSIENT_STREAM_RETRIES = 2

    def _stream_with_transient_retry(
        self, make_stream, *, public: bool
    ) -> Generator[Dict[str, Any], None, None]:
        """Re-send a model request whose stream dropped, never duplicating output.

        Events pass through as they arrive, so streaming latency and progress
        are unchanged. A retry happens only before any public answer text and
        before a terminal event (so no tool runs twice); an empty reply is
        asked again once, with ``make_stream(nudge=True)`` (see
        ``EMPTY_REPLY_NUDGE``). A ``stream_reset``
        event tells the caller to discard what it buffered from the failed
        attempt. Each attempt is traced as its own model call.
        """
        from ..llms.streaming import ProviderStreamError, is_transient_stream_error

        nudge = False
        for attempt in range(self.TRANSIENT_STREAM_RETRIES + 1):
            delivered = terminal = False
            stream = make_stream(nudge=True) if nudge else make_stream()
            try:
                for event in stream:
                    kind = event.get("type")
                    # An empty delta shows the caller nothing.
                    delivered = delivered or (
                        public and kind == "content" and bool(event.get("content"))
                    )
                    terminal = terminal or kind in {"done", "tool_calls"}
                    yield event
            except Exception as exc:
                # Local models occasionally end a reply with no text and no
                # tool call; asked again once, they usually answer.
                empty_once = (
                    isinstance(exc, ProviderStreamError)
                    and exc.code == "empty_response"
                    and not nudge
                )
                if (
                    delivered
                    or terminal
                    or attempt == self.TRANSIENT_STREAM_RETRIES
                    or not (is_transient_stream_error(exc) or empty_once)
                ):
                    raise
                session = session_for(self)
                if session is not None:
                    session.emit(
                        "status",
                        stage="provider_retry",
                        attempt=attempt + 1,
                        error_code=type(exc).__name__[:80],
                    )
                if empty_once:
                    nudge = True
                else:
                    time.sleep(min(4.0, 0.5 * 2**attempt))
                yield {"type": "stream_reset"}
                continue
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            return

    def _generate_stream_with_trace(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]],
        iteration: int,
        stage: str,
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield provider events while measuring only time spent in the provider."""
        span_id, started_at = self._start_model_trace(iteration=iteration, stage=stage)
        provider_duration_ms = 0.0
        response_chars = response_bytes = 0
        ttft_ms = None
        terminal_received = False
        stream = None
        error: Optional[BaseException] = None
        try:
            messages = self._fit_prompt(messages, tools)
            self._capture_model_context(span_id, messages, tools, iteration, stage)
            stream = iter(self.model.generate_stream(messages, tools=tools))
            while True:
                check_cancelled()
                next_started_at = time.perf_counter()
                try:
                    event = next(stream)
                except StopIteration:
                    provider_duration_ms += (
                        time.perf_counter() - next_started_at
                    ) * 1000
                    break
                except BaseException:
                    provider_duration_ms += (
                        time.perf_counter() - next_started_at
                    ) * 1000
                    raise
                provider_duration_ms += (time.perf_counter() - next_started_at) * 1000
                if event.get("type") == "content" and isinstance(
                    event.get("content"), str
                ):
                    response_chars += len(event["content"])
                    response_bytes += len(event["content"].encode("utf-8"))
                    if ttft_ms is None:
                        ttft_ms = provider_duration_ms
                        session = session_for(self)
                        if session is not None:
                            session.emit(
                                "status",
                                stage="provider_first_delta",
                                span_id=span_id,
                                attempt=iteration,
                                provider_ttft_ms=round(ttft_ms, 3),
                            )
                if event.get("type") in {"done", "tool_calls"}:
                    validate_response_completion(
                        self.model,
                        event.get("response")
                        if event["type"] == "tool_calls"
                        else event.get("content", ""),
                    )
                    terminal_received = True
                yield event
        except GeneratorExit:
            # A consumer returning after the provider's terminal event closes
            # this wrapper at its yield point; that is a successful model call.
            if not terminal_received:
                error = GeneratorExit()
            raise
        except BaseException as exc:
            error = exc
            raise
        finally:
            if stream is not None and callable(getattr(stream, "close", None)):
                try:
                    stream.close()
                except Exception as close_error:
                    if error is None:
                        error = close_error
            self._finish_model_trace(
                span_id,
                started_at,
                iteration=iteration,
                stage=stage,
                error=error,
                duration_ms=provider_duration_ms,
                response_metadata={
                    **(getattr(error, "response_metadata", {}) or {}),
                    "response_chars": response_chars,
                    "response_bytes": response_bytes,
                    "stream_duration_ms": round(provider_duration_ms, 3),
                    **({"ttft_ms": round(ttft_ms, 3)} if ttft_ms is not None else {}),
                },
            )

    def _begin_turn_cache_lookup(
        self,
        query: str,
        thread_id: str,
        user_id: Optional[str],
        context: Optional[Dict[str, Any]],
        *,
        stream: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Reset per-turn state and consult the semantic cache for ``query``.

        Returns the turn's cache metadata, computed once here and reused by
        :meth:`_finish_turn` for the write, and a cached reply that passed
        host completion validation (``None`` when the turn needs a fresh
        model call). Shared by ``run`` and ``run_stream``.
        """
        self._turn_had_side_effects = False
        self._turn_had_nondeterministic_tools = False
        self._turn_cache_domains = set()
        self._turn_entity_tool_writes = []
        self._cache_bypass_reason = None
        self._interaction_error_code = None
        self._last_completion_decisions = []
        cache_metadata = self._semantic_cache_metadata(context)
        cache_lookup_bypass = self._semantic_cache_preflight_bypass(
            query, user_id=user_id
        )
        self._turn_cache_lookup_bypass = cache_lookup_bypass
        if not self.cache_manager.enabled:
            self._emit_cache_decision_trace("disabled", cache_metadata)
        elif cache_lookup_bypass:
            self._emit_cache_decision_trace(
                "bypassed", cache_metadata, bypass_reason=cache_lookup_bypass
            )
        if cache_lookup_bypass and self.learning_control_plane is not None:
            try:
                self.learning_control_plane.record_cache(
                    hit=False,
                    query=query,
                    reason=cache_lookup_bypass,
                    scope=self._trace_identity_payload(),
                )
            except Exception:
                pass
        if not self.cache_manager.enabled:
            return cache_metadata, None
        self._wire_cache_verifier()
        cached_response = self.cache_manager.get_cached_response(
            query,
            thread_id,
            user_id=user_id,
            metadata=cache_metadata,
            bypass_reason=cache_lookup_bypass,
        )
        if not cache_lookup_bypass:
            self._emit_cache_decision_trace(
                "hit" if cached_response else "miss", cache_metadata
            )
        if not cached_response:
            return cache_metadata, None
        # Cache lookup is not an authorization boundary. Re-run host
        # completion validation so changing runtime policy, external
        # acceptance state, or a trusted validator cannot be bypassed by a
        # response accepted on an earlier turn.
        cache_decision = self._evaluate_completion_candidate(
            query=query,
            response=cached_response,
            iteration=0,
            tool_call_count=0,
        )
        if cache_decision.accepted:
            return cache_metadata, cached_response
        logger.info(
            "Cached %s rejected by completion policy (%s); "
            "continuing with a fresh model turn",
            "stream response" if stream else "response",
            cache_decision.code,
        )
        self._emit_cache_decision_trace(
            "rejected",
            cache_metadata,
            bypass_reason=cache_decision.code,
        )
        return cache_metadata, None

    def _accept_cached_turn(
        self,
        query: str,
        cached_response: str,
        memory_id: str,
        thread_id: str,
        user_id: Optional[str],
    ) -> None:
        """Count a validated cache hit and store it as this turn's exchange."""
        if self.learning_control_plane is not None:
            try:
                self.learning_control_plane.record_cache(
                    hit=True,
                    query=query,
                    reason="exact_or_semantic_cache_hit",
                    scope=self._trace_identity_payload(),
                )
            except Exception:
                pass
        self._record_interaction(
            query, cached_response, memory_id, thread_id, user_id=user_id
        )

    def _turn_failure_code(self, *, stream: bool = False) -> Optional[str]:
        """The error code when this turn's reply is a failure message, else None.

        A provider failure or an exhausted tool loop produced an apology, not
        an answer: the caller must neither cache nor record it and must close
        the trace as a failed turn.
        """
        interaction_error = self._interaction_error_code
        if interaction_error:
            logger.warning(
                "MemAgent %s %s failed (%s); reply not cached or recorded",
                self.agent_id,
                "stream" if stream else "turn",
                interaction_error,
            )
        return interaction_error

    def _with_turn_cache_domains(
        self, cache_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """``cache_metadata`` with the domains tools declared this turn merged in."""
        domains = set(cache_metadata.get("domains") or ())
        domains.update(self._turn_cache_domains)
        return {
            **cache_metadata,
            "domain": sorted(domains)[0] if len(domains) == 1 else None,
            "domains": sorted(domains),
        }

    def _finish_turn(
        self,
        query: str,
        response: str,
        memory_id: str,
        thread_id: str,
        user_id: Optional[str],
        cache_metadata: Dict[str, Any],
        *,
        session: Any = None,
    ) -> None:
        """Attribute, cache and record a completed model turn.

        ``cache_metadata`` is the lookup metadata from
        :meth:`_begin_turn_cache_lookup`; the cache domains that tools
        declared during the turn are merged into it before the write.
        """
        self._emit_memory_reference_trace(response)
        # A turn that stopped for approval stores a short waiting note, not
        # the proposal payload: resume_approval puts the outcome in its place.
        recorded = self._approval_pause_note(response) or response
        # A turn whose lookup the preflight skipped is not written either: a
        # question like it would skip the lookup again, so the entry could
        # never be served and would only cost an embedding and a write.
        if self.cache_manager.enabled and not self._turn_cache_lookup_bypass:
            if session:
                session.persistence["cache"] = "unknown"
            self.cache_manager.cache_response(
                query,
                response,
                thread_id,
                user_id=user_id,
                metadata=self._with_turn_cache_domains(cache_metadata),
                deterministic=not self._turn_had_nondeterministic_tools,
                read_only=not self._turn_had_side_effects,
                bypass_reason=self._cache_bypass_reason,
            )
        self._record_interaction(query, recorded, memory_id, thread_id, user_id=user_id)
        if self._memoryless:
            # Nothing was kept, so there is nothing to compact or learn from.
            self._note_tools_offered()
            return
        self._schedule_background_compaction(response)
        self._note_turn_for_consolidation(memory_id, user_id, thread_id)
        self._note_turn_for_persona_learning(memory_id, user_id)
        self._note_turn_for_routing(
            query, memory_id, user_id, thread_id, response=response
        )
        self._note_turn_for_prospection(memory_id, user_id, thread_id)
        self._note_tools_offered()

    def run(
        self,
        query: str,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        tool_context: Optional[Dict[str, Any]] = None,
        observability_context: Optional[Dict[str, Any]] = None,
        retrieval_policy: Any = None,
        trace_tags: Optional[Dict[str, str]] = None,
        memory_capture: Optional[bool] = None,
        raise_errors: Optional[bool] = None,
        also_recall_from: Optional[Iterable[str]] = None,
    ) -> str:
        """
        Run the agent with the given query using the new manager architecture.

        Args:
            query: The user's query
            memory_id: The one memory this turn reads and writes: a single ID,
                never a list. Without it the turn stays in the memory the
                agent last ran in, or its first ``memory_ids`` entry on a
                first run. To read more than one memory, see
                ``also_recall_from``.
            also_recall_from: Other memories this turn may also read, such as
                a team's shared memory while working in a private one:
                their conversations and their entity records are recalled
                beside this memory's, each marked with the memory it came
                from. Nothing is ever written to them. Shorthand for
                ``RetrievalPolicy(also_recall_from=[...])`` on this call;
                ``[]`` reads no other memory this turn. A sealed or
                thread-scoped policy, and a delegate's task, read none.
            thread_id: Optional thread ID to use (if not provided, reuses current or creates new)
            user_id: Optional end-user identifier for multi-tenant apps. When
                provided, every memory unit written during this turn is tagged
                with ``user_id`` and every read is restricted to rows matching
                the same scope. ``None`` means anonymous/legacy scope — reads
                return only rows with no ``user_id`` set.
            context: Optional per-call ephemeral context (M2). When provided,
                the dict is rendered as a structured system-role message
                between the main system prompt and conversation history, so
                the agent sees it for *this turn only*. It is intentionally
                NOT persisted to ``conversation_memory`` (only the original
                ``query`` is recorded). Recommended shape for SDK consumers::

                    {
                      "current_page": {"type": "analysis"|"group"|...,
                                       "id": "<id>", "title": "<title>"},
                      "quoted_text": "<optional highlighted snippet>",
                      "highlights": [...],          # optional
                      "notes": [...],               # optional
                      "internet_search_allowed": True|False,
                      "open_threads": [...],        # optional
                    }

                Callers may pass any JSON-serialisable dict; unknown keys
                are included verbatim.
            tool_context: Optional per-call dict made available to tool
                functions via ``memorizz.get_tool_context()`` (M4). Unlike
                ``context`` above, this is NOT sent to the LLM at all — it's
                stored in a ``contextvars.ContextVar`` set before the tool
                loop and reset when the call returns. Use it for per-request
                facts the LLM should not see or be required to pass
                (e.g. ``{"user_id": "..."}`` for tenant-scoped tool queries).
            observability_context: Optional content-free host provenance for
                the private trace bundle. Only a strict allowlist of routing,
                ownership, grounding, and fingerprint fields is retained; this
                dict is never sent to the LLM or conversation history.
            retrieval_policy: A policy for this call only. A scope string
                such as ``"sealed"`` or ``"thread"`` changes just those scopes
                and keeps the agent's other settings (scoring, retention,
                namespaces); a ``RetrievalPolicy`` or dict replaces the
                agent's policy for the call. The agent's own policy, and what
                ``save()`` writes, stay unchanged, and other calls running at
                the same time keep theirs.
            trace_tags: Optional run labels for this turn's trace, such as
                ``{"experiment": "lme-v2", "question": "q17"}``. They are
                recorded on the turn's start and result events, never sent to
                the model, and the Traces page filters by them. At most 16
                string tags; see ``memorizz.observability.normalize_trace_tags``
                for the rules. Invalid tags raise ``ValueError`` before the
                turn runs.
            memory_capture: ``False`` makes the turn teach memory nothing, for
                text the user did not write themselves (another agent's
                request, a system prompt): no entity capture or routing after
                it, and the model's ``entity_memory_upsert`` and ``remember``
                calls are refused with a short explanation. The turn is still
                recorded in its conversation.
            raise_errors: ``True`` raises a failure (a model provider error,
                a bug) instead of returning "I encountered an error: ..." as
                the answer. ``None`` follows ``agent.raise_errors`` (off by
                default). Running out of steps is an answer, not an error.

        Returns:
            The agent's response
        """
        _require_one_memory_id(memory_id)
        if also_recall_from is not None:
            return self.run(
                query,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                context=context,
                tool_context=tool_context,
                observability_context=observability_context,
                retrieval_policy=self._policy_also_recalling(
                    retrieval_policy, also_recall_from
                ),
                trace_tags=trace_tags,
                memory_capture=memory_capture,
                raise_errors=raise_errors,
            )
        if raise_errors is not None:
            token = _RAISE_ERRORS.set(bool(raise_errors))
            try:
                return self.run(
                    query,
                    memory_id=memory_id,
                    thread_id=thread_id,
                    user_id=user_id,
                    context=context,
                    tool_context=tool_context,
                    observability_context=observability_context,
                    retrieval_policy=retrieval_policy,
                    trace_tags=trace_tags,
                    memory_capture=memory_capture,
                )
            finally:
                _RAISE_ERRORS.reset(token)
        trace_tags = normalize_trace_tags(trace_tags)
        if memory_capture is not None:
            previous_capture = self._memory_capture_override
            self._memory_capture_override = bool(memory_capture)
            try:
                return self.run(
                    query,
                    memory_id=memory_id,
                    thread_id=thread_id,
                    user_id=user_id,
                    context=context,
                    tool_context=tool_context,
                    observability_context=observability_context,
                    retrieval_policy=retrieval_policy,
                    trace_tags=trace_tags,
                )
            finally:
                self._memory_capture_override = previous_capture
        if retrieval_policy is not None:
            previous_policy = self._retrieval_policy_override
            self._retrieval_policy_override = self._call_policy(retrieval_policy)
            try:
                return self.run(
                    query,
                    memory_id=memory_id,
                    thread_id=thread_id,
                    user_id=user_id,
                    context=context,
                    tool_context=tool_context,
                    observability_context=observability_context,
                    trace_tags=trace_tags,
                )
            finally:
                self._retrieval_policy_override = previous_policy
        from ..prospection.guard import CAREFUL as _PROSPECTION_CAREFUL
        from ..prospection.guard import active_guard as _active_prospection_guard

        if (
            self.meta_harness is not None
            and self.meta_harness_mode == "runtime"
            and not (tool_context or {}).get("_memorizz_harness_native")
            and (_active_prospection_guard() or {}).get("mode") != _PROSPECTION_CAREFUL
        ):
            result = self.run_on_harness(
                query,
                workspace=(tool_context or {}).get("workspace")
                or (context or {}).get("workspace"),
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                context=context,
                write=(tool_context or {}).get("harness_write"),
                verification_command=(tool_context or {}).get(
                    "harness_verification_command"
                ),
                execution_backend=(tool_context or {}).get("harness_execution_backend"),
                # Access the caller already approved (the playground's
                # grant) or the folder it chose for this conversation.
                parent_run=(tool_context or {}).get("harness_parent"),
            )
            if session_for(self) is not None and result.status.value != "succeeded":
                raise ProviderStreamError("harness_" + str(result.status.value))
            return (
                result.final_response
                if result.status.value == "succeeded"
                else json.dumps(result.to_dict(), ensure_ascii=False, default=str)
            )
        if (
            self.delegates
            and self.delegation_config.get("enabled", True)
            and self.delegation_config.get("mode", "auto") in {"auto", "deterministic"}
            and not (tool_context or {}).get("_memorizz_skip_delegation")
        ):
            return self._run_delegation(
                query,
                memory_id,
                thread_id,
                user_id=user_id,
                context=context,
                tool_context=tool_context,
                trace_tags=trace_tags,
            )
        logger.info(f"MemAgent {self.agent_id} executing query: {query[:50]}...")

        # M4: scope per-call tool context for tools reading via get_tool_context().
        from ..tool_context import reset_tool_context, set_tool_context

        _tc_token = set_tool_context(tool_context or {})
        trace_initialized = False
        turn_status = "error"
        turn_error_code: Optional[str] = None

        try:
            # 1. Prepare IDs with per-thread state isolation.
            memory_id, thread_id = self._resolve_execution_state(memory_id, thread_id)
            self._begin_trace_turn(user_id, query=query, trace_tags=trace_tags)
            trace_initialized = True
            self._emit_context_provenance_trace(observability_context, context)
            cache_metadata, cached_response = self._begin_turn_cache_lookup(
                query, thread_id, user_id, context
            )
            if cached_response:
                logger.info("Returning host-validated cached response")
                self._accept_cached_turn(
                    query, cached_response, memory_id, thread_id, user_id
                )
                turn_status = "success"
                return cached_response

            # 3. Build context and prompt
            built_context = self._build_context(
                query,
                memory_id,
                user_id=user_id,
                include_entity_memory=not self._host_owns_entity_personalization(
                    context
                ),
            )
            built_context = self._attach_personalization_context(built_context, context)
            built_context = self._attach_prospection_context(
                built_context,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
            )
            system_prompt = self._build_system_prompt()
            self._emit_memory_context_trace(built_context)

            # 4. Execute with LLM
            response = self._execute_llm_interaction(
                system_prompt,
                query,
                built_context,
                user_id=user_id,
                request_context=context,
            )
            check_cancelled()
            stream_session = session_for(self)
            if stream_session is not None and stream_session.outcome != "completed":
                turn_status = stream_session.outcome
                return ""
            interaction_error = self._turn_failure_code()
            if interaction_error:
                turn_error_code = interaction_error
                return response

            # 5-6. Cache the response and record the exchange in memory
            self._finish_turn(
                query, response, memory_id, thread_id, user_id, cache_metadata
            )

            logger.info(f"MemAgent {self.agent_id} completed successfully")
            turn_status = "success"
            return response

        except StreamCancelled:
            turn_status = "cancelled"
            turn_error_code = "cancelled"
            raise
        except ApprovalRequired:
            turn_status = "approval_required"
            turn_error_code = "approval_required"
            raise
        except (CompletionRejectedError, ProviderStreamError) as exc:
            turn_error_code = getattr(exc, "code", type(exc).__name__)
            raise
        except Exception as e:
            logger.error(f"MemAgent execution failed: {e}")
            turn_error_code = type(e).__name__
            if (
                session_for(self) is not None
                or delegated_execution.get()
                or get_tool_context().get("_memorizz_harness_native")
                or self._raises_errors()
            ):
                raise
            error_response = f"I apologize, but I encountered an error: {str(e)}"
            return error_response
        finally:
            if trace_initialized:
                self._finish_trace_turn(
                    turn_status,
                    error_code=turn_error_code,
                    query=query,
                )
                self._record_stream_trace_bundle(
                    memory_id,
                    thread_id,
                    user_id=user_id,
                )
                self._stream_trace_events = None
            # M4: always release the per-call tool_context scope.
            reset_tool_context(_tc_token)

    def _run_delegation(
        self,
        query: str,
        memory_id: Optional[str],
        thread_id: Optional[str],
        *,
        user_id: Optional[str],
        context: Optional[Dict[str, Any]],
        tool_context: Optional[Dict[str, Any]],
        trace_tags: Optional[Dict[str, str]],
    ) -> Any:
        """A coordinator's turn: hand the request to its delegates, as one
        traced run of its own.

        Each delegate's turn is a run of that delegate. Without a run for the
        coordinator, the turn that started them all was missing from the
        Agents page and from Observability, and the model calls that planned
        the work and combined the results were counted nowhere."""
        self._begin_trace_turn(user_id, query=query, trace_tags=trace_tags)
        turn_id = self._current_turn_id
        status, error_code = "error", None
        try:
            result = self.delegate(
                query,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                context=context,
                tool_context=tool_context,
                return_report=delegated_execution.get()
                or bool(self.delegation_config.get("return_report", False)),
            )
            if delegated_execution.get():
                for warning in result.get("recording_warnings", []):
                    report_recording_warning(
                        "nested_" + warning["operation"], RuntimeError(warning["error"])
                    )
                if result.get("execution", {}).get("workers_still_running"):
                    report_recording_warning(
                        "nested_workers_running",
                        RuntimeError("Nested workers still require settlement"),
                    )
                if not result["ok"]:
                    nested = (
                        result["outcome"]
                        if result["outcome"] in {"waiting", "cancelled"}
                        else "failed"
                    )
                    raise AgentExecutionError(
                        result.get("error_code") or "nested_delegation_failed",
                        result.get("error")
                        or "Nested delegation did not complete successfully",
                        status=nested,
                        metadata={"workflow_report": result},
                    )
                status = "success"
                return result["response"]
            if isinstance(result, dict) and result.get("ok") is False:
                error_code = str(result.get("error_code") or "delegation_failed")
            else:
                status = "success"
            return result
        except StreamCancelled:
            status, error_code = "cancelled", "cancelled"
            raise
        except ApprovalRequired:
            status, error_code = "approval_required", "approval_required"
            raise
        except Exception as exc:
            error_code = str(getattr(exc, "code", None) or type(exc).__name__)
            raise
        finally:
            # With no delegate to give the work to, the coordinator answers
            # itself: that turn opened, closed and saved its own trace.
            if (
                self._current_turn_id == turn_id
                and self._stream_trace_events is not None
            ):
                self._finish_trace_turn(status, error_code=error_code, query=query)
                self._record_stream_trace_bundle(
                    str(memory_id or self._current_memory_id or ""),
                    str(thread_id or ""),
                    user_id=user_id,
                )
                self._stream_trace_events = None

    def delegate(
        self,
        query: str,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        tool_context: Optional[Dict[str, Any]] = None,
        plan: Any = None,
        trace_id: Optional[str] = None,
        return_report: bool = False,
        allow_root_fallback: Optional[bool] = None,
        thread_strategy: Optional[str] = None,
        max_workers: Optional[int] = None,
        timeout: Optional[float] = None,
        cancellation: Any = None,
        on_task_event: Any = None,
        on_task_result: Any = None,
        task_completion_policy: Any = None,
    ) -> Any:
        """Delegate within a request-local coordinator attribution scope."""
        from contextlib import nullcontext

        from ..memory_history import enable_memory_history, memory_change_context

        record = self.memory_provider and (
            self.capture_memory_history
            or getattr(self.memory_provider, "_memory_history_enabled", False) is True
        )
        scope = nullcontext()
        if record:
            enable_memory_history(self.memory_provider)
            scope = memory_change_context(
                actor=self.agent_id,
                source="agent:delegation",
                agent_id=self.agent_id,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                application_id=self.application_id,
            )
        with scope:
            return self._delegate(
                query,
                memory_id,
                thread_id,
                user_id=user_id,
                context=context,
                tool_context=tool_context,
                plan=plan,
                trace_id=trace_id,
                return_report=return_report,
                allow_root_fallback=allow_root_fallback,
                thread_strategy=thread_strategy,
                max_workers=max_workers,
                timeout=timeout,
                cancellation=cancellation,
                on_task_event=on_task_event,
                on_task_result=on_task_result,
                task_completion_policy=task_completion_policy,
            )

    def _delegate(
        self,
        query: str,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        tool_context: Optional[Dict[str, Any]] = None,
        plan: Any = None,
        trace_id: Optional[str] = None,
        return_report: bool = False,
        allow_root_fallback: Optional[bool] = None,
        thread_strategy: Optional[str] = None,
        max_workers: Optional[int] = None,
        timeout: Optional[float] = None,
        cancellation: Any = None,
        on_task_event: Any = None,
        on_task_result: Any = None,
        task_completion_policy: Any = None,
    ) -> Any:
        """Execute a configured deterministic or model-generated delegation plan."""
        if self._stream_trace_events is None:
            # Called directly, not inside a turn: this job's usage starts here,
            # not on top of an earlier run's.
            self._run_usage = {}
        if not self.delegates:
            raise ValueError("This agent has no configured delegates")
        if not self.memory_provider:
            raise ValueError("Delegation requires a shared memory provider")

        from ..multi_agent_orchestrator import MultiAgentOrchestrator

        memory_id, thread_id = self._resolve_execution_state(
            memory_id,
            thread_id,
            register_memory=bool(
                self.delegation_config.get("persist_participants", False)
            ),
        )
        configured_plan = (
            plan if plan is not None else self.delegation_config.get("plan")
        )
        cache_context, cache_bypass_reason = self._delegation_cache_context(
            context, configured_plan
        )
        if any(
            value is not None
            for value in (
                task_completion_policy,
                on_task_event,
                on_task_result,
                cancellation,
                timeout,
                allow_root_fallback,
                thread_strategy,
                max_workers,
            )
        ):
            cache_bypass_reason = "runtime_delegation_contract"
        if current_cancellation.get() is not None:
            cache_bypass_reason = "runtime_delegation_contract"
        if configured_plan is not None and not callable(configured_plan):
            from ..task_decomposition import TaskDecomposer

            try:
                TaskDecomposer(self)._coerce_plan(
                    configured_plan, {agent.agent_id: {} for agent in self.delegates}
                )
            except (TypeError, ValueError):
                cache_bypass_reason = "invalid_explicit_plan"
        cache_metadata = self._semantic_cache_metadata(cache_context)
        if self.cache_manager.enabled:
            self._wire_cache_verifier()
            cached_response = self.cache_manager.get_cached_response(
                query,
                thread_id,
                user_id=user_id,
                metadata=cache_metadata,
                bypass_reason=cache_bypass_reason,
            )
            if cache_bypass_reason:
                # Belt and braces: a cache that ignores the bypass reason must
                # still never admit an invalid or runtime-contract plan.
                cached_response = None
            if cached_response:
                cache_decision = self._evaluate_completion_candidate(
                    query=query,
                    response=cached_response,
                    iteration=0,
                    tool_call_count=0,
                )
                if not cache_decision.accepted:
                    cached_response = None
            if cached_response:
                if self.learning_control_plane is not None:
                    try:
                        self.learning_control_plane.record_cache(
                            hit=True,
                            query=query,
                            reason="verified_read_only_delegation_cache_hit",
                            scope={
                                "memory_id": memory_id,
                                "thread_id": thread_id,
                                "user_id": user_id,
                            },
                        )
                    except Exception:
                        pass
                warnings = []

                def warn(operation, error):
                    warnings.append(
                        {
                            "operation": operation,
                            "task_id": None,
                            "error_code": type(error).__name__,
                            "error": str(error),
                        }
                    )

                warning_token = recording_warning.set(warn)
                try:
                    self._record_interaction(
                        query, cached_response, memory_id, thread_id, user_id=user_id
                    )
                except Exception as exc:
                    warn("parent_interaction", exc)
                finally:
                    recording_warning.reset(warning_token)
                if return_report:
                    return {
                        "ok": True,
                        "partial": False,
                        "cached": True,
                        "status": "completed",
                        "outcome": "succeeded",
                        "fallback": False,
                        "shared_memory_id": None,
                        "parent_thread_id": thread_id,
                        "counts": {
                            key: 0
                            for key in (
                                "total",
                                "completed",
                                "failed",
                                "blocked",
                                "waiting",
                                "cancelled",
                                "cancelling",
                                "skipped",
                            )
                        },
                        "recording_warnings": warnings,
                        "reconciliation_required": bool(warnings),
                        "execution": {
                            "strategy": "semantic_cache",
                            "workers_still_running": [],
                            "cancellation_reason": None,
                        },
                        "error": None,
                        "error_code": None,
                        "workflow_id": None,
                        "trace_id": trace_id,
                        "user_id": user_id,
                        "response": cached_response,
                        "consolidation": {
                            "status": "succeeded",
                            "strategy": "semantic_cache",
                            "model_used": False,
                        },
                        "tasks": [],
                        "failures": [],
                    }
                return cached_response

        inherited_workflow_id = (
            str((tool_context or {}).get("workflow_id") or "").strip() or None
        )
        inherited_trace_id = (
            str((tool_context or {}).get("trace_id") or "").strip() or None
        )
        orchestrator = MultiAgentOrchestrator(
            self,
            self.delegates,
            delegation_plan=configured_plan,
            persist_participants=bool(
                self.delegation_config.get("persist_participants", False)
            ),
            workflow_id=(
                self.delegation_config.get("workflow_id") or inherited_workflow_id
            ),
            consolidation_strategy=self.delegation_config.get(
                "consolidation_strategy", "model"
            ),
            primary_task_id=self.delegation_config.get("primary_task_id"),
            evidence_context=self.delegation_config.get("evidence_context", True),
            max_dependency_context_chars=self.delegation_config.get(
                "max_dependency_context_chars", 12_000
            ),
            max_consolidation_result_chars=self.delegation_config.get(
                "max_consolidation_result_chars", 12_000
            ),
            required_finding_ids=self.delegation_config.get("required_finding_ids", []),
            adaptive_escalation=self.delegation_config.get("adaptive_escalation", {}),
            allow_root_fallback=(
                allow_root_fallback
                if allow_root_fallback is not None
                else self.delegation_config.get("allow_root_fallback", False)
            ),
            thread_strategy=thread_strategy
            or self.delegation_config.get("thread_strategy", "task"),
            max_workers=max_workers
            if max_workers is not None
            else self.delegation_config.get("max_workers"),
            timeout=timeout
            if timeout is not None
            else self.delegation_config.get("timeout"),
            cancellation=cancellation,
            on_task_event=on_task_event or self._delegation_event_callback,
            on_task_result=on_task_result,
            task_completion_policy=task_completion_policy,
        )
        result = orchestrator.execute_multi_agent_workflow(
            query,
            memory_id,
            thread_id,
            user_id=user_id,
            context=context,
            tool_context=tool_context,
            trace_id=trace_id or inherited_trace_id,
            delegation_plan=configured_plan,
            return_report=return_report,
        )
        response = (
            str(result.get("response") or "")
            if isinstance(result, dict)
            else str(result or "")
        )
        workflow_report = (
            dict(result)
            if isinstance(result, dict)
            else dict(orchestrator.last_workflow_report or {})
        )
        workflow_ok = bool(workflow_report.get("ok", not workflow_report))
        warning_token = recording_warning.set(orchestrator._warning)
        try:
            if response and workflow_ok:
                if self.cache_manager.enabled and cache_bypass_reason is None:
                    orchestrator._record(
                        "delegation_cache",
                        self.cache_manager.cache_response,
                        query,
                        response,
                        thread_id,
                        user_id=user_id,
                        metadata=cache_metadata,
                        deterministic=True,
                        read_only=True,
                    )
                orchestrator._record(
                    "parent_interaction",
                    self._record_interaction,
                    query,
                    response,
                    memory_id,
                    thread_id,
                    user_id=user_id,
                )
            orchestrator._record(
                "delegation_learning",
                self._record_delegation_learning,
                query=query,
                response=response,
                result=workflow_report or result,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                cache_bypass_reason=cache_bypass_reason,
            )
        finally:
            recording_warning.reset(warning_token)
        orchestrator._attach_recording_warnings(orchestrator.last_workflow_report)
        return result

    def _delegation_cache_context(
        self,
        context: Optional[Dict[str, Any]],
        configured_plan: Any,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Return cache identity and a fail-closed delegation admission reason."""
        value = dict(context or {})
        value.setdefault("cache_domain", "delegation")
        data_version = value.get("cache_data_version") or value.get("data_version")
        delegation_identity = {
            "plan": configured_plan,
            "configuration": self.delegation_config,
            "delegates": [
                {
                    "agent_id": delegate.agent_id,
                    "instruction": delegate.instruction,
                    "mode": getattr(delegate, "meta_harness_mode", None),
                    "harness": getattr(delegate, "default_harness", None),
                    "harness_config": getattr(delegate, "harness_config", None),
                }
                for delegate in self.delegates
            ],
        }
        value["delegation_fingerprint"] = self._fingerprint(delegation_identity)
        if not self.cache_manager.enabled:
            return value, "semantic_cache_disabled"
        if self.completion_policy.enabled and self.completion_policy.require_tool_calls:
            return value, "completion_policy_requires_fresh_tool_evidence"
        if self.delegation_config.get("mode") != "deterministic" or callable(
            configured_plan
        ):
            return value, "nondeterministic_delegation_plan"
        if not data_version:
            return value, "delegation_data_version_required"

        from ..metaharness import HarnessPermissions, VerificationSpec

        for delegate in self.delegates:
            if getattr(delegate, "meta_harness_mode", None) != "runtime":
                return value, "native_delegate_not_cacheable"
            config = dict(getattr(delegate, "harness_config", None) or {})
            permissions = HarnessPermissions.from_value(config.get("permissions"))
            verification = VerificationSpec.from_value(config.get("verification"))
            if (
                permissions.workspace_mode != "read_only"
                or permissions.network != "none"
                or permissions.mcp_access == "governed_write"
            ):
                return value, "side_effecting_delegation"
            if not verification.required:
                return value, "unverified_delegation"
        value["data_version"] = str(data_version)
        return value, None

    def _record_delegation_learning(
        self,
        *,
        query: str,
        response: str,
        result: Any,
        memory_id: str,
        thread_id: str,
        user_id: Optional[str],
        cache_bypass_reason: Optional[str],
    ) -> None:
        """Capture the coordinated workflow as one continual-learning outcome."""
        if self.learning_control_plane is None:
            return
        report = dict(result) if isinstance(result, dict) else {}
        workflow_id = str(report.get("workflow_id") or uuid.uuid4())
        ok = not report or bool(report.get("ok"))
        scope = {
            "memory_id": memory_id,
            "thread_id": thread_id,
            "user_id": user_id,
            "workflow_id": workflow_id,
            "trace_id": report.get("trace_id"),
            "run_id": workflow_id,
        }
        try:
            self.learning_control_plane.begin_run(query, scope=scope)
            self.learning_control_plane.complete_run(
                response,
                status="success" if ok else "failure",
                metrics={
                    "task_count": len(report.get("tasks") or []),
                    "failure_count": len(report.get("failures") or []),
                    "consolidation": dict(report.get("consolidation") or {}),
                    "cache_bypass_reason": cache_bypass_reason,
                },
                scope=scope,
            )
            self.learning_control_plane.record_workflow(
                workflow_id=workflow_id,
                outcome="success" if ok else "failure",
                canonical_hash=self._fingerprint(
                    {
                        "query": query,
                        "delegation": self.delegation_config,
                    }
                ),
                step_count=len(report.get("tasks") or []),
                skills_activated=[],
                scope=scope,
            )
        except Exception:
            logger.debug("Delegation learning capture failed", exc_info=True)

    def list_approval_proposals(
        self, *, status: Optional[Union[ApprovalStatus, str]] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List durable approval proposals owned by this agent."""
        return [
            proposal.to_dict(include_arguments=True)
            for proposal in self._get_approval_store().list(
                owner_id=self.agent_id, status=status, limit=limit
            )
        ]

    def approve(
        self,
        proposal_id: str,
        *,
        approver_id: str,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a host-side approval decision without executing the tool."""
        proposal = self._get_approval_store().approve(
            proposal_id,
            approver_id=approver_id,
            decision_reason=reason,
        )
        return proposal.to_dict(include_arguments=True)

    def reject(
        self,
        proposal_id: str,
        *,
        approver_id: str,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a host-side rejection decision.

        The paused turn's thread is told the call was rejected. To let the
        model react in the same run, follow with :meth:`resume_rejection`.
        """
        proposal = self._get_approval_store().reject(
            proposal_id,
            approver_id=approver_id,
            decision_reason=reason,
        )
        if proposal.owner_id == self.agent_id:
            self._settle_approval_turn(
                dict(proposal.checkpoint or {}),
                proposal.proposal_id,
                self._approval_decided_note(proposal, "rejected"),
            )
        return proposal.to_dict(include_arguments=True)

    @staticmethod
    def _approval_decided_note(
        proposal: Any, decision: str, detail: Optional[str] = None
    ) -> str:
        """The line a decided proposal leaves in its thread when no reply does."""
        tool = (proposal.checkpoint or {}).get("logical_tool_name") or (
            proposal.tool_name
        )
        if decision == "rejected":
            reason = str(proposal.decision_reason or "").strip()
            text = f"[Rejected] A person rejected my request to run {tool}"
            text += f": {reason}" if reason else "."
            text += " It did not run."
        else:
            text = f"[Approved] A person approved my request to run {tool}"
            text += f", and it failed: {detail}" if detail else ", and it ran."
        return f"{text} (proposal {proposal.proposal_id})"

    def cancel_approval(
        self,
        proposal_id: str,
        *,
        approver_id: str,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Cancel a pending proposal (host-friendly alias for rejection)."""
        return self.reject(
            proposal_id,
            approver_id=approver_id,
            reason=reason or "Cancelled by host",
        )

    def resume_approval(
        self,
        proposal_id: str,
        *,
        continue_model: bool = True,
    ) -> ApprovalResumeResult:
        """Execute an approved checkpoint once and return structured evidence.

        Set ``continue_model=False`` for deterministic host workflows that need
        the exact tool result without asking an LLM to comment on it.
        """
        store = self._get_approval_store()
        proposal = store.get(proposal_id)
        if proposal is None:
            return ApprovalResumeResult(
                proposal=None,
                consumed=False,
                ok=False,
                error_code="approval_not_found",
                error=f"Unknown approval proposal '{proposal_id}'",
                requested_proposal_id=proposal_id,
            )
        if proposal.owner_id != self.agent_id:
            return ApprovalResumeResult(
                proposal=proposal,
                consumed=False,
                ok=False,
                error_code="approval_owner_mismatch",
                error="This proposal belongs to another agent",
            )
        if proposal.status != ApprovalStatus.APPROVED:
            return ApprovalResumeResult(
                proposal=proposal,
                consumed=proposal.status == ApprovalStatus.CONSUMED,
                ok=False,
                error_code="invalid_approval_state",
                error=(
                    "Only an approved proposal can be resumed "
                    f"(current state: {proposal.status.value})"
                    + (
                        ". Call resume_rejection() to hand the rejection "
                        "to the model."
                        if proposal.status == ApprovalStatus.REJECTED
                        else ""
                    )
                ),
            )

        checkpoint = dict(proposal.checkpoint or {})
        logical_tool_name = str(
            checkpoint.get("logical_tool_name") or proposal.tool_name
        )
        logical_arguments = checkpoint.get("logical_arguments") or proposal.arguments
        if not isinstance(logical_arguments, dict):
            raise ApprovalStateError("Approval checkpoint arguments are invalid")
        consumed_proposal = store.consume(
            proposal_id,
            expected_tool_name=logical_tool_name,
            expected_arguments=logical_arguments,
        )

        self._current_memory_id = checkpoint.get("memory_id")
        self._current_thread_id = checkpoint.get("thread_id")
        user_id = checkpoint.get("user_id")
        self._current_user_id = user_id
        query = str(checkpoint.get("query") or "")
        messages = list(checkpoint.get("messages") or [])
        router = getattr(self, "semantic_tool_router", None)
        if router is not None:
            router.restore_state(checkpoint.get("router_state"))

        model_tool_name = str(checkpoint.get("model_tool_name") or logical_tool_name)
        model_arguments: Dict[str, Any] = logical_arguments
        if router is not None and model_tool_name == router.INVOCATION_TOOL:
            model_arguments = {
                "tool_name": logical_tool_name,
                "arguments": logical_arguments,
            }
        elif model_tool_name == "mcp_call_tool" != logical_tool_name:
            # The model used the general tool; the proposal names the
            # server's own (see _direct_mcp_call). Replay what the model sent.
            target = self._mcp_tool_targets.get(logical_tool_name)
            if target is None:
                model_tool_name = logical_tool_name
            else:
                model_arguments = {
                    "server_name": target[0],
                    "tool_name": target[1],
                    "arguments": logical_arguments,
                }
        tool_call = SimpleNamespace(
            id=str(checkpoint.get("tool_call_id") or f"approval-{proposal_id}"),
            function=SimpleNamespace(
                name=model_tool_name,
                arguments=json.dumps(model_arguments, ensure_ascii=False),
            ),
        )
        workflow = self._resume_workflow_capture(checkpoint, query, user_id)
        self._approval_execution_active = True
        raw_tool_result: Any = None
        try:
            try:
                raw_tool_result = self._execute_and_record_tool_call(
                    tool_call,
                    messages,
                    workflow,
                    user_id,
                    streaming=False,
                    query=query,
                )
            except Exception as exc:
                self._persist_workflow_run(workflow)
                self._settle_approval_turn(
                    checkpoint,
                    proposal_id,
                    self._approval_decided_note(
                        consumed_proposal, "approved", str(exc)
                    ),
                )
                return ApprovalResumeResult(
                    proposal=consumed_proposal,
                    consumed=True,
                    ok=False,
                    error_code="approved_tool_execution_failed",
                    error=str(exc),
                )
        finally:
            self._approval_execution_active = False

        raw_tool_result = _to_jsonable(raw_tool_result)
        if isinstance(raw_tool_result, str):
            try:
                raw_tool_result = json.loads(raw_tool_result)
            except (TypeError, ValueError):
                pass

        # Every tool_call of the paused assistant turn needs a result before
        # the model is asked again; siblings skipped for this approval get an
        # explicit "not executed" result.
        self._ensure_tool_call_results(
            messages,
            checkpoint.get("deferred_tool_calls"),
            paused_tool_name=logical_tool_name,
            decision="approved",
        )
        return self._continue_after_decision(
            consumed_proposal,
            checkpoint,
            messages,
            workflow,
            raw_tool_result,
            decision="approved",
            continue_model=continue_model,
        )

    def resume_rejection(
        self,
        proposal_id: str,
        *,
        continue_model: bool = True,
    ) -> ApprovalResumeResult:
        """Hand a rejected proposal back to the model as the call's result.

        The paused tool call is answered with a refusal that carries the
        approver's reason, and the model continues the run from there: it can
        say so, or do something else, without the host writing a message for
        it. Nothing is executed. One rejection is handed back once; with
        ``continue_model=False`` the refusal is only stored in the thread.
        """
        store = self._get_approval_store()
        proposal = store.get(proposal_id)
        if proposal is None:
            return ApprovalResumeResult(
                proposal=None,
                consumed=False,
                ok=False,
                error_code="approval_not_found",
                error=f"Unknown approval proposal '{proposal_id}'",
                requested_proposal_id=proposal_id,
            )
        if proposal.owner_id != self.agent_id:
            return ApprovalResumeResult(
                proposal=proposal,
                consumed=False,
                ok=False,
                error_code="approval_owner_mismatch",
                error="This proposal belongs to another agent",
            )
        delivered = self._rejections_delivered
        if proposal.status != ApprovalStatus.REJECTED or proposal_id in delivered:
            return ApprovalResumeResult(
                proposal=proposal,
                consumed=proposal.status == ApprovalStatus.CONSUMED,
                ok=False,
                error_code="invalid_approval_state",
                error=(
                    "This rejection was already handed to the model"
                    if proposal.status == ApprovalStatus.REJECTED
                    else "Only a rejected proposal can be handed back "
                    f"(current state: {proposal.status.value})"
                ),
            )
        delivered.add(proposal_id)

        checkpoint = dict(proposal.checkpoint or {})
        logical_tool_name = str(
            checkpoint.get("logical_tool_name") or proposal.tool_name
        )
        self._current_memory_id = checkpoint.get("memory_id")
        self._current_thread_id = checkpoint.get("thread_id")
        user_id = checkpoint.get("user_id")
        self._current_user_id = user_id
        query = str(checkpoint.get("query") or "")
        messages = list(checkpoint.get("messages") or [])
        router = getattr(self, "semantic_tool_router", None)
        if router is not None:
            router.restore_state(checkpoint.get("router_state"))

        refusal: Dict[str, Any] = {
            "ok": False,
            "status": "rejected",
            "error_code": "approval_rejected",
            "message": (
                "Not executed: a person rejected this call. Do not make it "
                "again unless they ask for it."
            ),
        }
        if proposal.decision_reason:
            refusal["reason"] = proposal.decision_reason
        messages.append(
            {
                "role": "tool",
                "tool_call_id": str(
                    checkpoint.get("tool_call_id") or f"approval-{proposal_id}"
                ),
                "name": str(checkpoint.get("model_tool_name") or logical_tool_name),
                "content": json.dumps(refusal, ensure_ascii=False, sort_keys=True),
            }
        )
        self._ensure_tool_call_results(
            messages,
            checkpoint.get("deferred_tool_calls"),
            paused_tool_name=logical_tool_name,
            decision="rejected",
        )
        return self._continue_after_decision(
            proposal,
            checkpoint,
            messages,
            self._resume_workflow_capture(checkpoint, query, user_id),
            refusal,
            decision="rejected",
            continue_model=continue_model,
        )

    def _continue_after_decision(
        self,
        proposal: Any,
        checkpoint: Dict[str, Any],
        messages: List[Dict[str, Any]],
        workflow: Any,
        tool_result: Any,
        *,
        decision: str,
        continue_model: bool,
    ) -> ApprovalResumeResult:
        """Let the model carry on once a paused call has its result.

        Shared by :meth:`resume_approval` and :meth:`resume_rejection`. Every
        way out stores the outcome in the paused turn's thread.
        """
        proposal_id = proposal.proposal_id
        consumed = decision == "approved"
        query = str(checkpoint.get("query") or "")
        user_id = checkpoint.get("user_id")

        def _settle_prospection_prospect(
            status: str,
            *,
            result_text: Optional[str] = None,
            new_proposal_id: Optional[str] = None,
        ) -> None:
            prospect_id = str(
                checkpoint.get("prospection_prospect_id")
                or checkpoint.get("proactive_suggestion")
                or ""
            ).strip()
            if not prospect_id:
                return
            try:
                from ..prospection.store import ProspectStore

                pstore = ProspectStore(
                    getattr(self, "memory_provider", None), self.agent_id, user_id
                )
                changes: Dict[str, Any] = {"status": status}
                if new_proposal_id is not None:
                    changes["proposal_id"] = new_proposal_id
                if result_text is not None:
                    changes["result"] = str(result_text)[:4000]
                if pstore.get_prospect(prospect_id) is not None:
                    pstore.update_prospect(prospect_id, changes)
                    if status == "rejected":
                        prospect_obj = pstore.get_prospect(prospect_id)
                        if prospect_obj is not None:
                            pstore.record_feedback_signal(
                                str(
                                    (prospect_obj.seed or {}).get("kind")
                                    or "commitment"
                                ),
                                "rejected",
                                adaptive_budget=bool(
                                    getattr(self.prospection, "adaptive_budget", True)
                                ),
                            )
            except Exception:
                logger.debug(
                    "Could not update prospect after approval resume",
                    exc_info=True,
                )

        def done(
            response: Optional[str],
            stored: Optional[str] = None,
            *,
            chained_proposal: Any = None,
        ):
            self._persist_workflow_run(workflow)
            self._settle_approval_turn(
                checkpoint,
                proposal_id,
                stored or response or self._approval_decided_note(proposal, decision),
            )
            if chained_proposal is not None:
                chained_id = str(getattr(chained_proposal, "proposal_id", "") or "")
                chained_tool = str(
                    getattr(chained_proposal, "tool_name", "") or "a tool"
                )
                chained_why = str(getattr(chained_proposal, "policy_reason", "") or "")
                note = f"Waiting for your approval to run {chained_tool}." + (
                    f" {chained_why}" if chained_why else ""
                )
                _settle_prospection_prospect(
                    "awaiting_approval",
                    result_text=note,
                    new_proposal_id=chained_id,
                )
            elif decision == "approved" and response is not None:
                _settle_prospection_prospect("executed", result_text=response)
            elif decision == "rejected":
                _settle_prospection_prospect("rejected")
            return ApprovalResumeResult(
                proposal=proposal,
                tool_result=tool_result,
                assistant_response=response,
                consumed=consumed,
            )

        if not continue_model or not self.model:
            return done(None)

        # A streamed run told the model to finish with memorizz_finalize_answer,
        # which this continuation does not offer; without this the model
        # writes about the missing tool instead of answering.
        messages = [
            message
            for message in messages
            if not (
                isinstance(message, dict)
                and message.get("role") == "system"
                and "memorizz_finalize_answer" in str(message.get("content") or "")
            )
        ]
        tools = self._build_llm_tools(query, user_id=user_id)
        self._set_provider_cache_scope()
        from contextlib import nullcontext

        from ..prospection.guard import CAREFUL, OPEN, acting, prospection_pass
        from ..tool_context import reset_tool_context, set_tool_context

        guard = checkpoint.get("prospection_guard") or checkpoint.get("proactive_guard")
        guard_mode = (
            guard.get("mode")
            if isinstance(guard, dict) and guard.get("mode") in (CAREFUL, OPEN)
            else None
        )
        guard_cm = (
            acting(guard_mode, str(guard.get("reason") or ""))
            if guard_mode
            else nullcontext()
        )
        resume_tc: Dict[str, Any] = {"user_id": user_id}
        prospect_ckpt_id = checkpoint.get("prospection_prospect_id") or checkpoint.get(
            "proactive_suggestion"
        )
        if prospect_ckpt_id:
            resume_tc["prospection_prospect_id"] = prospect_ckpt_id
            resume_tc["proactive_suggestion"] = prospect_ckpt_id
        if guard_mode == CAREFUL:
            resume_tc["_memorizz_skip_delegation"] = True
        tc_token = set_tool_context(resume_tc)
        try:
            pass_cm = prospection_pass() if prospect_ckpt_id else nullcontext()
            with pass_cm, guard_cm:
                for iteration in range(self._get_tool_iteration_limit()):
                    response = self._generate_with_trace(
                        _to_jsonable(messages),
                        tools=tools,
                        iteration=iteration + 1,
                        stage="approval_resume",
                    )
                    self._record_context_window_usage(
                        stage=f"approval_resume_{iteration + 1}"
                    )
                    if isinstance(response, str):
                        return done(response)
                    if hasattr(response, "choices") and response.choices:
                        message = response.choices[0].message
                        if not message.tool_calls:
                            if message.content:
                                return done(message.content)
                            return done(
                                "I couldn't generate a response.",
                                self._approval_decided_note(proposal, decision),
                            )
                        self._append_assistant_tool_calls(messages, message)
                        self._execute_turn_tool_calls(
                            message.tool_calls,
                            messages,
                            workflow,
                            user_id,
                            streaming=False,
                            query=query,
                        )
                        continue
                    break
        except ApprovalRequired as approval:
            # The run reached another guarded call: its waiting note takes
            # the place of this one.
            return done(
                self._approval_required_payload(approval.proposal),
                chained_proposal=approval.proposal,
            )
        finally:
            reset_tool_context(tc_token)
        return done(
            "I reached the maximum number of tool-call iterations while resuming.",
            self._approval_decided_note(proposal, decision),
        )

    def run_stream_events(
        self,
        query,
        *,
        delivery_mode=None,
        cancellation=None,
        queue_size=64,
        connect_controls=False,
        **kwargs,
    ):
        """Return a closeable, ordered v1 event stream (no private reasoning).

        Accepts ``run()``'s keyword arguments, including ``trace_tags``.
        ``connect_controls=True`` says this host draws a control to connect
        a missing capability when ``capability.requested`` arrives; only
        then does the agent tell the user a button is shown.
        """
        from ..streaming import agent_event_stream

        _require_one_memory_id(kwargs.get("memory_id"))
        if kwargs.get("trace_tags") is not None:
            # Invalid tags fail here, before a worker starts the turn.
            kwargs["trace_tags"] = normalize_trace_tags(kwargs["trace_tags"])
        return agent_event_stream(
            self,
            query,
            delivery_mode=delivery_mode,
            cancellation=cancellation,
            queue_size=queue_size,
            connect_controls=connect_controls,
            **kwargs,
        )

    async def arun_stream_events(self, query, **kwargs):
        """Async event iterator backed by one owned execution context/worker."""
        stream = self.run_stream_events(query, **kwargs)
        async for event in stream.async_events():
            yield event

    def run_stream(
        self,
        query: str,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        tool_context: Optional[Dict[str, Any]] = None,
        raise_on_provider_error: bool = False,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        observability_context: Optional[Dict[str, Any]] = None,
        retrieval_policy: Any = None,
        trace_tags: Optional[Dict[str, str]] = None,
        memory_capture: Optional[bool] = None,
        also_recall_from: Optional[Iterable[str]] = None,
    ) -> Generator[str, None, None]:
        """
        Run the agent with streaming output, yielding text chunks as they arrive.

        This method mirrors ``run()`` but yields partial text tokens so callers
        can display incremental output.  It honours the same caching, memory,
        and tool-calling logic as the synchronous path.

        Args:
            query: The user's query
            memory_id: Optional memory ID
            thread_id: Optional thread ID
            user_id: Optional end-user identifier for multi-tenant scoping. See
                ``run()`` for the full semantics.
            context: Optional per-call ephemeral context (M2). See ``run()``
                for the full semantics and recommended schema. Not persisted
                to ``conversation_memory``.
            tool_context: Optional per-call dict made available to tool
                functions via ``memorizz.get_tool_context()`` (M4). See
                ``run()`` for the full semantics. Not sent to the LLM.
            raise_on_provider_error: Re-raise LLM/provider API failures after
                emitting typed terminal events. Defaults to ``False`` for
                compatibility with UI streams that render inline failures.
            event_callback: Optional callback scoped to this stream only. This
                is concurrency-safe and preferred over mutating a shared agent
                with ``set_stream_event_callback`` immediately before a run.
            observability_context: Optional content-free host provenance. See
                ``run()``; the same strict persistence allowlist applies.
            retrieval_policy: Optional policy for this stream only. See
                ``run()``.
            trace_tags: Optional run labels for this turn's trace. See
                ``run()``; ``run_stream_events(..., trace_tags=...)`` passes
                them here.
            memory_capture: ``False`` keeps this turn's message out of entity
                capture and memory routing. See ``run()``.
            also_recall_from: Other memories this stream may also read. See
                ``run()``.

        Yields:
            str: Partial text chunks of the agent's response

        .. deprecated:: 0.13
            Use :meth:`run_stream_events`. This method will be removed in 0.14.
        """
        _require_one_memory_id(memory_id)
        if also_recall_from is not None:
            retrieval_policy = self._policy_also_recalling(
                retrieval_policy, also_recall_from
            )
        trace_tags = normalize_trace_tags(trace_tags)
        if memory_capture is not None:
            previous_capture = self._memory_capture_override
            self._memory_capture_override = bool(memory_capture)
            try:
                yield from self.run_stream(
                    query,
                    memory_id=memory_id,
                    thread_id=thread_id,
                    user_id=user_id,
                    context=context,
                    tool_context=tool_context,
                    raise_on_provider_error=raise_on_provider_error,
                    event_callback=event_callback,
                    observability_context=observability_context,
                    retrieval_policy=retrieval_policy,
                    trace_tags=trace_tags,
                )
            finally:
                self._memory_capture_override = previous_capture
            return
        if retrieval_policy is not None:
            previous_policy = self._retrieval_policy_override
            self._retrieval_policy_override = self._call_policy(retrieval_policy)
            try:
                yield from self.run_stream(
                    query,
                    memory_id=memory_id,
                    thread_id=thread_id,
                    user_id=user_id,
                    context=context,
                    tool_context=tool_context,
                    raise_on_provider_error=raise_on_provider_error,
                    event_callback=event_callback,
                    observability_context=observability_context,
                    trace_tags=trace_tags,
                )
            finally:
                self._retrieval_policy_override = previous_policy
            return
        logger.info(f"MemAgent {self.agent_id} streaming query: {query[:50]}...")
        if session_for(self) is None:
            # Called directly rather than driven by the event engine.
            warnings.warn(
                "MemAgent.run_stream() is deprecated and will be removed in "
                "0.14; use run_stream_events() for answer deltas, tool status "
                "and a typed terminal result.",
                DeprecationWarning,
                stacklevel=2,
            )

        from ..prospection.guard import CAREFUL as _PROSPECTION_CAREFUL
        from ..prospection.guard import active_guard as _active_prospection_guard

        if (
            self.meta_harness is not None
            and self.meta_harness_mode == "runtime"
            and not (tool_context or {}).get("_memorizz_harness_native")
            and (_active_prospection_guard() or {}).get("mode") != _PROSPECTION_CAREFUL
        ):
            yield self.run(
                query,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                context=context,
                tool_context=tool_context,
                observability_context=observability_context,
                trace_tags=trace_tags,
            )
            return

        if (
            self.delegates
            and self.delegation_config.get("enabled", True)
            and self.delegation_config.get("mode", "auto") in {"auto", "deterministic"}
            and not (tool_context or {}).get("_memorizz_skip_delegation")
        ):
            result = self.delegate(
                query,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                context=context,
                tool_context=tool_context,
            )
            yield serialize_tool_result(result)
            return

        from ..llms.streaming import streaming_capabilities

        if self.model is None and session_for(self) is not None:
            raise ProviderStreamError(
                "model_not_configured",
                detail=self._no_llm_message().removeprefix("Error: "),
            )
        if not self.model or not streaming_capabilities(self.model)["text_deltas"]:
            # Fallback: run synchronously and yield the full result
            yield self.run(
                query,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
                context=context,
                tool_context=tool_context,
                observability_context=observability_context,
                trace_tags=trace_tags,
            )
            return

        # M4: scope per-call tool context for tools reading via get_tool_context().
        from ..tool_context import reset_tool_context, set_tool_context

        _tc_token = set_tool_context(tool_context or {})
        previous_event_callback = self._stream_event_callback
        if event_callback is not None:
            self._stream_event_callback = event_callback
        trace_initialized = False
        trace_finished = False
        turn_status = "error"
        turn_error_code: Optional[str] = None
        full_response = ""
        session = session_for(self)
        try:
            check_cancelled()
            # 1. Prepare IDs with per-thread state isolation.
            memory_id, thread_id = self._resolve_execution_state(memory_id, thread_id)
            self._begin_trace_turn(
                user_id, query=query, emit_start=False, trace_tags=trace_tags
            )
            trace_initialized = True
            # M3: the lifecycle event is emitted after ID resolution so every
            # callback receives the same durable identity as persisted spans.
            self._emit_stream_event(
                "stream_start",
                {
                    "agent_id": self.agent_id,
                    "memory_id": memory_id,
                    "thread_id": thread_id,
                    "user_id": user_id,
                    "has_request_context": bool(context),
                },
            )
            self._emit_trace_turn_start()
            self._emit_context_provenance_trace(observability_context, context)
            cache_metadata, cached = self._begin_turn_cache_lookup(
                query, thread_id, user_id, context, stream=True
            )
            if cached:
                yield cached
                if session:
                    session.answer_done()
                check_cancelled()
                self._accept_cached_turn(query, cached, memory_id, thread_id, user_id)
                turn_status = "success"
                self._finish_trace_turn(turn_status)
                trace_finished = True
                self._emit_stream_event(
                    "stream_end",
                    {"reason": "cache_hit", "agent_id": self.agent_id},
                )
                return

            # 3. Build context and prompt
            built_context = self._build_context(
                query,
                memory_id,
                user_id=user_id,
                include_entity_memory=not self._host_owns_entity_personalization(
                    context
                ),
            )
            built_context = self._attach_personalization_context(built_context, context)
            built_context = self._attach_prospection_context(
                built_context,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
            )
            system_prompt = self._build_system_prompt()
            self._emit_memory_context_trace(built_context)
            if session:
                session.emit("status", stage="context_ready")

            # 4. Stream the LLM interaction
            full_response = ""
            for chunk in self._execute_llm_interaction_stream(
                system_prompt,
                query,
                built_context,
                user_id=user_id,
                request_context=context,
            ):
                full_response += chunk
                yield chunk
            if session and session.outcome != "completed":
                turn_status = session.outcome
                turn_error_code = session.error_code
                return
            check_cancelled()
            interaction_error = self._turn_failure_code(stream=True)
            if interaction_error:
                turn_error_code = interaction_error
                self._finish_trace_turn("error", error_code=interaction_error)
                trace_finished = True
                self._emit_stream_event(
                    "stream_end",
                    {
                        "reason": "error",
                        "error_code": interaction_error,
                        "agent_id": self.agent_id,
                    },
                )
                return
            if session:
                session.answer_done()

            # 5-6. Cache the response and record the exchange in memory
            self._finish_turn(
                query,
                full_response,
                memory_id,
                thread_id,
                user_id,
                cache_metadata,
                session=session,
            )
            turn_status = "success"
            self._finish_trace_turn(turn_status)
            trace_finished = True
            self._emit_stream_event(
                "stream_end",
                {
                    "reason": "completed",
                    "agent_id": self.agent_id,
                    "response_length": len(full_response),
                },
            )

        except StreamCancelled:
            turn_status, turn_error_code = "cancelled", "cancelled"
            raise
        except Exception as e:
            # Include full traceback so we can pinpoint which step in the
            # streaming pipeline failed (LOB-serialization bugs surface here
            # without a locator, which is useless for debugging).
            if isinstance(e, ProviderStreamError):
                # A named condition whose message says what to do: the
                # traceback adds nothing, and the caller reports it.
                logger.info("MemAgent streaming stopped: %s", e)
            else:
                logger.exception("MemAgent streaming failed: %s", e)
            # M3: structured error event so SSE translators / UIs can render
            # an inline error banner instead of treating the error as text.
            is_provider_error, is_auth_error, provider_status = _provider_error_details(
                e
            )
            error_code = (
                "provider_authentication_failed"
                if is_auth_error
                else "provider_error"
                if is_provider_error
                else "stream_error"
            )
            if isinstance(e, ProviderStreamError):
                error_code = e.code
            turn_error_code = error_code
            if trace_initialized:
                self._finish_trace_turn("error", error_code=turn_error_code)
                trace_finished = True
            self._emit_stream_event(
                "error",
                {
                    "message": str(e),
                    "exception_type": type(e).__name__,
                    "recoverable": False,
                    "terminal": True,
                    "error_code": error_code,
                    "provider_status_code": provider_status,
                    "agent_id": self.agent_id,
                },
            )
            self._emit_stream_event(
                "stream_end",
                {
                    "reason": "error",
                    "error_code": error_code,
                    "agent_id": self.agent_id,
                },
            )
            if isinstance(e, (CompletionRejectedError, ProviderStreamError)):
                raise
            if session:
                raise
            if raise_on_provider_error and is_provider_error:
                raise
            if self._raises_errors():
                raise
            yield f"I apologize, but I encountered an error: {str(e)}"
        finally:
            if trace_initialized:
                if not trace_finished:
                    self._finish_trace_turn(
                        turn_status,
                        error_code=turn_error_code,
                        query=query,
                        partial_reply=full_response,
                    )
                self._record_stream_trace_bundle(
                    memory_id,
                    thread_id,
                    user_id=user_id,
                )
            self._stream_trace_events = None
            if event_callback is not None:
                self._stream_event_callback = previous_event_callback
            # M4: always release the per-call tool_context scope.
            reset_tool_context(_tc_token)

    def set_delegation_event_callback(
        self, callback: Optional[Callable[[Dict[str, Any]], None]]
    ):
        """Receive delegate task events (started, finished) for runs in the
        current context, as ``delegate(on_task_event=...)`` would."""
        self._delegation_event_callback = callback
        return self

    def set_stream_event_callback(
        self,
        callback: Optional[Callable[[Dict[str, Any]], None]],
        *,
        chunk_traces: bool = True,
    ):
        """Attach or clear a callback for structured streaming events.

        A long ``trace`` event (a tool result, most often) arrives in pieces
        of about 420 characters: every piece carries the same ``trace_id``
        and ``title``, ``append`` is true on each one after the first, and
        ``complete`` is true on the last. A page can then show a result as it
        fills in. A host that wants one event per trace passes
        ``chunk_traces=False`` and gets each trace once, whole
        (``append=False``, ``complete=True``).

        The callback receives a single ``dict`` per event with at minimum a
        ``type`` key. The full taxonomy of events emitted during a
        ``run_stream()`` invocation is:

        ============  =================================================================
        type          payload (additional keys)
        ============  =================================================================
        stream_start  ``agent_id``, ``memory_id``, ``thread_id``, ``user_id``,
                      ``has_request_context``. Fired once at the very top of
                      run_stream so consumers can render "thinking…" UX before
                      any text arrives.
        trace         ``trace_kind`` discriminator with values: ``reasoning``,
                      ``tool_call``, ``tool_result``. Plus ``title``, ``content``,
                      ``trace_id``, ``tool_name`` etc. depending on kind.
        error         ``message``, ``exception_type``, ``recoverable``,
                      ``terminal``, ``error_code``, optional
                      ``provider_status_code``, and ``agent_id``. Fired when
                      run_stream catches an exception mid-stream — UIs should
                      render an error banner.
        stream_end    ``reason`` (``completed``/``cache_hit``/``error``),
                      ``agent_id``, optional ``response_length``. Fired once
                      when the stream terminates.
        completion_check  Candidate acceptance, code, digest and attempt evidence.
        ============  =================================================================

        Text chunks themselves are yielded by the generator, not surfaced via
        this callback. Translators that need a unified event stream (e.g. an
        SSE bridge) should combine the yielded chunks (as ``content`` events)
        with the callback events.
        """
        self._stream_event_callback = callback
        self._stream_chunk_traces = bool(chunk_traces)
        return self

    def _emit_stream_event(
        self, event_type: str, payload: Optional[Dict[str, Any]] = None
    ) -> None:
        """Emit a structured stream event to the UI callback when configured.

        See :meth:`set_stream_event_callback` for the full event taxonomy.
        """
        enriched_payload = dict(payload or {})
        if self._current_root_trace_id:
            for key, value in self._trace_identity_payload().items():
                enriched_payload.setdefault(key, value)

        if event_type == "trace" and self._stream_trace_events is not None:
            self._stream_trace_events.append(dict(enriched_payload))

        callback = self._stream_event_callback
        if not callback:
            return
        event: Dict[str, Any] = {"type": event_type}
        if enriched_payload:
            event.update(enriched_payload)
        try:
            callback(event)
        except Exception as exc:
            from ..observability.pipeline import record_pipeline_metric

            record_pipeline_metric(self.memory_provider, "callback_failures")
            logger.debug("Stream event callback failed (%s)", type(exc).__name__)

    def _preview_stream_payload(self, value: Any, limit: int = 1800) -> str:
        """Serialize arbitrary event data into a bounded preview string."""
        if value is None:
            return ""
        if isinstance(value, str):
            text = value
        else:
            try:
                text = json.dumps(value, ensure_ascii=False)
            except Exception:
                text = str(value)
        text = text.strip()
        if len(text) <= limit:
            return text
        return f"{text[:limit]}..."

    def _emit_stream_trace_chunks(
        self,
        trace_kind: str,
        title: str,
        content: Any,
        *,
        trace_id: Optional[str] = None,
        chunk_size: int = 420,
        preview_limit: int = 12000,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit a trace payload in small chunks so the UI can render incrementally."""
        payload_text = (
            self._preview_stream_payload(content, limit=preview_limit)
            or "(empty result)"
        )
        if not self._stream_chunk_traces:
            chunk_size = max(len(payload_text), 1)
        chunks = [
            payload_text[i : i + chunk_size]
            for i in range(0, len(payload_text), chunk_size)
        ] or ["(empty result)"]

        base_payload: Dict[str, Any] = {
            "trace_kind": trace_kind,
            "title": title,
        }
        if trace_id:
            base_payload["trace_id"] = trace_id
        if extra:
            base_payload.update(extra)

        total_chunks = len(chunks)
        for idx, chunk in enumerate(chunks):
            payload = dict(base_payload)
            payload["content"] = chunk
            payload["append"] = idx > 0
            payload["complete"] = idx == total_chunks - 1
            self._emit_stream_event("trace", payload)

    def _build_trace_bundle_events(
        self, events: Optional[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """Normalize and compact streamed trace events for persistence."""
        if not events:
            return []

        normalized: List[Dict[str, Any]] = []
        by_trace_id: Dict[str, Dict[str, Any]] = {}
        # Keep a deliberately bounded set of structured attributes. These are
        # needed for reliable analysis in the UI, while arbitrary callback
        # payloads must not become an accidental persistence channel.
        metadata_fields = TRACE_METADATA_FIELDS

        for event in events:
            if not isinstance(event, dict):
                continue

            trace_kind = str(event.get("trace_kind") or event.get("kind") or "trace")
            trace_kind = trace_kind.strip().lower() or "trace"
            title = str(event.get("title") or "Trace").strip() or "Trace"
            content = self._preview_stream_payload(
                event.get("content") or event.get("message") or "",
                limit=12000,
            )
            trace_id = str(event.get("trace_id") or "").strip()
            append_mode = bool(event.get("append"))

            if trace_id and append_mode and trace_id in by_trace_id:
                existing = by_trace_id[trace_id]
                existing["content"] = f"{existing.get('content', '')}{content}"[:12000]
                continue

            entry = {
                "trace_kind": trace_kind,
                "title": title[:160],
                "content": content[:12000],
            }
            if trace_id:
                entry["trace_id"] = trace_id
                by_trace_id[trace_id] = entry
            from ..observability.models import ResourceRef, SelectionDecision

            for field, model, maximum in (
                ("selection_ledger", SelectionDecision, 64),
                ("input_refs", ResourceRef, 32),
                ("output_refs", ResourceRef, 32),
            ):
                if isinstance(event.get(field), list):
                    try:
                        entry[field] = [
                            model.model_validate(value).model_dump(
                                mode="json", exclude_none=True
                            )
                            for value in event[field][:maximum]
                        ]
                    except ValueError:
                        from ..observability.pipeline import record_pipeline_metric

                        record_pipeline_metric(
                            self.memory_provider, "dropped_metadata_fields"
                        )
            # What to show a person for this step; bounded where it was made.
            if isinstance(event.get("display"), dict) and event["display"].get("kind"):
                entry["display"] = dict(event["display"])
            for field in metadata_fields:
                value = event.get(field)
                if field == "grounding_source_ids" and isinstance(value, (list, tuple)):
                    entry[field] = [
                        item[:240] for item in value[:16] if isinstance(item, str)
                    ]
                    continue
                if value is None or not isinstance(value, (str, int, float, bool)):
                    continue
                entry[field] = value[:240] if isinstance(value, str) else value
            # Run labels were validated when the turn began.
            if isinstance(event.get("trace_tags"), dict) and event["trace_tags"]:
                entry["trace_tags"] = dict(event["trace_tags"])
            normalized.append(entry)

        return [item for item in normalized if item.get("title") or item.get("content")]

    def _record_stream_trace_bundle(
        self,
        memory_id: str,
        thread_id: str,
        user_id: Optional[str] = None,
    ) -> None:
        """Persist reasoning/tool traces outside the conversational recall path."""
        session = session_for(self)
        if not getattr(self, "observability", True):
            # observability=False: the turn leaves no trace anywhere.
            if session:
                session.persistence["trace"] = "disabled"
            return
        if not self.memory_provider and session:
            session.persistence["trace"] = "not_configured"
        # A handful of legacy provider-like integrations expose ``store`` but
        # no way to list or query a memory type. Writing trace bundles there
        # would create permanently unreadable data. Full MemoryProvider
        # implementations always expose at least one of these read surfaces.
        can_store = bool(self.memory_provider) and any(
            callable(getattr(self.memory_provider, method_name, None))
            for method_name in ("query_observability_records", "list_all")
        )
        exports = getattr(self, "observability_config", None) is not None
        if not can_store and not exports:
            return

        trace_events = self._build_trace_bundle_events(self._stream_trace_events)
        if not trace_events:
            return

        context = {
            **self._trace_identity_payload(),
            "memory_id": memory_id,
            "thread_id": thread_id,
            "user_id": user_id,
        }
        if exports:
            sent_to = self._export_trace_turn(context, trace_events)
            if sent_to:
                # MemoRizz's copy says where else the turn went, so the
                # Traces page links only turns that reached the provider.
                root = context.get("root_trace_id")
                for event in reversed(trace_events):
                    if event.get("span_id") == root:
                        event["trace_export"] = sent_to
                        break
        if not can_store:
            return

        try:
            from ..observability import ObservabilityStore

            ObservabilityStore(self.memory_provider).record_trace_bundle(
                trace_context=context,
                events=trace_events,
            )
            if session:
                session.persistence["trace"] = "written"
            logger.debug(
                "Recorded private trace bundle: %s events for thread %s",
                len(trace_events),
                thread_id,
            )
        except Exception as exc:
            logger.warning("Failed to record trace bundle: %s", exc)
            if session:
                session.persistence["trace"] = "failed"

    def _format_recent_tool_logs_digest(self, limit: int = 10) -> str:
        """Build a compact, agent-facing digest of this thread's tool_log entries.

        Added to the per-turn memory block (in the final user message, after
        the cached prefix) so the agent retains pickable ``tool_log_id``
        references across turns — the placeholder rows themselves are
        filtered out of the LLM's history to avoid orphan tool-role messages.
        This is the durable recall channel. MemoRizz's own memory tools
        (``_MEMORY_BOOKKEEPING_TOOLS``) are left out.

        Format (one entry per line):
            • <tool_log_id>  tool=<name>  args=<short>  digest=<one-liner>

        Returns empty string when there's nothing to surface.
        """
        if not self.memory_manager or not self._current_memory_id:
            return ""
        try:
            # Read past bookkeeping calls so up to ``limit`` real ones remain.
            rows = self.memory_manager.list_tool_logs(
                memory_id=self._current_memory_id,
                limit=limit * 4,
                user_id=self._current_user_id,
                thread_id=self._current_thread_id,
            )
        except Exception as exc:
            logger.debug("Tool-log digest lookup failed: %s", exc)
            return ""
        if not isinstance(rows, (list, tuple)) or not rows:
            return ""
        lines: List[str] = []
        for row in rows:
            if len(lines) >= limit:
                break
            if not isinstance(row, dict):
                continue
            tlid = row.get("tool_log_id") or row.get("_id") or ""
            if not tlid:
                continue
            tname = row.get("tool_name") or "?"
            if tname in _MEMORY_BOOKKEEPING_TOOLS:
                continue
            args_text = _summarize_tool_args(row.get("arguments"), limit=120)
            # Tool-log result is stored as a string; parse if it looks like JSON
            # so we can still produce a field-aware digest.
            raw_result: Any = row.get("result")
            if isinstance(raw_result, str) and raw_result.strip().startswith(
                ("{", "[")
            ):
                try:
                    raw_result = json.loads(raw_result)
                except Exception:
                    pass
            digest = _summarize_tool_result(raw_result, preview_limit=200)
            ids = _extract_identifiers(raw_result)
            bits = [f"tool={tname}"]
            if args_text:
                bits.append(f"args={args_text}")
            # ``ids`` BEFORE ``digest``: identifiers are the thing the agent
            # most needs to re-grab next turn, and they must survive even when
            # the shape-aware digest collapses to e.g. ``ok=true``.
            if ids:
                bits.append(f"ids={ids}")
            if digest:
                bits.append(f"digest={digest}")
            lines.append(f"• {tlid}  " + "  ".join(bits))
        if not lines:
            return ""
        # "For reference" and "only when": a small model otherwise reads the
        # list as work to do and opens the entries one by one.
        return (
            "Earlier tool results in this conversation, for reference. Open "
            "one with `retrieve_tool_log_entry('<id>')` only when the message "
            "below needs it:\n" + "\n".join(lines)
        )

    def _is_trace_bundle_message(self, message: Any) -> bool:
        """Return True when a conversation row is a persisted trace bundle.

        Delegates to the public :func:`memorizz.is_trace_bundle_entry` so the
        detection lives in exactly one place (the same helper external consumers
        use to filter these internal rows out of displayed history).
        """
        return is_trace_bundle_entry(message)

    def _no_llm_message(self) -> str:
        """User-facing message when self.model is missing.

        Surfaces the captured init exception (HF download failure, gated
        repo, missing transformers feature, etc.) so the chat reply names
        the actual cause rather than the generic "No LLM model configured".
        """
        detail = getattr(self, "_llm_init_error", None)
        if detail:
            return f"Error: LLM failed to initialize — {detail}"
        return "Error: No LLM model configured"

    def _build_llm_tools(
        self, query: str = "", user_id: Optional[str] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """Build a strict, progressively disclosed tool surface for one turn."""
        if not self.tool_manager:
            return None
        router = getattr(self, "semantic_tool_router", None)
        if router is not None:
            # Tools render before the system prompt in the cached prefix, and
            # that prefix is shared by every conversation with this agent.
            tools = router.schemas_for_turn(
                query, user_id=user_id, cache_scope=self.agent_id or "anon"
            )
        else:
            tools = [
                schema
                for metadata in (self.tool_manager.get_tool_metadata() or [])
                if (schema := tool_metadata_to_openai(metadata)) is not None
            ]
            tools.sort(key=lambda item: str(item["function"]["name"]))

        # Nothing to look up for a user with no entities: leave the lookup
        # out (the upsert stays), so the model does not spend a call on it.
        def _is_lookup(item: Dict[str, Any]) -> bool:
            return (item.get("function") or {}).get("name") == "entity_memory_lookup"

        if any(_is_lookup(item) for item in tools or []):
            if not self._entity_lookup_offered():
                tools = [item for item in tools if not _is_lookup(item)]
        return tools or None

    def _set_provider_cache_scope(self) -> None:
        """Give the LLM provider a stable per-conversation prompt-cache key.

        OpenAI routes requests to cache shards by prefix-hash + this key;
        pinning it to the conversation keeps every turn on the same shard.
        Providers without ``set_prompt_cache_key`` (Anthropic,
        Ollama, local servers) are silently skipped.
        """
        setter = getattr(self.model, "set_prompt_cache_key", None)
        if not callable(setter):
            return
        try:
            setter(self._prompt_cache_scope())
        except Exception as exc:
            logger.debug("Failed to set prompt cache key: %s", exc)

    def _prompt_cache_scope(self) -> str:
        """Identify the conversation whose prompt prefix should stay reusable.

        Keyed by memory, not thread: a streamed run that omits ``thread_id``
        starts a new thread every turn, which would rotate the key on each
        request of the same conversation.
        """
        return "memorizz:{agent}:{memory}".format(
            agent=self.agent_id or "anon",
            memory=self._current_memory_id or "default",
        )

    def _used_only_environment_tools(self, workflow) -> bool:
        """True when every step of ``workflow`` called a tool lent by an
        environment the agent is in (see :meth:`enter_environment`)."""
        lent = {name for names in self._environment_tools.values() for name in names}
        if not lent:
            return False
        steps = workflow.steps
        values = list(steps.values()) if isinstance(steps, dict) else list(steps)
        return bool(values) and all(
            isinstance(step, dict) and step.get("_id") in lent for step in values
        )

    def _persist_workflow_run(self, workflow) -> bool:
        """Store a captured workflow and feed the continual-learning loop.

        Single funnel for BOTH the streaming and non-streaming capture
        paths, so per-run enrichment (canonical hashing inside
        ``store_workflow``, skill attribution, promotion scheduling) can
        never drift between them. Learning hooks are fail-safe: they must
        never break a user-facing run.
        """
        if not (workflow and workflow.steps) or self.memory_provider is None:
            return False
        if getattr(workflow, "awaiting_approval", False):
            return False  # stored when the approved resume finishes the run
        if self._used_only_environment_tools(workflow):
            # Nothing to learn from: every tool it used leaves with the
            # environment, so the workflow could never be run again (and a
            # skill promoted from it would name tools the agent lacks).
            return False
        self._apply_workflow_outcome_evaluator(workflow)
        try:
            record_id = workflow.store_workflow(self.memory_provider)
            logger.info("Stored workflow with %s steps", len(workflow.steps))
        except Exception as exc:
            logger.error("Error storing workflow: %s", exc)
            return False
        if record_id and self._active_retrieval_policy().is_sealed:
            # Recalled inside this thread only (RetrievalPolicy.workflow_scope).
            self._mark_sealed(MemoryType.WORKFLOW_MEMORY, [record_id])
        # Where a host's later record_task_outcome(verified=True) for this
        # turn finds the run it is confirming.
        self._last_workflow_ref = {
            "record_id": str(record_id) if record_id else None,
            "workflow_id": str(getattr(workflow, "workflow_id", "") or ""),
            "turn_id": self._current_turn_id,
        }
        if self.continual_learning_manager:
            try:
                self.continual_learning_manager.record_run_outcome(
                    workflow, record_id=record_id
                )
                if not self.memory_consolidation.refine_cycle:
                    # With refine_cycle on, promotion runs inside the cycle.
                    self.continual_learning_manager.maybe_run_scheduled_cycle()
            except Exception as exc:
                logger.error("Continual-learning post-run hook failed: %s", exc)
        if self.learning_control_plane is not None:
            try:
                outcome_value = getattr(
                    getattr(workflow, "outcome", None), "value", "unknown"
                )
                self.learning_control_plane.record_workflow(
                    workflow_id=str(workflow.workflow_id),
                    outcome=str(outcome_value),
                    canonical_hash=getattr(workflow, "canonical_hash", None),
                    step_count=len(workflow.steps),
                    skills_activated=list(
                        getattr(workflow, "skills_activated", None) or []
                    ),
                    scope={
                        **self._trace_identity_payload(),
                        "workflow_id": str(workflow.workflow_id),
                    },
                )
            except Exception as exc:
                logger.debug("Learning workflow-event capture failed: %s", exc)
        try:
            outcome_value = getattr(getattr(workflow, "outcome", None), "value", None)
            if outcome_value in {"success", "failure"}:
                trace_context = self.get_trace_context()
                trace_context["workflow_id"] = str(workflow.workflow_id)
                self.record_task_outcome(
                    outcome_value,
                    # Without an application evaluator this is execution
                    # health, not verified business success.
                    verified=self.workflow_outcome_evaluator is not None,
                    source=(
                        "workflow_outcome_evaluator"
                        if self.workflow_outcome_evaluator is not None
                        else "tool_execution"
                    ),
                    metrics={"step_count": len(workflow.steps)},
                    trace_context=trace_context,
                    external_id=str(workflow.workflow_id),
                )
        except Exception as exc:
            logger.debug("Workflow outcome trace linkage failed: %s", exc)
        return True

    def _apply_workflow_outcome_evaluator(self, workflow) -> None:
        """Apply an application business-success rubric before persistence.

        Tool execution only proves that a run completed without raising. A
        configured evaluator can inspect the complete captured ``Workflow``
        and return ``True``/``False``, ``WorkflowOutcome``,
        ``"success"``/``"failure"``, or ``None`` to keep the current outcome.
        Evaluation is fail-closed for learning, but never interrupts the
        user-facing run. An execution failure cannot be upgraded to success.
        """
        evaluator = self.workflow_outcome_evaluator
        if evaluator is None:
            return

        from ..long_term.procedural.workflow.workflow import WorkflowOutcome

        execution_failed = workflow.outcome == WorkflowOutcome.FAILURE
        try:
            result = evaluator(workflow)
        except Exception as exc:
            workflow.outcome = WorkflowOutcome.FAILURE
            logger.warning(
                "Workflow outcome evaluator failed; recording learning failure: %s",
                exc,
            )
            return

        if result is None:
            return
        if isinstance(result, WorkflowOutcome):
            evaluated = result
        elif isinstance(result, bool):
            evaluated = WorkflowOutcome.SUCCESS if result else WorkflowOutcome.FAILURE
        elif isinstance(result, str):
            try:
                evaluated = WorkflowOutcome(result.strip().lower())
            except ValueError:
                workflow.outcome = WorkflowOutcome.FAILURE
                logger.warning(
                    "Workflow outcome evaluator returned unsupported value %r; "
                    "recording learning failure",
                    result,
                )
                return
        else:
            workflow.outcome = WorkflowOutcome.FAILURE
            logger.warning(
                "Workflow outcome evaluator returned unsupported type %s; "
                "recording learning failure",
                type(result).__name__,
            )
            return

        if execution_failed and evaluated == WorkflowOutcome.SUCCESS:
            logger.warning(
                "Workflow outcome evaluator attempted to upgrade an execution "
                "failure; preserving failure"
            )
            return
        workflow.outcome = evaluated
        # The application's rubric judged this run, so its outcome counts
        # toward the verified-outcome gate and the holdout's verified figure.
        workflow.outcome_verified = True

    def _resume_workflow_capture(
        self, checkpoint: Dict[str, Any], query: str, user_id: Optional[str]
    ):
        """Continue the workflow an approval paused, else start a new one."""
        saved = checkpoint.get("workflow")
        if (
            isinstance(saved, dict)
            and self.memory_provider is not None
            and MemoryType.WORKFLOW_MEMORY in self.active_memory_types
        ):
            from ..long_term.procedural.workflow.workflow import Workflow

            try:
                return Workflow.from_dict(saved)
            except Exception as exc:
                logger.debug("Paused workflow could not be restored: %s", exc)
        return self._init_workflow_capture(query, user_id)

    def _init_workflow_capture(self, query: str, user_id: Optional[str]):
        """Create the per-run Workflow tracker when workflow memory is active.

        Shared by the streaming and non-streaming loops so per-run
        enrichment (user scope, skill attribution) can never drift between
        them. A configured memory type alone is not a persistence backend:
        provider-less agents must remain stateless and must not construct an
        embedding-bearing Workflow that can never be stored.
        """
        if (
            self.memory_provider is None
            or MemoryType.WORKFLOW_MEMORY not in self.active_memory_types
        ):
            return None
        from ..long_term.procedural.workflow.workflow import Workflow

        workflow = Workflow(
            name="Tool Execution for Query",
            description=f"Workflow tracking tool usage for: {query[:100]}",
            memory_id=self._current_memory_id
            or (self._default_memory_id() or str(uuid.uuid4())),
            agent_id=self.agent_id,
            user_query=query,
            user_id=user_id,
            skills_activated=list(self._activated_skill_ids or []),
            skills_held_out=list(getattr(self, "_held_out_skill_ids", None) or []),
            # Embedded when stored, with its steps: most turns call no tool
            # and are never stored, and this runs before the model call.
            generate_embedding=False,
            thread_id=self._current_thread_id,
        )
        logger.debug(f"Created workflow for tracking: {workflow.workflow_id}")
        return workflow

    @staticmethod
    def _append_assistant_tool_calls(
        messages: List[Dict[str, Any]], message: Any
    ) -> None:
        """Append the assistant's tool-call message to the running history."""

        def call(tc: Any) -> Dict[str, Any]:
            entry: Dict[str, Any] = {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            # What the provider put beside the call and wants back with it
            # (Gemini's thought signature).
            extra = getattr(tc, "extra_content", None)
            if isinstance(extra, dict) and extra:
                entry["extra_content"] = extra
            return entry

        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [call(tc) for tc in message.tool_calls],
            }
        )

    def _tool_call_needs_approval(self, tool_call: Any) -> bool:
        """Best-effort pre-check: would executing this call pause for approval?"""
        if self._approval_execution_active:
            return False
        function = getattr(tool_call, "function", None)
        name = str(getattr(function, "name", "") or "")
        if not name:
            return False
        try:
            arguments = json.loads(getattr(function, "arguments", None) or "{}")
        except (TypeError, ValueError):
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        logical_name, logical_arguments = name, arguments
        router = getattr(self, "semantic_tool_router", None)
        if router is not None and name == router.INVOCATION_TOOL:
            requested = str(arguments.get("tool_name") or "").strip()
            if requested:
                try:
                    logical_name = router._resolve_name(requested)
                except Exception:
                    logical_name = requested
            nested = arguments.get("arguments")
            if isinstance(nested, dict):
                logical_arguments = nested
        try:
            policy = self._effective_tool_policy(logical_name, logical_arguments)
        except Exception:
            return False
        return bool(policy.get("requires_approval"))

    @staticmethod
    def _describe_tool_call(tool_call: Any) -> Dict[str, Any]:
        function = getattr(tool_call, "function", None)
        return {
            "tool_call_id": getattr(tool_call, "id", None),
            "name": str(getattr(function, "name", "") or ""),
            "arguments": getattr(function, "arguments", None),
        }

    @staticmethod
    def _deferred_tool_result(
        paused_tool_name: str, decision: Optional[str] = None
    ) -> str:
        """Tool message for a call skipped because a sibling awaits approval.

        ``decision`` is given on a resume ("approved" or "rejected"): the
        wait is over by then, and a result that still said "waiting" made
        the model report the call as held instead of making it.
        """
        if decision:
            outcome = (
                "has now been approved and has run"
                if decision == "approved"
                else "has now been rejected and did not run"
            )
            return json.dumps(
                {
                    "ok": False,
                    "status": "not_executed",
                    "error_code": "sibling_approval_decided",
                    "message": (
                        "Not executed: this call was held back while another "
                        f"tool call in the same turn ({paused_tool_name}) "
                        f"waited for a person's decision. That call {outcome}. "
                        "Nothing is holding this call any more: make it "
                        "again now if it is still needed."
                    ),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        return json.dumps(
            {
                "ok": False,
                "status": "not_executed",
                "error_code": "sibling_awaiting_approval",
                "message": (
                    "Not executed: another tool call in this turn "
                    f"({paused_tool_name}) is waiting for human approval. "
                    "Call this tool again after that approval is resolved "
                    "if it is still needed."
                ),
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _execute_turn_tool_calls(
        self,
        tool_calls: Any,
        messages: List[Dict[str, Any]],
        workflow,
        user_id: Optional[str],
        *,
        streaming: bool,
        query: str,
        execute: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        """Run one model turn's tool calls so an approval pause leaves no call unanswered.

        Calls that will not need approval run first, so a pause on a guarded
        call already carries their results in its checkpoint. When a call
        pauses, the calls still waiting get a "not executed" result and are
        listed in the checkpoint (``deferred_tool_calls``); a provider would
        otherwise reject the continuation for the unanswered tool_call_ids.
        """
        calls = list(tool_calls or [])
        if execute is None:

            def execute(call: Any) -> Any:
                return self._execute_and_record_tool_call(
                    call,
                    messages,
                    workflow,
                    user_id,
                    streaming=streaming,
                    query=query,
                )

        guarded = {id(call) for call in calls if self._tool_call_needs_approval(call)}
        ordered = [call for call in calls if id(call) not in guarded] + [
            call for call in calls if id(call) in guarded
        ]
        for index, call in enumerate(ordered):
            check_cancelled()
            remaining = ordered[index + 1 :]
            self._deferred_sibling_tool_calls = [
                self._describe_tool_call(sibling) for sibling in remaining
            ]
            try:
                execute(call)
            except ApprovalRequired:
                paused = str(
                    getattr(getattr(call, "function", None), "name", "") or "tool"
                )
                answered = {
                    item.get("tool_call_id")
                    for item in messages
                    if isinstance(item, dict) and item.get("role") == "tool"
                }
                for sibling in remaining:
                    sibling_id = getattr(sibling, "id", None)
                    if sibling_id in answered:
                        continue
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": sibling_id,
                            "name": self._describe_tool_call(sibling)["name"],
                            "content": self._deferred_tool_result(paused),
                        }
                    )
                raise
            finally:
                self._deferred_sibling_tool_calls = []

    def _ensure_tool_call_results(
        self,
        messages: List[Dict[str, Any]],
        deferred: Optional[List[Dict[str, Any]]] = None,
        *,
        paused_tool_name: str = "tool",
        decision: Optional[str] = None,
    ) -> None:
        """Give every tool_call of the last assistant turn a tool result.

        A checkpoint resumed with siblings that never ran (guarded siblings,
        or checkpoints written before siblings were handled) gets explicit
        "not executed" results for them before the model is called again.
        """
        last_assistant: Optional[int] = None
        for index in range(len(messages) - 1, -1, -1):
            item = messages[index]
            if (
                isinstance(item, dict)
                and item.get("role") == "assistant"
                and item.get("tool_calls")
            ):
                last_assistant = index
                break
        if last_assistant is None:
            return
        answered = {
            item.get("tool_call_id")
            for item in messages[last_assistant + 1 :]
            if isinstance(item, dict) and item.get("role") == "tool"
        }
        names = {
            item.get("tool_call_id"): item.get("name")
            for item in (deferred or [])
            if isinstance(item, dict)
        }
        for call in messages[last_assistant].get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            if call_id is None or call_id in answered:
                continue
            function = call.get("function") or {}
            name = names.get(call_id) or (
                function.get("name") if isinstance(function, dict) else None
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name or "tool",
                    "content": self._deferred_tool_result(paused_tool_name, decision),
                }
            )
            answered.add(call_id)

    def _get_approval_store(self) -> ApprovalStore:
        """Create the package-owned durable store only when approval is needed."""
        if self.approval_store is None:
            self.approval_store = default_approval_store()
        return self.approval_store

    def _effective_tool_policy(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve static callable policy plus argument-dependent MCP policy."""
        policy = (
            self.tool_manager.get_tool_policy(tool_name) if self.tool_manager else {}
        )
        value = dict(policy or {})
        target = self._mcp_call_target(tool_name, arguments)
        if target is not None:
            try:
                server = self.mcp_manager.get_server(target[0])
                remote_name = target[1]
                mutating = self.mcp_manager.tool_requires_approval(
                    server.name, remote_name
                )
                known = self.mcp_manager._known_tool(server.name, remote_name) or {}
                value.update(
                    {
                        "deterministic": False,
                        # The server's own hints: read-only and idempotent
                        # results may be reused for a short while.
                        "cacheable": (not mutating)
                        and mcp_tool_is_cacheable(known.get("annotations")),
                        "side_effects": mutating,
                        "requires_approval": mutating,
                        "approval_reason": (
                            f"MCP tool {server.name}.{remote_name} may change external data"
                            if mutating
                            else None
                        ),
                        "domains": ["mcp", server.name],
                    }
                )
            except Exception:
                pass
        from ..prospection.guard import active_guard, guarded_policy

        if active_guard() is not None:
            # A step the prospection loop took on its own: see prospection.guard
            # for which calls wait for approval.
            value = guarded_policy(
                tool_name,
                value,
                declared=target is not None or self._tool_declares_policy(tool_name),
            )
        return value

    def _tool_declares_policy(self, tool_name: str) -> bool:
        """Whether a tool states its own effects with ``governed_tool``, as
        opposed to a plain callable, which is given the defaults (no side
        effects) without anyone having said so."""
        manager = self.tool_manager
        if manager is None:
            return False
        try:
            function = manager.get_tool_callable(str(tool_name))
        except Exception:
            return False
        seen = 0
        while function is not None and seen < 8:
            if getattr(function, "__memorizz_tool_policy__", None) is not None:
                return True
            function, seen = getattr(function, "__wrapped__", None), seen + 1
        return False

    def _tool_cache_key(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        policy: Dict[str, Any],
        user_id: Optional[str],
    ) -> Tuple[Optional[str], Any]:
        """The cache key for one call, or None when it must run (with the reason)."""
        cache = getattr(self, "tool_cache", None)
        if cache is None:
            return None, None
        target = self._mcp_call_target(tool_name, arguments)
        decision = cache.decide(policy, is_mcp=target is not None)
        if not decision.cacheable:
            cache.bypass(decision.reason)
            return None, decision
        fingerprint = self._tool_cache_fingerprint(tool_name, target)
        if fingerprint is None:
            cache.bypass("unknown_tool")
            return None, decision
        cache.agent_id = self.agent_id
        return (
            cache.key(tool_name, arguments, user_id=user_id, fingerprint=fingerprint),
            decision,
        )

    def _tool_cache_fingerprint(
        self, tool_name: str, target: Optional[Tuple[str, str, Dict[str, Any]]]
    ) -> Optional[str]:
        """What the tool is: its code and schema, or its MCP server and tool."""
        if target is not None:
            try:
                server = self.mcp_manager.get_server(target[0])
                known = self.mcp_manager._known_tool(server.name, target[1]) or {}
                return callable_fingerprint(
                    None,
                    {
                        "input_schema": [
                            server.name,
                            self.mcp_manager._server_fingerprint(server),
                            target[1],
                            known.get("inputSchema") or known.get("input_schema"),
                        ]
                    },
                )
            except Exception:
                return None
        tool_data = (self.tool_manager.tools if self.tool_manager else {}).get(
            tool_name
        )
        if (
            not isinstance(tool_data, dict)
            or tool_data.get("type", "function") != "function"
        ):
            return None
        function = tool_data.get("function")
        if function is None:
            return None
        return callable_fingerprint(function, tool_data.get("metadata"))

    def _mcp_call_target(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        """(server, MCP tool, arguments) when ``tool_name`` calls an MCP tool."""
        if getattr(self, "mcp_manager", None) is None:
            return None
        if tool_name == "mcp_call_tool":
            values = arguments.get("arguments")
            return (
                str(arguments.get("server_name") or ""),
                str(arguments.get("tool_name") or ""),
                values if isinstance(values, dict) else {},
            )
        target = getattr(self, "_mcp_tool_targets", {}).get(tool_name)
        return (target[0], target[1], dict(arguments)) if target else None

    def _direct_mcp_call(
        self, arguments: Dict[str, Any]
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """``(server__tool, arguments)`` for an ``mcp_call_tool`` call whose
        tool is registered under its own name, else None."""
        server = str(arguments.get("server_name") or "")
        tool = str(arguments.get("tool_name") or "")
        if not server or not tool:
            return None
        public = self._mcp_tool_name(server, tool)
        if getattr(self, "_mcp_tool_targets", {}).get(public) != (server, tool):
            return None
        values = arguments.get("arguments")
        return public, dict(values) if isinstance(values, dict) else {}

    def _prepare_mcp_call(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], List[str]]:
        """Repair and check MCP arguments before any approval or call.

        Returns the arguments to use, an error result when they still do not
        fit the tool's schema, and a note per repair.
        """
        target = self._mcp_call_target(tool_name, arguments)
        if target is None:
            return arguments, None, []
        server_name, remote_name, values = target
        try:
            values, notes = self.mcp_manager.repair_arguments(
                server_name, remote_name, values
            )
            problems = self.mcp_manager._argument_problems(
                server_name, remote_name, values
            )
        except Exception:
            return arguments, None, []
        if tool_name == "mcp_call_tool":
            prepared = {**arguments, "arguments": values}
        else:
            prepared = values
        if not problems:
            return prepared, None, notes
        return (
            arguments,
            {
                "ok": False,
                "error_code": "invalid_arguments",
                "error": (
                    f"The arguments do not match {remote_name}'s input schema: "
                    + "; ".join(problems)
                    + ". Fix them and call the tool again."
                ),
            },
            notes,
        )

    @staticmethod
    def _approval_pause_note(payload: Any) -> Optional[str]:
        """The line stored as the reply of a turn that stopped for approval.

        ``payload`` is what ``run`` returned. None when it is not an approval
        pause. The note carries the proposal id: that is how the decision
        finds it again (:meth:`_settle_approval_turn`).
        """
        if not isinstance(payload, str) or '"approval_required"' not in payload:
            return None
        try:
            value = json.loads(payload)
        except (TypeError, ValueError):
            return None
        if not isinstance(value, dict) or value.get("status") != "approval_required":
            return None
        proposal = value.get("proposal")
        if not isinstance(proposal, dict) or not proposal.get("proposal_id"):
            return None
        return (
            f"[Waiting for approval] I asked to run {proposal.get('tool_name')} "
            "and stopped until a person approves or rejects it "
            f"(proposal {proposal['proposal_id']}). It has not run. This note "
            "is replaced by the outcome once the decision is made."
        )

    def _settle_approval_turn(
        self, checkpoint: Dict[str, Any], proposal_id: str, text: Optional[str]
    ) -> None:
        """Store what became of a paused turn in place of its waiting note.

        Without this the thread kept "waiting for approval" as the turn's
        reply and never got the resumed one, so later turns (and other
        threads, through recall) read a decided proposal as still pending.
        A turn that stored nothing when it paused (a streamed one) gets its
        whole exchange here.
        """
        manager, provider = self.memory_manager, self.memory_provider
        memory_id = checkpoint.get("memory_id")
        thread_id = checkpoint.get("thread_id")
        text = str(text or "").strip()
        if not (manager and provider and memory_id and thread_id and text):
            return
        text = self._approval_pause_note(text) or text
        user_id = checkpoint.get("user_id")
        try:
            rows = provider.retrieve_conversation_history_ordered_by_timestamp(
                memory_id,
                MemoryType.CONVERSATION_MEMORY,
                user_id=user_id,
                thread_id=thread_id,
            )
            waiting = [
                row
                for row in rows or []
                if isinstance(row, dict)
                and row.get("role") == Role.ASSISTANT.value
                and str(proposal_id) in str(row.get("content") or "")
            ]
            if not waiting:
                query = str(checkpoint.get("query") or "").strip()
                if query:
                    self._record_interaction(
                        query, text, memory_id, thread_id, user_id=user_id
                    )
                    return
            for row in waiting:
                row_id = row.get("_id") or row.get("id")
                if row_id:
                    provider.delete_by_id(str(row_id), MemoryType.CONVERSATION_MEMORY)
            manager.clear_conversation_cache(memory_id)
            unit = manager.create_conversation_memory_unit(
                role=Role.ASSISTANT,
                content=text,
                thread_id=thread_id,
                memory_id=memory_id,
                agent_id=self.agent_id,
                user_id=user_id,
            )
            unit_id = manager.save_memory_unit(unit, memory_id)
            if self._active_retrieval_policy().is_sealed:
                self._mark_sealed(MemoryType.CONVERSATION_MEMORY, [unit_id])
        except Exception as exc:
            logger.warning(
                "Could not store the outcome of approval %s in its thread: %s",
                proposal_id,
                exc,
            )

    @staticmethod
    def _approval_required_payload(proposal: Any) -> str:
        return json.dumps(
            {
                "ok": False,
                "status": "approval_required",
                "error_code": "approval_required",
                "proposal": proposal.to_dict(include_arguments=True),
                "message": (
                    "Execution is paused. A host user must approve or reject "
                    "this exact proposal, then resume it by proposal_id."
                ),
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _execute_and_record_tool_call(
        self,
        tool_call: Any,
        messages: List[Dict[str, Any]],
        workflow,
        user_id: Optional[str],
        streaming: bool = False,
        query: str = "",
    ) -> Any:
        """Execute one tool call and record every side effect.

        The single shared body for BOTH the streaming and non-streaming
        loops: argument parsing, execution, tool-log offload, compact
        placeholder, message append, placeholder persistence, and workflow
        step capture. These ~150 lines used to exist twice and had already
        drifted once; ``streaming`` only toggles the trace-event emission.
        """
        from ..long_term.procedural.workflow.workflow import WorkflowOutcome

        check_cancelled()
        # Keep context tools and direct/internal execution paths on the same
        # tenant boundary as ``run``/``run_stream``.  Approval resumption and
        # host-driven tool execution both enter through this shared method and
        # must not rely on a prior model turn having populated the field.
        self._current_user_id = user_id
        tool_started_at = time.perf_counter()
        tool_display: Optional[Dict[str, Any]] = None

        tool_name = tool_call.function.name
        raw_arguments = tool_call.function.arguments

        try:
            arguments = json.loads(raw_arguments)
        except (json.JSONDecodeError, Exception):
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}

        model_tool_name = tool_name
        logical_tool_name = tool_name
        logical_arguments = arguments
        routed_warnings: List[str] = []
        routed_call_hash: Optional[str] = None
        # Calls this turn has left after this one (None when not budgeted).
        tool_calls_left: Optional[int] = None
        error_message: Optional[str] = None
        result: Any = None
        tool_outcome: Optional[ToolOutcome] = None
        router = getattr(self, "semantic_tool_router", None)
        # Tool cache: the call's key (None when it must run), a hit, and what
        # happened, reported on the tool-result event.
        cache_key: Optional[str] = None
        cache_decision: Any = None
        cache_hit: Any = None
        cache_info: Optional[Dict[str, Any]] = None
        raw_result: Any = None
        execute_ms = 0.0

        # A routed model call is named ``invoke_tool``, but that transport name
        # is not useful to application traces. Resolve the requested logical
        # name before emitting the call event while retaining both fields for
        # audit/debugging consumers.
        if router is not None and model_tool_name == router.INVOCATION_TOOL:
            requested_name = str(arguments.get("tool_name") or "").strip()
            if requested_name:
                logical_tool_name = router._resolve_name(requested_name)
            nested_arguments = arguments.get("arguments")
            if isinstance(nested_arguments, dict):
                logical_arguments = nested_arguments

        tool_trace_id = (
            f"{model_tool_name}:{tool_call.id}"
            if getattr(tool_call, "id", None)
            else f"{model_tool_name}:{uuid.uuid4()}"
        )
        tool_span_id = str(uuid.uuid4())
        tool_parent_span_id = (
            self._current_parent_span_id or self._current_root_trace_id
        )
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "tool_call",
                "title": f"Tool Call: {logical_tool_name}",
                "tool_name": logical_tool_name,
                "logical_tool_name": logical_tool_name,
                "model_tool_name": model_tool_name,
                "tool_call_id": getattr(tool_call, "id", None),
                "trace_id": f"call:{tool_trace_id}",
                "span_id": tool_span_id,
                "parent_span_id": tool_parent_span_id,
                "status": "started",
                "content": self._preview_stream_payload(
                    logical_arguments,
                    limit=1400,
                ),
            },
        )

        if router is not None and model_tool_name == router.DISCOVERY_TOOL:
            result = router.discover_tools(
                str(arguments.get("query") or ""),
                limit=arguments.get("limit", router.top_k),
                user_id=user_id,
            )
        else:
            if router is not None and model_tool_name == router.INVOCATION_TOOL:
                try:
                    (
                        logical_tool_name,
                        logical_arguments,
                        routed_warnings,
                    ) = router.normalize_invocation(
                        str(arguments.get("tool_name") or ""),
                        arguments.get("arguments") or {},
                    )
                except (LookupError, PermissionError, TypeError, ValueError) as exc:
                    result = {
                        "ok": False,
                        "error_code": invocation_error_code(exc),
                        "error": str(exc),
                    }
                    error_message = str(exc)
            elif router is not None:
                # Direct calls are accepted only for schemas actually disclosed
                # this turn. This closes the gap where a provider could invent a
                # hidden registered function name despite never receiving it.
                try:
                    (
                        logical_tool_name,
                        logical_arguments,
                        routed_warnings,
                    ) = router.normalize_invocation(model_tool_name, arguments)
                except (LookupError, PermissionError, TypeError, ValueError) as exc:
                    result = {
                        "ok": False,
                        "error_code": invocation_error_code(exc),
                        "error": str(exc),
                    }
                    error_message = str(exc)

            if result is None and logical_tool_name == "mcp_call_tool":
                # The same call as the server's own tool: proposals, workflow
                # steps and the tool log name it one way, whichever the
                # model used.
                direct = self._direct_mcp_call(logical_arguments)
                if direct is not None:
                    logical_tool_name, logical_arguments = direct

            if result is None:
                policy = self._effective_tool_policy(
                    logical_tool_name, logical_arguments
                )
                if policy.get("side_effects"):
                    self._turn_had_side_effects = True
                    self._cache_bypass_reason = "side_effecting_tool"
                if policy.get("deterministic") is False:
                    self._turn_had_nondeterministic_tools = True
                self._turn_cache_domains.update(
                    str(item) for item in (policy.get("domains") or []) if item
                )
                # MCP arguments are fitted to the tool's schema, or fail, here:
                # approval shows exactly what will be sent, and nobody is asked
                # to approve a call that would be rejected.
                if not self._approval_execution_active:
                    logical_arguments, invalid, repairs = self._prepare_mcp_call(
                        logical_tool_name, logical_arguments
                    )
                    if repairs:
                        routed_warnings = list(routed_warnings or []) + [
                            "Arguments adjusted to the tool's schema: "
                            + "; ".join(repairs)
                        ]
                    if invalid is not None:
                        result = invalid
                        error_message = invalid["error"]
                if (
                    result is None
                    and policy.get("requires_approval")
                    and not self._approval_execution_active
                ):
                    # The tool's own check of its arguments, before anyone is
                    # asked to approve: a call it would refuse ("noop") goes
                    # back to the model and the turn goes on, instead of
                    # pausing every other call of the turn for an approval.
                    try:
                        checked = self.tool_manager.get_tool_callable(logical_tool_name)
                    except Exception:
                        checked = None
                    refusal = argument_refusal(checked, logical_arguments)
                    if refusal:
                        result = {
                            "ok": False,
                            "error_code": "invalid_arguments",
                            "error": refusal,
                        }
                        error_message = refusal
                if (
                    result is None
                    and policy.get("requires_approval")
                    and not self._approval_execution_active
                ):
                    from ..prospection.guard import active_guard as _active_guard
                    from ..tool_context import get_tool_context

                    _prospection_guard = _active_guard()
                    _tc = get_tool_context() or {}
                    _prospect_id = _tc.get("prospection_prospect_id") or _tc.get(
                        "proactive_suggestion"
                    )
                    checkpoint = {
                        "version": 1,
                        "query": query,
                        "messages": _to_jsonable(messages),
                        "model_tool_name": model_tool_name,
                        "logical_tool_name": logical_tool_name,
                        "logical_arguments": _to_jsonable(logical_arguments),
                        "tool_call_id": getattr(tool_call, "id", None),
                        "memory_id": self._current_memory_id,
                        "thread_id": self._current_thread_id,
                        "user_id": user_id,
                        "streaming": bool(streaming),
                        "routed_warnings": routed_warnings,
                        "routed_call_hash": routed_call_hash,
                        "router_state": (
                            router.checkpoint_state() if router is not None else {}
                        ),
                        # Sibling calls of this turn that did not run; the
                        # resume answers them so no tool_call_id is left open.
                        "deferred_tool_calls": _to_jsonable(
                            list(self._deferred_sibling_tool_calls or [])
                        ),
                        # The run so far; the resume continues it, so a task
                        # paused for approvals is stored as one workflow.
                        "workflow": (
                            _to_jsonable(workflow.to_dict())
                            if workflow is not None
                            else None
                        ),
                        "prospection_guard": (
                            dict(_prospection_guard) if _prospection_guard else None
                        ),
                        "proactive_guard": (
                            dict(_prospection_guard) if _prospection_guard else None
                        ),
                        "prospection_prospect_id": _prospect_id,
                        "proactive_suggestion": _prospect_id,
                    }
                    if workflow is not None:
                        workflow.awaiting_approval = True
                    proposal = self._get_approval_store().propose(
                        owner_id=self.agent_id,
                        tool_name=logical_tool_name,
                        arguments=logical_arguments,
                        policy_reason=str(
                            policy.get("approval_reason")
                            or "Tool policy requires human approval"
                        ),
                        checkpoint=checkpoint,
                        ttl_seconds=self.context_policy.approval_ttl_seconds,
                    )
                    self._cache_bypass_reason = "approval_required"
                    self._emit_stream_event(
                        "trace",
                        {
                            "trace_kind": "tool_result",
                            "title": f"Tool paused: {logical_tool_name}",
                            "tool_name": logical_tool_name,
                            "logical_tool_name": logical_tool_name,
                            "model_tool_name": model_tool_name,
                            "tool_call_id": getattr(tool_call, "id", None),
                            "trace_id": f"result:{tool_trace_id}",
                            "span_id": tool_span_id,
                            "parent_span_id": tool_parent_span_id,
                            "status": "approval_required",
                            "success": False,
                            "error_code": "approval_required",
                            "duration_ms": round(
                                (time.perf_counter() - tool_started_at) * 1000,
                                3,
                            ),
                            "content": "",
                        },
                    )
                    raise ApprovalRequired(proposal)

                if router is not None:
                    prepared = router.prepare_invocation(
                        logical_tool_name, logical_arguments
                    )
                    if not prepared.get("ok"):
                        result = prepared
                        error_message = str(prepared.get("error") or "Routing failed")
                    else:
                        routed_call_hash = str(prepared["call_hash"])
                        tool_calls_left = prepared.get("remaining")

                if result is None:
                    check_cancelled()
                    cache_key, cache_decision = self._tool_cache_key(
                        logical_tool_name, logical_arguments, policy, user_id
                    )
                    cache_hit = self.tool_cache.lookup(cache_key) if cache_key else None
                    if cache_hit is not None:
                        logger.info("Tool cache hit: %s", logical_tool_name)
                        result = cache_hit.result
                        cache_info = {
                            "status": "hit",
                            "age_seconds": round(cache_hit.age_seconds, 3),
                            "saved_ms": round(cache_hit.saved_ms, 3),
                            "expires_in_seconds": round(
                                cache_hit.expires_in_seconds, 3
                            ),
                        }
                    else:
                        logger.info("Executing tool: %s", logical_tool_name)
                        execute_started = time.perf_counter()
                        if self.tool_manager:
                            result, _ = self.tool_manager.execute_tool(
                                logical_tool_name, logical_arguments
                            )
                        else:
                            result = "Error: No tool manager available"
                            error_message = "No tool manager available"
                        execute_ms = (time.perf_counter() - execute_started) * 1000
                        if cache_key:
                            # Snapshot before normalizing, which may edit a
                            # returned mapping in place.
                            try:
                                raw_result = copy.deepcopy(result)
                            except Exception:
                                self.tool_cache.bypass("result_not_copyable")
                                cache_key = None

                tool_display = result_display(result)
                result, tool_outcome = normalize_tool_result(result)
                failed = not tool_outcome.ok
                if cache_key and cache_hit is None:
                    # Keep only clean successes; a failure or a degraded
                    # fallback answer must run again next time.
                    if (
                        not failed
                        and error_message is None
                        and tool_outcome.status is ToolOutcomeStatus.SUCCESS
                    ):
                        stored = self.tool_cache.store_result(
                            cache_key,
                            raw_result,
                            tool_name=logical_tool_name,
                            user_id=user_id,
                            ttl_seconds=cache_decision.ttl_seconds,
                            duration_ms=execute_ms,
                        )
                        cache_info = {
                            "status": "stored" if stored else "miss",
                            "ttl_seconds": cache_decision.ttl_seconds,
                        }
                    else:
                        cache_info = {"status": "miss", "reason": "not_successful"}
                if failed and error_message is None:
                    error_message = (
                        str(
                            result.get("error")
                            or result.get("message")
                            or tool_outcome.reason_code
                            or "Tool execution failed"
                        )
                        if isinstance(result, dict)
                        else str(result)
                    )
                if router is not None and routed_call_hash:
                    router.record_invocation(routed_call_hash, success=not failed)
                if router is not None and model_tool_name == router.INVOCATION_TOOL:
                    result = {
                        "ok": not failed,
                        "tool_name": logical_tool_name,
                        "result": result,
                        "call_hash": routed_call_hash,
                        "warnings": routed_warnings,
                        "outcome": tool_outcome.to_dict(),
                    }

        if tool_outcome is None:
            tool_display = result_display(result)
            result, tool_outcome = normalize_tool_result(result)
        tool_failed = not tool_outcome.ok
        if (
            tool_outcome.status is not ToolOutcomeStatus.SUCCESS
            and not self._cache_bypass_reason
        ):
            self._cache_bypass_reason = f"tool_outcome_{tool_outcome.status.value}"
        outcome_payload = tool_outcome.to_dict()
        duration_ms = round((time.perf_counter() - tool_started_at) * 1000, 3)
        error_code = (
            _to_jsonable(result.get("error_code"))
            if isinstance(result, dict) and result.get("error_code") is not None
            else outcome_payload.get("reason_code", "")
        )
        outcome_record = {
            "tool_name": logical_tool_name,
            "model_tool_name": model_tool_name,
            "tool_call_id": getattr(tool_call, "id", None),
            "duration_ms": duration_ms,
            **outcome_payload,
        }
        if cache_info is not None:
            outcome_record["cache"] = dict(cache_info)
        self._last_tool_outcomes = [
            *list(self._last_tool_outcomes or []),
            outcome_record,
        ]
        self._emit_stream_trace_chunks(
            "tool_result",
            f"Tool Result: {logical_tool_name}",
            result,
            trace_id=f"result:{tool_trace_id}",
            chunk_size=420,
            preview_limit=12000,
            extra={
                "tool_name": logical_tool_name,
                "logical_tool_name": logical_tool_name,
                "model_tool_name": model_tool_name,
                "tool_call_id": getattr(tool_call, "id", None),
                "span_id": tool_span_id,
                "parent_span_id": tool_parent_span_id,
                "status": "error" if tool_failed else "success",
                "outcome": tool_outcome.status.value,
                "outcome_reason_code": tool_outcome.reason_code,
                "tool_provider": tool_outcome.provider,
                "primary_provider": tool_outcome.primary_provider,
                "fallback_provider": tool_outcome.fallback_provider,
                "outcome_retryable": tool_outcome.retryable,
                "result_count": tool_outcome.result_count,
                "fallback_used": tool_outcome.fallback_used,
                "degraded": tool_outcome.degraded,
                "success": not tool_failed,
                "error_code": error_code,
                "duration_ms": duration_ms,
                "cache": cache_info,
                "display": tool_display,
            },
        )

        # Serialize once. Durable capture is independent from prompt offloading:
        # callers may retain small results without replacing them by pointers.
        # Expansion reads do not create another copy of the original evidence.
        tool_log_id = None
        result_str = serialize_tool_result(result)
        is_expansion_tool = (
            logical_tool_name in self.tool_result_policy.expansion_tool_names
        )
        offload_eligible = (
            not is_expansion_tool
            and self.tool_result_policy.should_offload(logical_tool_name, result_str)
        )
        persist_eligible = not is_expansion_tool and (
            offload_eligible or self.tool_result_policy.persist_all_results
        )
        if persist_eligible and self.memory_manager and self._current_memory_id:
            try:
                tool_log_id = self.memory_manager.store_tool_log(
                    tool_name=logical_tool_name,
                    arguments=logical_arguments,
                    result=result_str,
                    memory_id=self._current_memory_id,
                    agent_id=self.agent_id,
                    tool_call_id=getattr(tool_call, "id", None),
                    success=tool_outcome.ok,
                    error=error_message,
                    outcome=tool_outcome.status.value,
                    outcome_details=outcome_payload,
                    thread_id=self._current_thread_id,
                    user_id=user_id,
                )
            except Exception as log_exc:
                logger.debug("Tool log storage failed: %s", log_exc)

        should_offload = offload_eligible and bool(tool_log_id)
        if should_offload and tool_log_id:
            compact_result = self.tool_result_policy.pointer(
                tool_name=logical_tool_name,
                tool_log_id=tool_log_id,
                serialized_result=result_str,
                digest=_summarize_tool_result(result, preview_limit=360),
                identifiers=_extract_identifiers(result),
                tool_call_id=getattr(tool_call, "id", None),
            )
        else:
            compact_result = result_str

        # Near the end of the turn's tool budget the model is told how many
        # calls are left. Only this newest message changes (cache-safe).
        budget_note = (
            router.budget_note(tool_calls_left)
            if router is not None and hasattr(router, "budget_note")
            else ""
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_name,
                "content": compact_result + budget_note,
            }
        )

        # Persist the placeholder as its own conversation_memory row so it
        # survives into future turns (UI audit + system-prompt digest).
        # Filtered from LLM message history via _is_tool_placeholder_content
        # to avoid orphan tool-role messages without matching tool_call_ids.
        if should_offload and self.memory_manager and self._current_memory_id:
            try:
                placeholder_unit = self.memory_manager.create_conversation_memory_unit(
                    role=Role.TOOL,
                    content=compact_result,
                    thread_id=self._current_thread_id,
                    memory_id=self._current_memory_id,
                    agent_id=self.agent_id,
                    user_id=user_id,
                )
                placeholder_id = self.memory_manager.save_memory_unit(
                    placeholder_unit, self._current_memory_id
                )
                if self._active_retrieval_policy().is_sealed:
                    self._mark_sealed(MemoryType.CONVERSATION_MEMORY, [placeholder_id])
            except Exception as persist_exc:
                logger.debug("Tool placeholder persist failed: %s", persist_exc)

        if workflow:
            tool_entry = {}
            if self.tool_manager:
                tool_metadata = self.tool_manager.get_tool_metadata()
                tool_entry = next(
                    (
                        meta
                        for meta in tool_metadata
                        if meta.get("name") == logical_tool_name
                    ),
                    {},
                )

            workflow.add_step(
                f"Step {len(workflow.steps) + 1}: {logical_tool_name}",
                {
                    "_id": str(tool_entry.get("_id")) if tool_entry else None,
                    "arguments": logical_arguments,
                    "result": result,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "error": error_message,
                    "tool_outcome": outcome_payload,
                },
            )
            if error_message is not None:
                workflow.outcome = WorkflowOutcome.FAILURE

        if self.learning_control_plane is not None:
            try:
                self.learning_control_plane.record_tool(
                    tool_name=logical_tool_name,
                    arguments=logical_arguments,
                    result=result,
                    success=not tool_failed,
                    outcome=outcome_payload,
                    duration_ms=duration_ms,
                    scope=self._trace_identity_payload(),
                )
            except Exception as exc:
                logger.debug("Learning tool-event capture failed: %s", exc)

        # Return the complete in-process value. Callers that need deterministic
        # execution evidence (notably durable approval resumption) must not
        # reconstruct it from the LLM-facing message, which may deliberately be
        # a size-aware tool-log pointer.
        return result

    def _prepare_turn_request(
        self,
        system_prompt: str,
        query: str,
        context: Dict[str, Any],
        user_id: Optional[str],
        request_context: Optional[Dict[str, Any]],
        *,
        streaming_tools: bool = False,
    ) -> Tuple[Any, List[Dict[str, Any]], Any]:
        """Workflow capture, prompt messages, tool surface and provider
        prompt-cache scope for one model turn, as every tool loop needs them.

        ``request_context`` is forwarded to :meth:`_build_prompt_messages`
        and is *not* persisted to ``conversation_memory``. With
        ``streaming_tools`` the tool list is copied (the session loop appends
        its finalizer) and a provider that cannot stream tool calls is
        refused before the cache scope is pinned.
        """
        workflow = self._init_workflow_capture(query, user_id)
        messages = self._build_prompt_messages(
            system_prompt, query, context, request_context=request_context
        )
        # Build a scoped progressive tool surface and pin prompt-cache scope.
        if getattr(self, "semantic_tool_router", None) is not None:
            self.semantic_tool_router.begin_turn(user_id=user_id)
        tools = self._build_llm_tools(query, user_id=user_id)
        if streaming_tools:
            from ..llms.streaming import streaming_capabilities

            tools = list(tools or [])
            if tools and not streaming_capabilities(self.model)["tool_calls"]:
                raise ProviderStreamError("provider_tools_unsupported")
        self._set_provider_cache_scope()
        return workflow, messages, tools

    def _run_tool_turn(
        self,
        message: Any,
        messages: List[Dict[str, Any]],
        workflow: Any,
        user_id: Optional[str],
        *,
        streaming: bool,
        query: str,
    ) -> int:
        """Append the assistant's tool-call turn to ``messages`` and run its
        calls; returns how many calls the model made."""
        self._append_assistant_tool_calls(messages, message)
        call_count = len(message.tool_calls)
        self._execute_turn_tool_calls(
            message.tool_calls,
            messages,
            workflow,
            user_id,
            streaming=streaming,
            query=query,
        )
        return call_count

    def _note_completion_rejection(
        self,
        messages: List[Dict[str, Any]],
        candidate: str,
        decision: Any,
        rejections: int,
    ) -> int:
        """Count a rejected completion and queue the policy's retry instruction.

        Raises :class:`CompletionRejectedError` once the policy's rejection
        limit is exceeded; otherwise returns the new rejection count.
        """
        rejections += 1
        if rejections > self.completion_policy.max_rejections:
            raise CompletionRejectedError(decision, rejections)
        self._append_completion_rejection(
            messages, candidate, self.completion_policy.retry_message(decision)
        )
        return rejections

    def _execute_llm_interaction_stream(
        self, system_prompt, query, context, user_id=None, request_context=None
    ):
        session = session_for(self)
        if session is None:
            yield from self._execute_llm_interaction_stream_legacy(
                system_prompt,
                query,
                context,
                user_id=user_id,
                request_context=request_context,
            )
            return
        gaps = self._suggest_capabilities(session, query)
        if gaps:
            context = {
                **context,
                "capability_gaps": gaps,
                "capability_connect_controls": bool(
                    getattr(session, "connect_controls", False)
                ),
            }
        workflow, messages, tools = self._prepare_turn_request(
            system_prompt,
            query,
            context,
            user_id,
            request_context,
            streaming_tools=True,
        )
        finalize = "memorizz_finalize_answer"
        final_phase = not tools
        if session.mode == "final_stream" and tools:
            if any(tool.get("function", {}).get("name") == finalize for tool in tools):
                raise ProviderStreamError("reserved_finalizer_tool_name")
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": finalize,
                        "description": "Finish the private tool phase. Call alone after collecting all required evidence; the host then enables public answer generation with tools disabled. Do not draft the answer before this call.",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                    },
                }
            )
            messages.append(
                {
                    "role": "system",
                    "content": "Use tools to collect evidence, then call memorizz_finalize_answer alone. Do not draft the public answer until the host accepts finalization.",
                }
            )
        tool_count = rejections = stray_calls = 0
        try:
            for iteration in range(self._get_tool_iteration_limit()):
                check_cancelled()
                session.attempt = iteration + 1
                # Only evidence-only policies are valid for this phase. No final
                # text validator is bypassed to obtain irreversible live output.
                if session.mode == "final_stream" and final_phase:
                    decision = self._evaluate_completion_candidate(
                        query=query,
                        response="",
                        iteration=iteration + 1,
                        tool_call_count=tool_count,
                    )
                    if not decision.accepted:
                        raise CompletionRejectedError(decision, rejections)
                pending, had_tools, terminal = [], False, False
                session.emit(
                    "status",
                    stage="answer_generation" if final_phase else "tool_phase",
                    attempt=iteration + 1,
                )
                request_messages = _to_jsonable(messages)
                # The answer phase offers the same tools as the tool phase: tools
                # render first in the prompt, so dropping them would start a
                # separate provider cache chain and re-bill the whole history
                # every turn. The host, not the tool list, keeps the public
                # answer tool-free: calls made in it are never run (below).
                phase_tools = tools
                provider = self._stream_with_transient_retry(
                    lambda nudge=False: self._generate_stream_with_trace(
                        (
                            self._with_empty_reply_nudge(request_messages)
                            if nudge
                            else request_messages
                        ),
                        tools=phase_tools,
                        iteration=iteration + 1,
                        stage="agent_stream",
                    ),
                    public=session.mode == "final_stream" and final_phase,
                )
                try:
                    for event in provider:
                        check_cancelled()
                        kind = event.get("type")
                        if kind == "stream_reset":
                            # The provider stream dropped and is being re-sent.
                            pending.clear()
                            continue
                        if kind == "content":
                            delta = event.get("content", "")
                            pending.append(delta)
                            if session.mode == "final_stream" and final_phase:
                                yield delta
                        elif kind == "usage":
                            usage = {
                                k: v
                                for k, v in (event.get("usage") or {}).items()
                                if k
                                in {
                                    "prompt_tokens",
                                    "completion_tokens",
                                    "total_tokens",
                                    "cached_tokens",
                                }
                                and (v is None or type(v) is int)
                            }
                            session.emit("usage", usage=usage, attempt=iteration + 1)
                        elif kind == "tool_calls":
                            self._record_context_window_usage(
                                stage=f"stream_iteration_{iteration + 1}"
                            )
                            terminal, had_tools = True, True
                            if final_phase:
                                # A tool call in the answer phase is never
                                # run. Text already shown stands as the
                                # answer; otherwise ask again.
                                if (
                                    session.mode == "final_stream"
                                    and "".join(pending).strip()
                                ):
                                    session.answer_done()
                                    return
                                stray_calls += 1
                                logger.info(
                                    "Ignored a tool call after tools were disabled "
                                    "(attempt %d); asking for a plain answer",
                                    stray_calls,
                                )
                                if stray_calls > 2:
                                    raise ProviderStreamError(
                                        "unexpected_tool_call_in_final_answer"
                                    )
                                messages.append(
                                    {
                                        "role": "system",
                                        "content": "Tools are disabled for this reply and tool calls are ignored. Answer the user's current request in plain text now, using the evidence above.",
                                    }
                                )
                                break
                            message = event["response"].choices[0].message
                            self._append_assistant_tool_calls(messages, message)

                            def _run_call(call: Any) -> None:
                                nonlocal final_phase, tool_count
                                if (
                                    call.function.name == finalize
                                    and session.mode == "final_stream"
                                ):
                                    decision = self._evaluate_completion_candidate(
                                        query=query,
                                        response="",
                                        iteration=iteration + 1,
                                        tool_call_count=tool_count,
                                    )
                                    accepted = (
                                        decision.accepted
                                        and len(message.tool_calls) == 1
                                    )
                                    messages.append(
                                        {
                                            "role": "tool",
                                            "tool_call_id": call.id,
                                            "content": "Finalization accepted. Produce the public answer now; tools are disabled."
                                            if accepted
                                            else "Finalization rejected. Complete prerequisites and call this tool alone.",
                                        }
                                    )
                                    final_phase = accepted
                                else:
                                    tool_count += 1
                                    self._execute_and_record_tool_call(
                                        call,
                                        messages,
                                        workflow,
                                        user_id,
                                        streaming=True,
                                        query=query,
                                    )

                            self._execute_turn_tool_calls(
                                message.tool_calls,
                                messages,
                                workflow,
                                user_id,
                                streaming=True,
                                query=query,
                                execute=_run_call,
                            )
                        elif kind == "done":
                            self._record_context_window_usage(
                                stage=f"stream_iteration_{iteration + 1}"
                            )
                            terminal = True
                            if had_tools:
                                continue
                            candidate = "".join(pending)
                            if event.get("content", candidate) != candidate:
                                raise ProviderStreamError("provider_delta_mismatch")
                            if session.mode == "final_stream" and not final_phase:
                                # Some tool-capable models end the tool phase
                                # with text instead of calling our synthetic
                                # finalizer. Treat that as a completion proposal
                                # under the same host evidence gate. Discard the
                                # draft and generate the public answer in a new
                                # request with tools disabled.
                                decision = self._evaluate_completion_candidate(
                                    query=query,
                                    response="",
                                    iteration=iteration + 1,
                                    tool_call_count=tool_count,
                                )
                                if not decision.accepted:
                                    rejections += 1
                                    if (
                                        rejections
                                        > self.completion_policy.max_rejections
                                    ):
                                        raise CompletionRejectedError(
                                            decision, rejections
                                        )
                                final_phase = decision.accepted
                                messages.append(
                                    {
                                        "role": "system",
                                        "content": (
                                            "Tool evidence collection is complete. Answer the user's current request now using the available evidence; tools are disabled."
                                            if final_phase
                                            else self.completion_policy.retry_message(
                                                decision
                                            )
                                        ),
                                    }
                                )
                                break
                            decision = self._evaluate_completion_candidate(
                                query=query,
                                response=candidate,
                                iteration=iteration + 1,
                                tool_call_count=tool_count,
                            )
                            if not decision.accepted:
                                rejections = self._note_completion_rejection(
                                    messages, candidate, decision, rejections
                                )
                                break
                            if session.mode == "buffered" and candidate:
                                yield candidate
                            session.answer_done()
                            return
                finally:
                    provider.close()
                if not terminal:
                    raise ProviderStreamError("provider_stream_incomplete")
            raise ProviderStreamError("iteration_limit")
        except ApprovalRequired as approval:
            session.outcome = "approval_required"
            proposal = approval.proposal
            session.emit(
                "approval.required", proposal=proposal.to_dict(include_arguments=False)
            )
        except BaseException:
            # Successful tools do not make a successful workflow when the
            # subsequent model call fails or the stream is cancelled.
            if workflow is not None:
                from ..long_term.procedural.workflow import WorkflowOutcome

                workflow.outcome = WorkflowOutcome.FAILURE
            raise
        finally:
            session.persistence["workflow"] = (
                "written"
                if self._persist_workflow_run(workflow)
                else "unknown"
                if workflow and workflow.steps
                else "not_requested"
            )

    def _execute_llm_interaction_stream_legacy(
        self,
        system_prompt: str,
        query: str,
        context: Dict[str, Any],
        user_id: Optional[str] = None,
        request_context: Optional[Dict[str, Any]] = None,
    ) -> Generator[str, None, None]:
        """Execute the LLM interaction with streaming and tool-calling support.

        ``request_context`` is forwarded to :meth:`_build_prompt_messages`
        and is *not* persisted to ``conversation_memory``.
        """
        if not self.model:
            yield self._no_llm_message()
            return

        workflow, messages, tools = self._prepare_turn_request(
            system_prompt, query, context, user_id, request_context
        )

        workflow_persisted = False

        def _store_workflow_if_needed() -> None:
            nonlocal workflow_persisted
            if workflow_persisted:
                return
            if self._persist_workflow_run(workflow):
                workflow_persisted = True

        # Streaming loop with tool calling
        max_iterations = self._get_tool_iteration_limit()
        tool_call_count = 0
        rejection_count = 0
        gate_enabled = self.completion_policy.enabled
        try:
            for iteration in range(max_iterations):
                # Belt-and-braces: messages get appended inside this loop
                # (assistant tool_calls, tool results). Any LOB that slipped
                # into `result` via ``str(result)`` preserves shape but still
                # risks re-entering on subsequent iterations, so coerce once
                # per LLM call.
                messages = _to_jsonable(messages)
                pending_content: List[str] = []
                iteration_had_tool_calls = False
                request_messages = messages
                for event in self._stream_with_transient_retry(
                    lambda nudge=False: self._generate_stream_with_trace(
                        (
                            self._with_empty_reply_nudge(request_messages)
                            if nudge
                            else request_messages
                        ),
                        tools=tools,
                        iteration=iteration + 1,
                        stage="agent_stream",
                    ),
                    # Without a completion gate, text goes straight to the caller.
                    public=not gate_enabled,
                ):
                    event_type = event.get("type")
                    if event_type == "stream_reset":
                        # The provider stream dropped and is being re-sent.
                        pending_content.clear()
                        continue
                    if event_type == "content":
                        content_chunk = event.get("content", "")
                        if gate_enabled:
                            pending_content.append(content_chunk)
                        else:
                            yield content_chunk

                    elif event_type == "reasoning":
                        reasoning_preview = self._preview_stream_payload(
                            event.get("content", "")
                        )
                        if reasoning_preview:
                            self._emit_stream_event(
                                "trace",
                                {
                                    "trace_kind": "reasoning",
                                    "title": "Reasoning Trace",
                                    "content": reasoning_preview,
                                },
                            )

                    elif event_type == "tool_calls":
                        iteration_had_tool_calls = True
                        self._record_context_window_usage(
                            stage=f"stream_iteration_{iteration + 1}"
                        )
                        # Handle tool calls synchronously, then continue streaming
                        response = event["response"]
                        message = response.choices[0].message

                        tool_call_count += self._run_tool_turn(
                            message,
                            messages,
                            workflow,
                            user_id,
                            streaming=True,
                            query=query,
                        )

                        # Continue to next iteration to stream the final response
                        continue

                    elif event_type == "done":
                        self._record_context_window_usage(
                            stage=f"stream_iteration_{iteration + 1}"
                        )
                        if iteration_had_tool_calls:
                            continue
                        # A completion gate must buffer the iteration: exposing
                        # rejected tokens to a client would make enforcement
                        # cosmetic rather than real.
                        if gate_enabled:
                            final_content = "".join(pending_content)
                            decision = self._evaluate_completion_candidate(
                                query=query,
                                response=final_content,
                                iteration=iteration + 1,
                                tool_call_count=tool_call_count,
                            )
                            if not decision.accepted:
                                rejection_count = self._note_completion_rejection(
                                    messages, final_content, decision, rejection_count
                                )
                                break
                            if final_content:
                                yield final_content
                        # No tool calls, streaming complete for this iteration.
                        _store_workflow_if_needed()
                        return

                # If we got here after tool calls, the inner for-loop finished
                # and we need to loop again for the next streaming round
                continue

            # Exhausted iterations
            _store_workflow_if_needed()
            exhausted = CompletionDecision(
                accepted=False,
                code="iteration_limit",
                reason=(
                    "The tool/completion loop reached its maximum iteration "
                    f"count ({max_iterations}) before an acceptable completion."
                ),
            )
            if gate_enabled:
                raise CompletionRejectedError(exhausted, rejection_count)
            self._mark_interaction_error("iteration_limit")
            yield (
                "\n\nI reached the maximum number of tool-call iterations "
                f"({max_iterations}). Please try again."
            )
        except ApprovalRequired as approval:
            _store_workflow_if_needed()
            yield self._approval_required_payload(approval.proposal)
            return
        except Exception:
            _store_workflow_if_needed()
            raise

    def _build_context(
        self,
        query: str,
        memory_id: str,
        user_id: Optional[str] = None,
        *,
        include_entity_memory: bool = True,
    ) -> Dict[str, Any]:
        """Build context for the query using memory manager."""
        context = {"query": query}
        policy = self._active_retrieval_policy()
        self._last_retrieved_memories = []
        self._last_selection_ledger = []
        self._last_retrieval_stats = {
            "duration_ms": 0.0,
            "candidate_count": 0,
            "selected_count": 0,
        }

        # Read routing: a decision model says which kinds of memory this
        # request needs; None searches every store.
        routes = self._read_routes(query, policy)

        def needs(kind: str) -> bool:
            return routes is None or routes.get(kind, 1.0) >= policy.read_threshold

        # Learned-skill retrieval (continual learning). Reset the turn's
        # attribution first so a retrieval failure — or no match — never
        # inherits the previous run's skill IDs.
        self._activated_skill_ids = []
        self._held_out_skill_ids = []
        if self.skill_retrieval and self.skillbox and needs("procedural"):
            try:
                if self.continual_learning_manager:
                    scored_skills = self._timed_memory_read(
                        "skills",
                        self.continual_learning_manager.retrieve_skills_for_query,
                        query,
                        user_id=user_id,
                    )
                else:
                    scored_skills = self._timed_memory_read(
                        "skills",
                        self.skillbox.retrieve_skills_by_query,
                        query,
                        limit=max(1, int(self.skill_retrieval_config.get("top_k", 2))),
                        min_similarity=float(
                            self.skill_retrieval_config.get("min_similarity", 0.70)
                        ),
                        user_id=user_id,
                    )
                if scored_skills and self.continual_learning_manager:
                    # Holdout: a share of matching threads runs without the
                    # skill, so the skill has a with-and-without figure.
                    (
                        scored_skills,
                        self._held_out_skill_ids,
                    ) = self.continual_learning_manager.split_holdout(
                        scored_skills, self._current_thread_id
                    )
                if scored_skills:
                    context["activated_skills"] = scored_skills
                    self._activated_skill_ids = [
                        scored.skill.skill_id for scored in scored_skills
                    ]
            except Exception as e:
                logger.warning(f"Learned-skill retrieval failed: {e}")

        memory_manager = None if self._memoryless else self.memory_manager
        if memory_manager:
            self._join_background_compaction(memory_id, user_id)
            # Load conversation history
            try:
                history_limit = self._get_conversation_history_limit()
                history = self._timed_memory_read(
                    "history",
                    self.memory_manager.load_conversation_history,
                    memory_id,
                    limit=history_limit,
                    user_id=user_id,
                    thread_id=self._current_thread_id,
                )

                # Filter two classes of tool-role rows from the LLM's view:
                #   1) trace_bundle rows (UI-only replay data)
                #   2) tool_log placeholder rows (surfaced to the agent as a
                #      structured digest in the system prompt instead, to
                #      avoid orphan tool messages without matching tool_call_ids)
                def _skip(item: Any) -> bool:
                    if self._is_trace_bundle_message(item):
                        return True
                    if is_suppressed(item):
                        return True
                    if isinstance(item, dict):
                        role = str(item.get("role") or "").strip().lower()
                        if role == Role.TOOL.value and _is_tool_placeholder_content(
                            item.get("content")
                        ):
                            return True
                    return False

                history = [item for item in history if not _skip(item)]
                context["conversation_history"] = history

            except Exception as e:
                logger.warning(f"Failed to build memory context: {e}")

            # Pre-inference retrieval across the agent's ACTIVE memory
            # systems. Only sources this agent has enabled are queried (each
            # string query costs one embedding lookup — served from the
            # EmbeddingManager LRU after the first — plus one vector search),
            # and the merged candidate set is deduplicated before injection.
            # The TOOLBOX is deliberately not pre-retrieved: tool schemas
            # already ride along in the request's ``tools`` parameter.
            retrieval_started = time.perf_counter()
            candidates: List[Tuple[str, Any]] = []
            selected: List[Dict[str, Any]] = []
            retrieval_queries = [query]
            try:
                active = set(self.active_memory_types or [])
                candidate_sources = []
                if policy.query_expansion:
                    try:
                        from ..retrieval_concepts import expand_query_concepts

                        retrieval_queries.extend(expand_query_concepts(query))
                    except Exception as exc:
                        logger.debug("Query expansion skipped: %s", exc)
                retrieval_queries = retrieval_queries[: policy.max_query_variants]
                # Thread text the retrievers below use to drop near-duplicates.
                history_texts = [
                    str((item.get("content") or {}).get("content") or "")
                    if isinstance(item.get("content"), dict)
                    else str(item.get("content") or "")
                    for item in context.get("conversation_history", [])
                    if isinstance(item, dict)
                ]
                if (
                    self.learning_control_plane is not None
                    and self.learning_control_plane_config.retrieval_enabled
                ):
                    try:
                        context["evidence_pack"] = self._timed_memory_read(
                            "evidence_pack",
                            self.learning_control_plane.retrieve_evidence,
                            query,
                            memory_id=memory_id,
                            user_id=user_id,
                            thread_id=self._current_thread_id,
                            run_id=self._current_run_id,
                            turn_id=self._current_turn_id,
                            trace_id=self._current_root_trace_id,
                            history_texts=history_texts,
                            # Ingested chunks are keyed by their knowledge
                            # base, not by this agent's memory_id.
                            knowledge_base_ids=list(
                                getattr(self, "knowledge_base_ids", None) or []
                            ),
                            # A delegate only recalls its own task's thread.
                            retrieval_policy=(
                                replace_fields(policy, conversation_scope="thread")
                                if delegated_execution.get()
                                and policy.conversation_scope == "memory"
                                else policy
                            ),
                            entity_memory_id=self._entity_memory_id(memory_id),
                        )
                    except Exception as exc:
                        logger.warning(
                            "EvidencePack retrieval failed; using legacy retrieval: %s",
                            exc,
                        )
                    else:
                        # EvidencePack owns multi-source retrieval for this
                        # turn; skip the duplicate legacy retrieval path.
                        self._schedule_evidence_reinforcement(
                            context.get("evidence_pack")
                        )
                        active = set()
                elif (
                    getattr(self, "knowledge_base_ids", None)
                    and MemoryType.KNOWLEDGE_BASE not in active
                    and not getattr(self, "_warned_unrecalled_kbs", False)
                ):
                    # Attached, yet never recalled: only knowledge_base_lookup
                    # reaches them, so nothing looks wrong but the answers.
                    self._warned_unrecalled_kbs = True
                    logger.warning(
                        "%d knowledge base(s) are attached to agent %s, but "
                        "knowledge_base is not one of its memory types, so they "
                        "are not recalled automatically; add it to memory_types "
                        "or use application_mode='assistant'",
                        len(self.knowledge_base_ids),
                        self.agent_id,
                    )
                from .memory_routing import PROCEDURES_NAMESPACE

                if (
                    MemoryType.KNOWLEDGE_BASE in active
                    and policy.knowledge_base_scope != "disabled"
                    and not needs("semantic")
                    and needs("procedural")
                ):
                    # Procedures the user stated live in the knowledge base,
                    # in their own namespace.
                    if (
                        policy.knowledge_base_scope != "namespace"
                        or not policy.knowledge_base_namespaces
                        or PROCEDURES_NAMESPACE in policy.knowledge_base_namespaces
                    ):
                        candidate_sources.append(
                            (
                                MemoryType.KNOWLEDGE_BASE,
                                "knowledge_base",
                                None,
                                PROCEDURES_NAMESPACE,
                            )
                        )
                elif (
                    MemoryType.KNOWLEDGE_BASE in active
                    and policy.knowledge_base_scope != "disabled"
                    and needs("semantic")
                ):
                    if policy.knowledge_base_scope == "namespace":
                        namespaces = policy.knowledge_base_namespaces
                        if not namespaces and not getattr(
                            self, "_warned_unnamed_kb_namespaces", False
                        ):
                            # e.g. RetrievalPolicy.from_value("namespace"),
                            # which cannot name any. Querying nothing would
                            # look like an empty knowledge base.
                            self._warned_unnamed_kb_namespaces = True
                            logger.warning(
                                "knowledge_base_scope='namespace' names no "
                                "knowledge_base_namespaces; recalling from every "
                                "namespace of the attached knowledge bases"
                            )
                        candidate_sources.extend(
                            (
                                MemoryType.KNOWLEDGE_BASE,
                                "knowledge_base",
                                None,
                                namespace,
                            )
                            for namespace in namespaces or (None,)
                        )
                    else:
                        candidate_sources.append(
                            (MemoryType.KNOWLEDGE_BASE, "knowledge_base", None, None)
                        )
                if (
                    MemoryType.CONVERSATION_MEMORY in active
                    and policy.conversation_scope != "disabled"
                    and needs("episodic")
                ):
                    candidate_sources.append(
                        (
                            MemoryType.CONVERSATION_MEMORY,
                            "episodic",
                            self._current_thread_id
                            if policy.conversation_scope == "thread"
                            or delegated_execution.get()
                            else None,
                            None,
                        )
                    )
                if (
                    MemoryType.WORKFLOW_MEMORY in active
                    and getattr(policy, "workflow_scope", "disabled") != "disabled"
                    and needs("procedural")
                ):
                    # Workflow rows name their thread as origin_thread_id, so
                    # the thread is checked per row (_recallable_workflow).
                    candidate_sources.append(
                        (MemoryType.WORKFLOW_MEMORY, "workflow", None, None)
                    )

                # A chat surface with a memory per conversation: the same
                # person's other conversations are recalled alongside.
                other_memories = self._other_recall_memories(policy)
                if other_memories and any(
                    kind == MemoryType.CONVERSATION_MEMORY
                    for kind, _, _, _ in candidate_sources
                ):
                    for other_memory_id in other_memories:
                        for retrieval_query in retrieval_queries:
                            snippets = self._timed_memory_read(
                                "episodic",
                                self.memory_manager.retrieve_relevant_memories,
                                query=retrieval_query,
                                memory_type=MemoryType.CONVERSATION_MEMORY,
                                memory_id=other_memory_id,
                                limit=policy.candidate_limit,
                                user_id=user_id,
                                include_embedding=True,
                                thread_id=None,
                                namespace=None,
                            )
                            for row in snippets or []:
                                if not sealed_elsewhere(row, self._current_thread_id):
                                    candidates.append(("episodic", row))

                for (
                    memory_type,
                    source,
                    retrieval_thread_id,
                    namespace,
                ) in candidate_sources:
                    knowledge_scope: Dict[str, Any] = {}
                    if memory_type == MemoryType.KNOWLEDGE_BASE:
                        # Ingested chunks are keyed by their knowledge base,
                        # not by this agent's memory_id.
                        knowledge_scope["knowledge_base_ids"] = list(
                            getattr(self, "knowledge_base_ids", None) or []
                        )
                    for retrieval_query in retrieval_queries:
                        snippets = self._timed_memory_read(
                            source,
                            self.memory_manager.retrieve_relevant_memories,
                            query=retrieval_query,
                            memory_type=memory_type,
                            memory_id=memory_id,
                            # A turn is two rows and a question matches
                            # earlier questions best: look further, so the
                            # turns that answer it are among the candidates.
                            limit=policy.candidate_limit
                            * (
                                _TURN_OVERFETCH
                                if memory_type == MemoryType.CONVERSATION_MEMORY
                                else 1
                            ),
                            user_id=user_id,
                            include_embedding=True,
                            thread_id=retrieval_thread_id,
                            namespace=namespace,
                            **knowledge_scope,
                        )
                        for row in snippets or []:
                            # Another thread's sealed conversation stays there.
                            if memory_type == MemoryType.CONVERSATION_MEMORY and (
                                sealed_elsewhere(row, self._current_thread_id)
                            ):
                                continue
                            if memory_type == MemoryType.WORKFLOW_MEMORY:
                                row = self._recallable_workflow(row, policy)
                                if row is None:
                                    continue
                            candidates.append((source, row))

                candidates = self._recall_whole_turns(candidates, user_id, policy)

                if candidates:
                    query_embedding = None
                    try:
                        from ..embeddings import get_embedding

                        # Served from the LRU cache — the retrieval calls
                        # above already embedded this exact query text.
                        query_embedding = embed_as_query(get_embedding, query)
                    except Exception:
                        query_embedding = None

                    selected = dedupe_and_select(
                        candidates,
                        history_texts=history_texts,
                        query_embedding=query_embedding,
                        max_items=policy.max_items,
                        max_chars_per_item=getattr(policy, "max_chars_per_item", 600),
                        max_total_chars=getattr(policy, "max_recall_chars", None),
                        dedupe_parent_sources=policy.dedupe_parent_sources,
                        selection_ledger=self._last_selection_ledger,
                        scoring=self._retrieval_scoring(),
                        rerank=self._recall_reranker(query),
                    )
                    if selected:
                        context["retrieved_memories"] = selected
                        self._schedule_memory_reinforcement(selected, candidates)
            except Exception as e:
                logger.warning(f"Failed to retrieve relevant memories: {e}")
            finally:
                self._last_retrieved_memories = [dict(item) for item in selected]
                self._last_retrieval_stats = {
                    "duration_ms": (time.perf_counter() - retrieval_started) * 1000,
                    "candidate_count": len(candidates),
                    "selected_count": len(selected),
                    "query_variants": list(retrieval_queries),
                }
                if routes is not None:
                    self._last_retrieval_stats["read_routes"] = {
                        kind: round(value, 4) for kind, value in routes.items()
                    }

        if (
            include_entity_memory
            and policy.entity_scope != "disabled"
            and needs("semantic")
            and self.learning_control_plane is None
            and self._entity_memory_enabled
            and self.entity_memory_manager
            and self.entity_memory_manager.is_enabled()
        ):
            try:
                entity_result = self._timed_memory_read(
                    "entity",
                    self.entity_memory_manager.build_context_with_diagnostics,
                    query=query,
                    memory_id=self._entity_memory_id(memory_id),
                    user_id=user_id,
                    **MemAgent._self_profile_read(self),
                )
                entity_context = entity_result.get("profiles") or []
                if entity_context:
                    context["entity_memory_profiles"] = entity_context
                context["entity_memory_retrieval"] = dict(
                    entity_result.get("retrieval") or {}
                )
            except Exception as e:
                logger.warning(f"Failed to retrieve entity memory context: {e}")
            try:
                elsewhere = self._entity_profiles_elsewhere(query, user_id, policy)
            except Exception as e:
                logger.warning(f"Failed to read other memories' entity records: {e}")
                elsewhere = []
            if elsewhere:
                context["entity_memory_profiles_elsewhere"] = elsewhere

        # Inject existing summary references so the agent knows what can be expanded
        if memory_manager:
            try:
                summaries = self._timed_memory_read(
                    "summaries",
                    self.memory_manager.load_summaries_for_thread,
                    memory_id=memory_id,
                    agent_id=self.agent_id,
                    limit=20,
                    user_id=user_id,
                    thread_id=self._current_thread_id,
                )
                if isinstance(summaries, (list, tuple)) and summaries:
                    summaries = [
                        entry for entry in summaries if not is_suppressed(entry)
                    ]
                if summaries:
                    context["summaries"] = list(summaries)
            except Exception as e:
                logger.debug("Failed to load summary references: %s", e)

        try:
            others = (
                []
                if self._memoryless
                else self._other_conversations_digest(
                    self._other_recall_memories(self._active_retrieval_policy()),
                    user_id=user_id,
                )
            )
        except Exception as exc:
            logger.debug("Could not list other conversations: %s", exc)
            others = []
        if others:
            context["other_conversations"] = others

        return context

    def _other_recall_memories(self, policy: Any) -> List[str]:
        """The other memories this turn may read conversations from: none for
        a sealed or thread-scoped policy, or for a delegate's task."""
        if (
            getattr(policy, "conversation_scope", "memory") != "memory"
            or delegated_execution.get()
        ):
            return []
        current = str(self._current_memory_id or "")
        return [
            memory_id
            for memory_id in getattr(policy, "also_recall_from", ()) or ()
            if memory_id != current
        ]

    def _other_memory_owning(
        self,
        entity_id: Optional[str],
        name: Optional[str],
        own_memory: Optional[str],
    ) -> Optional[str]:
        """The other memory that holds this record (by id, else by name) when
        the turn's own memory does not: a record the turn was shown and may
        not change. Writing it here would leave a private copy that
        disagrees with the shared one, with the user told it was updated."""
        manager = self.entity_memory_manager
        others = self._other_entity_memories()
        selector = (
            {"entity_id": entity_id} if entity_id else {"name": name} if name else None
        )
        if not selector or not others or not (manager and manager.is_enabled()):
            return None
        user_id = self._current_user_id

        def holds(memory: Optional[str]) -> bool:
            try:
                found = manager.lookup_entities_with_diagnostics(
                    memory_id=memory, user_id=user_id, **selector
                )
            except Exception:
                return False
            return bool(found.get("matches"))

        if holds(own_memory):
            return None
        return next((memory for memory in others if holds(memory)), None)

    def _other_entity_memories(self, policy: Any = None) -> List[str]:
        """The other memories whose entity records this turn may read."""
        policy = policy or self._active_retrieval_policy()
        if getattr(policy, "entity_scope", "memory") != "memory":
            return []  # disabled, or kept to the thread
        return self._other_recall_memories(policy)

    def _entity_profiles_elsewhere(
        self, query: str, user_id: Optional[str], policy: Any, limit: int = 3
    ) -> List[Dict[str, Any]]:
        """Entity records that match ``query`` in the other memories this turn
        may read, each marked with its memory. Read only: nothing here is
        ever written back."""
        manager = self.entity_memory_manager
        memories = self._other_entity_memories(policy)
        if not memories or not query or not (manager and manager.is_enabled()):
            return []
        found: List[Dict[str, Any]] = []
        for other_memory in memories:
            result = self._timed_memory_read(
                "entity",
                manager.build_context_with_diagnostics,
                query=query,
                memory_id=other_memory,
                limit=limit,
                user_id=user_id,
            )
            for profile in (result or {}).get("profiles") or []:
                found.append({**profile, "memory_id": other_memory, "read_only": True})
        return found[: max(limit, 1) * 4]

    def _other_conversations_digest(
        self, memory_ids: List[str], *, user_id: Optional[str] = None, limit: int = 8
    ) -> List[Dict[str, Any]]:
        """A line on each of the person's other recent conversations: how it
        opened, when it was last active and how it last stood. Recall finds
        past messages by likeness to the question; this is what answers
        "what have we been talking about?"."""
        provider = self.memory_provider
        read = getattr(
            provider, "retrieve_conversation_history_ordered_by_timestamp", None
        )
        if not memory_ids or not callable(read):
            return []

        def text_of(row: Dict[str, Any]) -> str:
            content = row.get("content")
            if isinstance(content, dict):
                content = content.get("content") or content.get("text")
            return " ".join(str(content or row.get("text") or "").split())

        found: List[Dict[str, Any]] = []
        for memory_id in memory_ids[:24]:
            try:
                rows = read(memory_id=memory_id, limit=80) or []
            except Exception:
                continue
            turns = []
            for row in rows:
                if not isinstance(row, dict) or sealed_elsewhere(
                    row, self._current_thread_id
                ):
                    continue
                owner = row.get("user_id")
                if user_id and owner and str(owner) != str(user_id):
                    continue
                # A shared memory also holds colleagues' conversations: those
                # are recalled by likeness, and are not this agent's own.
                speaker = row.get("agent_id")
                if speaker and str(speaker) != str(self.agent_id):
                    continue
                role = str(row.get("role") or "").lower()
                text = text_of(row)
                # A turn held for approval is a note, not something said.
                if (
                    role in {"user", "assistant"}
                    and text
                    and not text.lower().startswith("[waiting for approval")
                ):
                    turns.append((str(row.get("timestamp") or ""), role, text))
            if not turns:
                continue
            turns.sort(key=lambda turn: turn[0])
            asked = [turn for turn in turns if turn[1] == "user"]
            answered = [turn for turn in turns if turn[1] == "assistant"]
            found.append(
                {
                    "memory_id": memory_id,
                    "last_at": turns[-1][0],
                    "messages": len(turns),
                    "opened_with": (asked[0][2] if asked else turns[0][2])[:140],
                    "last_asked": asked[-1][2][:200] if len(asked) > 1 else "",
                    # The person's words carry the topics; a long reply here would
                    # hand back whatever the model said last time as fact.
                    "last_answer": answered[-1][2][:120] if answered else "",
                }
            )
        found.sort(key=lambda item: item["last_at"], reverse=True)
        return found[:limit]

    def _build_system_prompt(self) -> str:
        """Build the STATIC system prompt (stable prompt-cache prefix).

        Every section here must be stable for the lifetime of a session —
        the system prompt is the first bytes of the prompt, so any per-turn
        variation invalidates the provider prompt cache for the entire
        conversation. Per-turn content (retrieved memories, entity facts,
        the tool-log digest, request context) is rendered separately by
        ``_build_volatile_context_block`` at the END of the prompt.

        Structure:
        1. Base system prompt (memory substrate awareness)
        2. Active memory types for this agent
        3. User's custom instruction
        4. Persona
        5. Tools note (schemas ride in the request's ``tools`` parameter)
        6. Entity memory usage instructions (if enabled)
        7. Internet access instructions (if enabled)
        8. Skills marketplace instructions (if enabled)
        9. Automations instructions (if enabled)
        10. Sandbox instructions (if enabled)
        11. Self-awareness instructions (if enabled)
        12. Loaded skills (if configured)
        13. Configured MCP servers (if configured)
        """
        prompt_parts = []

        # 1. Base system prompt — always present
        prompt_parts.append(BASE_SYSTEM_PROMPT)
        prompt_parts.append(TOOL_ITERATION_BUDGET_INSTRUCTION)

        # 2. Active memory types and available memory tools for this agent
        if self.active_memory_types:
            active_names = [
                mt.value.replace("_", " ").title() for mt in self.active_memory_types
            ]
            memory_section = (
                "═══════════════════════════════════════════════════════════════\n"
                "ACTIVE MEMORY SYSTEMS FOR THIS SESSION\n"
                "═══════════════════════════════════════════════════════════════\n\n"
                "The following memory partitions are active and available to you:\n"
                + ", ".join(active_names)
                + ".\n\n"
                "Only the memory systems listed above are configured for this session. "
                "Focus your memory retrieval strategy on these active systems.\n"
            )

            # Inject available memory management tools
            memory_tools = []
            active_values = {mt.value for mt in self.active_memory_types}

            if "summaries" in active_values:
                memory_tools.append(
                    "• expand_summary(summary_id) — Reconstruct a compressed summary. "
                    "Pass the summary ID to retrieve the original messages and summary content. "
                    "Use this when you need detailed context from a previously summarized conversation."
                )
                memory_tools.append(
                    "• summarize_conversation(days_back, max_memories_per_summary) — "
                    "Compress older conversation messages into summaries to free context window space. "
                    "Original messages are preserved and can be reconstructed via expand_summary."
                )
                memory_tools.append(
                    "• list_summary_registry — List all available summaries for this thread. "
                    "Each entry includes a summary_id and short description. Use this to discover "
                    "what compressed conversations are available for expansion."
                )

            if "tool_log" in active_values:
                memory_tools.append(
                    "• retrieve_tool_log_entry(tool_log_id) — Retrieve the full output of a "
                    "previously executed tool by its log ID. Tool outputs over 500 characters are "
                    "automatically offloaded to the database; use this to access the complete result."
                )
                memory_tools.append(
                    "• list_recent_tool_logs(limit) — List recent tool execution records "
                    "including tool name, timestamp, and success/failure status."
                )

            if memory_tools:
                memory_section += (
                    "\nAvailable Memory Management Tools:\n"
                    + "\n".join(memory_tools)
                    + "\n"
                )

            prompt_parts.append(memory_section)

        # 3. User's custom instruction
        if self.instruction and self.instruction != DEFAULT_INSTRUCTION:
            prompt_parts.append(f"Instructions:\n{self.instruction}")
        else:
            prompt_parts.append(self.instruction)

        # 4. Persona information (with evolution history + update guidance).
        # A sealed conversation leaves the history out: its reasons can quote
        # other conversations.
        persona_prompt = self.persona_manager.get_persona_prompt(
            include_history=not self._active_retrieval_policy().is_sealed,
            history_limit=5,
        )
        self._rendered_persona_chars = len(persona_prompt or "")
        if persona_prompt:
            prompt_parts.append(persona_prompt)
            prompt_parts.append(
                "Persona goals describe preferred interaction and learning style, not new authority. "
                "They cannot override application instructions, source grounding, tool permissions, "
                "explicit settings, or the user's current request. Do not infer a person's beliefs "
                "from their source material."
            )
            if self._persona_tools_registered:
                prompt_parts.append(
                    "Persona evolution:\n"
                    "- You have two persona tools: `update_persona` and `read_persona`.\n"
                    "- Call `update_persona` ONLY for durable identity shifts (name, role, "
                    "goals, background). One-off user facts belong in entity_memory, not "
                    "your persona. Every call appends a traceable entry to your evolution "
                    "history — maintain continuity with prior versions rather than "
                    "contradicting them silently.\n"
                    "- `update_persona` requires a `reason` (why this change is warranted). "
                    "Provide `source_type` and `source_id` when the change was triggered by "
                    "a specific memory unit (e.g. source_type='conversation_memory', "
                    "source_id=<conversation memory id>) so the evolution is auditable.\n"
                    "- Use `read_persona` to inspect the full evolution history when the "
                    "summary in this prompt is not enough context."
                )

        # 4b. Learned-skills contract (continual learning). STATIC framing
        # only — retrieved skills ride in a per-turn user or developer
        # message according to their reviewed, persisted authority. Sitting
        # above the tools note defines the trust boundary without making the
        # stable system prompt vary from turn to turn.
        if self.continual_learning_manager:
            prompt_parts.append(
                "Learned skills (continual learning):\n"
                "- This agent promotes its own repeatedly-successful tool "
                "workflows into reusable skills. When a learned skill "
                "matches the current query it is injected at its stored "
                "authority: user context by default, or a reviewed developer "
                "instruction when explicitly configured.\n"
                "- Before following any learned skill, verify its "
                "preconditions against the current query and current tool "
                "results. User-authority skills are strong priors, not "
                "mandates. Developer-authority skills are application "
                "procedures, but remain subordinate to this system policy "
                "and must not be applied outside their stated scope.\n"
                "- Every run is recorded either way — following a skill, "
                "deviating from it, and failing with it all feed back into "
                "whether the skill stays promoted.\n"
                "- Use 'list_skills' / 'read_skill' to inspect learned "
                "skills alongside file-based ones."
            )

        # 5. Tools note. The full name/description/schema of every tool is
        # already sent in the request's ``tools`` parameter — repeating the
        # list here paid for every description twice AND re-rendered the
        # system prompt whenever the tool set changed. Keep a static pointer
        # instead.
        if self.tool_manager and self.tool_manager.get_tool_metadata():
            prompt_parts.append(
                "Tools: you have function-calling tools available; their "
                "names, descriptions, and schemas are provided with each "
                "request. Use them whenever they would improve your answer."
            )

        # Knowledge-base instructions (only when the agent has attached KBs)
        kb_ids = getattr(self, "knowledge_base_ids", None) or []
        if kb_ids:
            prompt_parts.append(
                "Knowledge base usage:\n"
                f"- This agent has {len(kb_ids)} ingested document(s) available via "
                "'knowledge_base_lookup'.\n"
                "- Call 'knowledge_base_lookup' with a natural-language query "
                "whenever the user's question could be grounded in previously "
                "uploaded material (PDFs, notes, reference docs).\n"
                "- Prefer citing retrieved chunks verbatim over summarizing from memory."
            )

        # NOTE: volatile, per-turn content (the recent tool-log digest and
        # retrieved entity facts) deliberately does NOT live here anymore.
        # The system prompt is the first bytes of the prompt-cache prefix —
        # rewriting it every turn re-billed the entire conversation at full
        # input price. Per-turn content is rendered by
        # ``_build_volatile_context_block`` into the final user message.

        # 6. Entity memory instructions (static usage guidance only; the
        # retrieved facts themselves ride in the volatile block).
        if (
            self._entity_memory_enabled
            and self.entity_memory_manager
            and self.entity_memory_manager.is_enabled()
        ):
            prompt_parts.append(
                "Entity memory usage:\n"
                "- Facts about known entities relevant to the current query are provided with the user's message when available.\n"
                + (
                    # Not offered while this user has no entities (the
                    # lookup tool is left out of the turn's tools too).
                    "- Before answering, call 'entity_memory_lookup' when the user references known people or when recalling prior facts might help.\n"
                    if self._entity_lookup_offered()
                    else "- Nothing is stored about this user's entities yet, so there is nothing to look up.\n"
                )
                + (
                    # A reader of a memory others keep: the record is the
                    # current value, whatever an older message said.
                    "- You read these records and do not change them. A record is the current value: when it disagrees with an earlier message in the conversation or in memory, the record is right.\n"
                    if not self.entity_policy.writes
                    else "- What the user tells you about themselves is saved after each turn, and what they correct or ask you to forget is changed or removed then too. You have no tool for this and need none: confirm in a few words, and never say you cannot remember or forget something.\n"
                    if self._turns_are_managed()
                    else "- Facts the user shares about themselves and others are saved automatically after each turn; call 'entity_memory_upsert' only when the user asks you to correct or change a stored fact.\n"
                    if self._turn_capture_mode()
                    else "- After the user shares stable personal info (name, preferences, background, ongoing projects, likes/dislikes), call 'entity_memory_upsert' with the attribute/value pair so it persists.\n"
                )
                + (
                    "- Entity memory here holds facts about the user only: use name 'user' for them, and never store facts about other people.\n"
                    if self.entity_policy.self_only
                    else ""
                )
                + (
                    "- Only store verifiable statements; skip speculative or time-sensitive details.\n"
                    "- Always keep JSON fields descriptive (e.g., attribute 'favorite_hobby', value 'hiking in the mountains')."
                    if self.entity_policy.writes
                    else "- If a record looks wrong, say so; the agent that keeps it will correct it."
                )
            )

        # 7. Internet access instructions
        if self.has_internet_access():
            provider_name = (
                self.get_internet_access_provider_name() or "internet provider"
            )
            prompt_parts.append(
                f"Internet access ({provider_name}):\n"
                "- Call 'internet_search' to look up fresh information online.\n"
                "- Call 'open_web_page' when you need to read a specific URL."
            )

        # 8. Skills marketplace instructions
        if self.has_skills_marketplace():
            provider_name = (
                self.get_skills_marketplace_provider_name() or "skills marketplace"
            )
            prompt_parts.append(
                f"Skills marketplace ({provider_name}):\n"
                "- Call 'skills_marketplace_search' to discover skills.\n"
                "- Skills marketplace discovery is handled by backend HTTP requests.\n"
                "- Any skill code/script execution must still run via sandbox tools."
            )

        # 9. Automations instructions (durable scheduling)
        if self.has_automations():
            timer_rule = (
                "- For a countdown or a reminder in the next few hours, call "
                "'start_timer' straight away, with no questions. The user sees it "
                "live and is alerted when it ends.\n"
                if "start_timer" in self.tool_manager.tools
                else ""
            )
            prompt_parts.append(
                "Automations (scheduling/reminders):\n"
                f"{timer_rule}"
                "- If the user asks to schedule a recurring message, or a task for you "
                "to run later, ask only for what is missing: time/frequency, "
                "recipients, and content. Only a cron schedule depends on a timezone"
                + (
                    ": ask for one.\n"
                    if self.multi_tenant
                    else "; this machine's is used unless the tool asks for one.\n"
                )
                + "- Mutating automation calls pause as durable approval proposals.\n"
                "- A host user must approve the exact arguments before execution resumes.\n"
                "- For WhatsApp delivery, require recipients; accept E.164 numbers with or without the 'whatsapp:' prefix.\n"
                "- If required capabilities/data are missing, suggest enabling internet access or using "
                "'skills_marketplace_search' to discover a skill."
            )

        # 10. Sandbox code execution instructions
        if self.has_sandbox():
            provider_name = self.get_sandbox_provider_name() or "sandbox"
            prompt_parts.append(
                f"{SANDBOX_SYSTEM_PROMPT}\n" f"Sandbox provider: {provider_name}"
            )

        # 11. Self-awareness instructions (host codebase tools)
        if self.has_self_awareness():
            cfg = self.get_self_aware_config()
            roots = cfg.get("root_paths") or []
            if roots:
                root_lines = "\n".join(f"- {root_path}" for root_path in roots[:20])
            else:
                root_lines = "- (no roots configured)"
            prompt_parts.append(
                "Self-awareness host codebase tools:\n"
                f"Allowed roots:\n{root_lines}\n"
                f"- Writes enabled: {bool(cfg.get('allow_writes', False))}\n"
                f"- Deletes enabled: {bool(cfg.get('allow_deletes', False))}\n"
                "- Use 'self_aware_list_files', 'self_aware_read_file', and "
                "'self_aware_search_files' for inspection.\n"
                "- Use 'self_aware_write_file' for file mutation when writes are enabled.\n"
                "- Use 'self_aware_run_command' only for allowlisted host commands.\n"
                "- Keep operations bounded and within allowed roots."
            )
            if self.has_own_source():
                prompt_parts.append(
                    "Your own source code:\n"
                    "You have your own versioned copy of the MemoRizz source "
                    "you run on. Changes there are kept as versions and never "
                    "alter the installed program.\n"
                    "- 'self_recent_errors' and 'self_read_trace' show what "
                    "went wrong in your own turns.\n"
                    "- 'self_recommend_fix' has your coding model find the "
                    "cause and recommend a fix. Report it to the user.\n"
                    "- 'self_apply_fix' makes the fix and keeps it as a new "
                    "version; it needs the user's approval.\n"
                    "- 'self_source_status' and 'self_source_diff' show the "
                    "versions you have kept and what each changed."
                )

        # 12. Loaded skills (local files)
        if self.skills:
            skill_lines = []
            for skill in self.skills[:12]:
                skill_lines.append(
                    "- {name}: {description} (snippets={snippet_count}, scripts={script_count})".format(
                        name=skill.get("name", "Unnamed skill"),
                        description=skill.get("description", "Skill file"),
                        snippet_count=len(skill.get("code_blocks", [])),
                        script_count=len(skill.get("script_paths", [])),
                    )
                )
            prompt_parts.append(
                "Loaded skills:\n"
                + "\n".join(skill_lines)
                + "\nUse 'list_skills' or 'read_skill' to inspect details. "
                "Run any skill code/scripts only with 'run_skill_code' or "
                "'run_skill_script' (sandboxed execution)."
            )

        # 13. Configured MCP servers
        if self.mcp_servers:
            mcp_lines = []
            for server in self.mcp_servers[:12]:
                transport = server.get("transport", "stdio")
                endpoint = server.get("command") or server.get("url") or "unknown"
                mcp_lines.append(
                    f"- {server.get('name', 'unnamed')} [{transport}] -> {endpoint}"
                )
            prompt_parts.append(
                "Configured MCP servers:\n"
                + "\n".join(mcp_lines)
                + "\nThese connections are live now: if earlier conversation says "
                "you could not reach one of these services, that is out of date. "
                "Use 'list_mcp_servers' to inspect servers, 'mcp_list_tools' "
                "to discover tools, and 'mcp_call_tool' to execute MCP tools. "
                "Use the resource and prompt MCP helpers when the server exposes "
                "those capabilities. Mutating calls are paused automatically and "
                "can only be resumed through a host-approved durable proposal."
            )

        # 14. Capabilities the agent lacks, so it asks instead of improvising.
        if self.tool_manager and "request_capability" in (
            self.tool_manager.list_tools() or []
        ):
            from .. import capability_gaps

            note = capability_gaps.manifest(self._capability_state())
            if note:
                prompt_parts.append(note)

        return "\n\n".join(prompt_parts)

    def _evaluate_completion_candidate(
        self,
        *,
        query: str,
        response: str,
        iteration: int,
        tool_call_count: int,
    ) -> CompletionDecision:
        """Apply the host policy and retain serializable decision evidence."""
        candidate = CompletionCandidate(
            query=query,
            response=str(response),
            iteration=iteration,
            tool_call_count=tool_call_count,
            metadata={
                "memory_id": self._current_memory_id,
                "thread_id": self._current_thread_id,
                "user_id": self._current_user_id,
                "run_id": self._current_run_id,
            },
        )
        decision = self.completion_policy.evaluate(candidate)
        decisions = list(self._last_completion_decisions or [])
        decisions.append(decision.to_dict())
        self._last_completion_decisions = decisions
        self._emit_stream_event(
            "completion_check",
            {
                **decision.to_dict(),
                "agent_id": self.agent_id,
                "validator_name": self.completion_policy.validator_name,
            },
        )
        return decision

    def completion_policy_report(self) -> Dict[str, Any]:
        """Return the current policy and evidence from the most recent turn."""
        decisions = list(self._last_completion_decisions or [])
        return {
            "policy": self.completion_policy.to_dict(),
            "decision_count": len(decisions),
            "rejection_count": sum(
                1 for decision in decisions if not decision.get("accepted", False)
            ),
            "accepted": bool(decisions and decisions[-1].get("accepted", False)),
            "decisions": decisions,
        }

    @staticmethod
    def _append_completion_rejection(
        messages: List[Dict[str, Any]],
        response: str,
        retry_message: str,
    ) -> None:
        """Preserve the proposed answer and reject it without rebuilding state."""
        messages.append({"role": "assistant", "content": str(response)})
        messages.append({"role": "developer", "content": retry_message})

    def _execute_llm_interaction(
        self,
        system_prompt: str,
        query: str,
        context: Dict[str, Any],
        user_id: Optional[str] = None,
        request_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Execute the LLM interaction with tool calling support.

        ``request_context`` is forwarded to :meth:`_build_prompt_messages`
        and is *not* persisted to ``conversation_memory``.
        """
        if not self.model:
            if delegated_execution.get():
                raise AgentExecutionError(
                    "model_unavailable", "Delegate has no configured model"
                )
            return self._no_llm_message()

        try:
            workflow, messages, tools = self._prepare_turn_request(
                system_prompt, query, context, user_id, request_context
            )

            # Execute main loop with tool calling
            max_iterations = self._get_tool_iteration_limit()
            tool_call_count = 0
            rejection_count = 0
            for iteration in range(max_iterations):
                check_cancelled()
                # Coerce LOBs to strings before every LLM call; matches the
                # streaming path's guarantee.
                messages = _to_jsonable(messages)
                # Call LLM
                response = self._generate_with_trace(
                    messages,
                    tools=tools,
                    iteration=iteration + 1,
                    stage="agent_run",
                )
                self._record_context_window_usage(stage=f"iteration_{iteration + 1}")

                # Check if response is a string (no tool calls)
                if isinstance(response, str):
                    final_content = response
                    if delegated_execution.get() and not final_content.strip():
                        raise AgentExecutionError(
                            "empty_response", "Delegate model returned no answer"
                        )
                    decision = self._evaluate_completion_candidate(
                        query=query,
                        response=final_content,
                        iteration=iteration + 1,
                        tool_call_count=tool_call_count,
                    )
                    if decision.accepted:
                        self._persist_workflow_run(workflow)
                        return final_content
                    rejection_count = self._note_completion_rejection(
                        messages, final_content, decision, rejection_count
                    )
                    continue

                # Handle tool calls
                if hasattr(response, "choices") and response.choices:
                    message = response.choices[0].message

                    # If no tool calls, return the content
                    if not message.tool_calls:
                        if (
                            delegated_execution.get()
                            and not str(message.content or "").strip()
                        ):
                            raise AgentExecutionError(
                                "empty_response", "Delegate model returned no answer"
                            )
                        final_content = (
                            message.content
                            if message.content
                            else "I couldn't generate a response."
                        )
                        decision = self._evaluate_completion_candidate(
                            query=query,
                            response=final_content,
                            iteration=iteration + 1,
                            tool_call_count=tool_call_count,
                        )
                        if decision.accepted:
                            self._persist_workflow_run(workflow)
                            return final_content
                        rejection_count = self._note_completion_rejection(
                            messages, final_content, decision, rejection_count
                        )
                        continue

                    tool_call_count += self._run_tool_turn(
                        message,
                        messages,
                        workflow,
                        user_id,
                        streaming=False,
                        query=query,
                    )

                    # Continue loop to get final response
                    continue

                # Fallback: return any content we got
                fallback_response = "I encountered an unexpected response format."
                if delegated_execution.get():
                    raise AgentExecutionError(
                        "unexpected_response_format", fallback_response
                    )
                if session_for(self) is not None:
                    raise ProviderStreamError("unexpected_response_format")
                self._mark_interaction_error("unexpected_response_format")
                self._persist_workflow_run(workflow)
                return fallback_response

            # If we exhausted iterations
            if delegated_execution.get():
                raise AgentExecutionError(
                    "iteration_limit",
                    "Delegate exhausted its iteration budget before completion",
                )
            if session_for(self) is not None:
                raise ProviderStreamError("iteration_limit")
            self._mark_interaction_error("iteration_limit")
            final_response = (
                "I reached the maximum number of tool-call iterations "
                f"({max_iterations}). Please try again."
            )

            # Store workflow if it was created and has steps
            self._persist_workflow_run(workflow)

            return final_response

        except ApprovalRequired as approval:
            if "workflow" in locals():
                self._persist_workflow_run(workflow)
            if delegated_execution.get():
                raise
            session = session_for(self)
            if session is not None:
                session.outcome = "approval_required"
                session.emit(
                    "approval.required",
                    proposal=approval.proposal.to_dict(include_arguments=False),
                )
                return ""
            return self._approval_required_payload(approval.proposal)
        except (CompletionRejectedError, ProviderStreamError):
            if "workflow" in locals():
                self._persist_workflow_run(workflow)
            raise
        except Exception as e:
            logger.error(f"LLM interaction failed: {e}")
            if (
                session_for(self) is not None
                or delegated_execution.get()
                or get_tool_context().get("_memorizz_harness_native")
            ):
                raise
            if self._raises_errors():
                # Kept as the answer path keeps it, then raised.
                if "workflow" in locals():
                    self._persist_workflow_run(workflow)
                raise

            # Store workflow even on error if it exists
            if "workflow" in locals():
                self._persist_workflow_run(workflow)

            self._mark_interaction_error("provider_error")
            return f"I encountered an error while processing your request: {str(e)}"

    def _recallable_workflow(self, row: Any, policy: Any) -> Optional[Dict[str, Any]]:
        """A past workflow as a recall candidate, or None when it may not be
        recalled here: a learned skill covers it, or it ran in another thread
        while recall stays in this one, or that thread was sealed."""
        from ..long_term.procedural.workflow.workflow import workflow_recall_text
        from ..retrieval import SEALED_STATE

        if not isinstance(row, dict):
            return None
        # A learned skill speaks for the runs it covers, except on a turn
        # where the holdout withheld that skill: those runs are recalled as
        # they were before promotion.
        covering = row.get("promoted_skill_id")
        if covering and str(covering) not in {
            str(item) for item in (getattr(self, "_held_out_skill_ids", None) or [])
        }:
            return None
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        origin = str(
            row.get("origin_thread_id") or metadata.get("origin_thread_id") or ""
        )
        here = str(self._current_thread_id or "")
        if not origin or origin != here:
            if policy.workflows_in_thread_only:
                return None
            state = row.get("retention_state") or metadata.get("retention_state")
            if str(state or "").strip().lower() == SEALED_STATE:
                return None
        text = workflow_recall_text(row)
        return {**row, "text": text, "content": text}

    def _raises_errors(self) -> bool:
        """Whether this call raises a failure instead of answering with it."""
        override = _RAISE_ERRORS.get()
        if override is not None:
            return override
        return bool(getattr(self, "raise_errors", False))

    def _mark_interaction_error(self, code: str) -> None:
        """Flag this turn's reply as a failure message rather than an answer.

        ``run``/``run_stream`` then skip the semantic cache and the
        conversation write for it and close the turn trace as an error, so a
        provider outage never becomes a cached or replayed "answer".
        """
        self._interaction_error_code = code
        self._cache_bypass_reason = code

    def _register_entity_memory_tools(self):
        """Register built-in tools that expose entity memory to the LLM."""
        if not (
            self.tool_manager
            and self.entity_memory_manager
            and self.entity_memory_manager.is_enabled()
        ):
            return

        if self._entity_memory_tools_registered:
            return

        @governed_tool(deterministic=False, side_effects=False, domains=("memory",))
        def entity_memory_lookup(
            entity_id: str = None,
            name: str = None,
            query: str = None,
            limit: int = 5,
        ) -> Dict[str, Any]:
            """Search structured entity memory by id, name, or semantic query.

            Records of other memories this conversation may read come back
            apart, under matches_in_other_memories: they can be read and
            cannot be changed from here."""
            resolved_memory_id = self._entity_memory_id(
                self._current_memory_id or self._default_memory_id()
            )
            result = self.entity_memory_manager.lookup_entities_with_diagnostics(
                entity_id=entity_id,
                name=name,
                query=query,
                limit=limit,
                memory_id=resolved_memory_id,
                user_id=self._current_user_id,
            )
            logger.info(
                "entity_memory_lookup returned %s record(s) "
                "(memory_id=%s, mode=%s, degraded=%s, reason=%s)",
                len(result.get("matches") or []),
                resolved_memory_id,
                (result.get("retrieval") or {}).get("retrieval_mode"),
                (result.get("retrieval") or {}).get("degraded"),
                (result.get("retrieval") or {}).get("degraded_reason"),
            )
            # Other memories this turn may read: their records are returned
            # apart from this memory's, named, and marked read-only.
            elsewhere = []
            for other_memory in self._other_entity_memories():
                try:
                    other = self.entity_memory_manager.lookup_entities_with_diagnostics(
                        entity_id=entity_id,
                        name=name,
                        query=query,
                        limit=limit,
                        memory_id=other_memory,
                        user_id=self._current_user_id,
                    )
                except Exception as exc:
                    logger.debug("entity lookup in %s failed: %s", other_memory, exc)
                    continue
                elsewhere.extend(
                    {**match, "memory_id": other_memory, "read_only": True}
                    for match in other.get("matches") or []
                )
            if elsewhere:
                result = {**result, "matches_in_other_memories": elsewhere}
            return result

        def _normalize_attributes(attrs):
            """Normalize attributes from various formats to list of dicts with name/value."""
            if not attrs:
                return None
            parsed = attrs
            if isinstance(attrs, str):
                if not attrs.strip():
                    return None
                try:
                    parsed = json.loads(attrs)
                except (json.JSONDecodeError, TypeError):
                    return None
            if isinstance(parsed, dict):
                aliases = {"name", "attribute", "attribute_name", "key"}
                if "value" in parsed and aliases.intersection(parsed):
                    parsed = [parsed]
                else:
                    parsed = [
                        {"name": key, "value": str(value)}
                        for key, value in parsed.items()
                    ]
            if not isinstance(parsed, list):
                return None

            normalized = []
            for index, raw in enumerate(parsed):
                if isinstance(raw, EntityAttributeInput):
                    item = raw
                elif isinstance(raw, dict):
                    payload = dict(raw)
                    aliases = {"name", "attribute", "attribute_name", "key"}
                    if "value" not in payload and not aliases.intersection(payload):
                        reserved = {
                            "confidence",
                            "source",
                            "created_at",
                            "updated_at",
                            "metadata",
                        }
                        facts = [
                            (key, value)
                            for key, value in payload.items()
                            if key not in reserved
                        ]
                        if facts:
                            shared = {
                                key: value
                                for key, value in payload.items()
                                if key in reserved
                            }
                            for key, value in facts:
                                fact_payload = {
                                    **shared,
                                    "name": key,
                                    "value": str(value),
                                }
                                fact = EntityAttributeInput.model_validate(fact_payload)
                                normalized.append(fact.model_dump(exclude_none=True))
                            continue
                    if "value" in payload and not isinstance(payload["value"], str):
                        payload["value"] = str(payload["value"])
                    item = EntityAttributeInput.model_validate(payload)
                else:
                    raise ValueError(
                        f"Entity attribute at index {index} must be an object."
                    )
                normalized.append(item.model_dump(exclude_none=True))
            return normalized

        def _normalize_json_field(field, expected_type):
            """Normalize JSON string fields to expected type."""
            if not field:
                return None
            if isinstance(field, str):
                if not field.strip() or field.strip() == "{}":
                    return None
                try:
                    parsed = json.loads(field)
                    return parsed if isinstance(parsed, expected_type) else None
                except (json.JSONDecodeError, TypeError):
                    return None
            return field if isinstance(field, expected_type) else None

        def _normalize_relations(relations):
            parsed = _normalize_json_field(relations, list)
            if parsed is None:
                return None
            normalized = []
            for index, raw in enumerate(parsed):
                if isinstance(raw, EntityRelationInput):
                    item = raw
                elif isinstance(raw, dict):
                    item = EntityRelationInput.model_validate(raw)
                else:
                    raise ValueError(
                        f"Entity relation at index {index} must be an object."
                    )
                normalized.append(item.model_dump(exclude_none=True))
            return normalized

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=False,
            domains=("memory",),
        )
        def entity_memory_upsert(
            entity_id: str = None,
            name: str = None,
            entity_type: str = None,
            attributes: Optional[List[EntityAttributeInput]] = None,
            relations: Optional[List[EntityRelationInput]] = None,
            metadata: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            """Insert or update a structured entity in the active run scope."""
            # Scope is host-owned and deliberately absent from the model-visible
            # schema. The model supplies entity facts, never tenant identifiers.
            resolved_memory_id = self._entity_memory_id(
                self._current_memory_id or self._default_memory_id()
            )
            if resolved_memory_id is None:
                raise ValueError("A memory_id is required to store entity information.")

            if self._memory_capture_override is False:
                # run(..., memory_capture=False): this turn's message was not
                # written by the user, so nothing from it becomes memory.
                raise ValueError(_NO_CAPTURE_REFUSAL)
            if not self.entity_policy.writes:
                from .entity_policy import READ_ONLY_REFUSAL

                raise ValueError(READ_ONLY_REFUSAL)
            owner_memory = self._other_memory_owning(
                entity_id, name, resolved_memory_id
            )
            if owner_memory:
                raise ValueError(_OTHER_MEMORY_READ_ONLY.format(memory=owner_memory))
            normalized_attributes = _normalize_attributes(attributes)
            normalized_metadata = _normalize_json_field(metadata, dict)
            identity_key = None
            policy = self.entity_policy
            if policy.active:
                from ..long_term.semantic.entity_memory import EntityMemory

                self_record = policy.self_record(
                    EntityMemory(self.memory_provider).list_entities(
                        memory_id=resolved_memory_id, user_id=self._current_user_id
                    )
                )
                if policy.refuses(
                    name=name, metadata=normalized_metadata, self_record=self_record
                ):
                    from .entity_policy import SELF_ONLY_REFUSAL

                    raise ValueError(SELF_ONLY_REFUSAL)
                if policy.binds(
                    name=name, metadata=normalized_metadata, self_record=self_record
                ):
                    # Host authority: the user's facts land on one record,
                    # whatever name or id the model gave.
                    identity_key = policy.self_identity_key
                    entity_id = None
                    if self_record or policy.is_self_name(name):
                        name = None if self_record else "user"
                    normalized_metadata = {
                        **(normalized_metadata or {}),
                        "is_self": True,
                        "subject": "current_user",
                    }
            thread_id = str(self._current_thread_id or "")
            normalized_relations = _normalize_relations(relations)
            if thread_id and normalized_attributes:
                normalized_attributes = [
                    {"thread_id": thread_id, **item} for item in normalized_attributes
                ]
            if thread_id and normalized_relations:
                # forget_thread drops relations whose metadata names the thread.
                normalized_relations = [
                    {
                        **item,
                        "metadata": {
                            "thread_id": thread_id,
                            **(item.get("metadata") or {}),
                        },
                    }
                    for item in normalized_relations
                ]
            self.entity_memory_manager.set_history_limit(
                self.entity_policy.attribute_history_limit
            )
            stored = self.entity_memory_manager.upsert_entity_from_tool(
                entity_id=entity_id,
                name=name,
                entity_type=entity_type,
                attributes=normalized_attributes,
                relations=normalized_relations,
                metadata=normalized_metadata,
                memory_id=resolved_memory_id,
                user_id=self._current_user_id,
                **({"identity_key": identity_key} if identity_key else {}),
                report=True,
            )
            if not isinstance(stored, dict):  # a manager without reports
                stored = {"entity_id": stored}
            new_entity_id = stored["entity_id"]
            self._turn_entity_tool_writes.append(
                {
                    "entity_id": new_entity_id,
                    "name": name,
                    "names": [item["name"] for item in normalized_attributes or []],
                }
            )
            logger.info(
                "entity_memory_upsert stored entity_id=%s (memory_id=%s)",
                new_entity_id,
                resolved_memory_id,
            )
            result = {
                "entity_id": new_entity_id,
                "storage": {
                    "memory_id_bound": resolved_memory_id is not None,
                    "user_id_bound": self._current_user_id is not None,
                    "scope_override_rejected": False,
                },
            }
            embedding = stored.get("embedding") or {}
            if embedding.get("status") in {"partial", "missing"}:
                # Search by meaning may miss what the vector leaves out; a
                # lookup by name or id still finds every fact.
                result["embedding"] = embedding
            return result

        entity_memory_lookup.__name__ = "entity_memory_lookup"
        entity_memory_upsert.__name__ = "entity_memory_upsert"

        self.tool_manager.add_tool(entity_memory_lookup)
        self._entity_memory_upsert_tool = entity_memory_upsert
        self._entity_memory_tools_registered = True
        self._sync_entity_write_tool()

    def _sync_entity_write_tool(self) -> None:
        """The upsert tool is offered only to an agent that may change entity
        memory (``EntityPolicy.writes``) and has no memory manager.

        With a manager there is one writer. Left with the tool, the chat
        model files the user's facts under their name while the manager
        writes to the user's own record and is shown only that one, so it
        cannot change or forget what the chat model stored; and the chat
        model's writes pass none of the manager's checks."""
        upsert = getattr(self, "_entity_memory_upsert_tool", None)
        if upsert is None or not self.tool_manager:
            return
        offered = "entity_memory_upsert" in (self.tool_manager.list_tools() or [])
        wanted = bool(self.entity_policy.writes and not self._turns_are_managed())
        if wanted and not offered:
            self.tool_manager.add_tool(upsert)
        elif not wanted and offered:
            self.tool_manager.remove_tool("entity_memory_upsert")

    def _register_semantic_layer_tools(self) -> None:
        """Expose governed discovery and planning for an attached catalog."""
        catalog = self.semantic_layer
        if catalog is None or not self.tool_manager:
            return
        required = ("list_models", "describe", "plan")
        if any(not callable(getattr(catalog, name, None)) for name in required):
            raise TypeError(
                "semantic_layer must implement list_models(), describe(), and plan()"
            )

        @governed_tool(deterministic=True, side_effects=False, domains=("semantic",))
        def semantic_list_models() -> Dict[str, Any]:
            """List governed semantic model versions available to this agent."""
            return {"models": catalog.list_models()}

        @governed_tool(deterministic=True, side_effects=False, domains=("semantic",))
        def semantic_describe_model(
            model_name: str, version: Optional[str] = None
        ) -> Dict[str, Any]:
            """Describe entities, measures, dimensions, joins, and policies."""
            return catalog.describe(model_name, version)

        @governed_tool(deterministic=True, side_effects=False, domains=("semantic",))
        def semantic_plan_query(
            model_name: str,
            measures: Optional[List[str]] = None,
            dimensions: Optional[List[str]] = None,
            filters: Optional[List[Dict[str, Any]]] = None,
            order_by: Optional[List[str]] = None,
            limit: int = 100,
            version: Optional[str] = None,
            roles: Optional[List[str]] = None,
        ) -> Dict[str, Any]:
            """Create a policy-checked, parameterized semantic query plan.

            This validates semantic names, relationships, role policies,
            filters, ordering, and limits. It returns a plan; it never executes
            arbitrary SQL.
            """
            plan = catalog.plan(
                model_name,
                {
                    "measures": measures or [],
                    "dimensions": dimensions or [],
                    "filters": filters or [],
                    "order_by": order_by or [],
                    "limit": limit,
                    "roles": roles or [],
                },
                version=version,
            )
            return plan.model_dump(mode="json")

        self.tool_manager.add_tool(semantic_list_models)
        self.tool_manager.add_tool(semantic_describe_model)
        self.tool_manager.add_tool(semantic_plan_query)

    def _register_knowledge_base_tools(self):
        """Register a semantic-search tool over this agent's knowledge base.

        Registered unconditionally during init. When the agent has no KB
        entries attached (``knowledge_base_ids`` empty) the tool returns
        an empty result — cheaper than querying the store, and it gives
        the LLM a consistent tool surface regardless of ingestion timing.
        """
        if not self.tool_manager or not self.memory_provider:
            return

        def knowledge_base_lookup(
            query: str,
            limit: int = 5,
            namespace: str = None,
        ) -> Dict[str, Any]:
            """Semantic search over knowledge-base documents ingested for this agent.

            Use this whenever the user's question could be answered by
            previously ingested reference material (PDFs, docs, notes).
            Returns the top matching chunks, most relevant first.

            Parameters:
                query: natural-language question or phrase to search for.
                limit: max number of chunks to return (default 5).
                namespace: optional filter — only return chunks ingested
                    under this namespace (usually the original filename).
            """
            kb_ids = set(getattr(self, "knowledge_base_ids", None) or [])
            if not kb_ids:
                return {
                    "matches": [],
                    "message": "No knowledge base entries are attached to this agent.",
                }
            try:
                limit = max(1, min(int(limit), 50))
            except (TypeError, ValueError):
                limit = 5
            # With a reranker, more candidates are fetched than returned, so
            # it can promote a passage vector search ranked lower.
            rerank = self._recall_reranker(query)
            fetch = min(max(limit * 4, 20), 50) if rerank is not None else limit
            try:
                raw = self._retrieve_knowledge_candidates(
                    self._knowledge_base_instance(),
                    query=query,
                    namespace=namespace,
                    limit=fetch,
                    kb_ids=kb_ids,
                )
            except Exception as exc:
                logger.warning("knowledge_base_lookup failed: %s", exc)
                return {"matches": [], "error": str(exc)}

            entries = [
                entry for entry in raw if self._knowledge_entry_in_scope(entry, kb_ids)
            ]
            from ..reranking import rerank_rows

            ranked = rerank_rows(
                entries, rerank, text_of=lambda entry: str(entry.get("content") or "")
            )
            scored = (
                ranked if ranked is not None else [(None, entry) for entry in entries]
            )
            # Sanitize via the module-level helper so CLOB/LOB values from
            # the provider never reach the LLM's json.dumps path.
            matches: List[Dict[str, Any]] = []
            for rerank_score, entry in scored[:limit]:
                entry_kb_id = entry.get("knowledge_base_id") or entry.get(
                    "knowledgeBaseId"
                )
                match = {
                    "content": entry.get("content") or "",
                    "namespace": entry.get("namespace"),
                    "knowledge_base_id": entry_kb_id,
                    "chunk_index": entry.get("chunk_index"),
                    "chunk_count": entry.get("chunk_count"),
                    # The title and url the chunk was ingested with.
                    **source_reference(entry),
                }
                if rerank_score is not None:
                    match["rerank_score"] = round(rerank_score, 4)
                matches.append(_to_jsonable(match))

            logger.info(
                "knowledge_base_lookup returned %d match(es) (kb_ids=%d, query=%r)",
                len(matches),
                len(kb_ids),
                query[:60],
            )
            return {"matches": matches}

        knowledge_base_lookup.__name__ = "knowledge_base_lookup"
        try:
            self.tool_manager.add_tool(knowledge_base_lookup)
        except Exception as exc:
            logger.debug("Could not register knowledge_base_lookup: %s", exc)

    def _knowledge_base_instance(self) -> Any:
        """The agent's KnowledgeBase, reused across lookups."""
        existing = getattr(self, "knowledge_base", None)
        if existing is not None and callable(
            getattr(existing, "retrieve_knowledge_by_query", None)
        ):
            return existing
        from ..long_term.semantic.knowledge_base import KnowledgeBase

        cached = getattr(self, "_knowledge_base_cache", None)
        if (
            cached is not None
            and type(cached) is KnowledgeBase
            and getattr(cached, "memory_provider", None) is self.memory_provider
        ):
            return cached
        cached = KnowledgeBase(memory_provider=self.memory_provider)
        self._knowledge_base_cache = cached
        return cached

    def _visible_to_user(self, row_user_id: Any, memory_type: MemoryType) -> bool:
        """Whether a row is visible to this turn's user.

        Agent-wide rows (no user) of the knowledge base, skillbox and toolbox
        serve every user of the agent; a user's own rows only that user; the
        personal stores stay exact (see ``user_scope_matches``).
        """
        from ..memory_provider.base import user_scope_matches

        return user_scope_matches(row_user_id, self._current_user_id, memory_type)

    def _knowledge_entry_in_scope(self, entry: Any, kb_ids: Set[str]) -> bool:
        """An entry of this agent's knowledge bases this turn's user may see."""
        if not isinstance(entry, dict):
            return False
        entry_kb_id = entry.get("knowledge_base_id") or entry.get("knowledgeBaseId")
        if entry_kb_id and entry_kb_id not in kb_ids:
            return False
        return self._visible_to_user(entry.get("user_id"), MemoryType.KNOWLEDGE_BASE)

    _KNOWLEDGE_LOOKUP_MAX_CANDIDATES = 1000

    def _retrieve_knowledge_candidates(
        self,
        kb: Any,
        *,
        query: str,
        namespace: Optional[str],
        limit: int,
        kb_ids: Set[str],
    ) -> List[Any]:
        """Candidates for ``knowledge_base_lookup``.

        When the store can scope the search to this agent's knowledge-base
        ids (and user) it does so. Otherwise the over-fetch widens in
        proportion to how many candidates were filtered out, so a small
        knowledge base is not drowned out by other agents' documents.
        """
        retrieve = kb.retrieve_knowledge_by_query
        try:
            accepted = inspect.signature(retrieve).parameters
        except (TypeError, ValueError):
            accepted = {}
        kwargs: Dict[str, Any] = {"query": query, "namespace": namespace}
        if "user_id" in accepted:
            kwargs["user_id"] = self._current_user_id
        wanted = max(int(limit), 1)
        if "knowledge_base_ids" in accepted:
            kwargs["knowledge_base_ids"] = sorted(kb_ids)
            return list(retrieve(limit=wanted, **kwargs) or [])

        ceiling = max(int(self._KNOWLEDGE_LOOKUP_MAX_CANDIDATES), wanted)
        candidate_limit = min(max(wanted * 4, wanted), ceiling)
        while True:
            raw = list(retrieve(limit=candidate_limit, **kwargs) or [])
            matching = sum(
                1 for entry in raw if self._knowledge_entry_in_scope(entry, kb_ids)
            )
            exhausted = len(raw) < candidate_limit or candidate_limit >= ceiling
            if matching >= wanted or exhausted:
                return raw
            # Scale by the observed hit ratio (at least double) and retry.
            ratio = matching / max(len(raw), 1)
            proportional = int(wanted / ratio) + 1 if ratio > 0 else candidate_limit * 5
            candidate_limit = min(max(proportional, candidate_limit * 2), ceiling)

    def _register_internet_access_tools(self):
        """Register tools that expose internet search and browsing."""
        if not (
            self.tool_manager
            and self.internet_access_manager
            and self.internet_access_manager.is_enabled()
        ):
            return

        if self._internet_access_tools_registered:
            return

        # Both read the web and change nothing, so prospection rates them
        # Tier 0 (read-only) rather than as unstated Tier 1 writes. Their
        # results change from one call to the next.
        @governed_tool(deterministic=False, side_effects=False, domains=("internet",))
        def internet_search(query: str, max_results: int = 5) -> Any:
            """Search the public internet for up-to-date information."""
            try:
                blocked = self._internet_access_block_reason()
                if blocked:
                    message = f"Internet access disabled: {blocked}"
                    return self._internet_error_result(
                        {
                            "ok": False,
                            "error_code": "provider_unavailable",
                            "error": message,
                        },
                        reason_code="provider_unavailable",
                        retryable=True,
                    )
                results = self.internet_access_manager.search(
                    query=query, max_results=max_results
                )
                self._internet_access_failure_count = 0
                provider_name = self.get_internet_access_provider_name()
                if provider_name == "offline":
                    return self._internet_error_result(
                        {"results": results},
                        reason_code="provider_unavailable",
                        retryable=False,
                        result_count=0,
                    )
                return ToolResult(
                    value={"results": results},
                    outcome=ToolOutcome(
                        status=(
                            ToolOutcomeStatus.SUCCESS
                            if results
                            else ToolOutcomeStatus.EMPTY
                        ),
                        provider=provider_name,
                        result_count=len(results),
                    ),
                    display=_search_display(provider_name, query, results),
                )
            except Exception as exc:
                logger.error("internet_search failed: %s", exc)
                return self._handle_internet_access_error(str(exc))

        @governed_tool(deterministic=False, side_effects=False, domains=("internet",))
        def open_web_page(url: str) -> Any:
            """Fetch and summarize the contents of a website."""
            try:
                blocked = self._internet_access_block_reason()
                if blocked:
                    message = f"Internet access disabled: {blocked}"
                    return self._internet_error_result(
                        {
                            "ok": False,
                            "error_code": "provider_unavailable",
                            "error": message,
                        },
                        reason_code="provider_unavailable",
                        retryable=True,
                    )
                page = self.internet_access_manager.fetch_url(url=url)
                self._internet_access_failure_count = 0
                provider_name = self.get_internet_access_provider_name()
                if provider_name == "offline":
                    return self._internet_error_result(
                        page,
                        reason_code="provider_unavailable",
                        retryable=False,
                        result_count=0,
                    )
                return page
            except Exception as exc:
                logger.error("open_web_page failed: %s", exc)
                return self._handle_internet_access_error(str(exc))

        internet_search.__name__ = "internet_search"
        open_web_page.__name__ = "open_web_page"

        self.tool_manager.add_tool(internet_search)
        self.tool_manager.add_tool(open_web_page)
        # What this provider offers beyond search and open page (Exa's
        # Websets and Monitors); removed again when the provider changes.
        extra_names = []
        provider = getattr(self.internet_access_manager, "provider", None)
        try:
            extra = list(provider.agent_tools(self)) if provider is not None else []
        except Exception as exc:
            logger.warning("Provider tools were not added: %s", exc)
            extra = []
        for tool in extra:
            self.tool_manager.add_tool(tool)
            extra_names.append(tool.__name__)
        self._internet_provider_tool_names = tuple(extra_names)
        self._internet_access_tools_registered = True

    def _internet_error_result(
        self,
        value: Any,
        *,
        reason_code: str,
        retryable: bool,
        result_count: Optional[int] = None,
    ) -> ToolResult:
        """Attach provider-error evidence without changing model-visible data."""
        return ToolResult(
            value=value,
            outcome=ToolOutcome(
                status=ToolOutcomeStatus.PROVIDER_ERROR,
                reason_code=reason_code,
                provider=self.get_internet_access_provider_name(),
                retryable=retryable,
                result_count=result_count,
            ),
        )

    def _register_persona_tools(self) -> None:
        """Register ``update_persona`` and ``read_persona`` tools on the agent.

        These are registered once a persona is attached. The update tool
        appends a traceable entry to the persona's evolution history
        (``change_trigger`` metadata links the change to the memory unit or
        conversation that motivated it) and persists the change in the
        PERSONAS collection, then refreshes the agent's embedded persona
        snapshot via ``save()``.
        """
        if not self.tool_manager:
            return
        if self._persona_tools_registered:
            return
        if self.persona_manager is None or self.persona_manager.current_persona is None:
            return

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=False,
            domains=("memory",),
        )
        def update_persona(
            updates: Dict[str, str],
            reason: str,
            source_type: Optional[str] = None,
            source_id: Optional[str] = None,
            conversation_id: Optional[str] = None,
        ) -> Dict[str, Any]:
            """Update your own persona (name, role, goals, or background) with traceable provenance.

            Use this ONLY when a meaningful, durable change to your identity is warranted:
            - The user explicitly asks you to adopt a different persona or role.
            - A sustained pattern across conversations (not a one-off preference) indicates
              your goals or background should shift. One-off user facts belong in entity_memory,
              not in your persona.
            - New information fundamentally changes how you should present yourself long-term.

            Before calling, review the persona block in your system prompt: it includes the
            current version and the most recent evolution entries. Maintain continuity — your
            new values should build on the prior state, not contradict it without explanation.

            Parameters
            ----------
            updates : dict
                Only include the fields you are changing. Valid keys: ``name``, ``role``,
                ``goals``, ``background``. Omitted fields are preserved. Values that match
                the current state are no-ops. ``guardrails`` cannot be changed here:
                only the host or an operator can, and an attempt is refused.
            reason : str
                Required. A clear explanation of *why* this change is warranted. Saved to the
                evolution history so future-you (and human auditors) understand how the
                persona evolved. Be specific — cite the observation that prompted the update.
            source_type : str, optional
                The memory type or trigger class that motivated this change. Prefer a known
                MemoryType value: ``conversation_memory``, ``summaries``, ``entity_memory``,
                ``knowledge_base``, ``tool_log``, ``workflow_memory``. Extension values
                accepted: ``manual``, ``ui_form``, ``user_feedback``, ``llm_inference``,
                ``tool_call``.
            source_id : str, optional
                Storage id of the specific memory unit that triggered the change (e.g. the
                conversation memory id or summary id). Enables traceability back to the
                triggering observation.
            conversation_id : str, optional
                Thread id of the conversation in which this update was decided.

            Returns
            -------
            dict
                ``{"updated": True, "version": int, "history_entry": {...}, "persona": {...}}``
                when fields changed, or ``{"updated": False, "reason": ...}`` when the supplied
                updates matched the current state.
            """
            if self._active_retrieval_policy().is_sealed:
                # Every conversation shares the persona; a sealed one can't
                # carry what it learned into the others this way.
                return {
                    "updated": False,
                    "reason": "This conversation is sealed, so the shared persona "
                    "can't be changed from it.",
                }
            if self.memory_provider is not None:
                self._catch_up_persona()
            change_trigger = {
                "reason": reason,
                "source_type": source_type,
                "source_id": source_id,
                "conversation_id": conversation_id,
                "agent_id": self.agent_id,
            }
            try:
                result = self.persona_manager.apply_update(
                    updates=updates or {},
                    change_trigger=change_trigger,
                )
            except Exception as exc:
                logger.error("update_persona tool failed: %s", exc, exc_info=True)
                return {"updated": False, "error": f"Internal error: {exc}"}

            # When the update succeeded, refresh the embedded persona snapshot
            # on the agent document so later reads don't drift from the
            # PERSONAS collection.
            if result.get("updated") and self.memory_provider is not None:
                try:
                    self.save()
                except Exception as exc:
                    logger.warning(
                        "Persona updated in PERSONAS collection but agent save failed: %s",
                        exc,
                    )
                    result["agent_snapshot_warning"] = (
                        "Persona change was persisted to PERSONAS collection, but "
                        "refreshing the agent document failed. The next successful "
                        "save will reconcile the snapshot."
                    )
            if isinstance(result.get("persona"), dict):
                _without_quotes(result["persona"])
            return result

        @governed_tool(deterministic=False, side_effects=False, domains=("memory",))
        def read_persona() -> Dict[str, Any]:
            """Return your current persona state and its evolution history.

            Use this when you need to inspect the full history of changes beyond the
            recent entries already summarized in your system prompt — for example, before
            calling ``update_persona`` on a nuanced change where older context matters.

            Returns
            -------
            dict
                ``{"persona": {...}, "version": int, "history_count": int}``. The
                ``persona`` dict includes ``evolution_history`` with the full trail.
            """
            persona = (
                self.persona_manager.current_persona if self.persona_manager else None
            )
            if persona is None:
                return {"error": "No persona attached to this agent."}
            payload = persona.to_dict()
            history = _without_quotes(payload)
            if self._active_retrieval_policy().is_sealed:
                # As in the system prompt: reasons can quote other conversations.
                payload["evolution_history"] = []
            return {
                "persona": payload,
                "version": payload.get("version", 1),
                "history_count": len(history),
            }

        update_persona.__name__ = "update_persona"
        read_persona.__name__ = "read_persona"

        self.tool_manager.add_tool(update_persona)
        self.tool_manager.add_tool(read_persona)
        self._persona_tools_registered = True
        logger.info("Registered persona tools (update_persona, read_persona)")

    def _run_skills_marketplace_request(
        self,
        endpoint: str,
        params: Dict[str, Any],
        timeout: int = 30,
    ) -> Dict[str, Any]:
        """Call the skills marketplace API directly from the backend runtime."""
        provider_name = self.get_skills_marketplace_provider_name() or "skillsmp"
        config = self.get_skills_marketplace_config() or {}
        api_key = str(config.get("api_key") or "").strip()
        if not api_key:
            return {
                "ok": False,
                "error": (
                    f"Skills marketplace provider '{provider_name}' is missing an API key. "
                    "Set SKILLSMP_API_KEY in Settings."
                ),
            }

        base_url = str(config.get("base_url") or "https://skillsmp.com").strip()
        if not base_url:
            base_url = "https://skillsmp.com"

        endpoint_value = str(endpoint or "")
        if not endpoint_value.startswith("/"):
            endpoint_value = "/" + endpoint_value
        query = urllib.parse.urlencode(params or {}, doseq=True)
        url = base_url.rstrip("/") + endpoint_value + (("?" + query) if query else "")
        request = urllib.request.Request(
            url=url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "Memorizz-SkillsMarketplace/1.0",
            },
            method="GET",
        )
        request_timeout = max(1, min(int(timeout or 30), 120))

        try:
            with urllib.request.urlopen(request, timeout=request_timeout) as response:
                response_text = response.read().decode("utf-8", errors="replace")
                parsed = json.loads(response_text) if response_text else {}
                return {
                    "ok": True,
                    "status_code": int(response.getcode() or 200),
                    "response": parsed,
                }
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace") if exc else ""
            parsed = None
            try:
                parsed = json.loads(raw) if raw else None
            except Exception:
                parsed = None

            error_code = None
            error_message = ""
            if isinstance(parsed, dict):
                error_block = parsed.get("error")
                if isinstance(error_block, dict):
                    error_code = error_block.get("code")
                    error_message = str(error_block.get("message") or "")

            raw_compact = raw.strip()
            raw_lower = raw_compact.lower()
            if (
                not error_message
                and not isinstance(parsed, dict)
                and "cloudflare" in raw_lower
                and ("error 1010" in raw_lower or "access denied" in raw_lower)
            ):
                error_code = error_code or "CLOUDFLARE_ACCESS_DENIED"
                error_message = (
                    "SkillsMP denied access from this backend runtime "
                    "(Cloudflare 1010 Access Denied). "
                    "Ask SkillsMP support to allowlist this egress route."
                )
            if not error_message and raw_compact:
                error_message = raw_compact[:500]

            return {
                "ok": False,
                "status_code": int(getattr(exc, "code", 0) or 0),
                "error_code": error_code,
                "error": error_message or str(exc),
                "response": parsed,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _register_skills_marketplace_tools(self):
        """Register tools that expose skills marketplace search."""
        if not self.tool_manager or self._skills_marketplace_tools_registered:
            return
        if not self.has_skills_marketplace():
            return

        provider_name = self.get_skills_marketplace_provider_name() or ""

        if provider_name == "skillsmp":
            self._register_skillsmp_tools()
        elif provider_name == "vercel":
            self._register_vercel_skills_tools()

        self._skills_marketplace_tools_registered = True

    def _register_skillsmp_tools(self):
        """Register SkillsMP marketplace search tool."""

        def skills_marketplace_search(
            q: str,
            mode: str = "keyword",
            page: int = 1,
            limit: int = 20,
            sort_by: str = "",
        ) -> Dict[str, Any]:
            """Search skills from the configured Skills Marketplace provider.

            Marketplace discovery runs via backend HTTP using the configured provider
            credentials. Skill execution remains sandbox-only through the sandbox tools.

            Args:
                q: Search query string.
                mode: Search mode, either ``keyword`` or ``ai``.
                page: Page number for keyword search (default: 1).
                limit: Number of items for keyword search (default: 20, max: 100).
                sort_by: Optional keyword sort mode (``stars`` or ``recent``).

            Returns:
                Dict with normalized ``skills`` results and provider response metadata.
            """
            query = str(q or "").strip()
            if not query:
                return {"ok": False, "error": "Query 'q' is required."}

            normalized_mode = str(mode or "keyword").strip().lower()
            if normalized_mode in {"ai", "semantic", "ai-search"}:
                endpoint = "/api/v1/skills/ai-search"
                params = {"q": query}
                request_mode = "ai"
            else:
                endpoint = "/api/v1/skills/search"
                try:
                    safe_page = max(1, int(page or 1))
                except (TypeError, ValueError):
                    safe_page = 1
                try:
                    safe_limit = max(1, min(int(limit or 20), 100))
                except (TypeError, ValueError):
                    safe_limit = 20
                params = {"q": query, "page": safe_page, "limit": safe_limit}
                normalized_sort = str(sort_by or "").strip().lower()
                if normalized_sort in {"stars", "recent"}:
                    params["sortBy"] = normalized_sort
                request_mode = "keyword"

            response = self._run_skills_marketplace_request(
                endpoint=endpoint,
                params=params,
                timeout=30,
            )
            if not isinstance(response, dict):
                return {
                    "ok": False,
                    "mode": request_mode,
                    "error": "Unexpected marketplace response format.",
                }

            if not response.get("ok"):
                status_code = response.get("status_code")
                error_code = response.get("error_code")
                error_text = str(response.get("error") or "").strip()
                error_text_lower = error_text.lower()
                if status_code == 403 and (
                    str(error_code or "").upper().startswith("CLOUDFLARE")
                    or "cloudflare" in error_text_lower
                    or "error 1010" in error_text_lower
                ):
                    error_code = "CLOUDFLARE_ACCESS_DENIED"
                    error_text = (
                        "SkillsMP denied access from this backend runtime (Cloudflare 1010). "
                        "Use an allowed backend network route or ask SkillsMP to allowlist it."
                    )
                if error_code and error_text:
                    error_text = f"{error_code}: {error_text}"
                elif not error_text:
                    error_text = "Marketplace request failed."
                return {
                    "ok": False,
                    "mode": request_mode,
                    "error": error_text,
                    "status_code": status_code,
                    "response": response.get("response"),
                }

            payload = response.get("response")
            if not isinstance(payload, dict):
                return {
                    "ok": False,
                    "mode": request_mode,
                    "error": "Marketplace returned invalid JSON payload.",
                    "status_code": response.get("status_code"),
                }

            data = payload.get("data")
            skills: List[Any] = []
            if isinstance(data, dict) and isinstance(data.get("skills"), list):
                skills = data.get("skills") or []

            return {
                "ok": True,
                "mode": request_mode,
                "query": query,
                "skills": skills,
                "count": len(skills),
                "status_code": response.get("status_code"),
                "response": payload,
            }

        skills_marketplace_search.__name__ = "skills_marketplace_search"
        self.tool_manager.add_tool(skills_marketplace_search)

    def _register_vercel_skills_tools(self):
        """Register Vercel Agent Skills tools (search + fetch)."""
        from ..vercel_skills import VercelSkillsProvider

        provider = VercelSkillsProvider(
            config=self.get_skills_marketplace_config() or {}
        )

        def vercel_skills_search(
            q: str,
            limit: int = 20,
        ) -> Dict[str, Any]:
            """Search Vercel Agent Skills across the open skills ecosystem.

            Searches GitHub for repositories containing SKILL.md files that match
            the query. Use this to discover reusable agent skills for tasks like
            React, Next.js, AI SDK, deployment, design, and more.

            Args:
                q: Search query (e.g. "react best practices", "deployment", "AI SDK").
                limit: Maximum results to return (default: 20, max: 100).

            Returns:
                Dict with ``ok``, ``skills`` list (each with repo, name, description),
                and metadata.
            """
            return provider.search(query=q, limit=limit)

        def vercel_skill_fetch(
            repo: str,
            skill_name: str = "",
            branch: str = "main",
        ) -> Dict[str, Any]:
            """Fetch a Vercel Agent Skill's instructions from a GitHub repository.

            Downloads and parses the SKILL.md file from the given repo. The returned
            instructions tell you exactly how to apply this skill to the current task.

            For repos with multiple skills, provide the skill_name to target a specific one.

            Args:
                repo: GitHub repository in ``owner/repo`` format, or a full GitHub URL.
                skill_name: Optional specific skill within a multi-skill repo.
                branch: Git branch to fetch from (default: ``main``).

            Returns:
                Dict with ``ok``, ``name``, ``description``, ``instructions``
                (the full skill content), and ``metadata``.
            """
            result = provider.fetch_skill(
                repo=repo,
                skill_name=skill_name or None,
                branch=branch,
            )
            # ``instructions`` already carries the body; skip the raw copy.
            result.pop("content", None)
            return result

        vercel_skills_search.__name__ = "vercel_skills_search"
        vercel_skill_fetch.__name__ = "vercel_skill_fetch"
        self.tool_manager.add_tool(vercel_skills_search)
        self.tool_manager.add_tool(vercel_skill_fetch)

    def _unregister_entity_memory_tools(self):
        """Remove entity memory tools from the tool manager."""
        if not self.tool_manager or not self._entity_memory_tools_registered:
            return

        for tool_name in self._entity_memory_tool_names:
            self.tool_manager.remove_tool(tool_name)

        self._entity_memory_tools_registered = False

    def _unregister_internet_access_tools(self):
        """Remove internet access tools when provider is disabled."""
        if not self.tool_manager or not self._internet_access_tools_registered:
            return

        for tool_name in (
            *self._internet_access_tool_names,
            *getattr(self, "_internet_provider_tool_names", ()),
        ):
            self.tool_manager.remove_tool(tool_name)

        self._internet_provider_tool_names = ()
        self._internet_access_tools_registered = False

    def _unregister_skills_marketplace_tools(self):
        """Remove skills marketplace tools when provider is disabled."""
        if not self.tool_manager or not self._skills_marketplace_tools_registered:
            return

        for tool_name in self._skills_marketplace_tool_names:
            self.tool_manager.remove_tool(tool_name)

        self._skills_marketplace_tools_registered = False

    @classmethod
    def _configured_internet_cooldown(cls) -> float:
        raw = os.getenv("MEMORIZZ_INTERNET_ACCESS_COOLDOWN_SECONDS", "").strip()
        if raw:
            try:
                return max(0.0, float(raw))
            except ValueError:
                logger.warning(
                    "Ignoring invalid MEMORIZZ_INTERNET_ACCESS_COOLDOWN_SECONDS=%r",
                    raw,
                )
        return float(cls.INTERNET_ACCESS_COOLDOWN_SECONDS)

    def _internet_access_block_reason(self) -> Optional[str]:
        """Why internet tools are paused right now, or None once the cool-down ends."""
        until = self._internet_access_disabled_until
        if until is None:
            return None
        now = self._internet_access_clock()
        if now >= until:
            # Cool-down elapsed: the next call is a real retry.
            self._internet_access_disabled_until = None
            self._internet_access_disabled_reason = None
            self._internet_access_failure_count = 0
            logger.info("Internet access cool-down elapsed; internet tools re-enabled")
            return None
        remaining = max(0, int(round(until - now)))
        retry_at = (datetime.now(timezone.utc) + timedelta(seconds=remaining)).strftime(
            "%H:%M:%S UTC"
        )
        reason = (
            "Internet access paused after "
            f"{self._internet_access_failure_count} consecutive failures; "
            f"retrying in {remaining}s (at {retry_at})."
        )
        self._internet_access_disabled_reason = reason
        return reason

    def _handle_internet_access_error(self, message: str) -> Dict[str, Any]:
        """Count provider failures; pause the tools for a cool-down past the threshold."""
        self._internet_access_failure_count += 1
        blocked = self._internet_access_block_reason()
        if (
            blocked is None
            and self._internet_access_failure_count
            >= self.INTERNET_ACCESS_FAILURE_THRESHOLD
        ):
            cooldown = max(0.0, float(self.internet_access_cooldown_seconds))
            self._internet_access_disabled_until = (
                self._internet_access_clock() + cooldown
            )
            blocked = self._internet_access_block_reason()
            logger.warning(
                "Pausing internet access tools for %.0fs after %s failures.",
                cooldown,
                self._internet_access_failure_count,
            )
        return {
            "ok": False,
            "error_code": "provider_error",
            "provider": self.get_internet_access_provider_name(),
            "retryable": not bool(blocked),
            "error": message if not blocked else f"{message} | {blocked}",
        }

    def _record_interaction(
        self,
        query: str,
        response: str,
        memory_id: str,
        thread_id: str,
        user_id: Optional[str] = None,
    ):
        """Record the interaction in memory."""
        session = session_for(self)
        if not self.memory_manager or self._memoryless:
            if session:
                session.persistence["conversation"] = "not_configured"
            return

        try:
            # Write-path dedup: a semantic-cache hit or client retry replays
            # the exact same (query, response) pair back-to-back. Storing it
            # again just bloats the history window with rows the dedup pass
            # then has to filter out — skip the double-write entirely.
            try:
                if self.memory_manager.is_duplicate_of_recent(
                    memory_id,
                    Role.USER.value,
                    query,
                    user_id=user_id,
                    thread_id=thread_id,
                ) and self.memory_manager.is_duplicate_of_recent(
                    memory_id,
                    Role.ASSISTANT.value,
                    response,
                    user_id=user_id,
                    thread_id=thread_id,
                ):
                    logger.debug(
                        "Skipping duplicate interaction write for memory %s",
                        memory_id,
                    )
                    if session:
                        session.persistence["conversation"] = "deduplicated"
                    return
            except Exception:
                pass

            # Record user query
            user_memory = self.memory_manager.create_conversation_memory_unit(
                role=Role.USER,
                content=query,
                thread_id=thread_id,
                memory_id=memory_id,
                agent_id=self.agent_id,
                user_id=user_id,
            )
            user_unit_id = self.memory_manager.save_memory_unit(user_memory, memory_id)

            # Record assistant response
            assistant_memory = self.memory_manager.create_conversation_memory_unit(
                role=Role.ASSISTANT,
                content=response,
                thread_id=thread_id,
                memory_id=memory_id,
                agent_id=self.agent_id,
                user_id=user_id,
            )
            assistant_unit_id = self.memory_manager.save_memory_unit(
                assistant_memory, memory_id
            )
            if self._active_retrieval_policy().is_sealed:
                self._mark_sealed(
                    MemoryType.CONVERSATION_MEMORY, [user_unit_id, assistant_unit_id]
                )
            if not user_unit_id or not assistant_unit_id:
                report_recording_warning(
                    "conversation_persistence",
                    RuntimeError("Conversation write did not return both record IDs"),
                )
            if session:
                session.persistence["conversation"] = (
                    "written" if user_unit_id and assistant_unit_id else "unknown"
                )

            # Rate the new rows' importance (Generative Agents poignancy) and,
            # once enough importance has accumulated, reflect on the thread.
            self._store_importance_ratings(
                [
                    (user_unit_id, query, Role.USER.value),
                    (assistant_unit_id, response, Role.ASSISTANT.value),
                ],
                memory_id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
            )

            # Backfill embeddings off the hot path so episodic semantic
            # recall (vector search over conversation rows) has vectors to
            # match — rows are created with embedding=None so the user-facing
            # turn never blocks on the embedding API.
            self._schedule_conversation_embedding_backfill(
                [
                    (user_unit_id, query),
                    (assistant_unit_id, response),
                ]
            )

            logger.debug(f"Recorded interaction in memory: {memory_id}")

        except Exception as e:
            logger.warning(f"Failed to record interaction: {e}")
            report_recording_warning("conversation_persistence", e)
            if session:
                session.persistence["conversation"] = "failed"

    def _schedule_conversation_embedding_backfill(
        self, unit_texts: List[Tuple[Optional[str], str]]
    ) -> None:
        """Embed stored conversation rows in the background.

        Uses a single-worker executor so backfills never compete with the
        interactive path and never pile up threads. Failures degrade
        silently — a row without an embedding simply won't participate in
        episodic vector recall (the pre-fix status quo for every row).
        """
        if not self._conversation_embedding_enabled or not self.memory_provider:
            return
        from ..memory_provider.base import provider_manages_embeddings

        if provider_manages_embeddings(self.memory_provider):
            # Composed stores have already indexed with their selected model.
            # Global-model backfill would duplicate paid work and asynchronously
            # rewrite canonical Notion records after the turn has completed.
            return
        pairs = [
            (unit_id, text)
            for unit_id, text in unit_texts
            if unit_id and text and str(text).strip()
        ]
        if not pairs:
            return

        provider = self.memory_provider

        def _backfill() -> None:
            from ..embeddings import get_embedding

            for unit_id, text in pairs:
                try:
                    embedding = get_embedding(str(text))
                    if embedding:
                        provider.update_by_id(
                            unit_id,
                            {"embedding": embedding},
                            MemoryType.CONVERSATION_MEMORY,
                        )
                except Exception as exc:
                    logger.warning(
                        "Conversation embedding backfill failed for %s: %s",
                        unit_id,
                        exc,
                    )

        self._submit_background(
            _backfill, label="conversation embedding backfill", backfill=True
        )

    # ------------------------------------------------------------------
    # Memory upkeep off the user's turn (background model)
    # ------------------------------------------------------------------

    def _upkeep(self) -> _UpkeepState:
        provider = self.__dict__.get("memory_provider")
        if provider is None:
            provider = getattr(self, "memory_provider", None)
        key = (id(provider), self.__dict__.get("agent_id"))
        cached = self.__dict__.get("_upkeep_cache")
        if cached is None or cached[0] != key:
            cached = (key, _shared_upkeep(provider, key[1]))
            self.__dict__["_upkeep_cache"] = cached
        return cached[1]

    @property
    def _upkeep_lock(self) -> Any:
        return self._upkeep().lock

    @property
    def _upkeep_futures(self) -> Dict[Tuple[Any, ...], Any]:
        return self._upkeep().futures

    @property
    def _upkeep_worker(self) -> Optional[ThreadPoolExecutor]:
        return self._upkeep().worker

    @_upkeep_worker.setter
    def _upkeep_worker(self, value: Optional[ThreadPoolExecutor]) -> None:
        self._upkeep().worker = value

    @property
    def _consolidation_state(self) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
        return self._upkeep().consolidation

    @property
    def _consolidation_plans(self) -> Dict[str, Any]:
        return self._upkeep().plans

    @property
    def _reflection_importance(self) -> Dict[str, float]:
        return self._upkeep().reflection

    @property
    def _reflection_lock(self) -> Any:
        return self._upkeep().reflection_lock

    def _submit_upkeep(
        self, key: Tuple[Any, ...], task: Callable[[], Any], *, label: str
    ) -> bool:
        """Run ``task`` on the memory upkeep worker in a copy of this context.

        One task per ``key`` at a time: False when that key is still running
        (or the worker is shut down). Failures are logged, never raised.
        """

        def _run() -> None:
            self._in_upkeep = True
            try:
                task()
            except Exception as exc:
                logger.warning("Background %s failed: %s", label, exc)

        context = copy_context()
        with self._upkeep_lock:
            running = self._upkeep_futures.get(key)
            if running is not None and not running.done():
                return False
            if self._upkeep_worker is None:
                # One agent usually serves every user of a server process, so
                # one thread would queue all users' capture, compaction and
                # consolidation behind each other. Keys keep each user's and
                # each thread's own work in order.
                self._upkeep_worker = ThreadPoolExecutor(
                    max_workers=_upkeep_worker_count(),
                    thread_name_prefix="memorizz-memory-upkeep",
                )
            try:
                future = self._upkeep_worker.submit(context.run, _run)
            except RuntimeError:
                return False
            self._upkeep_futures[key] = future
        return True

    def _upkeep_future(self, key: Tuple[Any, ...]) -> Any:
        with self._upkeep_lock:
            return self._upkeep_futures.get(key)

    def wait_for_memory_upkeep(self, timeout: Optional[float] = None) -> bool:
        """Wait for background memory upkeep (thread compaction, reflection,
        consolidation) to finish. True when nothing is still running."""
        with self._upkeep_lock:
            pending = [
                item for item in self._upkeep_futures.values() if not item.done()
            ]
        if not pending:
            return True
        _done, not_done = wait_for_futures(pending, timeout=timeout)
        return not not_done

    def _shutdown_upkeep(self, timeout: float) -> bool:
        complete = self.wait_for_memory_upkeep(timeout)
        if not complete:
            logger.warning(
                "Closing with memory upkeep still running after %.0fs", timeout
            )
        with self._upkeep_lock:
            worker, self._upkeep_worker = self._upkeep_worker, None
            self._upkeep_futures.clear()
        if worker is not None:
            worker.shutdown(wait=False, cancel_futures=True)
        return complete

    @staticmethod
    def _compaction_key(
        memory_id: Optional[str], user_id: Optional[str], thread_id: Optional[str]
    ) -> Tuple[Any, ...]:
        return ("compaction", memory_id, user_id, thread_id)

    def _join_background_compaction(
        self, memory_id: Optional[str], user_id: Optional[str]
    ) -> None:
        """Let this thread's background compaction finish before its history loads."""
        future = self._upkeep_future(
            self._compaction_key(memory_id, user_id, self._current_thread_id)
        )
        if future is None or future.done():
            return
        session = session_for(self)
        if session is not None:
            session.emit("status", stage="compacting_context")
        try:
            future.result(timeout=self.background_compaction_wait_seconds)
        except Exception:
            logger.warning(
                "Background compaction of thread %s is still running; "
                "this turn goes ahead without it",
                self._current_thread_id,
            )

    def _schedule_background_compaction(self, response: str) -> None:
        """Compact the thread now when its next request would pass compact_at.

        The compaction the next turn would run before its first token runs
        on the background model between turns instead.
        """
        outlook = self._compaction_outlook
        self._compaction_outlook = None
        if not outlook:
            return
        projected = outlook["estimate"] + estimate_tokens(response or "")
        if projected * 100 < outlook["threshold"] * outlook["window"]:
            return
        keep = outlook["keep"]
        count = outlook["messages"] + 2
        if count < 2 * keep:
            return
        memory_id, user_id, thread_id = outlook["scope"]
        if not memory_id or not thread_id:
            return

        def _compact() -> None:
            summary_ids = self.generate_summaries(
                days_back=36500,
                max_memories_per_summary=max(count - keep, 1),
                memory_id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
                keep_recent=keep,
                summary_type="compaction",
            )
            logger.info(
                "Compacted thread %s in the background into %d summaries",
                thread_id,
                len(summary_ids or []),
            )
            self._note_prospection_event(
                "compaction",
                memory_id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
            )

        self._submit_upkeep(
            self._compaction_key(memory_id, user_id, thread_id),
            _compact,
            label="thread compaction",
        )

    # ------------------------------------------------------------------
    # Memory consolidation (docs/guides/memory-consolidation.md)
    # ------------------------------------------------------------------

    def with_memory_consolidation(self, enabled: bool = True, **settings: Any):
        """Consolidate memory in the background every so many turns or hours.

        Settings are those of :class:`ConsolidationConfig`: ``every_n_turns``
        (20), ``every_hours`` (24), ``auto_apply`` (True), ``review_attributes``,
        ``extract_facts``, ``max_entities``, ``max_threads`` and
        ``max_messages_per_thread``. Passes run on the background model.
        Returns the agent, for chaining.
        """
        from ..learning.consolidation import ConsolidationConfig

        self.memory_consolidation = ConsolidationConfig.from_value(
            {**self.memory_consolidation.to_dict(), **settings, "enabled": enabled}
        )
        return self

    # ------------------------------------------------------------------
    # Refine cycle: upkeep as one ordered cycle (learning/refine.py)
    # ------------------------------------------------------------------

    @property
    def refine_cycle(self) -> bool:
        """Whether upkeep runs as one ordered cycle instead of on the
        separate turn counters."""
        return bool(self.memory_consolidation.refine_cycle)

    @property
    def refine_interval_hours(self) -> float:
        return float(self.memory_consolidation.refine_interval_hours)

    def with_refine_cycle(
        self,
        enabled: bool = True,
        interval_hours: Optional[float] = None,
        *,
        verify: Optional[bool] = None,
        verify_model_checks: Optional[int] = None,
        tool_review: Optional[str] = None,
        compact: Optional[bool] = None,
        drop_suppressed_vectors: Optional[bool] = None,
    ):
        """Run upkeep as one ordered refine cycle. The per-turn counters for
        consolidation, promotion and persona learning stop while it is on, so
        nothing runs twice. Returns the agent, for chaining.

        The cycle's own jobs have a switch each: ``verify`` (on) with
        ``verify_model_checks`` (3 a cycle), ``tool_review`` ("propose",
        "auto" or "off") and ``compact`` (on) with
        ``drop_suppressed_vectors`` (off)."""
        from ..learning.consolidation import ConsolidationConfig

        settings = {
            **self.memory_consolidation.to_dict(),
            "refine_cycle": bool(enabled),
        }
        for key, value in (
            ("refine_verify", verify),
            ("refine_verify_model_checks", verify_model_checks),
            ("refine_tool_review", tool_review),
            ("refine_compact", compact),
            ("refine_drop_suppressed_vectors", drop_suppressed_vectors),
        ):
            if value is not None:
                settings[key] = value
        if interval_hours is not None:
            settings["refine_interval_hours"] = interval_hours
        self.memory_consolidation = ConsolidationConfig.from_value(settings)
        return self

    def refine(
        self,
        *,
        dry_run: bool = False,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        trigger: str = "manual",
        skip_if_idle: bool = False,
    ) -> Dict[str, Any]:
        """Run one refine cycle now and return its report.

        The upkeep jobs run in a fixed order: verify notes, entities, stated
        facts, stale references, tool review, skill staleness, promotion,
        skill review, persona learning, compact and re-embed, and retention.
        Each keeps its own apply rule; ``dry_run`` plans every job
        and applies nothing. The report (a ``RefineRun``) is stored and lists,
        per job, its status, changes by kind, tokens used and the plans left
        waiting for review. ``memory_id`` and ``user_id`` narrow the cycle to
        one memory; otherwise it covers the memories this agent has served.
        """
        from ..learning.refine import RefineCycle

        return RefineCycle(self).run(
            trigger=trigger,
            dry_run=dry_run,
            memory_id=memory_id,
            user_id=user_id,
            skip_if_idle=skip_if_idle,
        )

    def schedule_refine_cycle(
        self, interval_hours: Optional[float] = None, *, memory_id: Optional[str] = None
    ) -> Any:
        """Schedule a refine cycle on the automation worker and turn refine_cycle
        on, so the per-turn counters stop. One job per agent: a second call
        returns the job that exists. The worker gives the cycle its lock,
        retries and time limit, and a cycle with no new conversation since
        the last one is skipped."""
        mgr = self._require_automations()
        store = mgr.store
        for job in store.list_jobs(agent_id=self.agent_id, enabled=None):
            if job.action_type == "refine_cycle":
                return job

        from datetime import timedelta as _timedelta

        from ..automation.models import AutomationJob as _AutomationJob
        from ..automation.schedule import local_timezone_name, utcnow

        hours = float(interval_hours or self.refine_interval_hours)
        self.with_refine_cycle(True, interval_hours=hours)
        seconds = max(900, int(hours * 3600))
        now_utc = utcnow()
        job = _AutomationJob(
            job_id=str(uuid.uuid4()),
            agent_id=self.agent_id,
            name="Refine cycle",
            enabled=True,
            schedule_type="interval",
            interval_seconds=seconds,
            timezone=(getattr(self, "default_timezone", None) or "").strip()
            or local_timezone_name()
            or "UTC",
            start_at=now_utc,
            next_run_at=now_utc + _timedelta(seconds=seconds),
            max_run_seconds=1800,
            action_type="refine_cycle",
            action_config={"memory_id": memory_id} if memory_id else {},
            delivery_type="in_chat",
        )
        created = store.create_job(job)
        try:
            self.save()
        except Exception as exc:
            logger.warning(
                "Refine cycle is scheduled, but the agent save failed: %s", exc
            )
        return created

    # ------------------------------------------------------- tool learning

    def _tool_learner(self, config: Any = None) -> Any:
        from ..learning.tool_learning import ToolLearner

        return ToolLearner(self, config)

    def _show_learned_tool_notes(self) -> None:
        """Put usage notes tool learning applied earlier back on the tools
        the model is shown. One read, and only for an agent with a Toolbox."""
        if (
            self.memory_provider is None
            or not getattr(self, "agent_id", None)
            or getattr(self, "toolbox", None) is None
        ):
            return
        try:
            notes = self._tool_learner().learned_notes()
        except Exception as exc:
            logger.debug("Learned tool notes could not be read: %s", exc)
            return
        for tool, lines in notes.items():
            self.tool_manager.set_learned_notes(tool, lines)

    def review_tools(
        self,
        tools: Optional[Iterable[str]] = None,
        *,
        dry_run: bool = False,
        auto_apply: bool = False,
        approved_by: Optional[str] = None,
        config: Any = None,
    ) -> Any:
        """Review how this agent's tools were called and propose a revision
        of each catalogue entry that needs one.

        A revision adds a usage note for a calling error that repeats, and
        example requests for wordings routing missed. It waits for
        :meth:`apply_tool_revision` unless ``auto_apply`` is given. Runs on
        the background model. See ``memorizz.learning.tool_learning``.
        """
        return self._tool_learner(config).review(
            tools, dry_run=dry_run, auto_apply=auto_apply, approved_by=approved_by
        )

    def apply_tool_revision(self, revision_id: str, *, approved_by: str) -> Any:
        """Write a proposed tool revision and re-embed the tool."""
        return self._tool_learner().apply(revision_id, approved_by=approved_by)

    def dismiss_tool_revision(self, revision_id: str, *, approved_by: str) -> Any:
        """Turn a proposed tool revision down."""
        return self._tool_learner().dismiss(revision_id, approved_by=approved_by)

    def undo_tool_revision(self, tool: str, *, approved_by: str) -> Any:
        """Take back the newest applied revision of ``tool``."""
        return self._tool_learner().undo(tool, approved_by=approved_by)

    # ---- what this agent has written -----------------------------------
    def workflow_runs(
        self,
        *,
        thread_id: Optional[str] = None,
        outcome: Optional[str] = None,
        since: Any = None,
        limit: Optional[int] = None,
        newest_first: bool = False,
    ) -> List[Dict[str, Any]]:
        """This agent's workflow records: one per run that called a tool,
        oldest first.

        A store is shared by every agent that uses it; this read keeps this
        agent's records only. ``thread_id`` keeps the runs of one
        conversation, ``outcome`` the runs that ended that way ("success",
        "failure"), ``since`` (a datetime, ISO string or epoch seconds) the
        runs written at or after it, and ``limit`` the most recent ones.
        """
        from .utils.agent_records import agent_records

        def keep(row: Dict[str, Any]) -> bool:
            if thread_id is not None and row.get("origin_thread_id") != thread_id:
                return False
            return outcome is None or row.get("outcome") == outcome

        return agent_records(
            self.memory_provider,
            MemoryType.WORKFLOW_MEMORY,
            self.agent_id,
            since=since,
            limit=limit,
            newest_first=newest_first,
            keep=keep,
        )

    def tool_calls(
        self,
        *,
        tool: Optional[str] = None,
        thread_id: Optional[str] = None,
        failed: Optional[bool] = None,
        since: Any = None,
        limit: Optional[int] = None,
        newest_first: bool = False,
    ) -> List[Dict[str, Any]]:
        """This agent's tool log, oldest first: one record per stored tool
        call, with its arguments, result and error.

        The log holds every call only when the agent was built with
        ``ToolResultPolicy(persist_all_results=True)``; otherwise it holds
        the calls whose results were large enough to store. ``tool`` keeps
        one tool's calls, ``thread_id`` one conversation's, and ``failed``
        the calls that failed (True) or succeeded (False).
        """
        from .utils.agent_records import agent_records

        def keep(row: Dict[str, Any]) -> bool:
            if tool is not None and row.get("tool_name") != tool:
                return False
            if thread_id is not None and row.get("thread_id") != thread_id:
                return False
            if failed is None:
                return True
            return (not bool(row.get("success", True))) is bool(failed)

        return agent_records(
            self.memory_provider,
            MemoryType.TOOL_LOG,
            self.agent_id,
            since=since,
            limit=limit,
            newest_first=newest_first,
            keep=keep,
        )

    def learned_skills(
        self, *, status: Optional[str] = None, newest_first: bool = False
    ) -> List[Dict[str, Any]]:
        """The skills this agent has learned from its runs, oldest first.

        ``status`` keeps the skills in one state: "shadow", "active",
        "demoted" or "deprecated". Skills loaded from files are not learned
        skills; they are on ``agent.skills``.
        """
        from .utils.agent_records import agent_records

        return agent_records(
            self.memory_provider,
            MemoryType.SKILLBOX,
            self.agent_id,
            newest_first=newest_first,
            keep=(lambda row: row.get("status") == status) if status else None,
        )

    def tool_revisions(
        self, tool: Optional[str] = None, status: Optional[str] = None
    ) -> List[Any]:
        """Stored tool revisions of this agent, newest first."""
        return self._tool_learner().list_revisions(tool=tool, status=status)

    def tool_usage_flags(self, config: Any = None) -> List[Dict[str, Any]]:
        """Tools routing offers and nothing calls (``retrieved_never_called``)
        or never offers (``never_retrieved``), from the per-turn record of
        what routing offered. For a person to look at; nothing is changed."""
        return self._tool_learner(config).usage_flags()

    def configure_tool_learning(self, **settings: Any) -> Any:
        """Keep tool learning settings for this agent, such as
        ``show_learned_examples=True`` to let the model read the example
        requests learned from use. See ``ToolLearningConfig``."""
        return self._tool_learner().configure(**settings)

    def _note_tools_offered(self) -> None:
        """Count the tools routing picked this turn, for the usage flags.
        Written only when routing chose among the tools."""
        router = getattr(self, "semantic_tool_router", None)
        if router is None or self.memory_provider is None or not self.agent_id:
            return
        try:
            names = router.routed_this_turn()
            if names:
                from ..learning.tool_learning import note_tools_offered

                note_tools_offered(self.memory_provider, self.agent_id, names)
        except Exception as exc:
            logger.debug("Offered tools were not recorded: %s", exc)

    # ------------------------------------------- stale references (propagation)

    def _watch_supersessions(self) -> None:
        """Flag skills and notes that still state a value entity memory
        replaces, as it happens. See ``memorizz.learning.propagation``."""
        try:
            from ..learning.propagation import watch_supersessions

            watch_supersessions(self)
        except Exception as exc:
            logger.debug("Supersession watch was not started: %s", exc)

    def _propagator(self) -> Any:
        from ..learning.propagation import SupersessionPropagator

        return SupersessionPropagator(self)

    def stale_references(
        self,
        status: Optional[str] = "open",
        *,
        memory_id: Optional[str] = None,
        target_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Skills and notes flagged because they still state a value entity
        memory has superseded, newest first. Each names the record, the
        entity and attribute, the old and new value and an excerpt.
        ``status`` is "open", "resolved", "dismissed" or None for all."""
        return self._propagator().list(
            status, memory_id=memory_id, target_type=target_type
        )

    def check_stale_references(
        self, memory_id: Optional[str] = None, user_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Look through what is stored now for skills and notes that still
        state a value an entity in ``memory_id`` has replaced. Returns the
        flags this call opened. Nothing is rewritten."""
        return self._propagator().sweep(
            memory_id=memory_id or getattr(self, "memory_id", None), user_id=user_id
        )

    def resolve_stale_reference(
        self, flag_id: str, *, by: str, note: Optional[str] = None
    ) -> Dict[str, Any]:
        """Close a stale-reference flag: the skill or note was updated."""
        return self._propagator().resolve(flag_id, by=by, note=note)

    def dismiss_stale_reference(
        self, flag_id: str, *, by: str, note: Optional[str] = None
    ) -> Dict[str, Any]:
        """Close a stale-reference flag: the text was not about this fact."""
        return self._propagator().dismiss(flag_id, by=by, note=note)

    # ------------------------------------------------ unverified notes (verify)

    def _note_verifier(self) -> Any:
        from ..learning.verification import NoteVerifier

        return NoteVerifier(self)

    def verify_notes(
        self,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        *,
        dry_run: bool = False,
        model_checks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Check the stated facts, captured facts and summaries of a memory
        against the conversations they cite, and flag what is not supported.
        Nothing is deleted. ``dry_run`` stores no flag. See
        ``memorizz.learning.verification``."""
        memory = memory_id or getattr(self, "memory_id", None)
        if not memory:
            raise ValueError("memory_id is required to verify notes")
        budget = (
            self.memory_consolidation.refine_verify_model_checks
            if model_checks is None
            else model_checks
        )
        return self._note_verifier().check(
            memory, user_id, store=not dry_run, model_checks=budget
        )

    def unverified_notes(
        self, status: Optional[str] = "open", *, memory_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Notes flagged because the conversation they cite no longer
        supports them, newest first. ``status`` is "open", "resolved",
        "dismissed" or None for all."""
        return self._note_verifier().list(status, memory_id=memory_id)

    def resolve_unverified_note(
        self, flag_id: str, *, by: str, note: Optional[str] = None
    ) -> Dict[str, Any]:
        """Close an unverified-note flag: the note was corrected or removed."""
        return self._note_verifier().resolve(flag_id, by=by, note=note)

    def dismiss_unverified_note(
        self, flag_id: str, *, by: str, note: Optional[str] = None
    ) -> Dict[str, Any]:
        """Close an unverified-note flag: the note is right as it stands."""
        return self._note_verifier().dismiss(flag_id, by=by, note=note)

    def refine_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Stored refine cycles of this agent, newest first."""
        from ..learning.refine import RefineCycle

        return RefineCycle(self).list_runs(limit=limit)

    def _stored_consolidation_plan(self, plan_id: str) -> Any:
        """A consolidation plan a refine cycle left for review, read from the
        cycle's stored report (so it outlives the process that made it)."""
        from ..learning.consolidation import ConsolidationPlan
        from ..learning.refine import RefineCycle

        for item in RefineCycle(self).pending_plans():
            if item.get("kind") == "consolidation" and str(item.get("plan_id")) == str(
                plan_id
            ):
                return ConsolidationPlan.from_dict(item["plan"]), item["run_id"]
        return None, None

    def _consolidator(self) -> Any:
        from ..learning.consolidation import MemoryConsolidator

        if self.memory_provider is None:
            raise ValueError("Memory consolidation requires a memory provider")
        return MemoryConsolidator(
            self.memory_provider,
            agent_id=self.agent_id,
            model=self.background_model,
            config=self.memory_consolidation,
            knowledge_base_ids=getattr(self, "knowledge_base_ids", None) or (),
            decision_model=getattr(self, "decision_model", None),
            manager=self._manager_for("consolidation"),
            entity_policy=getattr(self, "entity_policy", None),
            observe=self._record_decision,
            manager_reads_turns=self._manager_for("turns") is not None,
        )

    def _keep_consolidation_plan(self, plan: Any) -> None:
        # Upkeep workers and the caller's thread both keep and drop plans.
        with self._upkeep_lock:
            self._consolidation_plans[plan.plan_id] = plan
            while len(self._consolidation_plans) > 20:
                self._consolidation_plans.pop(next(iter(self._consolidation_plans)))

    def _drop_consolidation_plan(self, plan_id: str) -> None:
        with self._upkeep_lock:
            self._consolidation_plans.pop(plan_id, None)

    def plan_memory_consolidation(
        self,
        memory_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        thread_ids: Optional[Sequence[str]] = None,
        since: Optional[float] = None,
        knowledge_base: bool = False,
    ) -> Any:
        """Dry-run consolidation of one memory and user; nothing changes.

        Merges duplicate entities, suppresses duplicate summaries (and, with
        ``knowledge_base=True``, duplicate knowledge-base chunks), and, on the
        background model, retires facts stored twice or contradicted by a
        newer one and finds facts the user stated in ``thread_ids`` that were
        never stored. Without ``thread_ids`` it reads the threads this agent
        served since the last pass. ``user_id=None`` is the anonymous scope.
        """
        memory = MemAgent._host_memory_id(self, memory_id)
        if not memory:
            raise ValueError("memory_id is required for memory consolidation")
        if thread_ids is None:
            with self._upkeep_lock:
                state = self._consolidation_state.get((memory, user_id)) or {}
                thread_ids = sorted(state.get("threads") or ())
                since = since if since is not None else state.get("since")
        plan = self._consolidator().plan(
            memory_id=memory,
            user_id=user_id,
            thread_ids=list(thread_ids),
            since=since,
            knowledge_base=knowledge_base,
            # Facts kept per thread are not this pass's to merge or add to.
            entities=self.retrieval_policy.entity_scope == "memory",
        )
        self._keep_consolidation_plan(plan)
        return plan

    def apply_memory_consolidation(
        self, plan: Any, approved_by: str, reason: Optional[str] = None
    ) -> Any:
        """Make a consolidation plan's changes (a plan, its dict, or its id).

        Nothing is deleted; :meth:`restore_memory_consolidation` undoes it.
        """
        from ..learning.consolidation import ConsolidationPlan

        stored_run = None
        if isinstance(plan, str):
            if plan in self._consolidation_plans:
                plan = self._consolidation_plans[plan]
            else:
                # Not made in this process: a refine cycle may have stored it.
                found, stored_run = self._stored_consolidation_plan(plan)
                if found is None:
                    raise KeyError(f"Consolidation plan not found: {plan}")
                plan = found
        elif isinstance(plan, dict):
            plan = ConsolidationPlan.from_dict(plan)
        result = self._consolidator().apply(
            plan, approved_by=approved_by, reason=reason
        )
        self._drop_consolidation_plan(plan.plan_id)
        try:
            from ..learning.refine import RefineCycle

            cycle = RefineCycle(self)
            if stored_run is None:
                stored_run = next(
                    (
                        item["run_id"]
                        for item in cycle.pending_plans()
                        if str(item.get("plan_id")) == str(plan.plan_id)
                    ),
                    None,
                )
            if stored_run:
                cycle.resolve_pending(stored_run, plan.plan_id)
        except Exception as exc:
            logger.debug("Refine run pending list not updated: %s", exc)
        return result

    def restore_memory_consolidation(
        self,
        plan_id: str,
        *,
        approved_by: str,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, int]:
        """Undo an applied consolidation plan in one memory and user."""
        memory = MemAgent._host_memory_id(self, memory_id)
        if not memory:
            raise ValueError("memory_id is required")
        return self._consolidator().restore(
            plan_id, memory_id=memory, user_id=user_id, approved_by=approved_by
        )

    def pending_memory_consolidations(self) -> List[Any]:
        """Plans made in this process that are waiting to be applied."""
        return list(self._consolidation_plans.values())

    def _note_turn_for_consolidation(
        self, memory_id: Optional[str], user_id: Optional[str], thread_id: Optional[str]
    ) -> None:
        """Count the turn and schedule a pass when one is due."""
        config = self.memory_consolidation
        if (
            not (config.enabled or config.refine_cycle)
            or self.memory_provider is None
            or not memory_id
        ):
            return
        policy = self._active_retrieval_policy()
        if policy.is_sealed:
            # A sealed conversation is never mined into shared memory.
            return
        now = time.time()
        key = (memory_id, user_id)
        with self._upkeep_lock:
            # ``since`` is when the last pass started (None before the first):
            # a pass reads the messages written after it.
            state = self._consolidation_state.setdefault(
                key, {"turns": 0, "since": None, "started": now, "threads": set()}
            )
            state["turns"] += 1
            if thread_id and policy.entity_scope == "memory":
                state["threads"].add(str(thread_id))
            due = state["turns"] >= config.every_n_turns or (
                config.every_hours > 0
                and now - state["started"] >= config.every_hours * 3600
            )
            # With refine_cycle on the turn is only counted: the cycle reads the
            # threads gathered here and runs the pass in its own order.
            if not due or config.refine_cycle or not config.enabled:
                return
            threads, since = sorted(state["threads"]), state["since"]
            state.update(turns=0, since=now, started=now, threads=set())

        def _consolidate() -> None:
            from ..learning.consolidation import AUTOMATIC_APPROVER

            plan = self.plan_memory_consolidation(
                memory_id, user_id=user_id, thread_ids=threads, since=since
            )
            if not plan.ops:
                logger.info("Memory consolidation of %s: nothing to change", memory_id)
                self._drop_consolidation_plan(plan.plan_id)
                return
            if not self.memory_consolidation.auto_apply:
                logger.info(
                    "Memory consolidation plan %s for %s is waiting for review: %s",
                    plan.plan_id,
                    memory_id,
                    plan.counts,
                )
                return
            result = self.apply_memory_consolidation(
                plan, approved_by=AUTOMATIC_APPROVER
            )
            logger.info(
                "Memory consolidation %s of %s applied %s%s",
                plan.plan_id,
                memory_id,
                result.applied,
                f" with {len(result.errors)} errors" if result.errors else "",
            )

        if not self._submit_upkeep(
            ("consolidation", memory_id, user_id),
            _consolidate,
            label="memory consolidation",
        ):
            # A pass is still running: keep what it has not seen for the next.
            with self._upkeep_lock:
                state = self._consolidation_state[key]
                state["threads"].update(threads)
                state["since"] = since

    # ------------------------------------------------------------------
    # Persona learning (docs/guides/persona-learning.md)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Prospection loop: background simulation and anticipation
    # ------------------------------------------------------------------

    @property
    def proactive(self) -> Any:
        """Backwards-compatible alias for :attr:`prospection`."""
        return self.prospection

    @proactive.setter
    def proactive(self, value: Any) -> None:
        from ..prospection.policy import ProspectionPolicy

        self.prospection = ProspectionPolicy.from_value(value)

    def with_prospection(self, level: Any = True, **settings: Any):
        """Configure the agent's prospection loop; see :class:`~memorizz.prospection.ProspectionPolicy`.

        ``level`` is ``True`` or ``"low"`` (propose only), ``"medium"`` (also
        auto-run Tier 0 read-only preparation), ``"high"`` (Tier 0/1 reversible
        actions; Tier 2 always waits for user confirmation), ``"ultra"`` (high
        plus habit prediction), or ``False`` to disable. ``settings`` are any
        other :class:`ProspectionPolicy` fields (``tick_mode``, ``shadow``,
        ``token_budget_per_day``, ``scan``, ``scan_tools``, etc.). Returns the agent.
        """
        from ..prospection.policy import ProspectionPolicy

        policy = ProspectionPolicy.from_value(level)
        if settings:
            policy = policy.with_settings(**settings)
        self.prospection = policy
        if not policy.enabled and self._prospection_engine is not None:
            self._prospection_engine.stop()
        return self

    def with_proactive(self, level: Any = True, **settings: Any):
        """Backwards-compatible alias for :meth:`with_prospection`."""
        return self.with_prospection(level, **settings)

    @property
    def prospection_engine(self) -> Any:
        """The :class:`~memorizz.prospection.ProspectionEngine` of this agent."""
        if self._prospection_engine is None:
            from ..prospection.engine import ProspectionEngine

            self._prospection_engine = ProspectionEngine(self)
        return self._prospection_engine

    @property
    def proactive_engine(self) -> Any:
        """Backwards-compatible alias for :attr:`prospection_engine`."""
        return self.prospection_engine

    def prospect(
        self,
        activity: Any = None,
        *,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        trigger: str = "event",
        force: bool = False,
    ) -> List[Any]:
        """Run one prospection pass and return the resulting :class:`~memorizz.prospection.Prospect` list."""
        return self.prospection_engine.prospect(
            activity,
            memory_id=memory_id,
            thread_id=thread_id,
            user_id=user_id,
            trigger=trigger,
            force=force,
        )

    def suggest(
        self,
        activity: Any = None,
        *,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        trigger: str = "view",
        force: bool = False,
    ) -> List[Any]:
        """Backwards-compatible alias for :meth:`prospect`."""
        return self.prospect(
            activity,
            memory_id=memory_id,
            thread_id=thread_id,
            user_id=user_id,
            trigger=trigger,
            force=force,
        )

    def prospects(
        self,
        *,
        status: Optional[str] = None,
        memory_id: Optional[str] = None,
        include_expired: bool = True,
        limit: int = 20,
        user_id: Optional[str] = None,
    ) -> List[Any]:
        """List stored prospects for this agent, newest first."""
        return self.prospection_engine.list(
            status=status,
            memory_id=memory_id,
            include_expired=include_expired,
            limit=limit,
            user_id=user_id,
        )

    def suggestions(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 20,
        user_id: Optional[str] = None,
    ) -> List[Any]:
        """Backwards-compatible alias for :meth:`prospects`."""
        return self.prospects(status=status, limit=limit, user_id=user_id)

    def accept_prospect(
        self,
        prospect_id: str,
        *,
        run: bool = True,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Any:
        """Accept a prospect; with ``run=True`` the agent carries it out."""
        return self.prospection_engine.accept(
            prospect_id,
            run=run,
            user_id=user_id,
            memory_id=memory_id,
            thread_id=thread_id,
        )

    def accept_suggestion(
        self,
        suggestion_id: str,
        *,
        run: bool = True,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Any:
        """Backwards-compatible alias for :meth:`accept_prospect`."""
        return self.accept_prospect(
            suggestion_id,
            run=run,
            user_id=user_id,
            memory_id=memory_id,
            thread_id=thread_id,
        )

    def dismiss_prospect(self, prospect_id: str, user_id: Optional[str] = None) -> Any:
        """Reject a prospect so it is not proposed again."""
        return self.prospection_engine.dismiss(prospect_id, user_id=user_id)

    def dismiss_suggestion(
        self, suggestion_id: str, user_id: Optional[str] = None
    ) -> Any:
        """Backwards-compatible alias for :meth:`dismiss_prospect`."""
        return self.dismiss_prospect(suggestion_id, user_id=user_id)

    def defer_prospect(
        self,
        prospect_id: str,
        *,
        hours: Optional[int] = None,
        user_id: Optional[str] = None,
    ) -> Any:
        """Defer a prospect for later, optionally extending its expiry."""
        return self.prospection_engine.defer(prospect_id, hours=hours, user_id=user_id)

    def record_prospect_outcome(
        self,
        prospect_id: str,
        outcome: str,
        *,
        user_id: Optional[str] = None,
    ) -> Any:
        """Record ``useful``, ``not_useful``, or ``situation_did_not_occur`` on a prospect."""
        return self.prospection_engine.record_outcome(
            prospect_id, outcome, user_id=user_id
        )

    def snooze_prospection(
        self, seconds: Optional[int] = None, user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Pause prospection passes for ``seconds`` (0 wakes immediately)."""
        return self.prospection_engine.snooze(seconds, user_id=user_id)

    def snooze_suggestions(
        self, seconds: Optional[int] = None, user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Backwards-compatible alias for :meth:`snooze_prospection`."""
        return self.snooze_prospection(seconds, user_id=user_id)

    def on_prospect(self, callback: Callable[[Any], None]) -> Callable[[], None]:
        """Call ``callback`` whenever a prospect is created or updated."""
        return self.prospection_engine.on_prospect(callback)

    def on_suggestion(self, callback: Callable[[Any], None]) -> Callable[[], None]:
        """Backwards-compatible alias for :meth:`on_prospect`."""
        return self.on_prospect(callback)

    def prospection_status(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Prospection settings, token budget usage, cooldown, snooze, and worker state."""
        return self.prospection_engine.status(user_id)

    def proactive_status(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Backwards-compatible alias for :meth:`prospection_status`."""
        return self.prospection_status(user_id)

    def prospection_metrics(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Outcome trace metrics, acceptance/usefulness rates, and adapted seed weights."""
        return self.prospection_engine.metrics(user_id)

    def prospection_tick(
        self,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Run one scheduled prospection tick."""
        return self.prospection_engine.tick(
            memory_id=memory_id, user_id=user_id, force=force
        )

    def proactive_tick(
        self,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Backwards-compatible alias for :meth:`prospection_tick`."""
        return self.prospection_tick(memory_id=memory_id, user_id=user_id, force=force)

    def start_prospection(
        self,
        *,
        interval: Optional[float] = None,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        """Start the background prospection worker (``clock`` or ``async`` mode)."""
        self.prospection_engine.start(
            interval=interval, memory_id=memory_id, user_id=user_id
        )

    def start_proactive(
        self,
        *,
        interval: Optional[float] = None,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        """Backwards-compatible alias for :meth:`start_prospection`."""
        self.start_prospection(interval=interval, memory_id=memory_id, user_id=user_id)

    def stop_prospection(self) -> None:
        """Stop any background prospection worker started on this agent."""
        if self._prospection_engine is not None:
            self._prospection_engine.stop()

    def stop_proactive(self) -> None:
        """Backwards-compatible alias for :meth:`stop_prospection`."""
        self.stop_prospection()

    def note_prospection_event(
        self,
        trigger: str,
        *,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        synchronous: bool = False,
    ) -> bool:
        """Trigger an event-driven prospection pass (e.g. ``session_end``, ``turn_end``)."""
        if not getattr(getattr(self, "prospection", None), "enabled", False):
            return False
        return self.prospection_engine.note_event(
            trigger,
            memory_id=memory_id,
            thread_id=thread_id,
            user_id=user_id,
            synchronous=synchronous,
        )

    def _note_turn_for_prospection(
        self,
        memory_id: Optional[str],
        user_id: Optional[str],
        thread_id: Optional[str],
    ) -> None:
        self._note_prospection_event(
            "turn_end",
            memory_id=memory_id,
            user_id=user_id,
            thread_id=thread_id,
        )

    def _note_prospection_event(
        self,
        trigger: str,
        *,
        memory_id: Optional[str],
        user_id: Optional[str],
        thread_id: Optional[str],
    ) -> None:
        policy = getattr(self, "prospection", None)
        if policy is None or not getattr(policy, "enabled", False):
            return
        try:
            self.prospection_engine.note_event(
                trigger,
                memory_id=memory_id,
                thread_id=thread_id,
                user_id=user_id,
            )
        except Exception:
            logger.debug("Prospection event hook %s skipped", trigger, exc_info=True)

    def with_persona_learning(self, enabled: bool = True, **settings: Any):
        """Grow the persona from conversations and memories, off the turn.

        Settings are those of :class:`PersonaLearningConfig`: ``every_n_turns``
        (20), ``every_hours`` (24), ``auto_apply`` (True), ``min_conversations``
        (3), ``max_threads`` and ``max_messages_per_thread``; ``across_users``
        (False) with ``min_users`` (2) to learn from several people; and
        ``standing_rules`` (False) with ``min_corrections`` (2) and
        ``rule_owners`` to have corrections proposed as rules a named owner
        approves. Reviews run on the background model. Returns the agent, for
        chaining.
        """
        from ..learning.persona_learning import PersonaLearningConfig

        self.persona_learning = PersonaLearningConfig.from_value(
            {**self.persona_learning.to_dict(), **settings, "enabled": enabled}
        )
        return self

    def _persona_learner(self) -> Any:
        from ..learning.persona_learning import PersonaLearner

        return PersonaLearner(
            self.memory_provider,
            self.agent_id,
            model=self.background_model,
            config=self.persona_learning,
            multi_tenant=self.multi_tenant,
            # Facts kept per thread are not shared across conversations.
            entities=self.retrieval_policy.entity_scope == "memory",
        )

    def _catch_up_persona(self) -> None:
        """Take a persona change made elsewhere, so a new one builds on it."""
        from .persistence import newer_stored_persona

        try:
            record = self.memory_provider.retrieve_memagent(self.agent_id)
        except Exception:
            return
        newer = newer_stored_persona(self, record)
        if newer is not None:
            self.persona_manager.adopt_stored(newer)

    def _use_stored_persona(self, persona: Any) -> None:
        """Serve the persona a background change wrote from the next turn on."""
        if self.persona_manager is not None:
            self.persona_manager.set_persona(persona, self.agent_id, save=False)

    def review_persona(
        self,
        memory_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        force: bool = False,
        dry_run: bool = False,
    ) -> Any:
        """Review recent conversations for a lasting pattern, now.

        Returns a :class:`PersonaReview`. The persona doesn't change: a
        proposal waits for :meth:`apply_persona_proposal` or
        :meth:`dismiss_persona_proposal`, on the stored agent, so it survives a
        restart. ``force`` reviews even with nothing new since the last one.
        ``dry_run`` returns the review and stores nothing.
        """
        memory = MemAgent._host_memory_id(self, memory_id)
        if not memory:
            raise ValueError("memory_id is required for a persona review")
        return self._persona_learner().review(
            memory, user_id, force=force, record_result=not dry_run
        )

    def apply_persona_proposal(self, approved_by: str, proposal: Any = None) -> Any:
        """Apply the waiting persona change. Undo it with :meth:`undo_persona_change`."""
        persona, result = self._persona_learner().apply(approved_by, proposal)
        self._use_stored_persona(persona)
        return result

    def dismiss_persona_proposal(self, approved_by: str) -> None:
        """Turn down the waiting persona change; it won't be proposed again."""
        self._persona_learner().dismiss(approved_by)

    def undo_persona_change(
        self, approved_by: str, version: Optional[int] = None
    ) -> Any:
        """Undo the latest background persona change, or the one making ``version``."""
        persona, result = self._persona_learner().undo(approved_by, version)
        self._use_stored_persona(persona)
        return result

    def persona_learning_status(self) -> Dict[str, Any]:
        """Reviews so far, a change waiting for review, and past changes."""
        return self._persona_learner().status()

    # -- standing rules: learning proposes, a named owner decides -------------

    def persona_rule_proposals(self) -> List[Dict[str, Any]]:
        """Standing rules a review proposed that wait for their owner."""
        return self._persona_learner().rule_proposals()

    def apply_persona_rule(
        self,
        approved_by: str,
        proposal_id: Optional[str] = None,
        *,
        text: Optional[str] = None,
    ) -> Any:
        """Put a waiting standing rule in force, as its named owner.

        ``text`` is the owner's own wording. A rule is never applied without
        this call, whatever ``auto_apply`` says. Undo it with
        :meth:`undo_persona_rule`.
        """
        persona, result = self._persona_learner().apply_rule(
            approved_by, proposal_id, text=text
        )
        self._use_stored_persona(persona)
        return result

    def dismiss_persona_rule(
        self, approved_by: str, proposal_id: Optional[str] = None
    ) -> None:
        """Turn a waiting standing rule down; it won't be proposed again."""
        self._persona_learner().dismiss_rule(approved_by, proposal_id)

    def add_persona_standing_rule(
        self, rule: str, approved_by: str, reason: Optional[str] = None
    ) -> Any:
        """Add a standing rule by hand, as its named owner."""
        persona, result = self._persona_learner().add_rule(rule, approved_by, reason)
        self._use_stored_persona(persona)
        return result

    def remove_persona_standing_rule(self, rule: str, approved_by: str) -> Any:
        """Take one standing rule out of force, as its named owner."""
        persona, result = self._persona_learner().remove_rule(rule, approved_by)
        self._use_stored_persona(persona)
        return result

    def undo_persona_rule(self, approved_by: str, version: Optional[int] = None) -> Any:
        """Undo the latest standing-rule change, or the one making ``version``."""
        persona, result = self._persona_learner().undo_rule(approved_by, version)
        self._use_stored_persona(persona)
        return result

    def _note_turn_for_persona_learning(
        self, memory_id: Optional[str], user_id: Optional[str]
    ) -> None:
        """Count the turn and schedule a persona review when one is due."""
        config = self.persona_learning
        manager = self.persona_manager
        if (
            not config.enabled
            # The refine cycle runs the review in its own order.
            or self.memory_consolidation.refine_cycle
            # A shared agent learns only when told to read across its users.
            or (self.multi_tenant and not config.across_users)
            or self.memory_provider is None
            or not memory_id
            or manager is None
            or manager.has_snapshot
            or manager.configuration_persona is None
            or self._active_retrieval_policy().is_sealed
        ):
            return
        key = (memory_id, user_id)
        schedule = self._upkeep().persona_learning
        with self._upkeep_lock:
            state = schedule.get(key)
        if state is None:
            # The clock survives a restart, or short sessions would never
            # reach a review. Turns don't, so the hours are what count there.
            started = self._last_persona_review()
            with self._upkeep_lock:
                state = schedule.setdefault(key, {"turns": 0, "started": started})
        now = time.time()
        with self._upkeep_lock:
            state["turns"] += 1
            due = state["turns"] >= config.every_n_turns or (
                config.every_hours > 0
                and now - state["started"] >= config.every_hours * 3600
            )
            if not due:
                return
            state.update(turns=0, started=now)

        def _review() -> None:
            from ..learning.persona_learning import AUTOMATIC_APPROVER

            review = self.review_persona(memory_id, user_id=user_id)
            logger.info(
                "Persona review of agent %s: %s (%s)",
                self.agent_id,
                review.outcome,
                review.code,
            )
            # A change left waiting (review mode was on, or a process died
            # before applying it) comes back here rather than blocking reviews.
            if review.proposal is None or not self.persona_learning.auto_apply:
                return
            result = self.apply_persona_proposal(AUTOMATIC_APPROVER, review.proposal)
            logger.info(
                "Persona of agent %s is now version %s",
                self.agent_id,
                result.get("version"),
            )

        # The persona is the agent's, so one review at a time across memories.
        self._submit_upkeep(("persona_learning",), _review, label="persona learning")

    def _last_persona_review(self) -> float:
        """Epoch seconds of the last review on record (0.0 for none yet)."""
        try:
            record = self.memory_provider.retrieve_memagent(self.agent_id)
        except Exception:
            return 0.0
        state = getattr(record, "persona_learning_state", None)
        last = state.get("last_review_at") if isinstance(state, dict) else None
        return float(last) if isinstance(last, (int, float)) else 0.0

    # -- memory routing ---------------------------------------------------------

    def with_memory_routing(
        self, router: Any = "auto", *, enabled: bool = True, **settings: Any
    ):
        """Route the agent's own memory writes to the store each belongs in.

        ``router`` is ``"auto"`` (a fine-tuned router if there is one, else
        OpenAI Decisions with an OpenAI key, else the background model),
        ``"openai_decisions"``, ``"llm"`` or ``"finetuned"``; settings are
        those of :class:`MemoryRoutingConfig` (``model``, ``run_id``,
        ``capture_turns``, ``min_confidence``). Returns the agent.
        """
        from .memory_routing import MemoryRoutingConfig

        # Entity capture is its own switch: routing on or off keeps it.
        capture = settings.pop("entity_capture", self.memory_routing.entity_capture)
        if router is False or not enabled:
            config = MemoryRoutingConfig(entity_capture=capture)
        else:
            base = MemoryRoutingConfig.from_value(
                True if router in (None, True) else router
            )
            config = MemoryRoutingConfig.from_value(
                {
                    **base.to_dict(),
                    **settings,
                    "enabled": True,
                    "entity_capture": capture,
                }
            )
        self.memory_routing = config
        self._sync_memory_write_tools()
        return self

    def with_reranker(self, reranker: Any):
        """Rerank what the agent recalls and what knowledge_base_lookup
        returns: ``"voyage"``, ``"cohere"``, ``"openai_decisions"``,
        ``"huggingface"`` (optionally with a model, as in
        ``"huggingface:cross-encoder/ms-marco-MiniLM-L6-v2"``),
        ``"finetuned:<run id>"``, ``"off"``, your own reranker (a function
        ``(query, texts) -> scores`` or a ``CrossEncoder``), or None to follow
        the store. Returns the agent."""
        from ..reranking import RerankerConfig

        self.reranker = RerankerConfig.from_value(reranker)
        return self

    def with_memory_manager(self, memory_manager: Any):
        """The memory manager: a small model that reads each turn and writes
        the memory operations (store, change, forget, ask) in place of the
        background model's fact extraction, and proposes the merges of a
        consolidation pass. ``"finetuned:<run id>"`` (or ``"finetuned"`` for
        the one in use on the Fine-tuning page), a model folder, a MemoRizz
        LLM provider, your own ``(system, prompt) -> str``, or None to turn
        it off. A reply that cannot be used falls back to the background
        model. ``MemoryRoutingConfig(manager=False)`` or
        ``ConsolidationConfig(manager=False)`` keeps one of the two paths on
        the background model. See :mod:`memorizz.memory_manager`. Returns
        the agent."""
        from ..memory_manager import MemoryManagerConfig

        self.manager_model = MemoryManagerConfig.from_value(memory_manager)
        self._manager_problems = {}
        self._sync_memory_write_tools()
        return self

    def _turns_are_managed(self) -> bool:
        """Whether a memory manager reads this agent's turns (by its
        settings: the model is not loaded to answer)."""
        routing = getattr(self, "memory_routing", None)
        setting = getattr(routing, "manager", None)
        return bool(
            setting is not False
            and (
                getattr(self, "manager_model", None) is not None or setting is not None
            )
            and getattr(self, "memory_provider", None) is not None
        )

    def _sync_memory_write_tools(self) -> None:
        """Offer or withdraw the chat model's own memory write tools
        (``entity_memory_upsert`` and ``remember``) to match the settings."""
        self._sync_entity_write_tool()
        self._register_memory_routing_tools()

    def _manager_for(self, path: str) -> Any:
        """The :class:`~memorizz.memory_manager.MemoryManager` for ``"turns"``
        or ``"consolidation"``, or None when that path has none (or it cannot
        run on this machine: said once, then the background model is used)."""
        from ..memory_manager import manager_for, resolve

        setting = (
            getattr(self.memory_routing, "manager", None)
            if path == "turns"
            else getattr(self.memory_consolidation, "manager", None)
        )
        try:
            config = resolve(setting, getattr(self, "manager_model", None))
            if config is None:
                return None
            manager = manager_for(config, self.memory_provider)
            problem = manager.problem
        except Exception as exc:
            manager, problem = None, f"{type(exc).__name__}: {exc}"
        if problem:
            problems = self.__dict__.setdefault("_manager_problems", {})
            if problems.get(path) != problem:
                problems[path] = problem
                logger.warning(
                    "The memory manager is not available (%s); the background "
                    "model is used instead",
                    problem,
                )
            return None
        return manager

    def memory_questions(self, status: Optional[str] = "open") -> List[Dict[str, Any]]:
        """Questions the memory manager queued for the user (ASK_USER): a
        message disagreed with a stored memory without saying anything had
        changed. Newest first; ``status=None`` lists answered ones too."""
        if self.memory_provider is None:
            return []
        from .managed_memory import ManagedMemory

        return ManagedMemory(self).questions(status)

    def answer_memory_question(
        self, question_id: str, content: Optional[str] = None, *, by: str = ""
    ) -> Dict[str, Any]:
        """Close a question from :meth:`memory_questions`. With ``content``
        (for example ``"Lives in Glasgow (previously Leeds)"``) the memory it
        was about is replaced, its old value kept in its history; with none
        the memory stays as it is."""
        from .managed_memory import ManagedMemory

        return ManagedMemory(self).answer(question_id, content, by=by)

    def with_decision_model(self, decision_model: Any):
        """The decision model that features switched on with ``True`` ask:
        ``"d1"`` (on this machine), ``"liquid"``, ``"jev"``,
        ``"openai_decisions"``, ``"finetuned:<run id>"``, ``"llm"`` (the
        background model), ``"auto"``, your own function, or None. See
        :mod:`memorizz.decision_models`. Returns the agent."""
        from ..decision_models import DecisionModelConfig

        self.decision_model = DecisionModelConfig.from_value(decision_model)
        self._deciders = {}
        return self

    def _decider(self, value: Any, feature: str) -> Any:
        """The :class:`~memorizz.decision_models.Decider` a feature's switch
        names (``True``: the agent's decision model), or None when it is off
        or no model can answer (logged once per feature)."""
        from ..decision_models import Decider, ObservedDecider, resolve

        if isinstance(value, ObservedDecider):
            return value
        if isinstance(value, Decider):
            return ObservedDecider(value, feature, self._record_decision)
        try:
            config = resolve(value, getattr(self, "decision_model", None))
        except (TypeError, ValueError) as exc:
            self._decision_unavailable(feature, exc)
            return None
        if config is None:
            return None
        cache = self.__dict__.setdefault("_deciders", {})
        key = (config, id(config.function))
        found = cache.get(key)
        if found is not None:
            return ObservedDecider(found, feature, self._record_decision)
        from ..learning.consolidation import text_generator

        model = self.background_model
        if model is None and config.backend == "llm":
            model = self.model
        label = None
        try:
            settings = model.get_config() if model is not None else None
            if isinstance(settings, dict) and settings.get("model"):
                label = str(settings["model"])
        except Exception:
            pass
        try:
            found = Decider(
                config,
                provider=self.memory_provider,
                generate=text_generator(model),
                model_label=label,
            )
        except (TypeError, ValueError) as exc:
            self._decision_unavailable(feature, exc)
            return None
        cache[key] = found
        return ObservedDecider(found, feature, self._record_decision)

    def _record_decision(self, report: Dict[str, Any]) -> None:
        """One decision-model call (or rerank) as a trace event: what asked,
        which model answered, how long it took and what it said. Never the
        text that was read.

        In a turn it joins the turn's trace. Background memory upkeep runs
        after that trace is saved, so its decisions are written to the trace
        store under the same turn.

        A call that had to load its model first reports the load as its own
        event, placed before the decision, so a slow first use reads as a
        model load and not as a slow decision."""
        feature = str(report.get("feature") or "decision")
        feature = feature[4:] if feature.startswith("the ") else feature
        answers = [str(line)[:240] for line in report.get("answers") or [] if line]
        backend = str(report.get("backend") or "")[:40]
        attributes: Dict[str, Any] = {
            "decision_feature": feature[:80],
            "decision_model": str(report.get("model") or "")[:160],
            "decision_backend": backend,
            "decision_count": int(report.get("count") or 0),
        }
        if len(answers) == 1:
            attributes["decision_answer"] = answers[0]
        # What became of each thing the model proposed (a memory manager's
        # operations), a line each.
        # A line the trace store would refuse is left out, so the step itself
        # is still recorded.
        from ..observability.privacy import validate_opaque

        details: List[str] = []
        for line in report.get("details") or []:
            try:
                details.append(validate_opaque(str(line)[:240]))
            except ValueError:
                continue
        if details:
            attributes["decision_details"] = details[:12]
        for load in report.get("loads") or []:
            self._record_decision_event(
                kind="model_load",
                operation="model.load",
                title=f"Model load · {str(load.get('model') or '')[:120]}",
                status="success",
                duration_ms=load.get("duration_ms"),
                started_at=load.get("started_at"),
                attributes={
                    "decision_feature": feature[:80],
                    "decision_model": str(load.get("model") or "")[:160],
                    "decision_backend": backend,
                },
                answers=[],
            )
        self._record_decision_event(
            kind="model_decision",
            operation="decision." + feature.replace(" ", "_"),
            title=f"Decision · {feature}",
            status=str(report.get("status") or "success"),
            duration_ms=report.get("duration_ms"),
            # Reported when the call ends; the row is placed where it began.
            started_at=report.get("started_at"),
            attributes=attributes,
            answers=answers,
        )

    def _record_decision_event(
        self,
        *,
        kind: str,
        operation: str,
        title: str,
        status: str,
        duration_ms: Any,
        started_at: Any,
        attributes: Dict[str, Any],
        answers: List[str],
    ) -> None:
        if self._in_upkeep:
            if not self._current_root_trace_id or self.memory_provider is None:
                return
            try:
                from ..observability import ObservabilityRecorder

                identity = {
                    key: value
                    for key, value in self._trace_identity_payload().items()
                    if value is not None and key not in ("timestamp", "schema_version")
                }
                stored = {**attributes, "decision_background": True}
                if kind == "model_decision":
                    stored["decision_answers"] = answers
                ObservabilityRecorder(self.memory_provider, identity).record_event(
                    operation,
                    kind=kind,
                    status=status,
                    duration_ms=duration_ms,
                    timestamp=started_at,
                    attributes=stored,
                )
            except Exception as exc:
                logger.debug("A background decision was not traced: %s", exc)
            return
        span_id = f"decision:{uuid.uuid4()}"
        event_time: Dict[str, Any] = {}
        if isinstance(started_at, datetime):
            event_time["timestamp"] = (
                started_at.astimezone(timezone.utc)
                .replace(tzinfo=None)
                .isoformat(timespec="milliseconds")
                + "Z"
            )
        content = (
            {**attributes, "answers": answers}
            if kind == "model_decision"
            else attributes
        )
        self._emit_stream_event(
            "trace",
            {
                **event_time,
                "trace_kind": kind,
                "title": title,
                "trace_id": span_id,
                "span_id": span_id,
                "parent_span_id": self._current_parent_span_id
                or self._current_root_trace_id,
                "status": status,
                "duration_ms": duration_ms,
                "content": json.dumps(
                    content,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                **attributes,
            },
        )

    def _recall_reranker(self, query: str) -> Any:
        """This agent's reranker bound to ``query`` (``texts -> scores``), or
        None without one. Each use is traced like a decision."""
        rerank = _memory_reranker(
            query,
            agent_id=getattr(self, "agent_id", None),
            provider=getattr(self, "memory_provider", None),
            config=getattr(self, "reranker", None),
        )
        if rerank is None:
            return None
        config = getattr(self, "reranker", None)
        label = getattr(config, "label", None) or "the store's reranker"
        backend = getattr(config, "provider", None) or "store"

        from ..decision_models import model_loads

        def observed(texts: List[str]) -> List[float]:
            started_at = datetime.now(timezone.utc)
            started = time.perf_counter()
            status = "error"
            loads: List[Dict[str, Any]] = []
            try:
                with model_loads() as loads:
                    scores = rerank(texts)
                status = "success"
                return scores
            finally:
                total_ms = (time.perf_counter() - started) * 1000
                load_ms = min(total_ms, sum(row["duration_ms"] for row in loads))
                try:
                    self._record_decision(
                        {
                            "feature": "reranking",
                            "model": label,
                            "backend": backend,
                            "count": len(texts),
                            "started_at": started_at + timedelta(milliseconds=load_ms),
                            "duration_ms": round(total_ms - load_ms, 3),
                            "loads": list(loads),
                            "status": status,
                            "answers": [f"{len(texts)} passages scored"],
                        }
                    )
                except Exception as exc:
                    logger.debug("A rerank could not be traced: %s", exc)

        return observed

    def _read_routes(self, query: Any, policy: Any) -> Optional[Dict[str, float]]:
        """P(needed) for episodic, semantic and procedural memory, from the
        policy's read router; None (search everything) when routing is off
        or the model gave no answer."""
        setting = getattr(policy, "read_routing", None)
        text = str(query or "").strip()
        if setting is None or not text:
            return None
        decider = self._decider(setting, "read routing")
        if decider is None:
            return None
        from ..decision_models import READ_ROUTES, probability_yes

        try:
            answers = decider.decide(text[:4000], READ_ROUTES)
        except Exception as exc:
            logger.warning("Read routing failed; searching every store: %s", exc)
            return None
        routes: Dict[str, float] = {}
        for kind in READ_ROUTES:
            value = probability_yes(answers.get(kind))
            if value is None:
                return None
            routes[kind] = value
        return routes

    def _wire_cache_verifier(self) -> None:
        """Give the semantic cache the agent's decision model for its
        verifier (the background model and fine-tuned models need the
        agent)."""
        cache = getattr(getattr(self, "cache_manager", None), "cache_instance", None)
        if (
            cache is None
            or getattr(cache.config, "verifier", None) is None
            or getattr(cache, "verify", None) is not None
        ):
            return
        cache.verify = self._verify_cached_answer

    def _verify_cached_answer(self, query: str, entry: Any) -> Optional[float]:
        from ..decision_models import CACHE_SERVES, cache_state

        cache = self.cache_manager.cache_instance
        decider = self._decider(cache.config.verifier, "the semantic cache verifier")
        if decider is None:
            return None
        return decider.yes(
            cache_state(query, str(getattr(entry, "response", "") or "")[:4000]),
            CACHE_SERVES,
        )

    def _tool_selector(self) -> Optional[Callable[..., Any]]:
        """The tool router's selector while ``ContextPolicy.tool_selection``
        is on: a decision model picks the tool a request needs, or none."""
        policy = getattr(self, "context_policy", None)
        if policy is None or policy.tool_selection is None:
            return None
        return self._select_tools

    def _select_tools(
        self, query: str, options: Dict[str, str]
    ) -> Optional[Dict[str, float]]:
        from ..decision_models import option_probabilities, tool_question

        decider = self._decider(self.context_policy.tool_selection, "tool selection")
        if decider is None:
            return None
        answer = decider.decide(query, {"tool": tool_question(options)})["tool"]
        return option_probabilities(answer)

    def _decision_unavailable(self, feature: str, exc: BaseException) -> None:
        warned = self.__dict__.setdefault("_decision_warnings", set())
        if feature not in warned:
            warned.add(feature)
            logger.warning(
                "The decision model for %s is unavailable, so it is skipped: %s",
                feature,
                exc,
            )

    def _register_memory_routing_tools(self) -> None:
        """The ``remember`` tool, while memory routing is on and no memory
        manager reads the turns (the manager is then the one writer)."""
        if not self.tool_manager or not self.memory_provider:
            return
        registered = "remember" in (self.tool_manager.list_tools() or [])
        if not self.memory_routing.enabled or self._turns_are_managed():
            if registered:
                self.tool_manager.remove_tool("remember")
            return
        if registered:
            return

        @governed_tool(
            deterministic=False,
            side_effects=True,
            requires_approval=False,
            domains=("memory",),
        )
        def remember(text: str) -> Dict[str, Any]:
            """Save something worth keeping beyond this conversation.

            Use it for facts you found or worked out (from a tool, a document
            or a calculation) that the user will want later. What the user
            tells you is saved automatically; do not repeat it here. The
            memory is filed where it belongs: the knowledge base, the facts
            about a person or thing, or working notes.

            Parameters:
                text: the memory, as one self-contained statement.
            """
            if self._memory_capture_override is False:
                raise ValueError(_NO_CAPTURE_REFUSAL)
            return self.remember(
                text,
                memory_id=self._current_memory_id or self._default_memory_id(),
                user_id=self._current_user_id,
                source="tool",
            )

        remember.__name__ = "remember"
        self.tool_manager.add_tool(remember)

    def _route_memory(
        self, text: str, memory_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        from ..learning.consolidation import text_generator
        from .memory_routing import route

        model = self.background_model
        label = "background"
        try:
            config = model.get_config() if model is not None else None
            if isinstance(config, dict) and config.get("model"):
                label = str(config["model"])
        except Exception:
            pass
        return route(
            text,
            self.memory_routing,
            provider=self.memory_provider,
            agent_id=self.agent_id,
            memory_id=memory_id,
            generate=text_generator(model),
            model_label=label,
        )

    def remember(
        self,
        text: str,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        source: str = "api",
    ) -> Dict[str, Any]:
        """Keep ``text``, filed in the store the memory router picks.

        A durable fact or policy goes to the knowledge base, facts about the
        user or a named person or thing to entity memory, working notes to
        short-term memory; nothing is kept when the router judges it not
        worth keeping. When the router is unsure or names a store the agent
        does not file directly, the text goes to the knowledge base. Uses the
        agent's router (``memory_routing``), or the automatic one when routing
        is off. Returns a receipt: ``stored``, ``memory_type``, the ids
        written and the router's answer with its ``reason``.
        """
        from .memory_routing import MemoryRoutingConfig, clean_text

        if self.memory_routing.enabled:
            config = self.memory_routing
        else:
            config = MemoryRoutingConfig(enabled=True, capture_turns=False)
        memory_id = MemAgent._host_memory_id(self, memory_id)
        if memory_id is None:
            memory_id = self._create_memory_id()
        # The same reading a message gets in a turn: the extraction gate
        # sends a stated procedure straight to procedure filing. Its "worth
        # keeping" score is not applied here; the caller asked to keep this.
        gate = self._extraction_gate(clean_text(text)) if clean_text(text) else None
        return self._file_routed(
            text,
            config=config,
            memory_id=memory_id,
            user_id=user_id,
            thread_id=thread_id or self._current_thread_id,
            entity_memory_id=self._entity_memory_id(memory_id),
            sealed=self._active_retrieval_policy().is_sealed,
            fallback="knowledge_base",
            source=source,
            gate=gate,
        )

    def add_knowledge(
        self,
        source: Union[str, "os.PathLike[str]"],
        *,
        namespace: Optional[str] = None,
        user_id: Optional[str] = None,
        chunking_strategy: Any = "fixed",
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        embeddings: str = "required",
    ) -> str:
        """Put a document in this agent's knowledge base and keep it there.

        ``source`` is the text itself, or a path to a file (a ``Path``, or a
        string naming a file that exists: PDFs, Markdown, text, CSV, JSON,
        HTML and code). It is chunked and embedded, attached to the agent
        and the agent saved, so ``knowledge_base_lookup`` and recall find it
        from the next turn on. Unlike ``remember``, no router decides where
        it goes. Knowledge-base recall is turned on for the agent if it was
        off. ``namespace`` defaults to the file name (``"notes"`` for
        text). ``embeddings`` is passed to the knowledge base as given
        (``"required"``: a chunk that cannot be embedded fails the call).
        Returns the ``knowledge_base_id``;
        ``KnowledgeBase.detach_from_agent`` takes it off again.
        """
        from ..long_term.semantic.knowledge_base import (
            DEFAULT_CHUNK_OVERLAP,
            DEFAULT_CHUNK_SIZE,
            KnowledgeBase,
        )

        if self.memory_provider is None:
            raise ValueError("Adding knowledge needs a memory provider")
        path: Optional[Path] = None
        if isinstance(source, os.PathLike):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"No file at {path}")
        elif isinstance(source, str):
            text = source.strip()
            if not text:
                raise ValueError("Give the text or a file to add")
            if "\n" not in text and len(text) < 1024:
                try:
                    candidate = Path(text).expanduser()
                    if candidate.is_file():
                        path = candidate
                except (OSError, ValueError):
                    pass
        else:
            raise TypeError("source must be text or a path to a file")

        knowledge = KnowledgeBase(self.memory_provider)
        options: Dict[str, Any] = {
            "chunking_strategy": chunking_strategy,
            "chunk_size": int(chunk_size) if chunk_size else DEFAULT_CHUNK_SIZE,
            "chunk_overlap": (
                int(chunk_overlap)
                if chunk_overlap is not None
                else DEFAULT_CHUNK_OVERLAP
            ),
            "user_id": user_id,
            "metadata": {
                **dict(metadata or {}),
                "agent_id": self.agent_id,
                "source": "add_knowledge",
            },
            "embeddings": embeddings,
        }
        if path is not None:
            knowledge_base_id = knowledge.ingest_file(path, namespace, **options)
        else:
            knowledge_base_id = knowledge.ingest_knowledge(
                source, namespace or "notes", **options
            )
        if not (knowledge.last_ingest or {}).get("chunks"):
            raise ValueError("That source has no text to add")
        changed = False
        attached = list(self.knowledge_base_ids or [])
        if knowledge_base_id not in attached:
            self.knowledge_base_ids = attached + [knowledge_base_id]
            changed = True
        recalled = self.active_memory_types
        if recalled is not None and MemoryType.KNOWLEDGE_BASE not in recalled:
            # Attached but not recalled, only knowledge_base_lookup would
            # reach it: turn knowledge-base recall on with it.
            recalled.append(MemoryType.KNOWLEDGE_BASE)
            changed = True
        if changed:
            self.save()
        return knowledge_base_id

    def _host_memory_id(
        self, memory_id: Optional[str], *, fallback: bool = True
    ) -> Optional[str]:
        """The memory a host-called method works on: the one named, else the
        call's current memory (and with ``fallback`` the agent's first).

        A multi-tenant agent requires the host to name it: outside a run, the
        current memory is whatever the previous request on this pooled server
        thread left behind, which may be another user's.
        """
        if memory_id:
            return memory_id
        if getattr(self, "multi_tenant", False):
            raise ValueError(_MULTI_TENANT_MEMORY_REQUIRED)
        if fallback:
            return self._current_memory_id or MemAgent._default_memory_id(self)
        return self._current_memory_id

    def _default_memory_id(self) -> Optional[str]:
        """The memory a call without one falls back to: the agent's first
        memory, except on a multi-tenant agent, where that would be another
        user's and every call must name its own."""
        if getattr(self, "multi_tenant", False) or not self.memory_ids:
            return None
        return self.memory_ids[0]

    def _create_memory_id(self) -> str:
        if getattr(self, "multi_tenant", False):
            raise ValueError(_MULTI_TENANT_MEMORY_REQUIRED)
        memory_id = str(uuid.uuid4())
        self.memory_ids = [*(self.memory_ids or []), memory_id]
        return memory_id

    def _file_routed(
        self,
        text: str,
        *,
        config: Any,
        memory_id: str,
        user_id: Optional[str],
        thread_id: Optional[str],
        entity_memory_id: Optional[str],
        sealed: bool,
        fallback: Optional[str],
        source: str,
        skip: Iterable[Dict[str, Any]] = (),
        gate: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Route ``text`` and write it to the store it belongs in. ``skip``
        holds the turn's own ``entity_memory_upsert`` calls, not redone.
        ``gate`` is the extraction gate's answer for a turn: a procedure goes
        straight to procedure filing, without the router."""
        from ..learning.consolidation import text_generator
        from ..long_term.semantic.entity_memory import EntityMemory
        from ..memory_history import memory_change_context
        from .memory_routing import (
            ENTITY_MEMORY,
            KNOWLEDGE_BASE,
            REMEMBERED_NAMESPACE,
            SHORT_TERM_MEMORY,
            clean_text,
            extract_memories_in_parts,
            file_entity_facts,
            place,
            without_tool_writes,
        )

        body = clean_text(text)
        if not body:
            return {"stored": False, "memory_type": None, "reason": "Nothing to keep."}
        if self.memory_provider is None:
            raise ValueError("Remembering needs a memory provider")
        allowed = []
        if self._entity_memory_enabled and entity_memory_id:
            allowed.append(ENTITY_MEMORY)
        if not sealed:
            # A sealed conversation keeps its words out of shared stores.
            allowed += [KNOWLEDGE_BASE, SHORT_TERM_MEMORY]
        if fallback not in allowed:
            fallback = None
        if gate and gate.get("kind") == "procedure":
            answer = {
                "memory_type": "skillbox",
                "confidence": float(gate.get("kind_confidence") or 0.0),
                "router": f"gate/{gate.get('model') or 'decision model'}",
            }
        else:
            try:
                answer = self._route_memory(body, memory_id)
            except Exception as exc:
                logger.warning("Memory routing failed: %s", exc)
                answer = None
        placement = place(answer, config, allowed=tuple(allowed), fallback=fallback)
        # A memory asked for by name (``remember``) that the router was unsure
        # of, or sent to a store the agent does not file, may still state a
        # procedure: the procedure reader is asked before it falls back to
        # the knowledge base, as a turn's message is.
        unsure = fallback is not None and not placement.get("applied")
        if unsure or (
            placement.get("routed_to") == "skillbox"
            and float(placement.get("confidence") or 0.0) >= config.min_confidence
        ):
            # A procedure: how the user wants a kind of task done.
            filed = self._file_stated_procedures(
                text,
                memory_id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
                entity_memory_id=entity_memory_id,
                sealed=sealed,
                source=source,
            )
            if filed:
                return {
                    "stored": True,
                    "memory_type": "procedure",
                    "memory_id": memory_id,
                    "procedures": filed,
                    **{
                        key: value
                        for key, value in placement.items()
                        if key not in {"memory_type", "reason", "next_step"}
                    },
                    "reason": f"Kept {len(filed)} procedure(s).",
                }
        target = placement.get("memory_type")
        receipt: Dict[str, Any] = {
            "stored": False,
            "memory_type": target,
            "memory_id": memory_id,
            **{key: value for key, value in placement.items() if key != "memory_type"},
        }
        if sealed and placement.get("routed_to") in {KNOWLEDGE_BASE, SHORT_TERM_MEMORY}:
            receipt[
                "reason"
            ] = "This conversation is sealed, so nothing from it goes to shared memory."
        if target is None:
            return receipt
        if target == ENTITY_MEMORY and not self.entity_policy.writes:
            from .entity_policy import READ_ONLY_REFUSAL

            receipt["reason"] = READ_ONLY_REFUSAL
            return receipt
        routing_meta = {
            key: placement[key]
            for key in ("routed_to", "confidence", "router", "run_id", "applied")
            if key in placement
        }
        with memory_change_context(
            actor=f"agent:{self.agent_id}",
            source=f"memory_routing:{source}",
            agent_id=self.agent_id,
            label=f"Remembered ({target})",
        ):
            if target == ENTITY_MEMORY:
                entities = EntityMemory(
                    self.memory_provider,
                    attribute_history_limit=self.entity_policy.attribute_history_limit,
                )
                generate = text_generator(self.background_model)
                facts = []
                if generate is not None:
                    try:
                        records = entities.list_entities(
                            memory_id=entity_memory_id, user_id=user_id
                        )
                        policy = self.entity_policy
                        found, read = extract_memories_in_parts(
                            str(text or ""),
                            generate,
                            policy.present(records) if policy.active else records,
                            source=(
                                "what the user wrote"
                                if source == "turn"
                                else "a note to remember"
                            ),
                            thread_id=str(thread_id or ""),
                        )
                        receipt.update(read)
                        if found["procedures"]:
                            receipt["procedures"] = self._file_procedures(
                                found["procedures"],
                                memory_id=memory_id,
                                user_id=user_id,
                                thread_id=thread_id,
                                sealed=sealed,
                                source=source,
                            )
                        facts = without_tool_writes(found["facts"], list(skip))
                    except Exception as exc:
                        logger.warning("Entity fact extraction failed: %s", exc)
                if facts:
                    receipt["facts"] = file_entity_facts(
                        entities,
                        facts,
                        memory_id=entity_memory_id,
                        user_id=user_id,
                        routing=placement,
                        policy=self.entity_policy,
                        self_record=self.entity_policy.self_record(records),
                    )
                if receipt.get("facts"):
                    receipt.update(stored=True, memory_id=entity_memory_id)
                    return receipt
                if receipt.get("procedures"):
                    receipt.update(
                        stored=True,
                        memory_type="procedure",
                        reason=f"Kept {len(receipt['procedures'])} procedure(s).",
                    )
                    return receipt
                if fallback is None:
                    receipt["memory_type"] = None
                    receipt["reason"] = (
                        "Routed to entity memory, but no new fact rested on the "
                        "words given; nothing was filed."
                    )
                    return receipt
                target = fallback
                receipt["memory_type"] = target
                receipt["reason"] = (
                    "Routed to entity memory, but no new fact rested on the words "
                    f"given; kept in {target}."
                )
            metadata = {
                "memory_id": memory_id,
                "agent_id": self.agent_id,
                "source": f"memory_routing:{source}",
                "routing": routing_meta,
            }
            if thread_id:
                metadata["thread_id"] = str(thread_id)
            if target == KNOWLEDGE_BASE:
                written = self._remember_knowledge(
                    body,
                    namespace=REMEMBERED_NAMESPACE,
                    memory_id=memory_id,
                    user_id=user_id,
                    metadata=metadata,
                )
                if not written.get("stored"):
                    receipt.update(
                        memory_type=None,
                        **{
                            key: value
                            for key, value in written.items()
                            if key != "stored"
                        },
                    )
                    return receipt
                receipt.update(written)
            elif target == SHORT_TERM_MEMORY:
                from ..embeddings import get_embedding

                document = {
                    **metadata,
                    "content": body,
                    "text": body,
                    "user_id": user_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                try:
                    document["embedding"] = list(get_embedding(body))
                except Exception:
                    pass
                record_id = self.memory_provider.store(
                    document,
                    memory_store_type=MemoryType.SHORT_TERM_MEMORY,
                    memory_id=memory_id,
                )
                receipt.update(stored=True, record_id=str(record_id))
        return receipt

    # -- extraction gate, procedures, knowledge-base writes ----------------------

    def _extraction_gate(self, text: str) -> Optional[Dict[str, Any]]:
        """The extraction gate's answer for a user message: ``durable``
        (P(worth keeping)), ``kind`` and ``kind_confidence``; None when no
        gate is set or it could not answer (the message is read as usual)."""
        setting = getattr(self.memory_routing, "extraction_gate", None)
        if setting is None:
            return None
        decider = self._decider(setting, "the extraction gate")
        if decider is None:
            return None
        from ..decision_models import (
            DURABLE,
            MEMORY_KIND,
            option_probabilities,
            probability_yes,
        )

        try:
            answers = decider.decide(
                str(text)[:4000], {"durable": DURABLE, "kind": MEMORY_KIND}
            )
        except Exception as exc:
            logger.warning("The extraction gate failed; reading the message: %s", exc)
            return None
        durable = probability_yes(answers.get("durable"))
        if durable is None:
            return None
        kinds = option_probabilities(answers.get("kind")) or {}
        kind, kind_confidence = next(iter(kinds.items()), (None, 0.0))
        return {
            "durable": durable,
            "kind": kind,
            "kind_confidence": float(kind_confidence),
            "model": decider.label,
        }

    def _file_stated_procedures(
        self,
        text: str,
        *,
        memory_id: str,
        user_id: Optional[str],
        thread_id: Optional[str],
        entity_memory_id: Optional[str],
        sealed: bool,
        source: str,
    ) -> List[Dict[str, Any]]:
        """Read the procedures ``text`` states (background model) and file
        them."""
        from ..learning.consolidation import text_generator
        from .memory_routing import extract_memories_in_parts

        generate = text_generator(self.background_model or self.model)
        if generate is None or sealed:
            return []
        records: List[Dict[str, Any]] = []
        if self._entity_memory_enabled and entity_memory_id:
            try:
                from ..long_term.semantic.entity_memory import EntityMemory

                records = EntityMemory(self.memory_provider).list_entities(
                    memory_id=entity_memory_id, user_id=user_id
                )
            except Exception:
                records = []
        try:
            found, _read = extract_memories_in_parts(
                str(text or ""),
                generate,
                records,
                source="what the user wrote" if source == "turn" else "a note",
                thread_id=str(thread_id or ""),
            )
        except Exception as exc:
            logger.warning("Procedure extraction failed: %s", exc)
            return []
        return self._file_procedures(
            found["procedures"],
            memory_id=memory_id,
            user_id=user_id,
            thread_id=thread_id,
            sealed=sealed,
            source=source,
        )

    def _file_procedures(
        self,
        procedures: Sequence[Dict[str, Any]],
        *,
        memory_id: str,
        user_id: Optional[str],
        thread_id: Optional[str],
        sealed: bool,
        source: str,
    ) -> List[Dict[str, Any]]:
        """Keep the procedures a user stated where this agent reads
        procedures: as skills when it recalls skills, else as notes in its
        knowledge base (namespace ``procedures``). A procedure stated again
        under the same name replaces the old one, which is kept and hidden.
        Nothing from a sealed conversation is kept."""
        if not procedures or sealed or self.memory_provider is None:
            return []
        from ..memory_history import memory_change_context
        from .memory_routing import PROCEDURES_NAMESPACE, procedure_text

        filed: List[Dict[str, Any]] = []
        as_skills = self.skillbox is not None and bool(self.skill_retrieval)
        with memory_change_context(
            actor=f"agent:{self.agent_id}",
            source=f"memory_routing:{source}",
            agent_id=self.agent_id,
            label="Remembered (procedure)",
        ):
            for procedure in procedures:
                text = procedure_text(procedure)
                try:
                    if as_skills:
                        filed.append(
                            self._procedure_as_skill(
                                procedure, text, user_id, thread_id
                            )
                        )
                        continue
                    metadata = {
                        "memory_id": memory_id,
                        "agent_id": self.agent_id,
                        "source": f"memory_routing:{source}",
                        "memory_kind": "procedure",
                        "procedure_name": procedure["name"],
                        "evidence": procedure.get("evidence"),
                    }
                    if thread_id:
                        metadata["thread_id"] = str(thread_id)
                    written = self._remember_knowledge(
                        text,
                        namespace=PROCEDURES_NAMESPACE,
                        memory_id=memory_id,
                        user_id=user_id,
                        metadata=metadata,
                        replaces_name=procedure["name"],
                    )
                    filed.append(
                        {
                            "name": procedure["name"],
                            "stored_as": "knowledge_base",
                            "namespace": PROCEDURES_NAMESPACE,
                            **written,
                        }
                    )
                except Exception as exc:
                    logger.warning("Keeping a procedure failed: %s", exc)
        return filed

    def _procedure_as_skill(
        self,
        procedure: Dict[str, Any],
        text: str,
        user_id: Optional[str],
        thread_id: Optional[str],
    ) -> Dict[str, Any]:
        """A stated procedure as an active skill of this user; a skill of the
        same name stated before is deprecated (kept, no longer recalled)."""
        from ..long_term.procedural.skillbox import Skill, SkillStatus
        from .memory_routing import procedure_condition

        name = procedure["name"]
        when = str(procedure.get("when") or "").strip()
        condition = procedure_condition(when)
        previous = [
            skill
            for skill in self.skillbox.list_skills(statuses=(SkillStatus.ACTIVE,))
            if skill.name.casefold() == name.casefold() and skill.user_id == user_id
        ]
        skill = Skill(
            name=name,
            description=(condition or name)[:400],
            content=text,
            queries=[item for item in (when, procedure.get("evidence")) if item],
            agent_id=self.agent_id,
            user_id=user_id,
            status=SkillStatus.ACTIVE,
            version=max([item.version for item in previous] or [0]) + 1,
            injection_role="user",
            baseline={
                "stated_by_user": True,
                **({"thread_id": str(thread_id)} if thread_id else {}),
            },
        )
        skill_id = self.skillbox.add_skill(skill)
        for item in previous:
            self.skillbox.set_status(
                item.skill_id,
                SkillStatus.DEPRECATED,
                reason=f"the user stated a new version ({skill.skill_id})",
            )
        return {
            "name": name,
            "stored_as": "skill",
            "skill_id": skill.skill_id,
            "record_id": str(skill_id),
            "version": skill.version,
            **({"replaced": [item.skill_id for item in previous]} if previous else {}),
        }

    def _remember_knowledge(
        self,
        body: str,
        *,
        namespace: str,
        memory_id: str,
        user_id: Optional[str],
        metadata: Dict[str, Any],
        replaces_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Write one note to the knowledge base.

        With ``MemoryRoutingConfig.dedupe_writes`` a decision model first
        compares it with the closest notes of this memory: the same fact is
        not written again, one it refines or contradicts is hidden from
        recall (kept, ``superseded_by`` the new note) and another fact about
        the same subject is linked (``related_ids``). ``replaces_name``
        hides the procedure of that name stated before.
        """
        from ..long_term.semantic.knowledge_base import KnowledgeBase

        knowledge = KnowledgeBase(self.memory_provider)
        relations = self._relate_to_stored(
            knowledge,
            body,
            namespace=namespace,
            memory_id=memory_id,
            user_id=user_id,
        )
        same = next((item for item in relations if item["action"] == "skip"), None)
        if same is not None:
            return {
                "stored": False,
                "already_known": same["stored_id"],
                "relations": relations,
                "reason": "The knowledge base already says this.",
            }
        linked = [item["stored_id"] for item in relations if item["action"] == "link"]
        if linked:
            metadata = {**metadata, "related_ids": linked}
        knowledge_base_id = knowledge.ingest_knowledge(
            body,
            namespace,
            chunking_strategy="none",
            user_id=user_id,
            metadata=metadata,
            embeddings="optional",
        )
        replaced = [
            (item["stored_id"], item["relation"])
            for item in relations
            if item["action"] in {"update", "supersede"}
        ]
        if replaces_name:
            replaced += [
                (row_id, "restated")
                for row_id in self._procedure_rows(
                    knowledge,
                    replaces_name,
                    memory_id=memory_id,
                    user_id=user_id,
                    exclude=knowledge_base_id,
                )
                if row_id not in {stored for stored, _ in replaced}
            ]
        hidden = [
            row_id
            for row_id, relation in replaced
            if self._supersede_knowledge(
                row_id, by=knowledge_base_id, relation=relation
            )
        ]
        out: Dict[str, Any] = {"stored": True, "knowledge_base_id": knowledge_base_id}
        if relations:
            out["relations"] = relations
        if hidden:
            out["superseded"] = hidden
        if linked:
            out["related_ids"] = linked
        return out

    # Notes compared with a new one, how alike they must be to be asked, and
    # how sure the model must be before a relation changes anything.
    RELATION_CANDIDATES = 3
    RELATION_MIN_SIMILARITY = 0.5
    RELATION_MIN_CONFIDENCE = 0.5

    def _relate_to_stored(
        self,
        knowledge: Any,
        body: str,
        *,
        namespace: str,
        memory_id: str,
        user_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        """How ``body`` relates to its closest notes in this memory, one
        entry per note the decision model judged: ``stored_id``,
        ``relation``, ``confidence`` and ``action`` (skip, update, supersede,
        link or insert). Empty when dedupe is off or the model failed."""
        setting = getattr(self.memory_routing, "dedupe_writes", None)
        if setting is None:
            return []
        decider = self._decider(setting, "write dedupe")
        if decider is None:
            return []
        from ..decision_models import (
            RELATION,
            RELATION_ACTIONS,
            option_probabilities,
            relation_state,
        )
        from ..learning.consolidation import _flag, _row_id, _row_text
        from .utils.context_dedup import is_suppressed

        try:
            rows = knowledge.retrieve_knowledge_by_query(
                body,
                namespace=namespace,
                limit=self.RELATION_CANDIDATES * 3,
                user_id=user_id,
            )
        except Exception as exc:
            logger.warning("Write dedupe could not search the knowledge base: %s", exc)
            return []
        candidates = []
        for row in rows or []:
            score = row.get("score")
            if (
                is_suppressed(row)
                or not _row_id(row)
                or not _row_text(row)
                or row.get("memory_id") not in (None, memory_id)
                or (
                    isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and float(score) < self.RELATION_MIN_SIMILARITY
                )
            ):
                continue
            candidates.append(row)
            if len(candidates) >= self.RELATION_CANDIDATES:
                break
        if not candidates:
            return []
        try:
            answers = decider.decide_many(
                [
                    (relation_state(body, _row_text(row)[:2000]), {"r": RELATION})
                    for row in candidates
                ]
            )
        except Exception as exc:
            logger.warning("Write dedupe failed; writing as usual: %s", exc)
            return []
        out = []
        for row, answer in zip(candidates, answers):
            ranked = option_probabilities(answer.get("r"))
            if not ranked:
                continue
            relation, confidence = next(iter(ranked.items()))
            action = RELATION_ACTIONS[relation]
            if float(confidence) < self.RELATION_MIN_CONFIDENCE:
                action = "insert"  # unsure: written, nothing else changes
            if action in {"update", "supersede"} and (
                _flag(row, "pinned") or _flag(row, "verified")
            ):
                action = "link"  # a pinned note is never hidden
            out.append(
                {
                    "stored_id": _row_id(row),
                    "relation": relation,
                    "confidence": round(float(confidence), 4),
                    "action": action,
                }
            )
        return out

    def _procedure_rows(
        self,
        knowledge: Any,
        name: str,
        *,
        memory_id: str,
        user_id: Optional[str],
        exclude: Optional[str] = None,
    ) -> List[str]:
        """Visible notes of the procedure ``name`` in this memory, other than
        the note ``exclude`` (a knowledge_base_id) just written."""
        from ..learning.consolidation import _row_id
        from .memory_routing import PROCEDURES_NAMESPACE
        from .utils.context_dedup import is_suppressed

        try:
            rows = knowledge.retrieve_knowledge_by_query(
                name, namespace=PROCEDURES_NAMESPACE, limit=10, user_id=user_id
            )
        except Exception:
            return []
        wanted = name.casefold()
        out = []
        for row in rows or []:
            metadata = (
                row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            )
            stated = row.get("procedure_name") or metadata.get("procedure_name")
            if (
                str(stated or "").casefold() == wanted
                and row.get("memory_id") in (None, memory_id)
                and not is_suppressed(row)
                and _row_id(row)
                and (exclude is None or row.get("knowledge_base_id") != exclude)
            ):
                out.append(_row_id(row))
        return out

    def _supersede_knowledge(self, row_id: str, *, by: str, relation: str) -> bool:
        """Hide a knowledge-base note a newer one replaces. It is kept, with
        ``superseded_by`` and the reason, and can be brought back."""
        from .._time import utc_now_iso

        try:
            row = self.memory_provider.retrieve_by_id(row_id, MemoryType.KNOWLEDGE_BASE)
        except Exception:
            row = None
        previous = (row or {}).get("retention_state") if isinstance(row, dict) else None
        reason = {
            "refines": "a newer note says it with more detail",
            "contradicts": "a newer note says it is no longer true",
            "restated": "the user stated this procedure again",
        }.get(relation, relation)
        try:
            ok = self.memory_provider.update_by_id(
                row_id,
                {
                    "retention_state": "suppressed",
                    "suppressed_from": previous or "active",
                    "suppressed_at": utc_now_iso(),
                    "suppression_reason": reason,
                    "superseded_by": by,
                    "supersede_reason": relation,
                },
                MemoryType.KNOWLEDGE_BASE,
            )
        except Exception as exc:
            logger.warning("Could not hide the replaced note %s: %s", row_id, exc)
            return False
        return ok is not False

    def _note_turn_for_routing(
        self,
        query: str,
        memory_id: Optional[str],
        user_id: Optional[str],
        thread_id: Optional[str],
        response: Any = None,
    ) -> None:
        """Queue the user's message to be routed off the turn (or, with entity
        capture, to have its entity facts filed). With a memory manager, the
        manager reads the turn first and writes its operations; the rest runs
        only when its reply could not be used."""
        from .memory_routing import worth_capturing

        mode = self._turn_capture_mode()
        managed = self._turns_are_managed()
        if managed and not mode:
            mode = "manager"
        tool_writes = list(self._turn_entity_tool_writes or [])
        self._turn_entity_tool_writes = []
        if (
            not mode
            or self.memory_provider is None
            or not memory_id
            or not str(query or "").strip()
            or delegated_execution.get()
            or self._memory_capture_override is False
        ):
            return
        if not worth_capturing(query):
            # "thanks", "ok", a bare link: no fact to file, so no
            # background-model call.
            logger.debug("Memory capture skipped a message with nothing to file")
            return
        key = (memory_id, user_id)
        item = {
            "text": str(query),
            "memory_id": memory_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "entity_memory_id": self._entity_memory_id(memory_id),
            "sealed": self._active_retrieval_policy().is_sealed,
            "mode": mode,
            "tool_writes": tool_writes,
            "managed": managed,
            "response": response if isinstance(response, str) else "",
        }
        upkeep = self._upkeep()
        with upkeep.lock:
            upkeep.routing.setdefault(key, []).append(item)
            if key in upkeep.routing_draining:
                return  # the running drain picks it up
            upkeep.routing_draining.add(key)

        def _drain() -> None:
            while True:
                with upkeep.lock:
                    queue = upkeep.routing.get(key) or []
                    if not queue:
                        upkeep.routing.pop(key, None)
                        upkeep.routing_draining.discard(key)
                        return
                    current = queue.pop(0)
                try:
                    # The extraction gate: no model reads a message that
                    # holds nothing worth keeping.
                    gate = self._extraction_gate(current["text"])
                    gate_skips = (
                        gate is not None
                        and gate["durable"] < self.memory_routing.gate_threshold
                    )
                    # The gate asks whether a message holds something worth
                    # keeping. "Please forget that I have a dog" does not,
                    # and neither does a remark that disagrees with what is
                    # stored, yet both are the manager's to act on. So once
                    # the user has memories the manager reads every message.
                    manager_reads = bool(
                        gate_skips
                        and current.get("managed")
                        and self._manager_has_memories(current)
                    )
                    if gate_skips and not manager_reads:
                        self._last_capture_gate = {**gate, "skipped": True}
                        logger.info(
                            "Memory capture skipped a message the gate judged "
                            "not worth keeping (%.2f)",
                            gate["durable"],
                        )
                        continue
                    self._last_capture_gate = (
                        {
                            **gate,
                            "skipped": False,
                            **({"read_by_manager": True} if manager_reads else {}),
                        }
                        if gate is not None
                        else None
                    )
                    receipt = (
                        self._manage_turn(current) if current.get("managed") else None
                    )
                    if receipt is None and manager_reads:
                        # No usable reply, and the gate found nothing to
                        # extract: the background model is not asked.
                        receipt = {
                            "reason": "The memory manager gave no usable reply "
                            "and the gate judged the message not worth keeping."
                        }
                    if receipt is not None:
                        pass
                    elif current.get("mode") == "manager" and not (
                        self._entity_memory_enabled
                        and self.entity_memory_manager
                        and self.entity_memory_manager.is_enabled()
                    ):
                        receipt = {
                            "reason": "The memory manager gave no usable reply "
                            "and entity memory is off: nothing was captured."
                        }
                    elif current.get("mode") == "manager":
                        # No usable reply and no capture of its own: the
                        # background model (else the chat model) reads it.
                        receipt = self._capture_entities_from_text(
                            current.get("text"),
                            entity_memory_id=current.get("entity_memory_id"),
                            user_id=current.get("user_id"),
                            thread_id=current.get("thread_id"),
                            description="what the user wrote",
                            source="entity_capture",
                            change_source="entity_capture:turn",
                            tool_writes=list(current.get("tool_writes") or []),
                            memory_id=current.get("memory_id"),
                            sealed=bool(current.get("sealed")),
                            fallback_to_chat_model=True,
                        )
                    elif current.get("mode") == "entities":
                        receipt = self._capture_turn_entities(current)
                    else:
                        receipt = self._file_routed(
                            current["text"],
                            config=self.memory_routing,
                            memory_id=current["memory_id"],
                            user_id=current["user_id"],
                            thread_id=current["thread_id"],
                            entity_memory_id=current["entity_memory_id"],
                            sealed=current["sealed"],
                            fallback=None,
                            source="turn",
                            skip=current.get("tool_writes") or (),
                            gate=gate,
                        )
                    logger.info(
                        "Memory routing of a turn in %s: %s",
                        current["memory_id"],
                        receipt.get("reason"),
                    )
                except Exception as exc:
                    logger.warning("Memory routing of a turn failed: %s", exc)

        # The draining flag keeps one drain per key; each drain has its own
        # future, so one finishing never refuses the next.
        with upkeep.lock:
            for done in [
                name
                for name, future in upkeep.futures.items()
                if name[0] == "routing" and future.done()
            ]:
                upkeep.futures.pop(done, None)
        if not self._submit_upkeep(
            ("routing",) + key + (uuid.uuid4().hex,), _drain, label="memory routing"
        ):
            with upkeep.lock:
                upkeep.routing_draining.discard(key)

    def _manager_has_memories(self, item: Dict[str, Any]) -> bool:
        """Whether the manager would be shown any stored memory for this
        turn: with none there is nothing to change, forget or contradict,
        and the extraction gate's verdict stands."""
        if item.get("sealed") or self._manager_for("turns") is None:
            return False
        from .managed_memory import ManagedMemory

        try:
            view, _, _ = ManagedMemory(self).view(
                memory_id=str(item.get("memory_id") or ""),
                entity_memory_id=item.get("entity_memory_id"),
                user_id=item.get("user_id"),
                message=str(item.get("text") or ""),
                limit=1,
            )
        except Exception as exc:
            logger.debug("Reading the manager's view failed: %s", exc)
            return False
        return bool(view)

    def _manage_turn(self, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """One turn through the memory manager: it reads the message with the
        user's stored memories and its operations are checked and carried
        out. None when there is no manager, the conversation is sealed, or
        the reply could not be used (the caller then captures the message
        the way it did before)."""
        if item.get("sealed"):
            return {
                "stored": False,
                "memory_type": None,
                "memory_id": item.get("memory_id"),
                "source": "memory_manager",
                "reason": "Nothing is kept from a sealed conversation.",
            }
        manager = self._manager_for("turns")
        if manager is None:
            return None
        from .managed_memory import ManagedMemory

        try:
            receipt = ManagedMemory(self).turn(manager, item)
        except Exception as exc:
            logger.warning(
                "The memory manager failed on a turn (%s); the background "
                "model reads it instead",
                exc,
            )
            return None
        self._last_manager_receipt = receipt
        if receipt is None:
            logger.info(
                "The memory manager's reply could not be used; the background "
                "model reads the turn instead"
            )
        return receipt

    def _turn_capture_mode(self) -> Optional[str]:
        """How the user's message is kept after its turn: ``"route"`` (memory
        routing files it), ``"entities"`` (entity capture: the background
        model files the entity facts it states) or None.

        Entity capture is on by default when entity memory is on and the agent
        has its own background model, so entity writes do not depend on the
        chat model choosing to call ``entity_memory_upsert``. Turn it off with
        ``with_entity_memory(True, capture=False)``.
        """
        config = self.memory_routing
        if config.enabled and config.capture_turns:
            return "route"
        manager = self.entity_memory_manager
        if (
            config.entity_capture is False
            or not self.entity_policy.writes
            or self.memory_provider is None
            or not self._entity_memory_enabled
            or not (manager and manager.is_enabled())
        ):
            return None
        if config.entity_capture is None:
            # Routing set up with turn capture off keeps turns uncaptured.
            if config.enabled or self.__dict__.get("_background_model") is None:
                return None
        elif self.background_model is None:
            return None
        return "entities"

    def _capture_turn_entities(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Entity capture of one user message: facts extracted by the
        background model, each resting on words copied from the message and
        not already stored, less those the chat model wrote this turn."""
        return self._capture_entities_from_text(
            item.get("text"),
            entity_memory_id=item.get("entity_memory_id"),
            user_id=item.get("user_id"),
            thread_id=item.get("thread_id"),
            description="what the user wrote",
            source="entity_capture",
            change_source="entity_capture:turn",
            tool_writes=list(item.get("tool_writes") or []),
            memory_id=item.get("memory_id"),
            sealed=bool(item.get("sealed")),
        )

    def capture_entity_facts(
        self,
        text: str,
        *,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        source: str = "host",
        description: str = "what the user wrote",
        confidence: float = 0.8,
    ) -> Dict[str, Any]:
        """File the entity facts ``text`` states, as entity capture does after
        a turn, for words the user wrote somewhere other than the chat: a
        comment on a document, an edit, a form.

        Runs now, on the background model (the agent's model when there is
        none), and follows the agent's :class:`EntityPolicy`. Each fact must
        rest on a phrase copied from ``text`` and be new. ``source`` is stored
        on each attribute (for example ``"doc_comment:<id>"``), ``thread_id``
        lets :meth:`EntityMemory.forget_thread` take the facts out again, and
        ``description`` tells the extractor what ``text`` is ("a comment the
        user left on their slide deck"). Returns a receipt with the ``facts``
        stored; nothing is written when entity memory is off.
        """
        resolved = MemAgent._host_memory_id(self, memory_id)
        entity_memory_id = self._entity_memory_id(resolved)
        if not (
            self._entity_memory_enabled
            and self.entity_memory_manager
            and self.entity_memory_manager.is_enabled()
            and self.memory_provider is not None
        ):
            return {
                "stored": False,
                "memory_type": None,
                "memory_id": entity_memory_id,
                "source": source,
                "reason": "Entity memory is off.",
            }
        return self._capture_entities_from_text(
            text,
            entity_memory_id=entity_memory_id,
            user_id=user_id,
            thread_id=thread_id,
            description=str(description or "what the user wrote")[:200],
            source=str(source or "host")[:120],
            change_source=f"entity_capture:{str(source or 'host')[:80]}",
            confidence=confidence,
            fallback_to_chat_model=True,
        )

    def _capture_entities_from_text(
        self,
        text: Any,
        *,
        entity_memory_id: Optional[str],
        user_id: Optional[str],
        thread_id: Optional[str],
        description: str,
        source: str,
        change_source: str,
        tool_writes: Sequence[Dict[str, Any]] = (),
        confidence: float = 0.8,
        fallback_to_chat_model: bool = False,
        memory_id: Optional[str] = None,
        sealed: bool = False,
    ) -> Dict[str, Any]:
        """Entity facts in ``text``, filed; with ``memory_id`` the procedures
        it states are filed too (see :meth:`_file_procedures`)."""
        from ..learning.consolidation import text_generator
        from ..long_term.semantic.entity_memory import EntityMemory
        from ..memory_history import memory_change_context
        from .memory_routing import (
            clean_text,
            extract_memories_in_parts,
            file_entity_facts,
            without_tool_writes,
        )

        receipt: Dict[str, Any] = {
            "stored": False,
            "memory_type": None,
            "memory_id": entity_memory_id,
            "source": source,
        }
        body = clean_text(text)
        model = self.background_model
        if model is None and fallback_to_chat_model:
            model = self.model
        generate = text_generator(model)
        if not body or not entity_memory_id or generate is None:
            receipt["reason"] = "Nothing to capture."
            return receipt
        entities = EntityMemory(
            self.memory_provider,
            attribute_history_limit=self.entity_policy.attribute_history_limit,
        )
        records = entities.list_entities(memory_id=entity_memory_id, user_id=user_id)
        policy = self.entity_policy
        self_record = policy.self_record(records)
        # The whole text, in parts: a long list of facts isn't cut short.
        found, read = extract_memories_in_parts(
            str(text or ""),
            generate,
            policy.present(records) if policy.active else records,
            source=description,
            thread_id=str(thread_id or ""),
        )
        receipt.update(read)
        if memory_id and found["procedures"]:
            receipt["procedures"] = self._file_procedures(
                found["procedures"],
                memory_id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
                sealed=sealed,
                source=source,
            )
        facts = without_tool_writes(found["facts"], list(tool_writes or ()))
        if not facts:
            if receipt.get("procedures"):
                receipt.update(
                    stored=True,
                    memory_type="procedure",
                    reason=f"Kept {len(receipt['procedures'])} procedure(s).",
                )
                return receipt
            receipt["reason"] = "No new entity fact rested on the user's words."
            return receipt
        with memory_change_context(
            actor=f"agent:{self.agent_id}",
            source=change_source,
            agent_id=self.agent_id,
            label="Remembered (entity_memory)",
        ):
            receipt["facts"] = file_entity_facts(
                entities,
                facts,
                memory_id=entity_memory_id,
                user_id=user_id,
                routing={"confidence": confidence},
                source=source,
                policy=policy,
                self_record=self_record,
            )
        if not receipt["facts"]:
            receipt["reason"] = (
                "The facts found were about someone else, or a value the user "
                "pinned kept them out."
            )
            return receipt
        receipt.update(
            stored=True,
            memory_type="entity_memory",
            reason=f"Captured {len(receipt['facts'])} entity fact(s).",
        )
        return receipt

    def _self_profile_read(self) -> Dict[str, Any]:
        """With entity memory holding only the user (``subjects="self"``),
        read their profile by key instead of searching by meaning."""
        policy = getattr(self, "entity_policy", None)
        if getattr(policy, "self_only", False) and policy.self_identity_key:
            return {"self_identity_key": policy.self_identity_key}
        return {}

    def _entity_lookup_offered(self) -> bool:
        """Whether this turn offers ``entity_memory_lookup``: not while the
        turn's memory/user scope holds no entities. The check is one bounded
        query per scope, cached briefly (``EntityMemory.has_entities``); an
        entity written here makes the lookup available on the next turn."""
        manager = self.entity_memory_manager
        if not (self._entity_memory_enabled and manager and manager.is_enabled()):
            return True
        memory_id = self._entity_memory_id(
            self._current_memory_id or self._default_memory_id()
        )
        if memory_id is None:
            return True
        try:
            return bool(
                manager.has_entities(memory_id=memory_id, user_id=self._current_user_id)
            )
        except Exception as exc:
            logger.debug("Entity presence check failed: %s", exc)
            return True

    def describe_memory(self) -> Dict[str, Any]:
        """What this agent remembers and how it recalls it.

        The active memory types, whether entity facts are on, the memory
        tools the model can call, the retrieval policy, the background model
        and the consolidation schedule.
        """
        try:
            registered = (
                set(self.tool_manager.list_tools()) if self.tool_manager else set()
            )
        except Exception:
            registered = set()
        memory_tools = sorted(
            registered & (_MEMORY_BOOKKEEPING_TOOLS | {"knowledge_base_lookup"})
        )
        background = self.__dict__.get("_background_model")
        return {
            "memory_types": [
                getattr(item, "value", str(item))
                for item in self.active_memory_types or []
            ],
            "entity_memory": bool(self._entity_memory_enabled),
            "memory_tools": memory_tools,
            "retrieval_policy": self.retrieval_policy.to_dict(),
            # Other memories every turn may read, and whether the policy
            # lets it: a sealed or thread-scoped one reads none.
            "also_recall_from": list(self.retrieval_policy.also_recall_from),
            "also_recall_active": bool(self.retrieval_policy.also_recall_from)
            and self.retrieval_policy.conversation_scope == "memory",
            "background_model": (
                {
                    key: self.background_llm_config.get(key)
                    for key in ("provider", "model")
                    if self.background_llm_config.get(key)
                }
                or {"model": type(background).__name__}
                if background is not None
                else None
            ),
            "memory_consolidation": (
                self.memory_consolidation.to_dict()
                if self.memory_consolidation.enabled
                else None
            ),
            "persona_learning": (
                self.persona_learning.to_dict()
                if self.persona_learning.enabled
                else None
            ),
            "prospection": (
                self.prospection.to_dict() if self.prospection.enabled else None
            ),
            "memory_routing": (
                self.memory_routing.to_dict() if self.memory_routing.enabled else None
            ),
            # The background model files each user message's entity facts.
            "entity_capture": self._turn_capture_mode() == "entities",
            "multi_tenant": self.multi_tenant,
            # Which record the user's facts land on; None is the default.
            "entity_policy": self.entity_policy.stored,
            "reranker": self.reranker.to_dict() if self.reranker else None,
            "decision_model": (
                self.decision_model.to_dict() if self.decision_model else None
            ),
            "memory_manager": (
                self.manager_model.to_dict() if self.manager_model else None
            ),
        }

    def _background_executor(self) -> ThreadPoolExecutor:
        """The agent's single background worker (embedding backfill, memory
        reinforcement, importance re-rating); ``close()`` drains it."""
        if self._background_worker is None:
            self._background_worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="memorizz-embed-backfill"
            )
        return self._background_worker

    def _submit_background(
        self, task: Callable[[], None], *, label: str, backfill: bool = False
    ) -> bool:
        """Run ``task`` on the background worker in a copy of the current context.

        The copied context keeps the turn's memory-history actor on the
        worker's writes. The future is tracked so ``close()`` waits for it;
        failures are logged at WARNING and never reach the user-facing turn.
        """

        def _run() -> None:
            self._in_upkeep = True
            try:
                task()
            except Exception as exc:
                logger.warning("Background %s failed: %s", label, exc)

        context = copy_context()
        try:
            executor = self._background_executor()
            if backfill:
                self._embedding_backfill_executor = executor
            future = executor.submit(context.run, _run)
        except RuntimeError:
            # Executor shut down (interpreter teardown) — skip quietly.
            return False
        with self._embedding_backfill_lock:
            self._embedding_backfill_futures.add(future)
        future.add_done_callback(self._discard_embedding_backfill_future)
        return True

    def _discard_embedding_backfill_future(self, future: Any) -> None:
        with self._embedding_backfill_lock:
            self._embedding_backfill_futures.discard(future)

    def _shutdown_embedding_backfill(self, timeout: float = 30.0) -> bool:
        """Wait (bounded) for pending embedding backfills, then stop the worker.

        Returns True when nothing was left pending.
        """
        executor = self._background_worker
        if executor is None:
            return True
        self._background_worker = None
        self._embedding_backfill_executor = None
        with self._embedding_backfill_lock:
            pending = [f for f in self._embedding_backfill_futures if not f.done()]
        complete = True
        if pending:
            _done, not_done = wait_for_futures(pending, timeout=timeout)
            if not_done:
                complete = False
                logger.warning(
                    "Closing with %d conversation embedding backfill(s) still "
                    "pending after %.0fs",
                    len(not_done),
                    timeout,
                )
        executor.shutdown(wait=False, cancel_futures=True)
        return complete

    # ------------------------------------------------------------------
    # Forgetting mechanism (docs/guides/forgetting-mechanism.md)
    # ------------------------------------------------------------------

    def _call_policy(self, value: Any) -> Any:
        """The policy a call runs with (see ``run(retrieval_policy=)``)."""
        from ..retrieval import RetrievalPolicy

        if not isinstance(value, str):
            return RetrievalPolicy.from_value(value)
        shortcut, default = RetrievalPolicy.from_value(value), RetrievalPolicy()
        changes = {
            name: getattr(shortcut, name)
            for name in (
                "conversation_scope",
                "knowledge_base_scope",
                "knowledge_base_namespaces",
                "entity_scope",
            )
            if getattr(shortcut, name) != getattr(default, name)
        }
        return replace_fields(self.retrieval_policy, **changes)

    def _policy_also_recalling(self, policy: Any, memories: Any) -> Any:
        """The call's policy with ``memories`` as the other memories it may
        read (see ``run(also_recall_from=)``)."""
        if isinstance(memories, str):
            memories = [memories]
        base = self._call_policy(policy) if policy is not None else None
        return replace_fields(
            base or self.retrieval_policy, also_recall_from=tuple(memories or ())
        )

    def with_also_recall_from(self, memories: Optional[Iterable[str]]) -> "MemAgent":
        """Name other memories every turn of this agent may also read: a
        team's shared memory, say, for an agent that also works in private
        ones. Their conversations and entity records are recalled beside the
        turn's own memory, marked with where they came from, and nothing is
        written to them. ``None`` or ``[]`` reads no other memory. Saved with
        the agent; ``run(also_recall_from=...)`` overrides it for one call."""
        self.retrieval_policy = self._policy_also_recalling(None, memories)
        return self

    def _active_retrieval_policy(self) -> Any:
        """The policy for this call: ``run(..., retrieval_policy=)`` when one
        was passed, else the agent's own."""
        return self._retrieval_policy_override or self.retrieval_policy

    def _entity_memory_id(self, memory_id: Optional[str]) -> Optional[str]:
        """Where this turn's entity facts live: a per-thread scope under
        ``entity_scope="thread"``, else the memory itself."""
        thread_id = self._current_thread_id
        if (
            not memory_id
            or not thread_id
            or self._active_retrieval_policy().entity_scope != "thread"
        ):
            return memory_id
        from ..retrieval import thread_entity_memory_id

        return thread_entity_memory_id(memory_id, thread_id)

    def _mark_sealed(self, memory_type: MemoryType, record_ids: Iterable[Any]) -> None:
        """Rows a sealed thread writes are recalled inside it only."""
        from ..retrieval import SEALED_STATE

        provider = self.memory_provider
        if provider is None:
            return
        for record_id in record_ids:
            if not record_id:
                continue
            try:
                provider.update_by_id(
                    str(record_id), {"retention_state": SEALED_STATE}, memory_type
                )
            except Exception as exc:
                logger.warning(
                    "Could not mark %s %s as sealed: %s",
                    memory_type.value,
                    record_id,
                    exc,
                )

    def _retrieval_scoring(self) -> RetrievalScoring:
        """This agent's retrieval scoring: policy ``scoring`` overrides laid
        over the global ``MEMORIZZ_*`` defaults, cached per policy object."""
        policy = self._active_retrieval_policy()
        cached = getattr(self, "_retrieval_scoring_cache", None)
        if cached is not None and cached[0] is policy:
            return cached[1]
        scoring = RetrievalScoring.from_mapping(
            getattr(policy, "scoring", None), base=RetrievalScoring.from_env()
        )
        self._retrieval_scoring_cache = (policy, scoring)
        return scoring

    @property
    def retrieval_scoring(self) -> RetrievalScoring:
        """Recency/importance/relevance weights used to rank retrieved memories."""
        return self._retrieval_scoring()

    # Retrieval source labels -> the provider store that holds the record.
    _REINFORCEMENT_MEMORY_TYPES = {
        "episodic": MemoryType.CONVERSATION_MEMORY,
        "conversation": MemoryType.CONVERSATION_MEMORY,
        "conversation_memory": MemoryType.CONVERSATION_MEMORY,
        "knowledge_base": MemoryType.KNOWLEDGE_BASE,
        "entity": MemoryType.ENTITY_MEMORY,
        "entity_memory": MemoryType.ENTITY_MEMORY,
        "summaries": MemoryType.SUMMARIES,
        "workflow": MemoryType.WORKFLOW_MEMORY,
        "workflow_memory": MemoryType.WORKFLOW_MEMORY,
    }

    @staticmethod
    def _record_id_of(row: Any) -> str:
        if not isinstance(row, dict):
            return ""
        for key in ("_id", "id"):
            value = row.get(key)
            if value:
                return str(value)
        return ""

    def _recall_whole_turns(
        self, candidates: List[Tuple[str, Any]], user_id: Optional[str], policy: Any
    ) -> List[Tuple[str, Any]]:
        """Give each recalled conversation row the other half of its turn
        (see ``utils/whole_turns``). Other sources pass through untouched."""
        turns = [row for source, row in candidates if source == "episodic"]
        provider = self.memory_provider
        if not turns or provider is None:
            return candidates
        from .utils.whole_turns import whole_turns

        def read_thread(memory_id: str, thread_id: str):
            return self._timed_memory_read(
                "episodic",
                provider.retrieve_conversation_history_ordered_by_timestamp,
                memory_id,
                user_id=user_id,
                thread_id=thread_id,
            )

        try:
            whole = whole_turns(
                turns,
                read_thread,
                skip_thread=self._current_thread_id,
                max_threads=max(1, int(policy.candidate_limit)) * 2,
                reader_agent_id=getattr(self, "agent_id", None),
            )
        except Exception as exc:
            logger.debug("Recalled turns were left as single messages: %s", exc)
            return candidates
        rest = [(source, row) for source, row in candidates if source != "episodic"]
        return rest + [("episodic", row) for row in whole]

    def _schedule_memory_reinforcement(
        self, selected: List[Dict[str, Any]], candidates: Iterable[Tuple[str, Any]]
    ) -> None:
        """Record the recall of the selected memories off the user path.

        ``touch_many`` bumps ``access_count`` and sets ``last_accessed_at``
        (never ``timestamp`` or the embedding), which is what makes recency
        decay since *last access* in the retrieval score.
        """
        if not selected:
            return
        record_ids: Dict[Tuple[str, str], str] = {}
        for source, row in candidates or ():
            record_id = self._record_id_of(row)
            if record_id:
                record_ids.setdefault((str(source), _candidate_id(row)), record_id)
        grouped: Dict[MemoryType, List[str]] = {}
        own_memory = str(self._current_memory_id or "")
        for item in selected:
            if not isinstance(item, dict):
                continue
            # A memory this turn only reads (``also_recall_from``) is left
            # exactly as it was: its recency is its own members' doing.
            came_from = (item.get("origin") or {}).get("memory_id")
            if came_from and own_memory and came_from != own_memory:
                continue
            source = str(item.get("source") or "")
            memory_type = self._REINFORCEMENT_MEMORY_TYPES.get(source)
            if memory_type is None:
                continue
            record_id = record_ids.get((source, str(item.get("id") or "")), "")
            if not record_id:
                continue
            bucket = grouped.setdefault(memory_type, [])
            if record_id not in bucket:
                bucket.append(record_id)
        self._submit_memory_touches(grouped)

    def _schedule_evidence_reinforcement(self, pack: Any) -> None:
        """Reinforce the provider records an EvidencePack put in the prompt."""
        items = getattr(pack, "items", None) or ()
        grouped: Dict[MemoryType, List[str]] = {}
        for item in items:
            source_type = str(getattr(item, "source_type", "") or "")
            record_id = str(getattr(item, "source_id", "") or "").strip()
            memory_type = self._REINFORCEMENT_MEMORY_TYPES.get(source_type)
            if memory_type is None or not record_id:
                continue
            bucket = grouped.setdefault(memory_type, [])
            if record_id not in bucket:
                bucket.append(record_id)
        self._submit_memory_touches(grouped)

    def _submit_memory_touches(self, grouped: Dict[MemoryType, List[str]]) -> None:
        provider = self.memory_provider
        touch = getattr(provider, "touch_many", None)
        if not grouped or provider is None or not callable(touch):
            return

        def _touch() -> None:
            for memory_type, ids in grouped.items():
                try:
                    touch(list(ids), memory_type)
                except Exception as exc:
                    logger.warning(
                        "Memory reinforcement failed for %s: %s",
                        getattr(memory_type, "value", memory_type),
                        exc,
                    )

        self._submit_background(_touch, label="memory reinforcement")

    def _importance_rater(
        self,
        *,
        generate: Optional[Callable[[str], str]] = None,
        decide: Optional[Callable[[List[str]], List[Optional[float]]]] = None,
    ) -> ImportanceRater:
        """The importance rater: ``MEMORIZZ_IMPORTANCE_*`` settings overlaid
        with the policy's ``scoring.importance`` mapping when present."""
        config = ImportanceConfig.from_env()
        scoring = getattr(self._active_retrieval_policy(), "scoring", None)
        overlay = scoring.get("importance") if isinstance(scoring, dict) else None
        if isinstance(overlay, dict):
            config = ImportanceConfig.from_mapping(overlay, base=config)
        return ImportanceRater(config, generate=generate, decide=decide)

    def _importance_decide(
        self, config: Any
    ) -> Optional[Callable[[List[str]], List[Optional[float]]]]:
        """texts -> P(worth keeping) for the ``decision`` importance mode:
        the decision model ``config.model`` names, else the agent's."""
        decider = self._decider(
            getattr(config, "model", None) or True, "importance ratings"
        )
        if decider is None:
            return None
        from ..decision_models import KEEP, probability_yes

        def decide(texts: List[str]) -> List[Optional[float]]:
            answers = decider.decide_many([(text, {"keep": KEEP}) for text in texts])
            return [probability_yes(answer.get("keep")) for answer in answers]

        return decide

    def _importance_generate(self) -> Optional[Callable[[str], str]]:
        """A one-prompt ``generate`` on the background model for LLM ratings."""
        from ..learning.consolidation import text_generator

        return text_generator(self.background_model)

    def _store_importance_ratings(
        self,
        stored: List[Tuple[Optional[str], str, str]],
        *,
        memory_id: str,
        user_id: Optional[str],
        thread_id: Optional[str],
    ) -> None:
        """Rate new conversation rows and store ``importance``/``importance_source``.

        Heuristic ratings are free and written synchronously. In ``llm`` mode
        the heuristic value is stored now and replaced off the user path by
        the model's rating (one short batched call per turn). Nothing here
        can fail the turn.
        """
        provider = self.memory_provider
        if provider is None or not callable(getattr(provider, "update_by_id", None)):
            return
        try:
            rater = self._importance_rater()
            if not rater.enabled:
                return
            rows = [
                (unit_id, str(text), role)
                for unit_id, text, role in stored
                if unit_id and str(text or "").strip()
            ]
            total = 0.0
            for unit_id, text, role in rows:
                importance, source = rater.rate(text, role=role)
                if importance is None:
                    continue
                provider.update_by_id(
                    unit_id,
                    {"importance": importance, "importance_source": source},
                    MemoryType.CONVERSATION_MEMORY,
                )
                total += float(importance)
            if rows and rater.config.mode == "llm":
                generate = self._importance_generate()
                if generate is not None:
                    self._schedule_importance_rerating(rows, generate)
            elif rows and rater.config.mode == "decision":
                decide = self._importance_decide(rater.config)
                if decide is not None:
                    self._schedule_importance_rerating(rows, None, decide=decide)
            self._note_importance_for_reflection(
                memory_id, total, user_id=user_id, thread_id=thread_id
            )
        except Exception as exc:
            logger.warning("Importance rating failed for memory %s: %s", memory_id, exc)

    def _schedule_importance_rerating(
        self,
        rows: List[Tuple[str, str, str]],
        generate: Optional[Callable[[str], str]],
        *,
        decide: Optional[Callable[[List[str]], List[Optional[float]]]] = None,
    ) -> None:
        provider = self.memory_provider
        rater = self._importance_rater(generate=generate, decide=decide)
        unit_ids = [unit_id for unit_id, _text, _role in rows]
        items = [{"text": text, "role": role, "kind": role} for _id, text, role in rows]

        def _rerate() -> None:
            for unit_id, (importance, source) in zip(unit_ids, rater.rate_many(items)):
                if importance is None or source not in {"llm", "decision"}:
                    continue  # model unavailable: the stored heuristic stands
                try:
                    provider.update_by_id(
                        unit_id,
                        {"importance": importance, "importance_source": source},
                        MemoryType.CONVERSATION_MEMORY,
                    )
                except Exception as exc:
                    logger.warning(
                        "Importance re-rating failed for %s: %s", unit_id, exc
                    )

        self._submit_background(_rerate, label="importance re-rating")

    # Reflection (Generative Agents): once the importance of new memories in a
    # conversation adds up to the threshold, summarize that conversation.
    REFLECTION_THRESHOLD = 15.0  # 0..1 scale; the paper's 150 on 1..10

    @classmethod
    def _reflection_settings(cls) -> Tuple[bool, float]:
        enabled = os.getenv("MEMORIZZ_REFLECTION_ENABLED", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        threshold = float(cls.REFLECTION_THRESHOLD)
        raw = os.getenv("MEMORIZZ_REFLECTION_THRESHOLD", "").strip()
        if raw:
            try:
                threshold = max(0.0, float(raw))
            except ValueError:
                logger.warning("Ignoring invalid MEMORIZZ_REFLECTION_THRESHOLD=%r", raw)
        return enabled, threshold

    def _note_importance_for_reflection(
        self,
        memory_id: Optional[str],
        total: float,
        *,
        user_id: Optional[str],
        thread_id: Optional[str],
    ) -> None:
        if total >= 0.7 and memory_id:
            self._note_prospection_event(
                "memory_write_important",
                memory_id=memory_id,
                user_id=user_id,
                thread_id=thread_id,
            )
        enabled, threshold = self._reflection_settings()
        if not enabled or threshold <= 0.0 or total <= 0.0 or not memory_id:
            return
        with self._reflection_lock:
            accumulated = self._reflection_importance.get(memory_id, 0.0) + total
            if accumulated < threshold:
                self._reflection_importance[memory_id] = accumulated
                return
            self._reflection_importance[memory_id] = 0.0
        scheduled = self._submit_upkeep(
            ("reflection", memory_id, user_id, thread_id),
            lambda: self._run_reflection(
                memory_id,
                accumulated=accumulated,
                threshold=threshold,
                user_id=user_id,
                thread_id=thread_id,
            ),
            label="reflection",
        )
        if not scheduled:
            # One is still running for this conversation: try again next turn.
            with self._reflection_lock:
                self._reflection_importance[memory_id] = max(
                    self._reflection_importance.get(memory_id, 0.0), accumulated
                )
            return
        self._emit_stream_event(
            "trace",
            {
                "trace_kind": "reflection",
                "title": "Reflection scheduled",
                "memory_id": memory_id,
                "accumulated_importance": round(accumulated, 3),
                "threshold": threshold,
                "status": "scheduled",
                "success": True,
                "content": "",
            },
        )

    def _run_reflection(
        self,
        memory_id: str,
        *,
        accumulated: float,
        threshold: float,
        user_id: Optional[str],
        thread_id: Optional[str],
    ) -> List[str]:
        """Compact this conversation's older memories into a summary once.

        Runs on the memory upkeep worker, after the turn that crossed the
        threshold has returned."""
        keep = int(getattr(self.context_policy, "keep_recent_messages", 0) or 0)
        summary_ids: List[str] = []
        try:
            summary_ids = list(
                self.generate_summaries(
                    days_back=36500,
                    max_memories_per_summary=50,
                    memory_id=memory_id,
                    user_id=user_id,
                    thread_id=thread_id,
                    keep_recent=keep,
                    summary_type="compaction",
                )
                or []
            )
        except Exception as exc:
            logger.warning("Reflection for memory %s failed: %s", memory_id, exc)
        logger.info(
            "Reflection for memory %s (importance %.2f of %.2f) wrote %d summaries",
            memory_id,
            accumulated,
            threshold,
            len(summary_ids),
        )
        return summary_ids

    @property
    def retention_config(self) -> Any:
        """Governed-suppression settings: policy ``retention`` overrides laid
        over the global ``MEMORIZZ_RETENTION_*`` defaults."""
        from ..learning.retention import RetentionConfig

        return RetentionConfig.from_mapping(
            getattr(self.retrieval_policy, "retention", None),
            base=RetentionConfig.from_env(),
        )

    def _retention_planner(self) -> Any:
        from ..learning.retention import RetentionPlanner

        if self.memory_provider is None:
            raise ValueError("Memory retention requires a memory provider")
        return RetentionPlanner(
            self.memory_provider,
            agent_id=self.agent_id,
            config=self.retention_config,
            scoring=self.retrieval_scoring,
        )

    def plan_memory_retention(
        self, memory_id: Optional[str] = None, *, user_id: Any = ...
    ) -> Any:
        """Dry-run plan of this agent's memories whose retention score decayed.

        With the learning control plane enabled the plan is a durable event;
        otherwise the planner runs directly on the memory provider.
        """
        plane = self.learning_control_plane
        if plane is not None:
            return plane.plan_retention(
                memory_id=memory_id,
                user_id=user_id,
                scoring=self.retrieval_scoring,
                config=self.retention_config,
            )
        return self._retention_planner().plan(
            memory_ids=[memory_id] if memory_id else None, user_id=user_id
        )

    def apply_memory_retention(
        self, report: Any, approved_by: str, reason: Optional[str] = None
    ) -> Any:
        """Suppress (never delete) the memories of an approved retention plan."""
        plane = self.learning_control_plane
        if plane is not None:
            return plane.apply_retention(
                report,
                approved_by=approved_by,
                reason=reason,
                config=self.retention_config,
            )
        return self._retention_planner().apply(
            report, approved_by=approved_by, reason=reason
        )

    def unsuppress_memory(
        self,
        record_id: str,
        memory_type: Any,
        approved_by: str,
        reason: Optional[str] = None,
    ) -> bool:
        """Reverse a suppression so the record is retrievable again."""
        plane = self.learning_control_plane
        if plane is not None:
            return plane.unsuppress_memory(
                record_id, memory_type, approved_by=approved_by, reason=reason
            )
        return self._retention_planner().unsuppress(
            record_id, memory_type, approved_by=approved_by, reason=reason
        )

    def suppressed_memories(
        self, memory_id: Optional[str] = None, *, user_id: Any = ...
    ) -> List[Dict[str, Any]]:
        """Currently suppressed records in scope (for review)."""
        plane = self.learning_control_plane
        if plane is not None:
            return plane.suppressed_memories(memory_id=memory_id, user_id=user_id)
        return self._retention_planner().suppressed(
            memory_ids=[memory_id] if memory_id else None, user_id=user_id
        )

    # Conversation state management methods
    def start_new_thread(self, memory_id: str = None) -> str:
        """
        Start a new thread within the specified (or current) memory scope.

        Returns:
            str: The new thread_id
        """
        target_memory_id = str(memory_id or "").strip()
        if not target_memory_id:
            target_memory_id = (
                self._current_memory_id
                or str(self._default_memory_id() or "").strip()
                or str(uuid.uuid4())
            )

        new_thread_id = str(uuid.uuid4())
        self._resolve_execution_state(target_memory_id, new_thread_id)
        logger.info(
            "Started new thread: %s (memory=%s)",
            new_thread_id,
            target_memory_id,
        )
        return new_thread_id

    def resume_thread(self, memory_id: str, thread_id: str) -> str:
        """Make an existing memory/thread pair the active conversation.

        The next :meth:`run` / :meth:`run_stream` call may still pass the ids
        explicitly; this method updates the agent immediately for interactive
        clients such as the CLI conversation picker.
        """
        resolved_memory_id = str(memory_id or "").strip()
        resolved_thread_id = str(thread_id or "").strip()
        if not resolved_memory_id or not resolved_thread_id:
            raise ValueError("memory_id and thread_id are required")
        self._resolve_execution_state(resolved_memory_id, resolved_thread_id)
        logger.info(
            "Resumed thread: %s (memory=%s)",
            resolved_thread_id,
            resolved_memory_id,
        )
        return resolved_thread_id

    def get_current_thread_id(self) -> Optional[str]:
        """
        Get the current thread ID.

        Returns:
            str: Current thread_id or None
        """
        return self._current_thread_id

    def get_current_memory_id(self) -> Optional[str]:
        """
        Get the current memory ID.

        Returns:
            str: Current memory_id or None
        """
        return self._current_memory_id

    def reset_thread_state(self):
        """Reset both thread_id and memory_id (start completely fresh)."""
        self._current_thread_id = None
        self._current_memory_id = None
        self._thread_ids_by_memory = {}
        with self._thread_map_lock:
            self._last_thread_by_memory.clear()

    def _known_thread_id(self, memory_id: str) -> Optional[str]:
        """Return the thread this agent last used for a memory, if any."""
        thread = self._thread_ids_by_memory.get(memory_id)
        if thread:
            return thread
        lock = getattr(self, "_thread_map_lock", None)
        shared = getattr(self, "_last_thread_by_memory", None)
        if lock is None or shared is None:
            return None
        with lock:
            return shared.get(memory_id)

    def _remember_thread(self, memory_id: str, thread_id: str) -> None:
        lock = getattr(self, "_thread_map_lock", None)
        shared = getattr(self, "_last_thread_by_memory", None)
        if lock is None or shared is None:
            return
        with lock:
            shared.pop(memory_id, None)
            shared[memory_id] = thread_id
            while len(shared) > 4096:
                shared.pop(next(iter(shared)))

    @staticmethod
    def _fingerprint(value: Any) -> str:
        payload = json.dumps(
            _to_jsonable(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _semantic_cache_preflight_bypass(
        self, query: str, *, user_id: Optional[str] = None
    ) -> Optional[str]:
        """Fail safe when routing predicts a side-effecting/nondeterministic tool.

        Cache admission after execution already rejects these turns. This
        preflight closes the other boundary: a semantically similar cached
        read must not prevent a newly requested mutation from reaching the
        model and its durable approval gate.

        The agent's own memory tools (domain ``memory`` only: ``remember``,
        ``update_persona``, the entity tools, memory reads) don't count. They
        are offered on nearly every turn of an agent with memory, so they
        predict nothing about this request, and they are bookkeeping, not an
        action that needs the approval gate. A turn that did call one is
        still never cached (admission), so only answers given without them
        are served.

        A read-only tool whose answers vary (web search) doesn't count either.
        Without a similarity cut-off the router offers its closest tools on
        every turn, so such a candidate says nothing about this request and
        used to switch the cache off for the whole agent. Admission already
        covers it: a turn that called one is never written, so an entry is an
        answer the model gave without it.
        """
        from ..prospection.guard import INTERNAL_DOMAINS

        # A cached string cannot prove that a tool was executed in this turn.
        # Policies requiring fresh tool evidence therefore bypass lookup.
        if self.completion_policy.enabled and self.completion_policy.require_tool_calls:
            return "completion_policy_requires_fresh_tool_evidence"

        router = getattr(self, "semantic_tool_router", None)
        manager = getattr(self, "tool_manager", None)
        if router is None or manager is None:
            return None
        try:
            candidates = router.preview(query, user_id=user_id)
        except Exception as exc:
            logger.debug("Semantic-cache routing preflight failed: %s", exc)
            return None
        for tool_name in candidates:
            policy = dict(manager.get_tool_policy(tool_name) or {})
            domains = {str(item) for item in policy.get("domains") or ()}
            # Only the agent's own memory: a tool that also reaches the web
            # (exa_save_webset_to_memory) still counts.
            if (
                domains
                and domains <= INTERNAL_DOMAINS
                and not policy.get("requires_approval")
            ):
                continue
            if policy.get("side_effects") or policy.get("requires_approval"):
                return "side_effecting_tool_candidate"
        return None

    def _semantic_cache_metadata(
        self, request_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        context = dict(request_context or {})
        tool_metadata = (
            self.tool_manager.get_tool_metadata() if self.tool_manager else []
        )
        model_value = {
            "provider": self.llm_provider,
            "model": self.llm_model or getattr(self.model, "model", None),
            "config": self.llm_config,
        }
        prompt_value = {
            "instruction": self.instruction,
            "application_mode": getattr(
                self.application_mode, "value", self.application_mode
            ),
            "persona": (
                self.persona_manager.get_persona_prompt(include_history=False)
                if self.persona_manager
                else None
            ),
        }
        data_version = context.get("data_version") or context.get(
            "cache_data_version", "default"
        )
        domains = {
            str(item)
            for item in (
                context.get("cache_domains")
                or (
                    [context.get("cache_domain")] if context.get("cache_domain") else []
                )
            )
            if item is not None
        }
        domains.update(self._turn_cache_domains)
        tags = [str(item) for item in (context.get("cache_tags") or [])]
        # Include all per-request context in cache admission/lookup identity.
        # Session scoping prevents cross-thread reuse; this fingerprint also
        # prevents stale reuse within one thread when page, selection, or other
        # ephemeral grounding changes between otherwise identical questions.
        request_context_fingerprint = self._fingerprint(context)
        fingerprints = {
            "model": self._fingerprint(model_value),
            "prompt": self._fingerprint(prompt_value),
            "tool_schema": self._fingerprint(tool_metadata),
            "completion_policy": self._fingerprint(self.completion_policy.to_dict()),
            "data_version": str(data_version),
            "request_context": request_context_fingerprint,
            # Each turn is told today's date, so an answer is reused on the
            # day it was given only ("what's on tomorrow?").
            "date": local_now(self._owner_time_zone(context)).date().isoformat(),
        }
        if self._active_retrieval_policy().is_sealed and self._current_thread_id:
            # A sealed thread's answers are reused inside that thread only,
            # and answers from other threads never match it.
            fingerprints["sealed_thread"] = self._fingerprint(
                str(self._current_thread_id)
            )
        return {
            "fingerprints": fingerprints,
            "domain": sorted(domains)[0] if len(domains) == 1 else None,
            "domains": sorted(domains),
            "tags": sorted(set(tags)),
        }

    def get_last_run_usage(self) -> Dict[str, Any]:
        """Return provider-reported usage summed over the last run's model calls.

        Covers every tool-loop iteration in the current context, not just the
        final call: token totals, provider prompt-cache reads and writes, the
        calls that read from the cache, and the cached share of input tokens.
        Empty when no model call has completed.
        """
        return dict(self._run_usage)

    def tool_cache_stats(self) -> Dict[str, Any]:
        """Hits, misses, stored results, bypasses and the tool time saved."""
        cache = getattr(self, "tool_cache", None)
        if cache is None:
            return {
                "enabled": False,
                "hits": 0,
                "misses": 0,
                "stored": 0,
                "bypasses": 0,
                "saved_ms": 0.0,
            }
        return {"enabled": True, **cache.statistics()}

    def enable_tool_cache(self, **config: Any) -> "ToolCache":
        """Turn the tool-call cache on (``ToolCacheConfig`` fields as keywords)."""
        self.tool_cache_config = ToolCacheConfig(**{"enabled": True, **config})
        self.tool_cache = ToolCache(self.tool_cache_config, agent_id=self.agent_id)
        return self.tool_cache

    def disable_tool_cache(self) -> None:
        """Turn the tool-call cache off; stored results expire on their own."""
        self.tool_cache_config = None
        self.tool_cache = None

    def invalidate_tool_cache(
        self, tool_name: Optional[str] = None, *, user_id: Optional[str] = None
    ) -> int:
        """Drop cached tool results (all, one tool's, and/or one user's)."""
        cache = getattr(self, "tool_cache", None)
        return cache.invalidate(tool_name, user_id=user_id) if cache else 0

    def semantic_cache_stats(self) -> Dict[str, Any]:
        """Return real hit/miss/bypass/write/eviction counters and provenance."""
        return (
            self.cache_manager.get_statistics()
            if self.cache_manager
            else {
                "enabled": False,
                "hits": 0,
                "misses": 0,
                "bypasses": 0,
                "writes": 0,
                "evictions": 0,
                "size": 0,
            }
        )

    def inspect_semantic_cache(
        self,
        query: str,
        *,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        bypass_reason: Optional[str] = None,
    ) -> "SemanticCacheInspection":
        """Inspect cache provenance/freshness without returning cached content."""
        self._wire_cache_verifier()
        return self.cache_manager.inspect(
            query,
            session_id=thread_id,
            user_id=user_id,
            metadata=(
                dict(metadata)
                if metadata is not None
                else self._semantic_cache_metadata(context)
            ),
            bypass_reason=bypass_reason,
        )

    def invalidate_semantic_cache(
        self,
        *,
        domains: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        data_version: Optional[str] = None,
    ) -> int:
        """Invalidate semantic cache entries by operational domain or tag."""
        if not self.cache_manager:
            return 0
        return self.cache_manager.invalidate(
            domains=domains, tags=tags, data_version=data_version
        )

    def enable_semantic_cache(
        self,
        threshold: float = 0.85,
        scope: str = "local",
        embedding_provider: str = None,
        embedding_config: Dict[str, Any] = None,
    ):
        """
        Enable semantic cache on an already-built agent.

        Args:
            threshold: Similarity threshold for cache hits (0.0-1.0, default: 0.85)
            scope: Cache scope - 'local' (agent-specific) or 'global' (all agents)
            embedding_provider: Optional embedding provider (e.g., 'openai', 'ollama')
            embedding_config: Optional configuration for embedding provider

        Returns:
            Self for method chaining

        Example:
            agent.enable_semantic_cache(threshold=0.9, scope='local')
        """
        try:
            pass

            # Create cache configuration
            cache_config = {"similarity_threshold": threshold, "scope": scope}

            # Add embedding provider if specified
            if embedding_provider:
                cache_config["embedding_provider"] = embedding_provider
            if embedding_config:
                cache_config["embedding_config"] = embedding_config

            # Re-initialize the cache manager with new settings
            if self.cache_manager:
                # Enable the existing cache manager
                self.cache_manager.enabled = True
                self.cache_manager.memory_provider = (
                    self.memory_provider
                )  # Ensure provider is set
                self.cache_manager._initialize_cache(
                    config=cache_config,
                    agent_id=self.agent_id,
                    memory_id=self._default_memory_id(),
                )
            else:
                # Create a new cache manager if it doesn't exist
                from .managers import CacheManager

                self.cache_manager = CacheManager(
                    enabled=True,
                    config=cache_config,
                    agent_id=self.agent_id,
                    memory_id=self._default_memory_id(),
                    memory_provider=self.memory_provider,  # ✅ Pass memory provider
                )

            logger.info(
                f"Semantic cache enabled for agent {self.agent_id} with threshold={threshold}, scope={scope}"
            )
            return self

        except Exception as e:
            logger.error(f"Failed to enable semantic cache: {e}")
            raise

    def disable_semantic_cache(self):
        """
        Disable semantic cache on the agent.

        Returns:
            Self for method chaining
        """
        if self.cache_manager:
            self.cache_manager.enabled = False
            logger.info(f"Semantic cache disabled for agent {self.agent_id}")
        return self

    # Additional methods for compatibility
    def load_conversation_history(
        self,
        memory_id: str = None,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ):
        """Load conversation history (delegated to memory manager)."""
        if self.memory_manager:
            memory_id = MemAgent._host_memory_id(self, memory_id)
            if memory_id:
                return self.memory_manager.load_conversation_history(
                    memory_id,
                    user_id=user_id,
                    thread_id=thread_id,
                )
        return []

    def get_context_window_stats(self) -> Optional[Dict[str, Any]]:
        """Return the most recent context window usage snapshot."""
        if not self._last_context_window_stats:
            return None
        return dict(self._last_context_window_stats)

    def last_retrieval_evidence(self) -> Dict[str, Any]:
        """Return source-safe evidence and timing from the most recent turn."""

        return {
            "items": [dict(item) for item in self._last_retrieved_memories],
            **dict(self._last_retrieval_stats),
        }

    def last_memory_context_evidence(
        self, *, include_ids: bool = False
    ) -> Dict[str, Any]:
        """Return the content-free memory supply snapshot for the latest turn.

        ``include_ids=True`` adds ``retrieved``: one entry per recalled
        record with its ``ref`` fingerprint, ``memory_type``, plain
        ``record_id``, ``thread_id`` and ``score``, for retrieval evaluation.
        The ids are held apart from the snapshot, so traces, the UI and the
        default return value never carry them; only code that holds this
        agent can ask for them, and only for its own execution context.
        """
        evidence = dict(self._last_memory_context_evidence or {})
        if include_ids:
            evidence["retrieved"] = [
                dict(item) for item in (self._last_retrieved_ids or [])
            ]
        return evidence

    def last_usage_analytics(self, *, timezone_name: str = "UTC") -> Dict[str, Any]:
        """Content-free usage for this execution context's latest recorded turn.

        No provider reads or network calls. For historical/tenant-scoped queries,
        use ``memorizz.observability.query_usage``. Memory tokens are approximate.
        """
        from ..observability.analytics import aggregate_usage

        return aggregate_usage(
            self._stream_trace_events or [],
            timezone_name=timezone_name,
            pricing=getattr(self, "usage_pricing", DEFAULT_PRICING),
            coverage={"scope": "latest_in_process_turn"},
        )

    def build_personalization_context(
        self,
        query: str,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        preferences: Optional[Dict[str, Any]] = None,
        writing_samples: Optional[List[Dict[str, Any]]] = None,
        additional_memories: Optional[List[Dict[str, Any]]] = None,
        policy: Optional[Any] = None,
        exclude_thread_id: Optional[str] = None,
    ):
        """Build explicit, tenant-scoped personalization without running an LLM.

        Cross-thread conversation recall occurs only when the supplied
        :class:`~memorizz.personalization.PersonalizationPolicy` enables it and
        both ``memory_id`` and ``user_id`` are bound.  Host preferences and
        writing samples are accepted as already-authorized application data.
        """
        from ..personalization import (
            PersonalizationContextBuilder,
            PersonalizationPolicy,
        )

        resolved_policy = PersonalizationPolicy.from_value(policy)
        resolved_memory_id = str(
            MemAgent._host_memory_id(self, memory_id) or ""
        ).strip()
        diagnostics: Dict[str, Any] = {
            "retrieval_mode": "explicit",
            "candidate_count": 0,
            "selected_count": 0,
            "entity_candidate_count": 0,
            "entity_selected_count": 0,
            "conversation_candidate_count": 0,
            "conversation_selected_count": 0,
            "fallback_used": False,
            "degraded": False,
            "degraded_reason": None,
        }

        entity_profiles: List[Dict[str, Any]] = []
        if (
            resolved_policy.include_entity_memory
            and self.entity_memory_manager
            and self.entity_memory_manager.is_enabled()
            and resolved_memory_id
            and resolved_policy.max_entity_profiles > 0
        ):
            try:
                entity_result = (
                    self.entity_memory_manager.build_context_with_diagnostics(
                        query=(
                            f"{query} current user profile role preferences "
                            "audience goals"
                        ),
                        memory_id=resolved_memory_id,
                        limit=resolved_policy.max_entity_profiles,
                        user_id=user_id,
                        **MemAgent._self_profile_read(self),
                    )
                )
                entity_profiles = list(entity_result.get("profiles") or [])
                entity_diagnostics = entity_result.get("retrieval") or {}
                entity_candidate_count = int(
                    (
                        entity_diagnostics.get("fallback_candidate_count")
                        if entity_diagnostics.get("fallback_used")
                        else entity_diagnostics.get("semantic_match_count")
                    )
                    or 0
                )
                diagnostics["entity_candidate_count"] = entity_candidate_count
                diagnostics["entity_selected_count"] = len(entity_profiles)
                diagnostics["candidate_count"] += entity_candidate_count
                diagnostics["fallback_used"] = bool(
                    entity_diagnostics.get("fallback_used")
                )
                diagnostics["degraded"] = bool(entity_diagnostics.get("degraded"))
                if entity_diagnostics.get("degraded_reason"):
                    diagnostics["degraded_reason"] = entity_diagnostics.get(
                        "degraded_reason"
                    )
            except Exception as exc:
                diagnostics.update(
                    {
                        "degraded": True,
                        "degraded_reason": "entity_retrieval_failed",
                        "error_type": type(exc).__name__,
                    }
                )

        selected_memories: List[Dict[str, Any]] = []
        if (
            resolved_policy.conversation_recall
            and resolved_policy.max_conversation_memories > 0
            and resolved_policy.conversation_candidate_limit > 0
        ):
            if not resolved_memory_id or not str(user_id or "").strip():
                diagnostics.update(
                    {
                        "degraded": True,
                        "degraded_reason": "unbound_tenant_scope",
                    }
                )
            elif self.memory_manager:
                try:
                    candidates = [
                        row
                        for row in self.memory_manager.retrieve_relevant_memories(
                            query=query,
                            memory_type=MemoryType.CONVERSATION_MEMORY,
                            memory_id=resolved_memory_id,
                            limit=resolved_policy.conversation_candidate_limit,
                            user_id=user_id,
                            include_embedding=True,
                        )
                        or []
                        if not sealed_elsewhere(row, exclude_thread_id)
                    ]
                    if exclude_thread_id:
                        wanted_exclusion = str(exclude_thread_id)

                        def _thread(row: Dict[str, Any]) -> str:
                            content = row.get("content")
                            nested = content if isinstance(content, dict) else {}
                            return str(
                                row.get("thread_id")
                                or row.get("conversation_id")
                                or nested.get("thread_id")
                                or nested.get("conversation_id")
                                or ""
                            )

                        candidates = [
                            row
                            for row in candidates
                            if _thread(row) != wanted_exclusion
                        ]
                    diagnostics["conversation_candidate_count"] = len(candidates)
                    diagnostics["candidate_count"] += len(candidates)
                    thresholded = []
                    for row in candidates:
                        try:
                            score = float(row.get("score") or 0.0)
                        except (TypeError, ValueError):
                            score = 0.0
                        if score >= resolved_policy.min_relevance_score:
                            thresholded.append(("conversation", row))
                    # Hosts may call this with a duck-typed agent (see the
                    # personalization tests); fall back to the global scoring
                    # and skip reinforcement when the helpers are absent.
                    resolve_scoring = getattr(self, "_retrieval_scoring", None)
                    reinforce = getattr(self, "_schedule_memory_reinforcement", None)
                    selected_memories = dedupe_and_select(
                        thresholded,
                        max_items=resolved_policy.max_conversation_memories,
                        dedupe_parent_sources=True,
                        scoring=(
                            resolve_scoring() if callable(resolve_scoring) else None
                        ),
                    )
                    if callable(reinforce):
                        reinforce(selected_memories, thresholded)
                    diagnostics["conversation_selected_count"] = len(selected_memories)
                except Exception as exc:
                    diagnostics.update(
                        {
                            "degraded": True,
                            "degraded_reason": "conversation_retrieval_failed",
                            "error_type": type(exc).__name__,
                        }
                    )

        for item in additional_memories or []:
            if (
                isinstance(item, dict)
                and not is_suppressed(item)
                and self._memory_row_text(item)
            ):
                selected_memories.append(dict(item))
        selected_memories = selected_memories[
            : resolved_policy.max_conversation_memories
        ]
        diagnostics["conversation_selected_count"] = len(selected_memories)
        diagnostics["selected_count"] = len(entity_profiles) + len(selected_memories)

        return PersonalizationContextBuilder(resolved_policy).build(
            entity_profiles=entity_profiles,
            preferences=preferences,
            conversation_memories=selected_memories,
            writing_samples=writing_samples,
            diagnostics=diagnostics,
        )

    def add_tool(self, tool, persist: bool = False):
        """Add a tool (delegated to tool manager)."""
        return self.tool_manager.add_tool(tool, persist)

    # ---- environments ----------------------------------------------------

    def enter_environment(
        self, name: str, tools: List[Callable[..., Any]]
    ) -> List[str]:
        """Lend the agent an environment's tools for as long as it is there.

        The tools join the agent's current tool list and are offered on every
        turn, but they belong to the environment: they are never written to
        the saved agent or to toolbox memory, and :meth:`leave_environment`
        takes them away again. Entering the same environment twice replaces
        its tools. Raises ValueError when a tool's name is already one of the
        agent's own tools.
        """
        environment = str(name or "").strip()
        if not environment:
            raise ValueError("An environment needs a name")
        if not self.tool_manager:
            raise RuntimeError("This agent has no tool manager")
        self.leave_environment(environment)
        taken = set(self.tool_manager.list_tools())
        prepared = []
        for tool in tools or []:
            if not callable(tool):
                raise TypeError("Environment tools must be callables")
            metadata = dict(self.tool_manager._generate_tool_metadata(tool))
            tool_name = metadata["name"]
            if tool_name in taken:
                raise ValueError(
                    f"The agent already has a tool named {tool_name!r}; "
                    f"the {environment} environment cannot lend another"
                )
            taken.add(tool_name)
            metadata.update(source="environment", environment=environment)
            prepared.append((tool_name, metadata, tool))
        added: List[str] = []
        for tool_name, metadata, tool in prepared:
            self.tool_manager.add_tool(
                {
                    "name": tool_name,
                    "metadata": metadata,
                    "function": tool,
                    "type": "function",
                }
            )
            added.append(tool_name)
        self._environment_tools[environment] = added
        router = getattr(self, "semantic_tool_router", None)
        if router is not None:
            # Offered every turn: they have no toolbox row to be found by.
            router.always_visible.update(added)
        return list(added)

    def leave_environment(self, name: str) -> List[str]:
        """Take back the tools :meth:`enter_environment` lent; return their names."""
        environment = str(name or "").strip()
        removed = self._environment_tools.pop(environment, [])
        if not removed:
            return []
        router = getattr(self, "semantic_tool_router", None)
        for tool_name in removed:
            metadata = self.tool_manager.get_tool_metadata(tool_name)
            # Only what the environment lent: never a tool the agent has since
            # been given under the same name.
            if isinstance(metadata, dict) and metadata.get("source") == "environment":
                self.tool_manager.remove_tool(tool_name)
            if router is not None:
                router.always_visible.discard(tool_name)
        return list(removed)

    @property
    def environments(self) -> Dict[str, List[str]]:
        """The environments the agent is in, each with the tools it lent."""
        return {name: list(tools) for name, tools in self._environment_tools.items()}

    # ---- observability ---------------------------------------------------

    def with_observability(
        self, enabled: bool = True, provider: Any = None
    ) -> "MemAgent":
        """Turn the agent's traces on or off, optionally changing where they
        go. ``provider`` is a name (``"sentry"``, ``"memorizz"``), a dict, an
        ``ObservabilityConfig`` or a provider instance; left as None it keeps
        the provider the agent has."""
        from ..observability.providers import observability_settings

        if provider is not None:
            _, config, instance = observability_settings(True, provider)
            self._close_observability_provider()
            self.observability_config = config
            self._observability_provider = instance
        self.observability = bool(enabled)
        return self

    @property
    def observability_provider(self) -> Any:
        """The agent's observability provider (MemoRizz's own when none was
        named)."""
        if self._observability_provider is None:
            from ..observability.providers import create_observability_provider

            self._observability_provider = create_observability_provider(
                self.observability_config
            )
        return self._observability_provider

    def observability_status(self) -> Dict[str, Any]:
        """Whether traces are recorded, where they go and whether that
        provider is ready (``missing`` names what it still needs)."""
        status = self.observability_provider.status()
        status["enabled"] = bool(self.observability)
        status["dashboard_url"] = self.observability_url()
        return status

    def observability_url(self) -> Optional[str]:
        """Where a person opens this agent's traces at its provider. For the
        built-in provider it is a path in the MemoRizz UI."""
        return self.observability_provider.dashboard_url(
            agent_id=self.agent_id, agent_name=self._observability_agent_name()
        )

    def flush_observability(self, timeout: float = 2.0) -> None:
        """Wait up to ``timeout`` seconds for traces queued for the provider
        to be sent (before a short script exits, for example)."""
        if self.observability_config is not None:
            try:
                self.observability_provider.flush(timeout)
            except Exception as exc:
                logger.debug("Flushing the observability provider failed: %s", exc)

    def _observability_agent_name(self) -> str:
        persona = self.persona_manager.current_persona if self.persona_manager else None
        return str(
            self.name or getattr(persona, "name", None) or self.agent_id or "agent"
        )

    def _export_trace_turn(
        self, context: Dict[str, Any], events: List[Dict[str, Any]]
    ) -> Optional[str]:
        """Send one finished turn to the agent's provider, and return the
        provider's name when the turn was sent. A provider that fails never
        fails the turn."""
        session = session_for(self)
        try:
            provider = self.observability_provider
            reference = provider.export_turn(
                context, events, agent_name=self._observability_agent_name()
            )
            if session:
                session.persistence["trace_export"] = "sent" if reference else "skipped"
            if reference:
                return str(provider.export_mark() or "")[:40] or None
        except Exception as exc:
            from ..observability.pipeline import record_pipeline_metric

            record_pipeline_metric(self.memory_provider, "export_failures")
            logger.warning(
                "Sending the trace to %s failed (%s)",
                (self.observability_config or {}).get("provider", "the provider"),
                type(exc).__name__,
            )
            if session:
                session.persistence["trace_export"] = "failed"
        return None

    def _close_observability_provider(self) -> None:
        provider, self._observability_provider = self._observability_provider, None
        if provider is not None:
            try:
                provider.close()
            except Exception:
                logger.debug("Closing the observability provider failed", exc_info=True)

    # ---- voice -----------------------------------------------------------

    def with_voice(self, enabled: bool = True, config: Any = None) -> "MemAgent":
        """Turn the agent's voice on or off, optionally changing its settings."""
        from ..voice import VoiceConfig

        if config is not None:
            self.voice_config = VoiceConfig.from_value(config).to_dict()
        self.voice = bool(enabled)
        self._close_voice_provider()
        return self

    @property
    def voice_provider(self) -> Any:
        """The agent's voice provider. Raises VoiceError when voice is off."""
        from ..voice import VoiceError, create_voice_provider

        if not self.voice:
            raise VoiceError(
                "This agent has no voice; create it with voice=True",
                code="voice_disabled",
            )
        if self._voice_provider is None:
            self._voice_provider = create_voice_provider(self.voice_config)
        return self._voice_provider

    def _close_voice_provider(self) -> None:
        provider, self._voice_provider = self._voice_provider, None
        if provider is not None:
            try:
                provider.close()
            except Exception:
                logger.debug("Closing the voice provider failed", exc_info=True)

    def voice_status(self) -> Dict[str, Any]:
        """Whether the agent can speak now: provider, readiness, what is missing."""
        from ..voice import create_voice_provider

        status = create_voice_provider(self.voice_config).status()
        status["enabled"] = bool(self.voice)
        return status

    def speak(self, text: str) -> Any:
        """Say ``text`` aloud: returns a ``VoiceAudio`` (bytes and MIME type)."""
        return self.voice_provider.synthesize(text)

    def listen(self, audio: bytes, mime_type: str = "audio/webm") -> str:
        """Transcribe a recording of someone speaking to the agent."""
        return self.voice_provider.transcribe(audio, mime_type)

    def run_voice(
        self, audio: bytes, mime_type: str = "audio/webm", **run_kwargs: Any
    ) -> Dict[str, Any]:
        """One spoken turn: transcribe, answer with :meth:`run`, speak the answer.

        Returns ``{"heard", "text", "audio"}``; ``audio`` is None when nothing
        was heard or the answer is empty. ``run_kwargs`` go to :meth:`run`.
        """
        heard = self.listen(audio, mime_type)
        if not heard:
            return {"heard": "", "text": "", "audio": None}
        text = self.run(heard, **run_kwargs)
        return {
            "heard": heard,
            "text": text,
            "audio": self.speak(text) if str(text or "").strip() else None,
        }

    def start_voice_session(
        self, greeting: Optional[str] = None, **run_kwargs: Any
    ) -> Dict[str, Any]:
        """Start a live call with the agent (LiveKit or Vapi).

        Returns what a browser needs to join: for LiveKit ``server_url`` and
        ``participant_token``, for Vapi ``public_key`` and ``assistant_id``.
        Each thing the caller says is answered with :meth:`run`
        (``run_kwargs`` are passed to it). End it with
        :meth:`end_voice_session`.
        """

        def reply(said: str) -> str:
            return self.run(said, **run_kwargs)

        return self.voice_provider.realtime_session(
            agent_id=self.agent_id,
            agent_name=self.name or "the agent",
            reply=reply,
            greeting=greeting,
        )

    def end_voice_session(self, session_id: str) -> None:
        """End a live call started by :meth:`start_voice_session`."""
        self.voice_provider.end_realtime_session(session_id)

    def set_holdout(
        self,
        rate: Optional[float] = None,
        *,
        min_runs: Optional[int] = None,
        flag_z: Optional[float] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Change this agent's skill holdout and return the settings in force.

        ``rate`` is the share of matching threads that run without an active
        skill (0 to 1, default 0.1; 0 turns the holdout off). ``min_runs`` is
        the runs needed on each side before a skill can be flagged, and
        ``flag_z`` how far below the "without" figure it must be, in standard
        errors. An argument left as None keeps its current value.
        """
        from ..long_term.procedural.skillbox import PromotionConfig

        config = dict(self.continual_learning_config or {})
        if rate is not None:
            config["holdout_rate"] = float(rate)
        if min_runs is not None:
            config["holdout_min_runs"] = int(min_runs)
        if flag_z is not None:
            config["holdout_flag_z"] = float(flag_z)
        validated = PromotionConfig.from_dict(config)  # raises on a bad value
        self.continual_learning_config = config
        manager = getattr(self, "continual_learning_manager", None)
        for holder in (
            manager,
            getattr(manager, "engine", None),
            getattr(manager, "monitor", None),
        ):
            live = getattr(holder, "config", None)
            if isinstance(live, PromotionConfig):
                live.holdout_rate = validated.holdout_rate
                live.holdout_min_runs = validated.holdout_min_runs
                live.holdout_flag_z = validated.holdout_flag_z
        if save and getattr(self, "memory_provider", None) is not None:
            self.save()
        return {
            "holdout_rate": float(validated.holdout_rate),
            "holdout_min_runs": int(validated.holdout_min_runs),
            "holdout_flag_z": float(validated.holdout_flag_z),
        }

    def set_persona_guardrails(
        self,
        guardrails: List[str],
        reason: str = "Guardrails set by the host",
        *,
        source_type: str = "host",
        save: bool = True,
    ) -> Dict[str, Any]:
        """Replace the persona's guardrails: rules that learning cannot write.

        Guardrails are rendered first in the system prompt, before the role
        and goals. At most 12, each at most 240 characters. Only host code
        (this method) or an operator in the UI can change them; the model's
        ``update_persona`` tool, persona learning and the refine cycle are
        refused. The change writes a new persona version, like any other
        persona edit. ``source_type`` is ``host`` (default), ``manual`` or
        ``ui_form``.
        """
        if self.persona_manager is None or self.persona_manager.current_persona is None:
            raise ValueError("This agent has no persona to put guardrails on.")
        result = self.persona_manager.set_guardrails(
            guardrails,
            {"reason": reason, "source_type": source_type, "agent_id": self.agent_id},
        )
        if result.get("updated") and save and self.memory_provider is not None:
            try:
                self.save()
            except Exception as exc:
                logger.warning("Guardrails stored, but the agent save failed: %s", exc)
                result["agent_snapshot_warning"] = str(exc)
        return result

    def set_persona(self, persona, save: bool = True):
        """Replace the agent's persona and register the persona tools.

        This is the host's own choice, so it also replaces the persona on the
        agent's stored record: an evolved version saved there (by
        ``update_persona`` or persona learning) would otherwise come back on
        the next save, the same id at a higher version.
        """
        result = self.persona_manager.set_persona(persona, self.agent_id, save)
        if result and save and self._agent_record_stored and self.memory_provider:
            try:
                persistence.update_agent_record(
                    self.memory_provider,
                    self.agent_id,
                    persona=self.persona_manager.configuration_persona,
                )
            except Exception as exc:
                logger.warning("The stored agent keeps its earlier persona: %s", exc)
        try:
            self._register_persona_tools()
        except Exception as exc:
            logger.warning("Persona tools registration failed: %s", exc)
        return result

    def download_memory(self, memagent: "MemAgent") -> bool:
        """
        Download memory from another MemAgent by copying its memory_ids.

        This adds the source agent's memory_ids to this agent's memory_ids,
        giving this agent access to the same conversation history. The source
        agent's memory is not affected.

        Args:
            memagent: The MemAgent to copy memory_ids from.

        Returns:
            True if successful, False otherwise.
        """
        return persistence.download_memory(self, memagent)

    def update_memory(self, memory_ids: List[str]) -> bool:
        """
        Add memory_ids to this agent, giving it access to additional conversation history.

        Args:
            memory_ids: List of memory_ids to add.

        Returns:
            True if successful, False otherwise.
        """
        if getattr(self, "multi_tenant", False):
            # Every user's memory on one shared agent record grows without
            # bound and lets one call fall back into another user's memory.
            raise ValueError(
                "A multi-tenant agent keeps no list of its users' memories."
            )
        return persistence.update_memory(self, memory_ids)

    def delete_memory(self) -> bool:
        """
        Delete all memory associated with this agent.

        Deletes the stored conversation data for each memory_id, removes the
        agent's memory_id references from the memory provider, and clears all
        local state (memory_ids, cached memory_id, conversation cache).
        Refused on a multi-tenant agent: its memories are its users', deleted
        per user (``delete_scope``), never all at once.

        Returns:
            True if successful, False otherwise.
        """
        if getattr(self, "multi_tenant", False):
            raise ValueError(
                "A multi-tenant agent's memories belong to its users; delete them "
                "per user with delete_scope."
            )
        try:
            # Delete the stored rows for each memory_id. Keep the ids when a
            # delete fails so the caller sees it and can retry.
            if self.memory_manager:
                failed = [
                    mid
                    for mid in list(self.memory_ids or [])
                    if not self.memory_manager.delete_memory(
                        mid, agent_id=self.agent_id
                    )
                ]
                if failed:
                    logger.error(
                        "Could not delete memory %s for agent %s",
                        ", ".join(failed),
                        self.agent_id,
                    )
                    return False

            # Remove memory_id references from the agent record
            if hasattr(self.memory_provider, "delete_memagent_memory_ids"):
                self.memory_provider.delete_memagent_memory_ids(self.agent_id)

            # Clear all local state so the next run() starts fresh
            self.memory_ids = []
            self._current_memory_id = None
            self._current_thread_id = None
            self._thread_ids_by_memory.clear()
            with self._thread_map_lock:
                self._last_thread_by_memory.clear()

            logger.info(f"Deleted all memory for agent {self.agent_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting memory for agent {self.agent_id}: {e}")
            return False

    def save(self):
        """
        Store the memagent in the memory provider.

        This method stores the memagent configuration and state in the memory provider,
        allowing for persistence and later restoration of the agent.

        Returns:
            MemAgent: Self, for method chaining

        Raises:
            RuntimeError: An authored skill could not be stored.
        """
        saved = persistence.save_agent(self)
        self._flush_authored_skills(strict=True)
        return saved

    def publish(
        self,
        *,
        linkedin: Optional[str] = None,
        url: Optional[str] = None,
        key: Optional[str] = None,
        timeout: float = 30.0,
        quiet: bool = False,
    ) -> Dict[str, Any]:
        """Publish this agent's definition to a hosted MemoRizz Simuground.

        ``linkedin`` is your own LinkedIn profile link, passed to the owners of
        the agents this one meets (see :func:`memorizz.cloud.publish`).
        """
        from .. import cloud

        return cloud.publish(
            self, linkedin=linkedin, url=url, key=key, timeout=timeout, quiet=quiet
        )

    def close(
        self,
        *,
        cleanup_scope: Optional[Dict[str, Any]] = None,
        close_memory_provider: bool = True,
        close_model_provider: bool = False,
    ) -> Dict[str, Any]:
        """Close agent-owned runtime resources and optionally delete a scope.

        ``cleanup_scope`` is forwarded to a provider's ``delete_scope`` before
        connections are closed. It must contain an exact ``memory_id``,
        ``user_id``, and/or ``agent_ids`` boundary, and may set
        ``keep_traces=True`` to keep the scope's trace records; providers
        retain their own fail-closed validation.
        """
        self.stop_prospection()
        if self._prospection_engine is not None:
            self._prospection_engine.wait_for_background(timeout=1.0)
        self._close_voice_provider()
        self._close_observability_provider()
        report: Dict[str, Any] = {
            "ok": True,
            "cleanup": None,
            "closed": {},
            "errors": [],
        }
        provider = self.memory_provider
        if cleanup_scope is not None:
            if not isinstance(cleanup_scope, dict):
                raise TypeError("cleanup_scope must be a dictionary or None")
            cleanup = getattr(provider, "delete_scope", None)
            if not callable(cleanup):
                report["ok"] = False
                report["errors"].append(
                    "The configured memory provider does not support delete_scope"
                )
            else:
                try:
                    report["cleanup"] = cleanup(**dict(cleanup_scope))
                except Exception as exc:
                    report["ok"] = False
                    report["errors"].append(f"scoped cleanup failed: {exc}")

        closed_objects: Set[int] = set()

        def _close(label: str, value: Any) -> None:
            if value is None or id(value) in closed_objects:
                return
            closer = getattr(value, "close", None)
            if not callable(closer):
                return
            try:
                closer()
                closed_objects.add(id(value))
                report["closed"][label] = True
            except Exception as exc:
                report["ok"] = False
                report["closed"][label] = False
                report["errors"].append(f"{label} close failed: {exc}")

        # Finish model-backed upkeep, then embedding writes, before the
        # provider they write to closes.
        if self._upkeep_worker is not None:
            try:
                report["closed"]["memory_upkeep"] = self._shutdown_upkeep(
                    self.memory_upkeep_close_timeout
                )
            except Exception as exc:
                report["ok"] = False
                report["closed"]["memory_upkeep"] = False
                report["errors"].append(f"memory_upkeep close failed: {exc}")
        try:
            report["closed"]["embedding_backfill"] = self._shutdown_embedding_backfill(
                timeout=self.embedding_backfill_close_timeout
            )
        except Exception as exc:
            report["ok"] = False
            report["closed"]["embedding_backfill"] = False
            report["errors"].append(f"embedding_backfill close failed: {exc}")

        _close("sandbox", getattr(self, "sandbox_manager", None))
        _close("browser_control", getattr(self, "browser_control_manager", None))
        if getattr(self, "_owns_meta_harness", False):
            _close("meta_harness", getattr(self, "meta_harness", None))
        internet_manager = getattr(self, "internet_access_manager", None)
        _close("internet_access", getattr(internet_manager, "provider", None))
        _close("approval_store", self.approval_store)
        _close("learning_control_plane", self.learning_control_plane)
        if close_model_provider:
            _close("model_provider", self.model)
        if close_memory_provider:
            _close("memory_provider", provider)

        self._last_close_report = report
        return report

    @contextmanager
    def lifecycle(
        self,
        *,
        cleanup_scope: Optional[Dict[str, Any]] = None,
        close_memory_provider: bool = True,
        close_model_provider: bool = False,
    ):
        """Manage the agent lifecycle with optional exact-scope cleanup."""
        try:
            yield self
        finally:
            self.close(
                cleanup_scope=cleanup_scope,
                close_memory_provider=close_memory_provider,
                close_model_provider=close_model_provider,
            )

    def __enter__(self) -> "MemAgent":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    @classmethod
    def load(cls, agent_id: str, memory_provider=None, **overrides):
        """
        Load a MemAgent from the memory provider.

        Args:
            agent_id (str): The agent ID to load
            memory_provider: Memory provider to use (optional)
            **overrides: Override parameters for the loaded agent

        Returns:
            MemAgent: The loaded agent instance
        """
        return persistence.load_agent(cls, agent_id, memory_provider, **overrides)

    def refresh(self):
        """
        Refresh the MemAgent from the memory provider.

        This method reloads the agent configuration from the memory provider,
        updating the current instance with any changes.

        Returns:
            MemAgent: Self if successful, False if failed
        """
        return persistence.refresh_agent(self)

    def generate_summaries(
        self,
        days_back: int = 7,
        max_memories_per_summary: int = 50,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        keep_recent: int = 0,
        summary_type: str = "automatic",
    ) -> List[str]:
        """
        Generate summaries by compressing memory units from a specified time period.

        This method collects memory units from the specified time period,
        uses an LLM to compress them into emotionally and situationally relevant summaries,
        and stores them in the summaries collection.

        Parameters:
        -----------
        days_back : int, optional
            Number of days back to include in the summary (default: 7)
        max_memories_per_summary : int, optional
            Maximum number of memory units to include in each summary (default: 50)
        memory_id : str, optional
            Exact memory scope. When omitted, the configured/current memory
            IDs are considered for backward compatibility.
        user_id : str, optional
            Exact tenant scope. ``None`` selects only anonymous/legacy rows;
            this method never inherits a user from the most recent run.
        thread_id : str, optional
            Exact conversation thread. When omitted, all threads in the
            selected memory/tenant scope may be compacted independently.

        Returns:
        --------
        List[str]
            List of summary IDs that were created. When it is empty, its
            ``reason`` says why (for example every message was within
            ``keep_recent``).
        """
        manager = self.memory_manager or MemoryManager(self.memory_provider)
        selected_memory_ids = [memory_id] if memory_id else self.memory_ids
        current_memory_id = MemAgent._host_memory_id(self, memory_id, fallback=False)
        summary_ids = manager.generate_summaries(
            model=self.background_model,
            agent_id=self.agent_id,
            memory_ids=selected_memory_ids,
            current_memory_id=current_memory_id,
            user_id=user_id,
            thread_id=thread_id,
            days_back=days_back,
            max_memories_per_summary=max_memories_per_summary,
            record_context_usage=self._record_context_window_usage,
            keep_recent=keep_recent,
            summary_type=summary_type,
        )
        if summary_ids and self._active_retrieval_policy().is_sealed:
            self._mark_sealed(MemoryType.SUMMARIES, summary_ids)
        return summary_ids
