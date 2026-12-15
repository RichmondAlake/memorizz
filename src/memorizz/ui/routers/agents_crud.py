# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Agent CRUD pages (list, create, edit, favorite).

Extracted verbatim from ``ui/app.py``: GET /agents, POST
/agents/{agent_id}/favorite, GET+POST /agents/new, GET+POST
/agents/{agent_id}/edit and the GET /agents/{agent_id} playground redirect,
plus the form-parsing helpers used only by
these routes. Route paths, response classes, template context keys, and
behavior are unchanged. ``/agents/new`` stays registered before
``/agents/{agent_id}`` so the literal path keeps winning the match.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from ...memagent.delegation_settings import (
    DELEGATION_CONSOLIDATIONS,
    delegate_ids,
    delegation_settings,
)
from ...metaharness import catalog
from ...metaharness.config import DEFAULT_HARNESS_CHOICES
from ...tool_cache import ToolCacheConfig
from ..helpers import (
    DEFAULT_LLM_MODEL_BY_PROVIDER,
    DEFAULT_LLM_PROVIDER,
    _agent_created_timestamp,
    _agent_entity_memory_enabled,
    _agent_field,
    _agent_workflow_memory_enabled,
    _build_agent_nav_items,
    _build_agent_threads,
    _build_agent_tool_count_map,
    _build_browser_control_config,
    _build_internet_provider_config,
    _build_memory_types_for_agent,
    _build_self_aware_config,
    _build_skills_marketplace_provider_config,
    _duplicate_agent_notes,
    _extract_agent_identifier,
    _extract_agent_memory_ids,
    _extract_agent_persona_name,
    _extract_agent_tools,
    _get_default_llm_model,
    _get_default_llm_provider,
    _json_object,
    _load_agent_last_run_map,
    _load_memagent_created_at_map,
    _normalize_browser_control_provider_name,
    _normalize_internet_provider_name,
    _normalize_llm_provider,
    _normalize_memory_type_values,
    _normalize_skills_marketplace_provider_name,
    _parse_bool,
    _parse_routing,
    _parse_self_aware_root_paths,
    _persist_mcp_configs_to_toolbox,
    _retrieve_conversation_history,
    _sort_agents_by_last_run_desc,
    _to_text,
    _unique_agents,
    _validate_browser_control_choice,
    _validate_internet_provider_choice,
    _validate_sandbox_provider_choice,
    _validate_self_aware_config,
    _validate_skills_marketplace_provider_choice,
)
from ..state import _state, get_meta_harness, templates

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agents-crud"])

AGENT_SORT_LAST_RUN = "last_run"
AGENT_SORT_LAST_CREATED = "last_created"
AGENT_SORT_OPTIONS = {AGENT_SORT_LAST_RUN, AGENT_SORT_LAST_CREATED}
SKILL_INJECTION_ROLES = {"user", "developer"}


def _normalize_agent_sort_option(sort_by: Optional[str]) -> str:
    """Normalize sort options for the agent list page."""
    value = _to_text(sort_by).strip().lower()
    if value in AGENT_SORT_OPTIONS:
        return value
    return AGENT_SORT_LAST_RUN


def _sort_agents_by_created_at_desc(agents: List[Any]) -> List[Any]:
    """Sort agents by creation time (newest first), preserving ties."""
    if not agents:
        return []

    created_by_agent = _load_memagent_created_at_map()
    indexed = [
        (_agent_created_timestamp(agent, created_by_agent), idx, agent)
        for idx, agent in enumerate(agents)
    ]
    indexed.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in indexed]


def _build_agent_threads_map(agents: List[Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Build per-agent thread metadata for agents page UI controls."""
    thread_rows_by_agent: Dict[str, List[Dict[str, Any]]] = {}
    for agent in agents or []:
        agent_id = _extract_agent_identifier(agent)
        if not agent_id:
            continue
        thread_rows_by_agent[agent_id] = _build_agent_threads(agent)
    return thread_rows_by_agent


def _build_agent_recent_messages(
    agents: List[Any],
    thread_rows_by_agent: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    per_agent_limit: int = 5,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, str]]:
    """Collect latest-thread chat previews per agent for the agents page."""
    provider = _state.get("provider")
    if not provider:
        return {}, {}

    previews: Dict[str, List[Dict[str, Any]]] = {}
    default_memory_by_agent: Dict[str, str] = {}
    for agent in agents or []:
        agent_id = _extract_agent_identifier(agent)
        if not agent_id:
            continue

        selected_memory_id = ""
        if thread_rows_by_agent:
            rows = thread_rows_by_agent.get(agent_id, [])
            if rows:
                selected_memory_id = _to_text(rows[0].get("memory_id")).strip()

        if not selected_memory_id:
            memory_ids = _extract_agent_memory_ids(agent)
            if memory_ids:
                selected_memory_id = memory_ids[0]

        if not selected_memory_id:
            continue

        default_memory_by_agent[agent_id] = selected_memory_id
        history = _retrieve_conversation_history(
            memory_id=selected_memory_id, limit=120
        )
        if not history:
            continue

        recent: List[Dict[str, Any]] = []
        for message in history:
            role = _to_text(message.get("role")).strip().lower()
            if role not in {"user", "assistant"}:
                continue
            writer = _to_text(message.get("agent_id")).strip()
            if writer and writer != agent_id:
                # A memory several agents and harnesses share holds their
                # turns too; this is the agent's own latest conversation.
                continue
            content = _to_text(
                message.get("content") or message.get("text", "")
            ).strip()
            if not content:
                continue
            if len(content) > 280:
                content = f"{content[:277]}..."
            recent.append({"role": role, "content": content})

        if recent:
            previews[agent_id] = recent[-max(1, per_agent_limit) :]

    return previews, default_memory_by_agent


def _parse_memory_ids(value: Optional[str]) -> List[str]:
    """Parse a comma- or newline-delimited memory ID list."""
    if not value:
        return []
    raw_parts = value.replace("\n", ",").split(",")
    return [part.strip() for part in raw_parts if part.strip()]


def _parse_llm_config(
    provider: str, model: str, raw_json: str
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Build an LLM config dict from form values.

    Special-cases:
    - ``local-openai`` is a UI-only sentinel for OpenAI-compatible local
      servers (llama.cpp's ``llama-server``, LM Studio, vLLM, etc). It
      collapses to ``provider=openai`` plus a ``base_url`` field so the
      saved config loads through the existing ``OpenAI`` provider.
    """
    config: Optional[Dict[str, Any]] = None
    error = None

    provider_value = (provider or "").strip().lower()
    model_value = (model or "").strip()

    is_local_openai = provider_value == "local-openai"
    if is_local_openai:
        provider_value = "openai"

    if provider_value or model_value:
        config = {}
        if model_value and not provider_value:
            provider_value = DEFAULT_LLM_PROVIDER
        if provider_value:
            config["provider"] = provider_value
        if model_value:
            if provider_value == "azure":
                config["deployment_name"] = model_value
            else:
                config["model"] = model_value
        if is_local_openai:
            # Default to llama.cpp's standard port; users can override
            # in the JSON or by including base_url in the form-level
            # config (handled below when raw_json is parsed).
            config.setdefault("base_url", "http://127.0.0.1:8080/v1")

    if raw_json and raw_json.strip():
        try:
            extra = json.loads(raw_json)
            if not isinstance(extra, dict):
                error = "LLM config JSON must be an object."
            else:
                if config is None:
                    config = extra
                else:
                    config.update(extra)
        except Exception as exc:
            error = f"Invalid LLM config JSON: {exc}"

    if config and not error and "routing" in config:
        routing, error = _parse_routing(config.get("routing"))
        if routing and config.get("provider") == "openrouter":
            config["routing"] = routing
        else:
            config.pop("routing", None)

    return config, error


def _build_continual_learning_config(
    skill_injection_role: str,
    require_shadow: bool,
    shadow_evaluation_enabled: bool = False,
    base_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Merge and validate the continual-learning controls exposed by the UI."""
    config = dict(base_config) if isinstance(base_config, dict) else {}
    raw_role = getattr(skill_injection_role, "value", skill_injection_role)
    role = _to_text(raw_role).strip().lower() or "user"
    config["skill_injection_role"] = role
    config["require_shadow"] = bool(require_shadow)
    config["shadow_evaluation_enabled"] = bool(shadow_evaluation_enabled)

    if role not in SKILL_INJECTION_ROLES:
        return config, "Learned skill authority must be user or developer."
    if role == "developer" and not require_shadow:
        return (
            config,
            "Developer-authority learned skills require shadow review before "
            "activation.",
        )
    return config, None


def _build_persona_payload(
    name: str, role: str, goals: str, background: str
) -> Optional[Dict[str, Any]]:
    """Build a minimal persona payload for persistence."""
    name_value = (name or "").strip()
    if not name_value:
        return None
    return {
        "name": name_value,
        "role": (role or "").strip() or "general",
        "goals": (goals or "").strip(),
        "background": (background or "").strip(),
    }


def _resolve_persona_for_agent(
    provider: Any,
    persona_payload: Optional[Dict[str, Any]],
    persona_id: str,
    agent_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Reconcile the form's persona payload with the PERSONAS collection.

    When a hidden ``persona_id`` is supplied (via the "Load saved persona"
    dropdown), this either reuses the existing record unchanged or applies a
    traceable :meth:`Persona.update` with ``source_type='ui_form'``. When no
    id is supplied and the payload has a name, a new record is stored. The
    returned dict (if any) is the canonical snapshot to embed on the agent
    document so the PERSONAS collection and the agent doc stay consistent.
    """
    if not persona_payload:
        return None
    if provider is None:
        return persona_payload

    from ...enums.memory_type import MemoryType
    from ...long_term.semantic.persona.persona import Persona

    persona_id = (persona_id or "").strip()

    existing_doc: Optional[Dict[str, Any]] = None
    if persona_id:
        try:
            existing_doc = provider.retrieve_by_id(
                persona_id, memory_store_type=MemoryType.PERSONAS
            )
        except Exception as exc:
            logger.warning(
                "Failed to retrieve persona %s for reconciliation: %s",
                persona_id,
                exc,
            )
            existing_doc = None

    if existing_doc:
        # Merge the stored record with form values, then diff
        persona = Persona.from_dict(existing_doc)
        if not persona._storage_id:
            persona._storage_id = persona_id

        fields_to_check = ("name", "role", "goals", "background")
        candidate_updates = {
            field: (persona_payload.get(field) or "").strip()
            for field in fields_to_check
        }
        diff = {
            field: value
            for field, value in candidate_updates.items()
            if value and value != (getattr(persona, field, "") or "").strip()
        }

        if not diff:
            # No changes — just re-embed the existing snapshot
            return persona.to_dict()

        try:
            persona.update(
                updates=diff,
                change_trigger={
                    "reason": "Persona edited via agent config form.",
                    "source_type": "ui_form",
                    "agent_id": agent_id,
                },
                provider=provider,
            )
        except Exception as exc:
            logger.error(
                "Failed to apply ui_form persona update for %s: %s",
                persona_id,
                exc,
            )
            return persona_payload
        return persona.to_dict()

    # No existing record — create a fresh Persona and store it
    try:
        persona = Persona(
            name=persona_payload.get("name", ""),
            role=persona_payload.get("role") or "general",
            goals=persona_payload.get("goals", ""),
            background=persona_payload.get("background", ""),
        )
        persona.store_persona(provider)
        return persona.to_dict()
    except Exception as exc:
        logger.warning(
            "Failed to store new persona in PERSONAS collection; embedding raw payload: %s",
            exc,
        )
        return persona_payload


def _extract_agent_id(result: Any, fallback: Optional[str]) -> Optional[str]:
    """Extract agent_id from provider return values."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return (
            result.get("agent_id")
            or result.get("_id")
            or result.get("agentId")
            or fallback
        )
    if hasattr(result, "agent_id"):
        return getattr(result, "agent_id")
    return fallback


# ---------------------------------------------------------------------------
# Delegates: other saved agents this agent hands parts of a request to.
# ---------------------------------------------------------------------------

_saved_delegate_ids = delegate_ids


HARNESS_LABELS = catalog.HARNESS_LABELS
_harness_backing = catalog.harness_backing


def _harness_form_options() -> Dict[str, Any]:
    """Harnesses a delegate can run on, and each one's model choices."""
    try:
        service = get_meta_harness()
    except RuntimeError:
        return {"harnesses": [], "models": {}}
    try:
        harnesses = list(service.list_harnesses())
    except Exception:
        harnesses = []
    try:
        models = catalog.model_choices(service, harnesses)
    except Exception:
        models = {}
    rows = [
        {
            "name": item.get("name"),
            "label": HARNESS_LABELS.get(item.get("name"), item.get("name")),
            "ready": bool(item.get("ready")),
        }
        for item in harnesses
        if item.get("name") in HARNESS_LABELS
    ]
    return {"harnesses": rows, "models": models}


def _delegation_form_context(
    agent_id: str,
    delegate_ids: List[str],
    config: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """The Delegates section's choices and current values."""
    config = config if isinstance(config, dict) else {}
    selected = set(delegate_ids)
    choices = []
    provider = _state.get("provider")
    try:
        agents = list(provider.list_memagents() or []) if provider else []
    except Exception:
        agents = []
    for agent in _sort_agents_by_created_at_desc(agents):
        choice_id = _extract_agent_identifier(agent)
        if not choice_id or choice_id == agent_id:
            continue
        llm_config = _agent_field(agent, "llm_config") or {}
        model = (
            llm_config.get("model") or llm_config.get("deployment_name")
            if isinstance(llm_config, dict)
            else None
        )
        choices.append(
            {
                "id": choice_id,
                "name": _extract_agent_persona_name(agent, fallback="Untitled agent"),
                "model": _to_text(model).strip(),
                "selected": choice_id in selected,
                "has_delegates": bool(_saved_delegate_ids(agent)),
                "runs_on": _harness_backing(agent),
            }
        )
    mode = _to_text(config.get("mode") or "auto").strip().lower()
    consolidation = _to_text(config.get("consolidation_strategy") or "model").lower()
    return {
        "delegate_choices": choices,
        "delegate_ids": list(delegate_ids),
        "delegation_enabled": bool(config.get("enabled", True)),
        "delegation_max_workers": config.get("max_workers") or "",
        "delegation_consolidation": consolidation
        if consolidation in DELEGATION_CONSOLIDATIONS
        else "model",
        "delegation_root_fallback": bool(config.get("allow_root_fallback", True)),
        # A plan written in code (SDK) is kept as it is; the form says so.
        "delegation_has_plan": bool(config.get("plan")) or mode == "deterministic",
        "delegation_consolidations": DELEGATION_CONSOLIDATIONS,
    }


def _parse_delegation_form(
    agent_id: Optional[str],
    delegate_ids: List[str],
    *,
    enabled: bool,
    max_workers: str,
    consolidation: str,
    root_fallback: bool,
    existing_config: Optional[Dict[str, Any]],
) -> Tuple[List[str], Dict[str, Any], Optional[str]]:
    """Validate the Delegates section: (delegate IDs, config, error)."""
    ids = list(
        dict.fromkeys(
            _to_text(item).strip() for item in delegate_ids if _to_text(item).strip()
        )
    )
    try:
        ids, config = delegation_settings(
            _state["provider"],
            agent_id,
            ids,
            enabled=enabled,
            max_workers=_to_text(max_workers),
            consolidation=_to_text(consolidation),
            root_fallback=root_fallback,
            existing_config=existing_config,
        )
        return ids, config, None
    except ValueError as exc:
        # Keep what was entered, so the form shows it with the message.
        config = dict(existing_config) if isinstance(existing_config, dict) else {}
        config.update(
            enabled=bool(enabled),
            consolidation_strategy=_to_text(consolidation).strip().lower() or "model",
            allow_root_fallback=bool(root_fallback),
        )
        try:
            config["max_workers"] = int(_to_text(max_workers).strip())
        except ValueError:
            config.pop("max_workers", None)
        return ids, config, str(exc)


def _build_agent_form_data(agent: Any) -> Dict[str, Any]:
    """Prepare agent data for edit form rendering."""
    from ...memagent.constants import DEFAULT_INSTRUCTION, DEFAULT_MAX_STEPS

    persona = getattr(agent, "persona", None)
    if isinstance(persona, dict):
        persona_name = persona.get("name", "")
        persona_role = persona.get("role", "")
        persona_goals = persona.get("goals", "")
        persona_background = persona.get("background", "")
        persona_id_value = (
            persona.get("storage_id") or persona.get("_id") or persona.get("id") or ""
        )
    else:
        persona_name = getattr(persona, "name", "") if persona else ""
        persona_role = getattr(persona, "role", "") if persona else ""
        persona_goals = getattr(persona, "goals", "") if persona else ""
        persona_background = getattr(persona, "background", "") if persona else ""
        persona_id_value = getattr(persona, "_storage_id", "") if persona else ""
    persona_id_value = str(persona_id_value) if persona_id_value else ""

    llm_config = getattr(agent, "llm_config", None) or {}
    llm_provider = _normalize_llm_provider(llm_config.get("provider", "openai"))
    llm_model = (
        llm_config.get("model")
        or llm_config.get("deployment_name")
        or _get_default_llm_model(llm_provider)
    )
    extra_config = {
        key: value
        for key, value in llm_config.items()
        if key not in {"provider", "model", "deployment_name"}
    }
    llm_config_json = json.dumps(extra_config, indent=2) if extra_config else ""

    memory_ids = getattr(agent, "memory_ids", None) or []

    # Sandbox provider
    sandbox_val = getattr(agent, "sandbox_provider", None) or ""
    if isinstance(sandbox_val, dict):
        sandbox_val = sandbox_val.get("provider", "")
    browser_control_val = _normalize_browser_control_provider_name(
        getattr(agent, "browser_control", None)
    )
    internet_val = _normalize_internet_provider_name(
        getattr(agent, "internet_access_provider", None)
    )
    skills_marketplace_val = _normalize_skills_marketplace_provider_name(
        getattr(agent, "skills_marketplace_provider", None)
    )
    memory_types = _normalize_memory_type_values(getattr(agent, "memory_types", None))
    self_aware_enabled = bool(getattr(agent, "self_aware", False))
    self_aware_config = getattr(agent, "self_aware_config", None)
    if not isinstance(self_aware_config, dict):
        self_aware_config = {}
    self_aware_root_paths = self_aware_config.get("root_paths")
    if not isinstance(self_aware_root_paths, list):
        self_aware_root_paths = []
    self_aware_root_paths_text = "\n".join(
        _to_text(path).strip()
        for path in self_aware_root_paths
        if _to_text(path).strip()
    )
    continual_learning_config = getattr(agent, "continual_learning_config", None)
    if not isinstance(continual_learning_config, dict):
        continual_learning_config = {}
    raw_skill_role = continual_learning_config.get("skill_injection_role", "user")
    raw_skill_role = getattr(raw_skill_role, "value", raw_skill_role)
    skill_injection_role = _to_text(raw_skill_role).strip().lower()
    if skill_injection_role not in SKILL_INJECTION_ROLES:
        skill_injection_role = "user"
    meta_harness_mode = (
        _to_text(getattr(agent, "meta_harness_mode", "")).strip().lower()
    )
    if meta_harness_mode not in {"delegate", "runtime"}:
        meta_harness_mode = ""
    harness_config = getattr(agent, "harness_config", None)
    if not isinstance(harness_config, dict):
        harness_config = {}

    return {
        "agent_id": getattr(agent, "agent_id", ""),
        "agent_name": _to_text(getattr(agent, "name", "")).strip(),
        "instruction": getattr(agent, "instruction", None) or DEFAULT_INSTRUCTION,
        "application_mode": getattr(agent, "application_mode", None) or "assistant",
        "memory_types": memory_types,
        "enable_entity_memory": _agent_entity_memory_enabled(agent),
        "enable_workflow_memory": _agent_workflow_memory_enabled(agent),
        "max_steps": getattr(agent, "max_steps", None)
        if getattr(agent, "max_steps", None) is not None
        else DEFAULT_MAX_STEPS,
        "tool_access": getattr(agent, "tool_access", None) or "private",
        "semantic_cache": bool(getattr(agent, "semantic_cache", False)),
        **_voice_form_values(agent),
        **_prospection_form_values(agent),
        **_observability_form_values(agent),
        "tool_cache": bool(getattr(agent, "tool_cache_config", None)),
        "continual_learning": bool(getattr(agent, "continual_learning", False)),
        "learning_control_plane": bool(getattr(agent, "learning_control_plane", False)),
        "forgetting": _forgetting_form_values(getattr(agent, "retrieval_policy", None)),
        **_memory_upkeep_form_values(agent),
        "skill_injection_role": skill_injection_role,
        "continual_learning_require_shadow": bool(
            continual_learning_config.get("require_shadow", False)
        ),
        "continual_learning_shadow_evaluation": bool(
            continual_learning_config.get("shadow_evaluation_enabled", False)
        ),
        "is_favorite": bool(getattr(agent, "is_favorite", False)),
        "memory_ids_raw": ", ".join(memory_ids),
        "persona_id": persona_id_value,
        "persona_name": persona_name,
        "persona_role": persona_role,
        "persona_goals": persona_goals,
        "persona_background": persona_background,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_config_json": llm_config_json,
        "sandbox_provider": sandbox_val,
        "browser_control_provider": browser_control_val,
        "meta_harness_mode": meta_harness_mode,
        "default_harness": _to_text(getattr(agent, "default_harness", "auto")).strip()
        or "auto",
        "harness_workspace": _to_text(harness_config.get("workspace")).strip(),
        "harness_model": _to_text(harness_config.get("model")).strip(),
        "internet_provider": internet_val,
        "skills_marketplace_provider": skills_marketplace_val,
        "skill_paths": getattr(agent, "skill_paths", None) or [],
        "mcp_servers": getattr(agent, "mcp_servers", None) or [],
        "self_aware": self_aware_enabled,
        "self_aware_root_paths": self_aware_root_paths_text,
        "self_aware_allow_writes": bool(self_aware_config.get("allow_writes", False)),
        "self_aware_allow_deletes": bool(self_aware_config.get("allow_deletes", False)),
        "automations_enabled": bool(getattr(agent, "automations_enabled", True)),
        "default_timezone": _to_text(getattr(agent, "default_timezone", "")).strip(),
        "whatsapp_enabled": bool(getattr(agent, "whatsapp_enabled", False)),
        "whatsapp_welcome_message": (getattr(agent, "whatsapp_config", None) or {}).get(
            "welcome_message", ""
        ),
        "agent_tools": _extract_agent_tools(agent),
        **_delegation_form_context(
            _to_text(getattr(agent, "agent_id", "")).strip(),
            _saved_delegate_ids(agent),
            getattr(agent, "delegation_config", None),
        ),
    }


def _with_duplicate_notes(overview, agent_copies: Dict[str, int], agent_ids=()):
    """List duplicate-record notes first: they change how every figure reads.
    Each item gets the links to where it can be fixed."""
    if overview:
        from ..dashboard import link_attention

        overview["attention"][:0] = _duplicate_agent_notes(agent_copies)
        link_attention(overview["attention"], agent_ids)
    return overview


def _fleet_rows(agents, overview) -> List[Dict[str, Any]]:
    """One monitor row per agent: configuration plus run health in the window."""
    from ...observability.overview import agent_health

    stats_by_agent = {
        row["agent_id"]: row for row in ((overview or {}).get("agents") or [])
    }
    rows = []
    for agent in agents:
        agent_id = _to_text(getattr(agent, "agent_id", "")).strip()
        llm_config = getattr(agent, "llm_config", None) or {}
        provider = _normalize_llm_provider(llm_config.get("provider", "openai"))
        stats = stats_by_agent.get(agent_id)
        rows.append(
            {
                "agent_id": agent_id,
                "model": llm_config.get("model")
                or llm_config.get("deployment_name")
                or _get_default_llm_model(provider),
                "provider": provider,
                "stats": stats,
                "health": agent_health(stats),
            }
        )
    return rows


_FORGETTING_SCORING_FIELDS = (
    "recency_decay_per_hour",
    "recency_anchor",
    "alpha_recency",
    "alpha_importance",
    "alpha_relevance",
)
_FORGETTING_RETENTION_FIELDS = ("enabled", "min_retention", "grace_days")


def _forgetting_form_values(retrieval_policy: Any) -> Dict[str, str]:
    """Template values for the per-agent Forgetting group ("" = inherit global)."""
    policy = retrieval_policy if isinstance(retrieval_policy, dict) else {}
    if hasattr(retrieval_policy, "to_dict"):
        policy = retrieval_policy.to_dict()
    scoring = policy.get("scoring") if isinstance(policy.get("scoring"), dict) else {}
    retention = (
        policy.get("retention") if isinstance(policy.get("retention"), dict) else {}
    )
    values: Dict[str, str] = {}
    for name in _FORGETTING_SCORING_FIELDS:
        value = scoring.get(name)
        values[f"scoring_{name}"] = "" if value in (None, "") else str(value)
    for name in _FORGETTING_RETENTION_FIELDS:
        value = retention.get(name)
        if name == "enabled":
            values["retention_enabled"] = (
                "" if value in (None, "") else ("on" if _parse_bool(value) else "off")
            )
        else:
            values[f"retention_{name}"] = "" if value in (None, "") else str(value)
    return values


def _retrieval_policy_with_forgetting(
    existing_policy: Any, form: Dict[str, Optional[str]]
) -> Optional[Dict[str, Any]]:
    """Merge the Forgetting form group into an agent's retrieval policy dict.

    Blank fields mean "inherit the global MEMORIZZ_* settings"; when every
    field is blank the override keys are removed so nothing is pinned.
    """
    policy: Dict[str, Any] = {}
    if hasattr(existing_policy, "to_dict"):
        policy = dict(existing_policy.to_dict())
    elif isinstance(existing_policy, dict):
        policy = dict(existing_policy)
    scoring: Dict[str, Any] = {}
    for name in _FORGETTING_SCORING_FIELDS:
        raw = _to_text(form.get(f"scoring_{name}")).strip()
        if not raw:
            continue
        if name == "recency_anchor":
            if raw.lower() in ("last_accessed", "created"):
                scoring[name] = raw.lower()
            continue
        try:
            scoring[name] = float(raw)
        except ValueError:
            continue
    retention: Dict[str, Any] = {}
    enabled = _to_text(form.get("retention_enabled")).strip().lower()
    if enabled in ("on", "off", "true", "false", "1", "0"):
        retention["enabled"] = enabled in ("on", "true", "1")
    for name in ("min_retention", "grace_days"):
        raw = _to_text(form.get(f"retention_{name}")).strip()
        if not raw:
            continue
        try:
            retention[name] = float(raw)
        except ValueError:
            continue
    if scoring:
        policy["scoring"] = scoring
    else:
        policy.pop("scoring", None)
    if retention:
        policy["retention"] = retention
    else:
        policy.pop("retention", None)
    return policy or None


def _memory_upkeep_form_values(agent: Any) -> Dict[str, Any]:
    """Template values for the Memory upkeep group."""
    from ...learning.consolidation import ConsolidationConfig
    from ...learning.persona_learning import PersonaLearningConfig
    from ...retrieval import RetrievalPolicy

    background = getattr(agent, "background_llm_config", None) or {}
    model = background.get("model") if isinstance(background, dict) else None
    try:
        sealed = RetrievalPolicy.from_value(
            getattr(agent, "retrieval_policy", None) or None
        ).is_sealed
    except (TypeError, ValueError):
        sealed = False
    try:
        consolidation = ConsolidationConfig.from_value(
            getattr(agent, "memory_consolidation", None)
        )
    except (TypeError, ValueError):
        consolidation = ConsolidationConfig()
    try:
        persona_learning = PersonaLearningConfig.from_value(
            getattr(agent, "persona_learning", None)
        )
    except (TypeError, ValueError):
        persona_learning = PersonaLearningConfig()
    policy = getattr(agent, "retrieval_policy", None) or {}
    if hasattr(policy, "to_dict"):
        policy = policy.to_dict()
    return {
        "persona_learning": persona_learning.enabled,
        "persona_learning_every_n_turns": persona_learning.every_n_turns,
        "persona_learning_auto_apply": persona_learning.auto_apply,
        "background_model": (
            f"{background.get('provider')}:{model}"
            if model and background.get("provider")
            else model or ""
        ),
        "sealed_conversations": sealed,
        "entity_scope": (
            str(policy.get("entity_scope") or "memory")
            if isinstance(policy, dict)
            else "memory"
        ),
        "memory_consolidation": consolidation.enabled,
        "consolidation_every_n_turns": consolidation.every_n_turns,
        "consolidation_auto_apply": consolidation.auto_apply,
        **_memory_model_form_values(agent),
    }


def _memory_model_form_values(agent: Any) -> Dict[str, Any]:
    """The reranker and memory-routing selects, as the form writes them."""
    from ...memagent.memory_routing import MemoryRoutingConfig
    from ...reranking import RerankerConfig

    try:
        reranker = RerankerConfig.from_value(getattr(agent, "reranker", None))
    except (TypeError, ValueError):
        reranker = None
    try:
        routing = MemoryRoutingConfig.from_value(getattr(agent, "memory_routing", None))
    except (TypeError, ValueError):
        routing = MemoryRoutingConfig()
    return {
        "reranker": _reranker_form_value(reranker),
        "memory_routing": _memory_routing_form_value(routing),
        "memory_routing_capture": routing.capture_turns,
        "decision_model": _decision_model_form_value(
            getattr(agent, "decision_model", None)
        ),
        "decision_features": _decision_features_on(agent),
        **_memory_manager_form_values(getattr(agent, "memory_manager", None)),
    }


#: The select's value for "a model folder": the path is its own field.
MANAGER_FOLDER = "folder"


def _memory_manager_form_values(value: Any) -> Dict[str, str]:
    """The memory-manager select and its folder field, as the form writes
    them: "" none, "finetuned" the manager in use, "finetuned:<run id>",
    "folder" with the path beside it; a manager set in code (a provider or
    a function) keeps its own name."""
    from ...memory_manager import ACTIVE, MemoryManagerConfig

    try:
        config = MemoryManagerConfig.from_value(value)
    except (TypeError, ValueError):
        config = None
    if config is None:
        return {"memory_manager": "", "memory_manager_folder": ""}
    if config.backend == "local":
        return {
            "memory_manager": MANAGER_FOLDER,
            "memory_manager_folder": str(config.model or ""),
        }
    if config.backend == "finetuned":
        choice = (
            "finetuned"
            if config.model in (None, ACTIVE)
            else f"finetuned:{config.model}"
        )
        return {"memory_manager": choice, "memory_manager_folder": ""}
    return {"memory_manager": f"code:{config.label}", "memory_manager_folder": ""}


def _memory_manager_value(
    value: Optional[str], folder: Optional[str], existing: Any = None
) -> Any:
    """The memory manager to save: None is none. One set in code (an LLM
    provider or a function) is not on the form, and stays as saved."""
    from ...memory_manager import MemoryManagerConfig

    if value is None:  # an older form without the select keeps what it had
        return existing
    text = _to_text(value).strip()
    if not text:
        return None
    if text.startswith("code:"):
        return existing
    if text == MANAGER_FOLDER:
        path = _to_text(folder).strip()
        if not path:
            raise ValueError(
                "Memory manager: give the folder of the model, or choose another option"
            )
        text = f"local:{path}"
    config = MemoryManagerConfig.from_value(text)
    return config.to_dict() if config else None


def _memory_manager_groups(
    runs: List[Dict[str, Any]], provider: Any, current: str = ""
) -> List[Dict[str, Any]]:
    """Options for the memory-manager select: none, the manager in use on
    the Fine-tuning page, each manager fine-tuned in this store, a folder."""
    from ...memory_manager import active_record

    in_use = None
    if provider is not None:
        try:
            in_use = active_record(provider)
        except Exception:
            in_use = None
    tuned = [
        {
            "value": f"finetuned:{run['run_id']}",
            "label": f"{run.get('label') or run.get('run_id')} "
            f"({_to_text(run.get('run_id'))[:8]})",
        }
        for run in runs
        if run.get("kind") == "manager"
    ]
    named = next(
        (
            option["label"]
            for option in tuned
            if in_use and option["value"] == f"finetuned:{in_use.get('run_id')}"
        ),
        None,
    )
    groups = [
        {
            "label": None,
            "options": [
                {"value": "", "label": "None: the background model extracts facts"},
                {
                    "value": "finetuned",
                    "label": "The fine-tuned manager in use"
                    + (f" (now {named})" if named else " (none swapped in yet)"),
                },
                {"value": MANAGER_FOLDER, "label": "A model folder on this machine…"},
            ],
        }
    ]
    if tuned:
        groups.append({"label": "Fine-tuned in this store", "options": tuned})
    values = {option["value"] for group in groups for option in group["options"]}
    if current and current not in values:
        label = (
            f"Set in code: {current[5:]}" if current.startswith("code:") else current
        )
        groups.append(
            {"label": "Current", "options": [{"value": current, "label": label}]}
        )
    return groups


#: What a decision model can answer for an agent, as the form offers it:
#: (form key, label). See memorizz.decision_models.
DECISION_FEATURES = (
    (
        "extraction_gate",
        "Before reading a message for facts: is anything worth keeping?",
    ),
    ("read_routing", "Before recall: which kinds of memory does the request need?"),
    ("tool_selection", "Which tool does the request need, if any?"),
    ("dedupe_writes", "Before writing a note: is it already known, or no longer true?"),
    ("relations", "In memory consolidation: how do the agent's notes relate?"),
    ("cache_verifier", "Before serving a cached answer: does it answer the question?"),
)


def _as_dict(value: Any) -> Dict[str, Any]:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    return dict(value) if isinstance(value, dict) else {}


def _decision_model_form_value(value: Any) -> str:
    from ...decision_models import DecisionModelConfig

    try:
        config = DecisionModelConfig.from_value(value)
    except (TypeError, ValueError):
        return ""
    return config.spec if config is not None else ""


def _decision_features_on(agent: Any) -> List[str]:
    """The form keys of the features this agent asks its decision model."""
    routing = _as_dict(getattr(agent, "memory_routing", None))
    switches = {
        "extraction_gate": routing.get("extraction_gate"),
        "dedupe_writes": routing.get("dedupe_writes"),
        "read_routing": _as_dict(getattr(agent, "retrieval_policy", None)).get(
            "read_routing"
        ),
        "tool_selection": _as_dict(getattr(agent, "context_policy", None)).get(
            "tool_selection"
        ),
        "relations": _as_dict(getattr(agent, "memory_consolidation", None)).get(
            "relations"
        ),
        "cache_verifier": _as_dict(getattr(agent, "semantic_cache_config", None)).get(
            "verifier"
        ),
    }
    return [key for key, _label in DECISION_FEATURES if switches.get(key)]


#: The decision features in a few words, for a page that lists the ones an
#: agent has switched on.
DECISION_FEATURE_NAMES = {
    "extraction_gate": "extraction gate",
    "read_routing": "read routing",
    "tool_selection": "tool selection",
    "dedupe_writes": "dedupe",
    "relations": "note relations",
    "cache_verifier": "cached-answer check",
}


def agent_memory_models(agent: Any) -> Dict[str, Any]:
    """The decision model and the memory manager of a saved agent, as a page
    states them: ``{"decision": {"label", "features"} or None, "manager":
    {"label", "title", "note"} or None}``. A feature that names its own
    model, on an agent without one, is listed under that model."""
    from ...decision_models import DecisionModelConfig, resolve
    from ...memory_manager import MemoryManagerConfig

    try:
        own = DecisionModelConfig.from_value(getattr(agent, "decision_model", None))
    except (TypeError, ValueError):
        own = None
    features = _decision_features_on(agent)
    labels = [own.label] if own is not None else []
    if own is None and features:
        switches = {
            **_as_dict(getattr(agent, "memory_routing", None)),
            **{
                "read_routing": _as_dict(getattr(agent, "retrieval_policy", None)).get(
                    "read_routing"
                ),
                "tool_selection": _as_dict(getattr(agent, "context_policy", None)).get(
                    "tool_selection"
                ),
                "relations": _as_dict(getattr(agent, "memory_consolidation", None)).get(
                    "relations"
                ),
                "cache_verifier": _as_dict(
                    getattr(agent, "semantic_cache_config", None)
                ).get("verifier"),
            },
        }
        for key in features:
            try:
                config = resolve(switches.get(key))
            except (TypeError, ValueError):
                config = None
            if config is not None and config.label not in labels:
                labels.append(config.label)
    decision = None
    if labels or features:
        decision = {
            "label": ", ".join(labels) or "automatic",
            "features": [DECISION_FEATURE_NAMES[key] for key in features],
        }

    try:
        config = MemoryManagerConfig.from_value(getattr(agent, "memory_manager", None))
    except (TypeError, ValueError):
        config = None
    manager = None
    if config is not None:
        after_turns = (
            _as_dict(getattr(agent, "memory_routing", None)).get("manager") is not False
        )
        manager = {
            "label": config.label,
            "title": str(config.model) if config.backend == "local" else "",
            "note": "" if after_turns else "not used after turns",
        }
    return {"decision": decision, "manager": manager}


def _decision_model_value(value: Optional[str], existing: Any = None) -> Any:
    """The decision model to save: None is none. A function passed in code
    is saved by name, and the form keeps it."""
    from ...decision_models import DecisionModelConfig

    if value is None:  # an older form without the select keeps what it had
        return existing
    text = _to_text(value).strip()
    if not text:
        return None
    try:
        config = DecisionModelConfig.from_value(text)
    except (TypeError, ValueError):
        return existing
    return config.to_dict() if config else None


async def _decision_features_posted(
    request: Request, memory_models_form: str
) -> Optional[List[str]]:
    """The decision-feature switches the form posted; None from a form
    without the Memory models group (the saved switches stay)."""
    if not memory_models_form:
        return None
    form = await request.form()
    return [
        key
        for key, _label in DECISION_FEATURES
        if _parse_bool(form.get(f"decision_{key}"))
    ]


def _switched(
    data: Any, key: str, on: bool, extra: Tuple[str, ...] = ()
) -> Dict[str, Any]:
    """``data`` with the switch ``key`` on (a model named in code stays) or
    off (with its ``extra`` settings)."""
    value = _as_dict(data)
    if on:
        if not value.get(key):
            value[key] = True
    else:
        for name in (key, *extra):
            value.pop(name, None)
    return value


def _with_decision_features(
    checked: Iterable[str],
    *,
    memory_routing: Any,
    retrieval_policy: Any,
    context_policy: Any,
    memory_consolidation: Any,
    semantic_cache_config: Any,
) -> Dict[str, Any]:
    """Each setting a decision-feature switch lives in, with the form's
    switches applied; None where nothing is left to save."""
    from ...memagent.memory_routing import MemoryRoutingConfig

    on = set(checked)
    routing = _switched(
        memory_routing, "extraction_gate", "extraction_gate" in on, ("gate_threshold",)
    )
    routing = _switched(routing, "dedupe_writes", "dedupe_writes" in on)
    routing_value = None
    if routing:
        config = MemoryRoutingConfig.from_value(routing)
        routing_value = config.to_dict() if config.worth_saving else None

    policy = _switched(
        retrieval_policy, "read_routing", "read_routing" in on, ("read_threshold",)
    )
    context = _switched(
        context_policy,
        "tool_selection",
        "tool_selection" in on,
        ("tool_selection_margin",),
    )
    consolidation = _as_dict(memory_consolidation)
    if consolidation or "relations" in on:
        consolidation.setdefault("enabled", False)
        consolidation = _switched(consolidation, "relations", "relations" in on)
        if not consolidation.get("enabled") and not consolidation.get("relations"):
            consolidation = {}

    cache = _as_dict(semantic_cache_config)
    verify = "cache_verifier" in on
    if bool(cache.get("verifier")) != verify:
        # The cache's default line moves with the verifier (0.7 with one,
        # 0.9 without); a saved default would pin the old one.
        if cache.get("similarity_threshold") in (0.7, 0.78, 0.9):
            cache.pop("similarity_threshold", None)
    cache = _switched(cache, "verifier", verify)
    if cache.get("verifier") is None:
        cache.pop("verifier", None)

    return {
        "memory_routing": routing_value,
        "retrieval_policy": policy or None,
        "context_policy": context or None,
        "memory_consolidation": consolidation or None,
        "semantic_cache_config": cache or None,
    }


def _reranker_form_value(reranker: Any) -> str:
    if reranker is None:
        return ""
    if reranker.provider == "off":
        return "off"
    if reranker.provider == "finetuned":
        return f"finetuned:{reranker.run_id}"
    if reranker.provider == "custom":
        return f"custom:{reranker.model}" if reranker.model else "custom"
    return f"{reranker.provider}:{reranker.model_name}"


def _memory_routing_form_value(routing: Any) -> str:
    if not routing.enabled:
        return ""
    if routing.router == "openai_decisions":
        from ...memagent.memory_routing import DEFAULT_DECISIONS_MODEL

        return f"openai_decisions:{routing.model or DEFAULT_DECISIONS_MODEL}"
    if routing.router == "finetuned" and routing.run_id:
        return f"finetuned:{routing.run_id}"
    return routing.router


def _reranker_value(value: Optional[str], existing: Any = None) -> Any:
    """The reranker to save: None follows the store."""
    from ...reranking import RerankerConfig

    if value is None:  # an older form without the select keeps what it had
        return existing
    try:
        config = RerankerConfig.from_value(_to_text(value).strip() or None)
    except (TypeError, ValueError):
        return existing
    return config.to_dict() if config else None


def _memory_routing_value(
    value: Optional[str], capture: Optional[str], existing: Any = None
) -> Any:
    """The memory-routing setting to save: None is off."""
    from ...memagent.memory_routing import MemoryRoutingConfig

    if value is None:
        return existing
    try:
        config = MemoryRoutingConfig.from_value(_to_text(value).strip() or None)
    except (TypeError, ValueError):
        return existing
    kept = existing if isinstance(existing, dict) else {}
    # Entity capture, the extraction gate and write dedupe are set in code,
    # not on the form: keep what is saved.
    in_code = {
        key: kept[key]
        for key in (
            "entity_capture",
            "extraction_gate",
            "gate_threshold",
            "dedupe_writes",
            "manager",
        )
        if kept.get(key) is not None
    }
    if not config.enabled:
        if not in_code:
            return None
        return MemoryRoutingConfig(**in_code).to_dict()
    return MemoryRoutingConfig.from_value(
        {
            **config.to_dict(),
            "min_confidence": kept.get("min_confidence", config.min_confidence),
            "capture_turns": _parse_bool(capture),
            **in_code,
        }
    ).to_dict()


def _memory_model_choices(
    agent_id: Optional[str],
    reranker: str = "",
    memory_routing: str = "",
    decision_model: str = "",
    memory_manager: str = "",
) -> Dict[str, Any]:
    """Options for the reranker and memory-routing selects: hosted models
    (marked when their key is missing), runs fine-tuned in this store, and
    the agent's current value even when it is none of those."""
    from ...memagent.memory_routing import DEFAULT_DECISIONS_MODEL
    from ...reranking import PROVIDERS, available

    keys = available()
    runs: List[Dict[str, Any]] = []
    store_reranker = None
    own: Dict[str, Any] = {}
    provider = _state.get("provider")
    if provider is not None:
        try:
            from ...finetune import FineTuning
            from ...finetune import agent_models as per_agent

            service = FineTuning(provider)
            runs = [run for run in service.runs() if run.get("status") == "succeeded"]
            if agent_id:
                own = {
                    job: per_agent.choice(provider, agent_id, job)
                    for job in per_agent.JOBS
                }
        except Exception:
            runs = []
    store_path = os.environ.get("MEMORIZZ_RERANKER_MODEL", "").strip()
    if store_path:
        store_reranker = Path(store_path).name or store_path

    def run_label(run: Dict[str, Any]) -> str:
        return f"{run.get('label') or run.get('run_id')} ({_to_text(run.get('run_id'))[:8]})"

    def needs_key(name: str) -> str:
        if keys.get(name):
            return ""
        env = PROVIDERS[name]["env"]
        return f" (needs {env})" if env else " (needs torch and transformers)"

    own_reranker = own.get("reranking") or {}
    follow = (
        f"Follow the store (fine-tuning page: {own_reranker.get('label') or own_reranker.get('run_id')})"
        if own_reranker.get("mode") == "run"
        else "Follow the store (fine-tuning page: off)"
        if own_reranker.get("mode") == "off"
        else f"Follow the store ({store_reranker})"
        if store_reranker
        else "Follow the store (none set)"
    )
    reranker_groups = [
        {
            "label": None,
            "options": [
                {"value": "", "label": follow},
                {"value": "off", "label": "Off"},
            ],
        },
        {
            "label": "Hosted",
            "options": [
                {
                    "value": f"{name}:{model}",
                    "label": f"{spec['title']} · {model}{needs_key(name)}",
                }
                for name, spec in PROVIDERS.items()
                if spec["env"]
                for model in spec["models"]
            ],
        },
        {
            "label": "On this machine",
            "options": [
                {
                    "value": f"{name}:{model}",
                    "label": f"{spec['title']} · {model}{needs_key(name)}",
                }
                for name, spec in PROVIDERS.items()
                if not spec["env"]
                for model in spec["models"]
            ],
        },
    ]
    tuned = [
        {"value": f"finetuned:{run['run_id']}", "label": run_label(run)}
        for run in runs
        if run.get("job") == "reranking"
    ]
    if tuned:
        reranker_groups.append({"label": "Fine-tuned in this store", "options": tuned})

    routing_groups = [
        {
            "label": None,
            "options": [
                {"value": "", "label": "Off"},
                {
                    "value": "auto",
                    "label": "Automatic (a fine-tuned router, else OpenAI Decisions, else the background model)",
                },
            ],
        },
        {
            "label": "Routers",
            "options": [
                {
                    "value": f"openai_decisions:{DEFAULT_DECISIONS_MODEL}",
                    "label": f"OpenAI Decisions · {DEFAULT_DECISIONS_MODEL}{needs_key('openai_decisions')}",
                },
                {"value": "llm", "label": "The background model"},
                {"value": "finetuned", "label": "The store's fine-tuned router"},
            ],
        },
    ]
    tuned = [
        {"value": f"finetuned:{run['run_id']}", "label": run_label(run)}
        for run in runs
        if run.get("job") == "memory_routing"
    ]
    if tuned:
        routing_groups.append({"label": "Fine-tuned in this store", "options": tuned})

    decision_groups = _decision_model_groups(runs)
    for groups, current in (
        (reranker_groups, reranker),
        (routing_groups, memory_routing),
        (decision_groups, decision_model),
    ):
        values = {option["value"] for group in groups for option in group["options"]}
        if current and current not in values:
            groups.append(
                {"label": "Current", "options": [{"value": current, "label": current}]}
            )
    return {
        "reranker": reranker_groups,
        "memory_routing": routing_groups,
        "decision_model": decision_groups,
        "memory_manager": _memory_manager_groups(runs, provider, memory_manager),
        "decision_features": [
            {"value": key, "label": label} for key, label in DECISION_FEATURES
        ],
    }


def _decision_model_groups(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Options for the decision-model select: none, automatic, the background
    model, d1 on this machine, the hosted ones (marked when their key is
    missing) and decision models fine-tuned in this store."""
    from ...decision_models import BACKENDS, HOSTED_MODELS, SYSTEM_ONE
    from ...reranking import _local_ready

    def needs(env: Optional[str]) -> str:
        return "" if not env or os.environ.get(env) else f" (needs {env})"

    hosted = [
        {
            "value": f"{name}:{model}",
            "label": f"{BACKENDS[name]['title']} · {model}"
            + needs(BACKENDS[name]["env"]),
        }
        for name in (*SYSTEM_ONE, "openai_decisions")
        for model in HOSTED_MODELS.get(name, (BACKENDS[name]["model"],))
    ]
    groups = [
        {
            "label": None,
            "options": [
                {"value": "", "label": "None"},
                {
                    "value": "auto",
                    "label": "Automatic (OpenAI Decisions with an OpenAI key, "
                    "else the background model)",
                },
                {"value": "llm", "label": "The background model"},
            ],
        },
        {
            "label": "On this machine",
            "options": [
                {
                    "value": "d1",
                    "label": f"Liquid d1 · {BACKENDS['d1']['model']}"
                    + ("" if _local_ready() else " (needs torch and transformers)"),
                }
            ],
        },
        {"label": "Hosted", "options": hosted},
    ]
    tuned = [
        {
            "value": f"finetuned:{run['run_id']}",
            "label": f"{run.get('label') or run.get('run_id')} "
            f"({_to_text(run.get('run_id'))[:8]})",
        }
        for run in runs
        if run.get("kind") == "decision"
    ]
    if tuned:
        groups.append({"label": "Fine-tuned in this store", "options": tuned})
    return groups


_BACKGROUND_PROVIDERS = (
    "openai",
    "anthropic",
    "gemini",
    "openrouter",
    "liquid",
    "azure",
    "ollama",
    "huggingface",
    "mlx",
    "local-openai",
)


def _parse_background_model(
    spec: Optional[str], chat_config: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """``provider:model``, or a model of the chat provider; blank is none."""
    text = _to_text(spec).strip()
    if not text:
        return None
    chat = {
        key: value
        for key, value in dict(chat_config or {}).items()
        if key not in {"model", "deployment_name", "api_key"}
    }
    head, _, rest = text.partition(":")
    if head.lower() in _BACKGROUND_PROVIDERS and rest.strip():
        provider = head.lower()
        base = chat if chat.get("provider") == provider else {}
        return {**base, "provider": provider, "model": rest.strip()}
    return {**chat, "model": text}


def _retrieval_policy_with_privacy(
    policy: Optional[Dict[str, Any]],
    sealed: bool,
    entity_scope: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Seal (or unseal) every conversation: nothing crosses between them.

    ``entity_scope`` (memory, thread, disabled) applies when not sealed;
    None leaves the stored one as it is.
    """
    current = dict(policy or {})
    if sealed:
        current.update(conversation_scope="thread", entity_scope="thread")
        return current
    if (
        current.get("conversation_scope") == "thread"
        and current.get("entity_scope") == "thread"
    ):
        current["conversation_scope"] = "memory"
        current.pop("entity_scope", None)
    scope = _to_text(entity_scope).strip().lower()
    if scope in {"thread", "disabled"}:
        current["entity_scope"] = scope
    elif scope == "memory":
        current.pop("entity_scope", None)
    return current or None


def _voice_form_values(agent: Any = None) -> Dict[str, Any]:
    """The agent form's voice fields, from a stored agent (or the defaults)."""
    from ...voice import DEFAULT_VOICE_PROVIDER

    config = _as_dict(getattr(agent, "voice_config", None)) if agent else {}
    return {
        "voice": bool(getattr(agent, "voice", False)) if agent else False,
        "voice_provider": config.get("provider") or DEFAULT_VOICE_PROVIDER,
        "voice_name": config.get("voice") or "",
    }


def _observability_form_values(agent: Any = None) -> Dict[str, Any]:
    """The agent form's observability fields, from a stored agent (or the
    defaults: traces on, kept in MemoRizz)."""
    config = _as_dict(getattr(agent, "observability_config", None)) if agent else {}
    return {
        "observability": getattr(agent, "observability", None) is not False
        if agent
        else True,
        "observability_provider": config.get("provider") or "memorizz",
        "observability_org": config.get("org") or "",
        "observability_project": config.get("project") or "",
        "observability_include_content": bool(config.get("include_content")),
    }


def _observability_value(
    posted: Optional[str],
    enabled: Optional[str],
    provider: Optional[str],
    org: Optional[str],
    project: Optional[str],
    include_content: Optional[str],
    existing: Any = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """``(observability, observability_config)`` from the form.

    A form without the section (``posted`` empty: an older page, a template)
    changes nothing. Settings the form does not show (a custom link, the
    environment, the sample rate) are kept from the stored configuration when
    the provider is unchanged."""
    from ...observability.providers import ObservabilityConfig, registered_providers

    kept = _as_dict(getattr(existing, "observability_config", None))
    if not posted:
        was_on = getattr(existing, "observability", None) is not False
        return (was_on if existing is not None else True), (kept or None)
    chosen = str(provider or "").strip().lower()
    if chosen not in registered_providers():
        chosen = "memorizz"
    is_on = _parse_bool(enabled)
    config: Dict[str, Any] = dict(kept) if kept.get("provider") == chosen else {}
    config["provider"] = chosen
    if chosen == "memorizz":
        # The built-in provider has nothing to configure here.
        return is_on, (config if len(config) > 1 else None)
    for key, value in (("org", org), ("project", project)):
        text = str(value or "").strip()
        if text:
            config[key] = text
        else:
            config.pop(key, None)
    config["include_content"] = _parse_bool(include_content)
    try:
        return is_on, ObservabilityConfig.from_value(config).to_dict()
    except ValueError:
        return is_on, {"provider": chosen}


def _voice_value(
    enabled: Optional[str],
    provider: Optional[str],
    name: Optional[str],
    existing: Any = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """``(voice, voice_config)`` from the form. Settings the form does not
    show (models, provider options) are kept from the stored configuration
    when the provider is unchanged."""
    from ...voice import DEFAULT_VOICE_PROVIDER, VOICE_PROVIDERS, VoiceConfig

    chosen = str(provider or "").strip().lower()
    if chosen not in VOICE_PROVIDERS:
        chosen = DEFAULT_VOICE_PROVIDER
    kept = _as_dict(existing)
    config: Dict[str, Any] = dict(kept) if kept.get("provider") == chosen else {}
    config["provider"] = chosen
    voice_name = str(name or "").strip()
    if voice_name:
        config["voice"] = voice_name
    else:
        config.pop("voice", None)
    is_on = _parse_bool(enabled)
    try:
        normalised = VoiceConfig.from_value(config).to_dict()
    except ValueError:
        normalised = {"provider": chosen}
    # Nothing chosen and voice off: store no configuration at all.
    if not is_on and normalised == {"provider": DEFAULT_VOICE_PROVIDER} and not kept:
        return False, None
    return is_on, normalised


def _persona_learning_value(
    enabled: Optional[str],
    every_n_turns: Optional[str],
    auto_apply: Optional[str],
    existing: Any = None,
) -> Optional[Dict[str, Any]]:
    from ...learning.persona_learning import PersonaLearningConfig

    if not _parse_bool(enabled):
        return None
    value = dict(existing) if isinstance(existing, dict) else {}
    value["enabled"] = True
    try:
        turns = int(_to_text(every_n_turns).strip())
    except ValueError:
        turns = 0
    if turns >= 1:
        value["every_n_turns"] = turns
    value["auto_apply"] = _parse_bool(auto_apply)
    return PersonaLearningConfig.from_value(value).to_dict()


def _prospection_form_values(agent: Any) -> Dict[str, Any]:
    """Template values for the Prospection section on agent_form.html."""
    from ...prospection import ProspectionPolicy

    raw = getattr(agent, "prospection", None)
    if raw is None:
        raw = getattr(agent, "proactive", None)
    try:
        policy = ProspectionPolicy.from_value(raw)
    except ValueError:
        policy = ProspectionPolicy.off()
    return {
        "prospection_enabled": policy.enabled,
        "prospection_level": policy.level if policy.enabled else "off",
        "prospection_tick_mode": policy.tick_mode,
        "prospection_clock_interval_minutes": policy.clock_interval_minutes,
        "prospection_token_budget_per_day": policy.token_budget_per_day,
        "prospection_adaptive_budget": policy.adaptive_budget,
        "prospection_min_score": policy.min_score,
        "prospection_top_k_to_main_thread": policy.top_k_to_main_thread,
        "prospection_default_expiry_hours": policy.default_expiry_hours,
        "prospection_shadow": policy.shadow,
        "prospection_surface_to_main_thread": policy.surface_to_main_thread,
        "prospection_scan": bool(policy.scan_tools),
        "prospection_allow_external_actions": policy.allow_external_actions,
        "prospection_predict": policy.predict,
    }


def _prospection_value(
    prospection_form: str,
    level: Optional[str],
    tick_mode: Optional[str],
    clock_interval_minutes: Optional[str],
    token_budget_per_day: Optional[str],
    adaptive_budget: Optional[str],
    min_score: Optional[str],
    top_k_to_main_thread: Optional[str],
    default_expiry_hours: Optional[str],
    shadow: Optional[str],
    surface_to_main_thread: Optional[str],
    scan: Optional[str],
    allow_external_actions: Optional[str],
    predict: Optional[str],
    existing: Any = None,
) -> Optional[Dict[str, Any]]:
    from ...prospection import ProspectionPolicy

    if not prospection_form:
        if existing is None:
            return None
        try:
            p = ProspectionPolicy.from_value(existing)
            return p.to_dict() if p.enabled else None
        except ValueError:
            return None

    chosen_level = _to_text(level).strip().lower() or "off"
    if chosen_level in ("off", "none", "false"):
        return None
    settings: Dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    settings.pop("auto_run_max_risk_tier", None)
    settings.pop("scan_interval_seconds", None)
    settings["enabled"] = True
    settings["level"] = "high" if chosen_level == "ultra" else chosen_level
    if chosen_level == "ultra":
        settings["predict"] = True
    else:
        settings["predict"] = _parse_bool(predict)
    chosen_tick = _to_text(tick_mode).strip().lower()
    if chosen_tick in ("event", "clock", "async"):
        settings["tick_mode"] = chosen_tick
    try:
        interval = int(_to_text(clock_interval_minutes).strip())
        if interval >= 1:
            settings["clock_interval_minutes"] = interval
    except ValueError:
        pass
    try:
        budget = int(_to_text(token_budget_per_day).strip())
        if budget >= 0:
            settings["token_budget_per_day"] = budget
    except ValueError:
        pass
    try:
        score = float(_to_text(min_score).strip())
        if 0.0 <= score <= 1.0:
            settings["min_score"] = score
    except ValueError:
        pass
    try:
        top_k = int(_to_text(top_k_to_main_thread).strip())
        if top_k >= 0:
            settings["top_k_to_main_thread"] = top_k
    except ValueError:
        pass
    try:
        expiry = int(_to_text(default_expiry_hours).strip())
        if expiry >= 1:
            settings["default_expiry_hours"] = expiry
    except ValueError:
        pass
    settings["adaptive_budget"] = _parse_bool(adaptive_budget)
    settings["shadow"] = _parse_bool(shadow)
    settings["surface_to_main_thread"] = _parse_bool(surface_to_main_thread)
    settings["scan_tools"] = ("*",) if _parse_bool(scan) else ()
    settings["allow_external_actions"] = _parse_bool(allow_external_actions)
    return ProspectionPolicy.from_value(settings).to_dict()


def _memory_consolidation_value(
    enabled: Optional[str],
    every_n_turns: Optional[str],
    auto_apply: Optional[str],
    existing: Any = None,
) -> Optional[Dict[str, Any]]:
    from ...learning.consolidation import ConsolidationConfig

    if not _parse_bool(enabled):
        return None
    value = dict(existing) if isinstance(existing, dict) else {}
    value["enabled"] = True
    try:
        turns = int(_to_text(every_n_turns).strip())
    except ValueError:
        turns = 0
    if turns >= 1:
        value["every_n_turns"] = turns
    value["auto_apply"] = _parse_bool(auto_apply)
    return ConsolidationConfig.from_value(value).to_dict()


def _parse_default_timezone(
    default_timezone: str, error: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """The Default timezone field: blank is unset; an unknown zone is the
    form's error unless an earlier check already set one."""
    default_timezone_value = _to_text(default_timezone).strip() or None
    if not error and default_timezone_value:
        try:
            from ...automation.schedule import validate_timezone_name

            validate_timezone_name(default_timezone_value)
        except Exception as exc:
            error = str(exc)
    return default_timezone_value, error


def _whatsapp_form_values(
    whatsapp_enabled: Optional[str], whatsapp_welcome_message: str
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """The WhatsApp toggle and, when it is on, the config the agent stores."""
    enabled = _parse_bool(whatsapp_enabled)
    config = None
    if enabled:
        config = {
            "welcome_message": _to_text(whatsapp_welcome_message).strip() or None,
            "auto_reply_enabled": True,
            "timeout_seconds": 60,
        }
    return enabled, config


def _parse_harness_form_fields(
    meta_harness_mode: str,
    default_harness: str,
    harness_workspace: str,
    error: Optional[str],
) -> Tuple[str, str, str, Optional[str]]:
    """Normalise the Harness fields: mode, default harness, workspace.

    The checks run in that order and the first error wins, so an error an
    earlier section set comes back unchanged (and the workspace is then
    left as typed, not resolved).
    """
    meta_harness_mode_value = _to_text(meta_harness_mode).strip().lower()
    if meta_harness_mode_value not in {"", "delegate", "runtime"} and not error:
        error = "Meta-harness mode must be disabled, delegate, or runtime"
    default_harness_value = (
        _to_text(default_harness).strip().lower().replace("_", "-") or "auto"
    )
    if default_harness_value not in DEFAULT_HARNESS_CHOICES and not error:
        error = "Default harness must be auto, codex, claude-code, openhands, deepseek, pi, hermes, or native"
    harness_workspace_value = _to_text(harness_workspace).strip()
    if harness_workspace_value and not error:
        try:
            resolved_harness_workspace = (
                Path(harness_workspace_value).expanduser().resolve(strict=True)
            )
            if not resolved_harness_workspace.is_dir():
                raise ValueError("not a directory")
            harness_workspace_value = str(resolved_harness_workspace)
        except (OSError, ValueError):
            error = "Harness workspace must be an existing directory"
    return (
        meta_harness_mode_value,
        default_harness_value,
        harness_workspace_value,
        error,
    )


def _render_agent_form(
    request: Request,
    *,
    error: Optional[str],
    form_data: Dict[str, Any],
    agent_id: Optional[str] = None,
):
    """Render ``agent_form.html`` with the chrome every create/edit response shares.

    ``agent_id`` set means the edit form (its title, action and the agent nav);
    unset means the create form. ``form_data`` holds the field values.
    """
    is_edit = agent_id is not None
    context: Dict[str, Any] = {
        "request": request,
        "provider_type": _state["provider_type"],
        "connection_info": _state["connection_info"],
    }
    if is_edit:
        context["agents_nav"] = _build_agent_nav_items(active_agent_id=agent_id)
        context["active_agent_id"] = agent_id
    else:
        context["agent_templates"] = _template_cards()
    context["builder_context"] = _builder_context(agent_id, form_data)
    context.update(
        {
            "active_page": "agents",
            "form_title": "Edit Agent" if is_edit else "Create Agent",
            "form_action": f"/agents/{agent_id}/edit" if is_edit else "/agents/new",
            "is_edit": is_edit,
            "error": error,
            **form_data,
        }
    )
    return templates.TemplateResponse("agent_form.html", context)


@router.get("/agents", response_class=HTMLResponse)
async def agents_list(
    request: Request,
    window: str = "7d",
    load: bool = False,
    start: Optional[str] = None,
    end: Optional[str] = None,
):
    """Fleet monitor: every agent with its run health, plus a quick chat."""
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)

    from datetime import datetime, timezone

    from starlette.concurrency import run_in_threadpool

    from ...observability.overview import WINDOWS
    from .. import dashboard as dash

    now = datetime.now(timezone.utc)
    health = await run_in_threadpool(
        dash.load_run_health,
        request,
        window,
        now=now,
        action="agents_fleet",
        load=load,
        start=start,
        end=end,
    )

    sort_by = _normalize_agent_sort_option(request.query_params.get("sort_by"))
    agents = []
    last_run_by_agent: Dict[str, float] = {}
    agent_copies: Dict[str, int] = {}
    try:
        agents, agent_copies = _unique_agents(_state["provider"].list_memagents())
        last_run_by_agent = _load_agent_last_run_map(agents)
        if sort_by == AGENT_SORT_LAST_CREATED:
            agents = _sort_agents_by_created_at_desc(agents)
        else:
            agents = _sort_agents_by_last_run_desc(
                agents, last_run_by_agent=last_run_by_agent
            )
    except Exception as e:
        logger.error(f"Failed to list agents: {e}")

    agent_threads = _build_agent_threads_map(agents)
    agent_recent_messages, agent_default_memory_ids = _build_agent_recent_messages(
        agents,
        thread_rows_by_agent=agent_threads,
        per_agent_limit=5,
    )
    agent_tool_counts = _build_agent_tool_count_map(agents)

    # Get active WhatsApp agent
    active_whatsapp_agent_id = None
    try:
        from memorizz.channels.whatsapp.settings import WhatsAppSettings

        settings = WhatsAppSettings(_state["provider"])
        active_whatsapp_agent_id = settings.get_active_agent_id()
    except Exception:
        pass

    return templates.TemplateResponse(
        "agents.html",
        {
            "request": request,
            "provider_type": _state["provider_type"],
            "connection_info": _state["connection_info"],
            "agents": agents,
            "fleet": {
                row["agent_id"]: row for row in _fleet_rows(agents, health["overview"])
            },
            "fleet_overview": _with_duplicate_notes(
                health["overview"],
                agent_copies,
                [_to_text(getattr(agent, "agent_id", "")).strip() for agent in agents],
            ),
            "agent_copies": agent_copies,
            "fleet_error": health["error"],
            "fleet_deferred": health["deferred"],
            "window": health["span"]["key"],
            "windows": list(WINDOWS),
            "span": health["span"],
            "coverage": health["coverage"],
            "loaded": load,
            "generated_at": now,
            **dash.template_helpers(),
            "agent_recent_messages": agent_recent_messages,
            "agent_default_memory_ids": agent_default_memory_ids,
            "agent_threads": agent_threads,
            "agent_tool_counts": agent_tool_counts,
            "sort_by": sort_by,
            "agents_nav": _build_agent_nav_items(
                active_agent_id=None,
                agents=agents,
                last_run_by_agent=last_run_by_agent,
            ),
            "active_page": "agents",
            "active_whatsapp_agent_id": active_whatsapp_agent_id,
        },
    )


@router.post("/agents/{agent_id}/favorite")
async def agent_toggle_favorite(
    agent_id: str,
    redirect_to: str = Form("/agents"),
    is_favorite: Optional[str] = Form(None),
):
    """Toggle or set an agent favorite flag."""
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)

    existing = _state["provider"].retrieve_memagent(agent_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Agent not found")

    if is_favorite is None:
        next_value = not bool(getattr(existing, "is_favorite", False))
    else:
        next_value = _parse_bool(is_favorite)

    updated = existing.model_copy(
        update={
            "agent_id": agent_id,
            "is_favorite": next_value,
        }
    )

    try:
        _state["provider"].store_memagent(updated)
    except Exception as exc:
        logger.error("Failed to update favorite for agent %s: %s", agent_id, exc)
        raise HTTPException(status_code=500, detail="Failed to update favorite")

    redirect_target = _to_text(redirect_to).strip() or "/agents"
    if not redirect_target.startswith("/"):
        redirect_target = f"/agents/{agent_id}/playground"
    return RedirectResponse(url=redirect_target, status_code=302)


def _default_sandbox_for_form() -> Dict[str, Any]:
    """The sandbox a new agent's form starts on: the default from Settings
    when it can run, else none with the reason. A default that is not set up
    (GraalPy with no executable) would refuse a save the person never chose."""
    default = os.environ.get("MEMORIZZ_DEFAULT_SANDBOX_PROVIDER", "").strip()
    if not default:
        return {"sandbox_provider": "", "sandbox_default_note": ""}
    try:
        problem = _validate_sandbox_provider_choice(default)
    except Exception as exc:
        problem = str(exc)
    if not problem:
        return {"sandbox_provider": default, "sandbox_default_note": ""}
    return {
        "sandbox_provider": "",
        "sandbox_default_note": (
            f"The default sandbox ({default}) is not set up, so this agent "
            "starts with none. Set it up in Settings to use it."
        ),
    }


@router.get("/agents/new", response_class=HTMLResponse)
def agent_create_page(
    request: Request, template: str = "", saved: str = "", deleted: str = ""
):
    """Show form to create a new agent; ``?template=<key>`` fills it in."""
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)

    from ...memagent.constants import DEFAULT_INSTRUCTION, DEFAULT_MAX_STEPS

    default_llm_provider = _get_default_llm_provider()
    default_llm_model = _get_default_llm_model(default_llm_provider)
    default_skills_marketplace_provider = (
        _normalize_skills_marketplace_provider_name(
            os.environ.get("MEMORIZZ_DEFAULT_SKILLS_MARKETPLACE_PROVIDER", "")
        )
        or ""
    )

    return _render_agent_form(
        request,
        error=None,
        form_data={
            "agent_id": "",
            "agent_name": "",
            "instruction": DEFAULT_INSTRUCTION,
            "application_mode": "assistant",
            "max_steps": DEFAULT_MAX_STEPS,
            "tool_access": "private",
            "semantic_cache": False,
            **_voice_form_values(),
            **_observability_form_values(),
            "tool_cache": False,
            "continual_learning": False,
            "learning_control_plane": False,
            "forgetting": _forgetting_form_values(None),
            "skill_injection_role": "user",
            "continual_learning_require_shadow": False,
            "continual_learning_shadow_evaluation": False,
            "memory_ids_raw": "",
            "persona_name": "",
            "persona_role": "",
            "persona_goals": "",
            "persona_background": "",
            "llm_provider": default_llm_provider,
            "llm_model": default_llm_model,
            "llm_config_json": "",
            **_default_sandbox_for_form(),
            "browser_control_provider": os.environ.get(
                "MEMORIZZ_BROWSER_CONTROL_PROVIDER", ""
            ),
            "meta_harness_mode": "",
            "default_harness": "auto",
            "harness_workspace": "",
            "harness_model": "",
            "internet_provider": os.environ.get(
                "MEMORIZZ_DEFAULT_INTERNET_PROVIDER", ""
            ),
            "skills_marketplace_provider": default_skills_marketplace_provider,
            "enable_entity_memory": True,
            "enable_workflow_memory": False,
            "self_aware": False,
            "self_aware_root_paths": "",
            "self_aware_allow_writes": False,
            "self_aware_allow_deletes": False,
            "automations_enabled": True,
            "default_timezone": _to_text(
                os.environ.get("MEMORIZZ_DEFAULT_TIMEZONE", "")
            ).strip(),
            "agent_tools": [],
            "apply_template": _to_text(template).strip().lower(),
            "template_notice": (
                f"Saved the template {saved.strip()}."
                if saved.strip()
                else f"Deleted the template {deleted.strip()}."
                if deleted.strip()
                else ""
            ),
            **_delegation_form_context("", [], {}),
        },
    )


def _builder_context(
    agent_id: Optional[str], form_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """What the form's overview and code view need: the store this UI is
    connected to (no secrets) and each mode's default memory types."""
    from ...enums import ApplicationMode
    from ..helpers import _default_memory_types_for_mode

    form_data = form_data or {}
    info = _state.get("connection_info") or {}
    provider_type = _to_text(_state.get("provider_type")).strip().lower()
    store: Dict[str, Any] = {"type": provider_type}
    if provider_type == "filesystem":
        store["path"] = _to_text(info.get("path") or info.get("root_path")).strip()
    elif provider_type == "mongodb":
        store["db_name"] = _to_text(info.get("db_name")).strip() or "memorizz"
    elif provider_type == "oracle":
        store["user"] = _to_text(info.get("user")).strip()
        store["dsn"] = _to_text(info.get("dsn")).strip()
    mcp_servers: List[str] = []
    if agent_id and _state.get("provider") is not None:
        try:
            agent = _state["provider"].retrieve_memagent(agent_id)
            mcp_servers = [
                _to_text(server.get("name")).strip()
                for server in (getattr(agent, "mcp_servers", None) or [])
                if isinstance(server, dict) and server.get("name")
            ]
        except Exception:
            mcp_servers = []
    return {
        "agent_id": agent_id or "",
        "store": store,
        "memory_models": _memory_model_choices(
            agent_id,
            form_data.get("reranker", ""),
            form_data.get("memory_routing", ""),
            form_data.get("decision_model", ""),
            form_data.get("memory_manager", ""),
        ),
        "mcp_servers": mcp_servers,
        "mode_memory_types": {
            mode.value: _default_memory_types_for_mode(mode.value)
            for mode in ApplicationMode
        },
    }


def _template_cards() -> List[Dict[str, Any]]:
    from ..agent_templates import template_cards

    return template_cards()


def _attach_template_servers(
    request: Request,
    agent_id: str,
    template: Any,
    google_client_id: str = "",
    google_client_secret: str = "",
) -> None:
    """Attach a template's MCP servers to a new agent."""
    from ...mcp import MCPClientManager
    from ...memagent.templates import template_mcp_servers
    from ..helpers import _load_agent
    from .mcp import _callback_url, _save_servers

    manager = MCPClientManager(owner_id=agent_id, servers=[])
    for server in template_mcp_servers(
        template,
        redirect_uri=_callback_url(request),
        google_client_id=_to_text(google_client_id).strip() or None,
        google_client_secret=_to_text(google_client_secret).strip() or None,
    ):
        manager.upsert_server(server)
    _save_servers(_load_agent(agent_id), manager.server_dicts())


def _agent_mcp_presets(agent_id: str) -> Tuple[str, ...]:
    """The built-in presets an agent's MCP servers were made from. A new agent
    made from it uses the same connectors, so their sign-ins carry over."""
    from ...mcp import catalog as mcp_catalog

    try:
        agent = _state["provider"].retrieve_memagent(agent_id)
    except Exception:
        return ()
    found: List[str] = []
    for server in getattr(agent, "mcp_servers", None) or []:
        match = mcp_catalog.preset_for(server) if isinstance(server, dict) else None
        if match and match[0] not in found:
            found.append(match[0])
    return tuple(found)


def _wants_json(request: Request) -> bool:
    return "application/json" in request.headers.get("accept", "")


@router.post("/agents/templates/save")
async def agent_template_save(request: Request):
    """Save the posted agent form as a template of the user's own."""
    from ...memagent.templates import save_user_template
    from ..agent_templates import find_template, values_from_form

    form = await request.form()
    values = values_from_form(form)
    title = (
        _to_text(form.get("template_title")).strip()
        or values.get("agent_name")
        or values.get("persona_name")
        or ""
    )
    base = find_template(form.get("template_key"))
    mcp_presets = base.mcp_presets if base else ()
    if not mcp_presets and _to_text(form.get("source_agent_id")).strip():
        mcp_presets = _agent_mcp_presets(_to_text(form.get("source_agent_id")).strip())
    try:
        template = save_user_template(
            title,
            values,
            summary=_to_text(form.get("template_summary")).strip(),
            mcp_presets=mcp_presets,
        )
    except ValueError as exc:
        if _wants_json(request):
            return JSONResponse({"detail": str(exc)}, status_code=400)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        logger.error("Failed to save agent template: %s", exc)
        detail = "Could not save the template"
        if _wants_json(request):
            return JSONResponse({"detail": detail}, status_code=500)
        raise HTTPException(status_code=500, detail=detail) from exc
    from urllib.parse import quote

    url = f"/agents/new?template={quote(template.key)}&saved={quote(template.title)}"
    if _wants_json(request):
        return JSONResponse({"key": template.key, "title": template.title, "url": url})
    return RedirectResponse(url=url, status_code=303)


@router.post("/agents/templates/{template_key}/delete")
async def agent_template_delete(request: Request, template_key: str):
    """Delete a template the user saved. Built-in templates stay."""
    from urllib.parse import quote

    from ...memagent.templates import delete_user_template
    from ..agent_templates import find_template

    template = find_template(template_key)
    if template is None or template.builtin:
        raise HTTPException(status_code=404, detail="No saved template by that name")
    delete_user_template(template.key)
    if _wants_json(request):
        return JSONResponse({"deleted": template.key})
    return RedirectResponse(
        url=f"/agents/new?deleted={quote(template.title)}", status_code=303
    )


@router.post("/agents/templates/{template_key}")
async def agent_create_from_template(
    request: Request,
    template_key: str,
    google_client_id: str = Form(""),
    google_client_secret: str = Form(""),
):
    """Create an agent from a template, attach its MCP servers, then open
    Connectors so the user can sign in to each one."""
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)

    from urllib.parse import quote

    from ...memagent.models import MemAgentModel
    from ...memagent.templates import get_template

    try:
        template = get_template(template_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    llm_provider = _get_default_llm_provider()
    llm_config, llm_error = _parse_llm_config(
        llm_provider, _get_default_llm_model(llm_provider), ""
    )
    if llm_error:
        raise HTTPException(status_code=400, detail=llm_error)
    persona = template.persona
    memagent = MemAgentModel(
        instruction=template.instruction,
        application_mode="assistant",
        memory_types=_build_memory_types_for_agent(
            application_mode="assistant",
            enable_entity_memory=template.enable_entity_memory,
            enable_workflow_memory=False,
        ),
        persona=_resolve_persona_for_agent(
            _state["provider"],
            _build_persona_payload(
                persona["name"],
                persona["role"],
                persona["goals"],
                persona["background"],
            ),
            "",
            agent_id=None,
        ),
        llm_config=llm_config,
        automations_enabled=template.automations_enabled,
        default_timezone=_to_text(
            os.environ.get("MEMORIZZ_DEFAULT_TIMEZONE", "")
        ).strip()
        or None,
    )
    try:
        agent_id = _extract_agent_id(
            _state["provider"].store_memagent(memagent), memagent.agent_id
        )
    except Exception as exc:
        logger.error("Failed to create agent from template %s: %s", template.key, exc)
        raise HTTPException(
            status_code=500, detail="Failed to create the agent"
        ) from exc
    if not agent_id:
        raise HTTPException(status_code=500, detail="Failed to create the agent")

    _attach_template_servers(
        request, agent_id, template, google_client_id, google_client_secret
    )
    return RedirectResponse(
        url=f"/connectors?agent_id={quote(agent_id)}&created={quote(template.key)}",
        status_code=303,
    )


FIRST_AGENT_NAME = "Assistant"
FIRST_AGENT_INSTRUCTION = (
    "You are a helpful assistant with long-term memory. Remember what the "
    "user tells you about themselves and their work, and use it in later "
    "conversations. Be direct, and say when you are unsure."
)


@router.post("/playground/first-agent")
async def playground_first_agent(request: Request, prompt: str = Form("")):
    """Make a store's first agent from the playground's first message and
    open the conversation with that message already sent.

    The agent gets the default model and the memory types of an assistant;
    everything about it can be changed afterwards. With an agent already in
    the store nothing is made: the newest one takes the message.
    """
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)
    if _state.get("read_only"):
        raise HTTPException(status_code=403, detail="This console is read-only")

    from urllib.parse import quote

    from starlette.concurrency import run_in_threadpool

    from ...memagent.models import MemAgentModel
    from ..helpers import _list_agents, first_agent_model

    def opened(agent_id: str) -> RedirectResponse:
        message = prompt.strip()
        suffix = f"?prompt={quote(message)}" if message else ""
        return RedirectResponse(
            url=f"/agents/{quote(str(agent_id), safe='')}/playground{suffix}",
            status_code=303,
        )

    existing = await run_in_threadpool(_list_agents)
    if existing:
        # A second submit, or another tab: do not make the same agent twice.
        newest = _sort_agents_by_created_at_desc(list(existing))[0]
        return opened(_extract_agent_identifier(newest))

    chosen = first_agent_model()
    llm_config, llm_error = _parse_llm_config(chosen["provider"], chosen["model"], "")
    if llm_error:
        raise HTTPException(status_code=400, detail=llm_error)
    memagent = MemAgentModel(
        name=FIRST_AGENT_NAME,
        instruction=FIRST_AGENT_INSTRUCTION,
        application_mode="assistant",
        memory_types=_build_memory_types_for_agent(
            application_mode="assistant",
            enable_entity_memory=True,
            enable_workflow_memory=False,
        ),
        llm_config=llm_config,
        default_timezone=_to_text(
            os.environ.get("MEMORIZZ_DEFAULT_TIMEZONE", "")
        ).strip()
        or None,
    )
    try:
        agent_id = _extract_agent_id(
            await run_in_threadpool(_state["provider"].store_memagent, memagent),
            memagent.agent_id,
        )
    except Exception as exc:
        logger.error("Failed to create the first agent: %s", exc)
        raise HTTPException(
            status_code=500, detail="Failed to create the agent"
        ) from exc
    if not agent_id:
        raise HTTPException(status_code=500, detail="Failed to create the agent")
    return opened(agent_id)


@router.post("/agents/new", response_class=HTMLResponse)
async def agent_create_submit(
    request: Request,
    instruction: str = Form(""),
    application_mode: str = Form("assistant"),
    enable_entity_memory: Optional[str] = Form(None),
    enable_workflow_memory: Optional[str] = Form(None),
    max_steps: int = Form(20),
    tool_access: str = Form("private"),
    semantic_cache: Optional[str] = Form(None),
    tool_cache: Optional[str] = Form(None),
    continual_learning: Optional[str] = Form(None),
    learning_control_plane: Optional[str] = Form(None),
    forgetting_scoring_recency_decay_per_hour: Optional[str] = Form(None),
    forgetting_scoring_recency_anchor: Optional[str] = Form(None),
    forgetting_scoring_alpha_recency: Optional[str] = Form(None),
    forgetting_scoring_alpha_importance: Optional[str] = Form(None),
    forgetting_scoring_alpha_relevance: Optional[str] = Form(None),
    forgetting_retention_enabled: Optional[str] = Form(None),
    forgetting_retention_min_retention: Optional[str] = Form(None),
    forgetting_retention_grace_days: Optional[str] = Form(None),
    background_model: Optional[str] = Form(None),
    sealed_conversations: Optional[str] = Form(None),
    entity_scope: Optional[str] = Form(None),
    memory_consolidation: Optional[str] = Form(None),
    consolidation_every_n_turns: Optional[str] = Form(None),
    consolidation_auto_apply: Optional[str] = Form(None),
    persona_learning: Optional[str] = Form(None),
    persona_learning_every_n_turns: Optional[str] = Form(None),
    persona_learning_auto_apply: Optional[str] = Form(None),
    voice: Optional[str] = Form(None),
    voice_provider: Optional[str] = Form(None),
    voice_name: Optional[str] = Form(None),
    prospection_form: str = Form(""),
    prospection_level: Optional[str] = Form(None),
    prospection_tick_mode: Optional[str] = Form(None),
    prospection_clock_interval_minutes: Optional[str] = Form(None),
    prospection_token_budget_per_day: Optional[str] = Form(None),
    prospection_adaptive_budget: Optional[str] = Form(None),
    prospection_min_score: Optional[str] = Form(None),
    prospection_top_k_to_main_thread: Optional[str] = Form(None),
    prospection_default_expiry_hours: Optional[str] = Form(None),
    prospection_shadow: Optional[str] = Form(None),
    prospection_surface_to_main_thread: Optional[str] = Form(None),
    prospection_scan: Optional[str] = Form(None),
    prospection_allow_external_actions: Optional[str] = Form(None),
    prospection_predict: Optional[str] = Form(None),
    observability_form: str = Form(""),
    observability: Optional[str] = Form(None),
    observability_provider: Optional[str] = Form(None),
    observability_org: Optional[str] = Form(None),
    observability_project: Optional[str] = Form(None),
    observability_include_content: Optional[str] = Form(None),
    skill_injection_role: str = Form("user"),
    continual_learning_require_shadow: Optional[str] = Form(None),
    continual_learning_shadow_evaluation: Optional[str] = Form(None),
    memory_ids: str = Form(""),
    agent_name: str = Form(""),
    persona_id: str = Form(""),
    persona_name: str = Form(""),
    persona_role: str = Form(""),
    persona_goals: str = Form(""),
    persona_background: str = Form(""),
    llm_provider: str = Form(DEFAULT_LLM_PROVIDER),
    llm_model: str = Form(DEFAULT_LLM_MODEL_BY_PROVIDER[DEFAULT_LLM_PROVIDER]),
    llm_config_json: str = Form(""),
    sandbox_provider: str = Form(""),
    browser_control_provider: str = Form(""),
    meta_harness_mode: str = Form(""),
    default_harness: str = Form("auto"),
    harness_workspace: str = Form(""),
    harness_model: str = Form(""),
    internet_provider: str = Form(""),
    skills_marketplace_provider: str = Form(""),
    self_aware: Optional[str] = Form(None),
    self_aware_root_paths: str = Form(""),
    self_aware_allow_writes: Optional[str] = Form(None),
    self_aware_allow_deletes: Optional[str] = Form(None),
    automations_enabled: Optional[str] = Form(None),
    default_timezone: str = Form(""),
    whatsapp_enabled: Optional[str] = Form(None),
    whatsapp_welcome_message: str = Form(""),
    delegation_form: str = Form(""),
    delegate_ids: List[str] = Form([]),
    delegation_enabled: Optional[str] = Form(None),
    delegation_max_workers: str = Form(""),
    delegation_consolidation: str = Form("model"),
    delegation_root_fallback: Optional[str] = Form(None),
    template_key: str = Form(""),
    google_client_id: str = Form(""),
    google_client_secret: str = Form(""),
    reranker: Optional[str] = Form(None),
    memory_routing: Optional[str] = Form(None),
    memory_routing_capture: Optional[str] = Form(None),
    memory_models_form: str = Form(""),
    decision_model: Optional[str] = Form(None),
    memory_manager: Optional[str] = Form(None),
    memory_manager_folder: Optional[str] = Form(None),
):
    """Create a new agent using the configured memory provider.

    A form filled from a template with MCP connections attaches them, then
    opens Connectors to sign in to each one."""
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)

    from ...memagent.constants import DEFAULT_INSTRUCTION
    from ...memagent.models import MemAgentModel

    error = None
    llm_config, llm_error = _parse_llm_config(llm_provider, llm_model, llm_config_json)
    if llm_error:
        error = llm_error

    persona_payload = _build_persona_payload(
        persona_name, persona_role, persona_goals, persona_background
    )
    agent_name_value = _to_text(agent_name).strip() or None
    memory_id_list = _parse_memory_ids(memory_ids)
    semantic_cache_enabled = _parse_bool(semantic_cache)
    tool_cache_enabled = _parse_bool(tool_cache)
    continual_learning_enabled = _parse_bool(continual_learning)
    learning_control_plane_enabled = _parse_bool(learning_control_plane)
    learning_control_plane_config_value = {"enabled": learning_control_plane_enabled}
    forgetting_form = {
        "scoring_recency_decay_per_hour": forgetting_scoring_recency_decay_per_hour,
        "scoring_recency_anchor": forgetting_scoring_recency_anchor,
        "scoring_alpha_recency": forgetting_scoring_alpha_recency,
        "scoring_alpha_importance": forgetting_scoring_alpha_importance,
        "scoring_alpha_relevance": forgetting_scoring_alpha_relevance,
        "retention_enabled": forgetting_retention_enabled,
        "retention_min_retention": forgetting_retention_min_retention,
        "retention_grace_days": forgetting_retention_grace_days,
    }
    retrieval_policy_value = _retrieval_policy_with_privacy(
        _retrieval_policy_with_forgetting(None, forgetting_form),
        _parse_bool(sealed_conversations),
        entity_scope,
    )
    background_llm_config_value = _parse_background_model(background_model, llm_config)
    memory_consolidation_value = _memory_consolidation_value(
        memory_consolidation, consolidation_every_n_turns, consolidation_auto_apply
    )
    persona_learning_value = _persona_learning_value(
        persona_learning, persona_learning_every_n_turns, persona_learning_auto_apply
    )
    voice_enabled, voice_config_value = _voice_value(voice, voice_provider, voice_name)
    prospection_value = _prospection_value(
        prospection_form,
        prospection_level,
        prospection_tick_mode,
        prospection_clock_interval_minutes,
        prospection_token_budget_per_day,
        prospection_adaptive_budget,
        prospection_min_score,
        prospection_top_k_to_main_thread,
        prospection_default_expiry_hours,
        prospection_shadow,
        prospection_surface_to_main_thread,
        prospection_scan,
        prospection_allow_external_actions,
        prospection_predict,
    )
    observability_enabled, observability_config_value = _observability_value(
        observability_form,
        observability,
        observability_provider,
        observability_org,
        observability_project,
        observability_include_content,
    )
    if memory_models_form:  # an empty select posts nothing: it means none
        reranker, memory_routing = reranker or "", memory_routing or ""
        decision_model = decision_model or ""
        memory_manager = memory_manager or ""
    reranker_value = _reranker_value(reranker)
    memory_routing_value = _memory_routing_value(memory_routing, memory_routing_capture)
    decision_model_value = _decision_model_value(decision_model)
    memory_manager_error = None
    try:
        memory_manager_value = _memory_manager_value(
            memory_manager, memory_manager_folder
        )
    except ValueError as exc:
        memory_manager_value, memory_manager_error = None, str(exc)
    decision_features = await _decision_features_posted(request, memory_models_form)
    decision_values = _with_decision_features(
        decision_features or (),
        memory_routing=memory_routing_value,
        retrieval_policy=retrieval_policy_value,
        context_policy=None,
        memory_consolidation=memory_consolidation_value,
        semantic_cache_config=None,
    )
    memory_routing_value = decision_values["memory_routing"]
    retrieval_policy_value = decision_values["retrieval_policy"]
    memory_consolidation_value = decision_values["memory_consolidation"]
    continual_learning_require_shadow_value = _parse_bool(
        continual_learning_require_shadow
    )
    continual_learning_shadow_evaluation_value = _parse_bool(
        continual_learning_shadow_evaluation
    )
    (
        continual_learning_config_value,
        continual_learning_config_error,
    ) = _build_continual_learning_config(
        skill_injection_role=skill_injection_role,
        require_shadow=continual_learning_require_shadow_value,
        shadow_evaluation_enabled=continual_learning_shadow_evaluation_value,
    )
    if not error and continual_learning_config_error:
        error = continual_learning_config_error
    enable_entity_memory_value = _parse_bool(enable_entity_memory)
    enable_workflow_memory_value = _parse_bool(enable_workflow_memory)
    self_aware_enabled = _parse_bool(self_aware)
    self_aware_allow_writes_value = _parse_bool(self_aware_allow_writes)
    self_aware_allow_deletes_value = _parse_bool(self_aware_allow_deletes)
    self_aware_root_paths_value = _parse_self_aware_root_paths(self_aware_root_paths)
    self_aware_config_value = _build_self_aware_config(
        root_paths=self_aware_root_paths_value,
        allow_writes=self_aware_allow_writes_value,
        allow_deletes=self_aware_allow_deletes_value,
    )
    automations_enabled_value = _parse_bool(automations_enabled)
    default_timezone_value, error = _parse_default_timezone(default_timezone, error)

    # Delegates (only when the form's Delegates section was posted).
    delegates_value: Optional[List[str]] = None
    delegation_config_value: Optional[Dict[str, Any]] = None
    delegation_form_ctx = _delegation_form_context("", [], {})
    if delegation_form:
        (
            delegate_list,
            delegation_config_value,
            delegation_error,
        ) = _parse_delegation_form(
            None,
            delegate_ids,
            enabled=_parse_bool(delegation_enabled),
            max_workers=delegation_max_workers,
            consolidation=delegation_consolidation,
            root_fallback=_parse_bool(delegation_root_fallback),
            existing_config=None,
        )
        delegates_value = delegate_list or None
        delegation_form_ctx = _delegation_form_context(
            "", delegate_list, delegation_config_value
        )
        if not error and delegation_error:
            error = delegation_error

    whatsapp_enabled_value, whatsapp_config_value = _whatsapp_form_values(
        whatsapp_enabled, whatsapp_welcome_message
    )

    memory_types_value = _build_memory_types_for_agent(
        application_mode=application_mode or "assistant",
        enable_entity_memory=enable_entity_memory_value,
        enable_workflow_memory=enable_workflow_memory_value,
    )
    skills_marketplace_provider_value = (
        _normalize_skills_marketplace_provider_name(skills_marketplace_provider) or ""
    )
    browser_control_provider_value = _normalize_browser_control_provider_name(
        browser_control_provider
    )
    (
        meta_harness_mode_value,
        default_harness_value,
        harness_workspace_value,
        error,
    ) = _parse_harness_form_fields(
        meta_harness_mode, default_harness, harness_workspace, error
    )
    harness_config_value = (
        {
            "workspace": harness_workspace_value,
            "permissions": {"allowed_roots": [harness_workspace_value]},
        }
        if harness_workspace_value
        else {}
    )
    if _to_text(harness_model).strip():
        harness_config_value["model"] = _to_text(harness_model).strip()

    # What was submitted, as the form shows it again when a check fails.
    form_data = {
        "agent_id": "",
        "agent_name": agent_name,
        "instruction": instruction,
        "application_mode": application_mode,
        "max_steps": max_steps,
        "tool_access": tool_access,
        "semantic_cache": semantic_cache_enabled,
        "voice": voice_enabled,
        "voice_provider": (voice_config_value or {}).get("provider") or "livekit",
        "voice_name": (voice_config_value or {}).get("voice") or "",
        **_prospection_form_values(SimpleNamespace(prospection=prospection_value)),
        "observability": observability_enabled,
        "observability_provider": (observability_config_value or {}).get("provider")
        or "memorizz",
        "observability_org": (observability_config_value or {}).get("org") or "",
        "observability_project": (observability_config_value or {}).get("project")
        or "",
        "observability_include_content": bool(
            (observability_config_value or {}).get("include_content")
        ),
        "tool_cache": tool_cache_enabled,
        "continual_learning": continual_learning_enabled,
        "learning_control_plane": learning_control_plane_enabled,
        "skill_injection_role": skill_injection_role,
        "continual_learning_require_shadow": continual_learning_require_shadow_value,
        "continual_learning_shadow_evaluation": (
            continual_learning_shadow_evaluation_value
        ),
        "memory_ids_raw": memory_ids,
        "persona_id": persona_id,
        "persona_name": persona_name,
        "persona_role": persona_role,
        "persona_goals": persona_goals,
        "persona_background": persona_background,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_config_json": llm_config_json,
        "sandbox_provider": sandbox_provider,
        "browser_control_provider": browser_control_provider_value,
        "meta_harness_mode": meta_harness_mode_value,
        "default_harness": default_harness_value,
        "harness_workspace": harness_workspace_value,
        "harness_model": _to_text(harness_model).strip(),
        "internet_provider": internet_provider,
        "skills_marketplace_provider": skills_marketplace_provider_value,
        "enable_entity_memory": enable_entity_memory_value,
        "enable_workflow_memory": enable_workflow_memory_value,
        "self_aware": self_aware_enabled,
        "self_aware_root_paths": self_aware_root_paths,
        "self_aware_allow_writes": self_aware_allow_writes_value,
        "self_aware_allow_deletes": self_aware_allow_deletes_value,
        "automations_enabled": automations_enabled_value,
        "default_timezone": default_timezone,
        "agent_tools": [],
        "template_key": _to_text(template_key).strip(),
        "reranker": _to_text(reranker).strip(),
        "memory_routing": _to_text(memory_routing).strip(),
        "memory_routing_capture": _parse_bool(memory_routing_capture)
        if memory_routing is not None
        else True,
        "decision_model": _to_text(decision_model).strip(),
        "decision_features": list(decision_features or ()),
        "memory_manager": _to_text(memory_manager).strip(),
        "memory_manager_folder": _to_text(memory_manager_folder).strip(),
        **delegation_form_ctx,
    }

    error = error or memory_manager_error
    if error:
        return _render_agent_form(request, error=error, form_data=form_data)

    instruction_value = instruction.strip() if instruction else ""
    sandbox_value = sandbox_provider.strip() if sandbox_provider else None
    browser_control_value = browser_control_provider_value or None
    browser_control_config = _build_browser_control_config(browser_control_value)
    internet_value = _normalize_internet_provider_name(internet_provider) or None
    internet_config = _build_internet_provider_config(internet_value)
    skills_marketplace_value = skills_marketplace_provider_value or None
    skills_marketplace_config = _build_skills_marketplace_provider_config(
        skills_marketplace_value
    )
    self_aware_validation_error = _validate_self_aware_config(self_aware_config_value)
    sandbox_validation_error = _validate_sandbox_provider_choice(sandbox_value)
    browser_control_validation_error = _validate_browser_control_choice(
        browser_control_value, browser_control_config
    )
    internet_validation_error = _validate_internet_provider_choice(
        internet_value, internet_config
    )
    skills_marketplace_validation_error = _validate_skills_marketplace_provider_choice(
        skills_marketplace_value,
        skills_marketplace_config,
    )
    if (
        sandbox_validation_error
        or browser_control_validation_error
        or internet_validation_error
        or skills_marketplace_validation_error
        or self_aware_validation_error
    ):
        return _render_agent_form(
            request,
            error=(
                sandbox_validation_error
                or browser_control_validation_error
                or internet_validation_error
                or skills_marketplace_validation_error
                or self_aware_validation_error
            ),
            form_data=form_data,
        )

    # Reconcile persona with PERSONAS collection: reuse/update linked
    # record, or store a new one so it shows up in the saved-personas picker.
    persona_payload = _resolve_persona_for_agent(
        _state["provider"],
        persona_payload,
        persona_id,
        agent_id=None,
    )

    memagent = MemAgentModel(
        name=agent_name_value,
        instruction=instruction_value or DEFAULT_INSTRUCTION,
        application_mode=application_mode or "assistant",
        memory_types=memory_types_value,
        max_steps=max_steps if max_steps is not None else 20,
        tool_access=tool_access or "private",
        semantic_cache=semantic_cache_enabled,
        tool_cache_config=ToolCacheConfig().to_dict() if tool_cache_enabled else None,
        is_favorite=False,
        memory_ids=memory_id_list or None,
        persona=persona_payload,
        llm_config=llm_config,
        sandbox_provider=sandbox_value,
        browser_control=browser_control_config,
        meta_harness=bool(meta_harness_mode_value),
        meta_harness_mode=meta_harness_mode_value or None,
        default_harness=default_harness_value,
        harness_config=harness_config_value,
        internet_access_provider=internet_value,
        internet_access_config=internet_config,
        skills_marketplace_provider=skills_marketplace_value,
        skills_marketplace_config=skills_marketplace_config,
        self_aware=self_aware_enabled,
        self_aware_config=self_aware_config_value,
        continual_learning=continual_learning_enabled,
        continual_learning_config=continual_learning_config_value,
        learning_control_plane=learning_control_plane_enabled,
        learning_control_plane_config=learning_control_plane_config_value,
        retrieval_policy=retrieval_policy_value,
        background_llm_config=background_llm_config_value,
        memory_consolidation=memory_consolidation_value,
        persona_learning=persona_learning_value,
        prospection=prospection_value,
        proactive=None,
        voice=voice_enabled,
        voice_config=voice_config_value,
        observability=observability_enabled,
        observability_config=observability_config_value,
        memory_routing=memory_routing_value,
        reranker=reranker_value,
        decision_model=decision_model_value,
        memory_manager=memory_manager_value,
        context_policy=decision_values["context_policy"],
        semantic_cache_config=decision_values["semantic_cache_config"],
        automations_enabled=automations_enabled_value,
        default_timezone=default_timezone_value,
        whatsapp_enabled=whatsapp_enabled_value,
        whatsapp_config=whatsapp_config_value,
        delegates=delegates_value,
        delegation_config=delegation_config_value,
    )

    try:
        result = _state["provider"].store_memagent(memagent)
        agent_id = _extract_agent_id(result, memagent.agent_id)
    except Exception as e:
        logger.error(f"Failed to create agent: {e}")
        error = str(e)
        agent_id = None

    if error or not agent_id:
        return _render_agent_form(
            request, error=error or "Failed to create agent.", form_data=form_data
        )

    from ..agent_templates import find_template

    template = find_template(template_key)
    if template is not None and template.mcp_presets:
        from urllib.parse import quote

        _attach_template_servers(
            request, agent_id, template, google_client_id, google_client_secret
        )
        return RedirectResponse(
            url=f"/connectors?agent_id={quote(agent_id)}&created={quote(template.key)}",
            status_code=303,
        )
    return RedirectResponse(url=f"/agents/{agent_id}/playground", status_code=302)


@router.get("/agents/{agent_id}/edit", response_class=HTMLResponse)
def agent_edit_page(request: Request, agent_id: str):
    """Show form to edit an agent."""
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)

    agent = _state["provider"].retrieve_memagent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    form_data = _build_agent_form_data(agent)

    return _render_agent_form(
        request, error=None, form_data=form_data, agent_id=agent_id
    )


@router.post("/agents/{agent_id}/edit", response_class=HTMLResponse)
async def agent_edit_submit(
    request: Request,
    agent_id: str,
    instruction: str = Form(""),
    application_mode: str = Form("assistant"),
    enable_entity_memory: Optional[str] = Form(None),
    enable_workflow_memory: Optional[str] = Form(None),
    max_steps: int = Form(20),
    tool_access: str = Form("private"),
    semantic_cache: Optional[str] = Form(None),
    tool_cache: Optional[str] = Form(None),
    continual_learning: Optional[str] = Form(None),
    learning_control_plane: Optional[str] = Form(None),
    forgetting_scoring_recency_decay_per_hour: Optional[str] = Form(None),
    forgetting_scoring_recency_anchor: Optional[str] = Form(None),
    forgetting_scoring_alpha_recency: Optional[str] = Form(None),
    forgetting_scoring_alpha_importance: Optional[str] = Form(None),
    forgetting_scoring_alpha_relevance: Optional[str] = Form(None),
    forgetting_retention_enabled: Optional[str] = Form(None),
    forgetting_retention_min_retention: Optional[str] = Form(None),
    forgetting_retention_grace_days: Optional[str] = Form(None),
    background_model: Optional[str] = Form(None),
    sealed_conversations: Optional[str] = Form(None),
    entity_scope: Optional[str] = Form(None),
    memory_consolidation: Optional[str] = Form(None),
    consolidation_every_n_turns: Optional[str] = Form(None),
    consolidation_auto_apply: Optional[str] = Form(None),
    persona_learning: Optional[str] = Form(None),
    persona_learning_every_n_turns: Optional[str] = Form(None),
    persona_learning_auto_apply: Optional[str] = Form(None),
    voice: Optional[str] = Form(None),
    voice_provider: Optional[str] = Form(None),
    voice_name: Optional[str] = Form(None),
    prospection_form: str = Form(""),
    prospection_level: Optional[str] = Form(None),
    prospection_tick_mode: Optional[str] = Form(None),
    prospection_clock_interval_minutes: Optional[str] = Form(None),
    prospection_token_budget_per_day: Optional[str] = Form(None),
    prospection_adaptive_budget: Optional[str] = Form(None),
    prospection_min_score: Optional[str] = Form(None),
    prospection_top_k_to_main_thread: Optional[str] = Form(None),
    prospection_default_expiry_hours: Optional[str] = Form(None),
    prospection_shadow: Optional[str] = Form(None),
    prospection_surface_to_main_thread: Optional[str] = Form(None),
    prospection_scan: Optional[str] = Form(None),
    prospection_allow_external_actions: Optional[str] = Form(None),
    prospection_predict: Optional[str] = Form(None),
    observability_form: str = Form(""),
    observability: Optional[str] = Form(None),
    observability_provider: Optional[str] = Form(None),
    observability_org: Optional[str] = Form(None),
    observability_project: Optional[str] = Form(None),
    observability_include_content: Optional[str] = Form(None),
    skill_injection_role: str = Form("user"),
    continual_learning_require_shadow: Optional[str] = Form(None),
    continual_learning_shadow_evaluation: Optional[str] = Form(None),
    memory_ids: str = Form(""),
    agent_name: str = Form(""),
    persona_id: str = Form(""),
    persona_name: str = Form(""),
    persona_role: str = Form(""),
    persona_goals: str = Form(""),
    persona_background: str = Form(""),
    llm_provider: str = Form(DEFAULT_LLM_PROVIDER),
    llm_model: str = Form(DEFAULT_LLM_MODEL_BY_PROVIDER[DEFAULT_LLM_PROVIDER]),
    llm_config_json: str = Form(""),
    sandbox_provider: str = Form(""),
    browser_control_provider: str = Form(""),
    meta_harness_mode: str = Form(""),
    default_harness: str = Form("auto"),
    harness_workspace: str = Form(""),
    harness_model: str = Form(""),
    internet_provider: str = Form(""),
    skills_marketplace_provider: Optional[str] = Form(None),
    self_aware: Optional[str] = Form(None),
    self_aware_root_paths: str = Form(""),
    self_aware_allow_writes: Optional[str] = Form(None),
    self_aware_allow_deletes: Optional[str] = Form(None),
    automations_enabled: Optional[str] = Form(None),
    default_timezone: str = Form(""),
    whatsapp_enabled: Optional[str] = Form(None),
    whatsapp_welcome_message: str = Form(""),
    delegation_form: str = Form(""),
    delegate_ids: List[str] = Form([]),
    delegation_enabled: Optional[str] = Form(None),
    delegation_max_workers: str = Form(""),
    delegation_consolidation: str = Form("model"),
    delegation_root_fallback: Optional[str] = Form(None),
    reranker: Optional[str] = Form(None),
    memory_routing: Optional[str] = Form(None),
    memory_routing_capture: Optional[str] = Form(None),
    memory_models_form: str = Form(""),
    decision_model: Optional[str] = Form(None),
    memory_manager: Optional[str] = Form(None),
    memory_manager_folder: Optional[str] = Form(None),
):
    """Update an existing agent."""
    if not _state["provider"]:
        return RedirectResponse(url="/connect", status_code=302)

    from ...memagent.constants import DEFAULT_INSTRUCTION

    existing = _state["provider"].retrieve_memagent(agent_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Agent not found")

    error = None
    llm_config, llm_error = _parse_llm_config(llm_provider, llm_model, llm_config_json)
    if llm_error:
        error = llm_error

    persona_payload = _build_persona_payload(
        persona_name, persona_role, persona_goals, persona_background
    )
    agent_name_value = _to_text(agent_name).strip() or None
    memory_id_list = _parse_memory_ids(memory_ids)
    semantic_cache_enabled = _parse_bool(semantic_cache)
    tool_cache_enabled = _parse_bool(tool_cache)
    continual_learning_enabled = _parse_bool(continual_learning)
    learning_control_plane_enabled = _parse_bool(learning_control_plane)
    existing_learning_control_plane_config = getattr(
        existing, "learning_control_plane_config", None
    )
    learning_control_plane_config_value = (
        dict(existing_learning_control_plane_config)
        if isinstance(existing_learning_control_plane_config, dict)
        else {}
    )
    learning_control_plane_config_value["enabled"] = learning_control_plane_enabled
    forgetting_form = {
        "scoring_recency_decay_per_hour": forgetting_scoring_recency_decay_per_hour,
        "scoring_recency_anchor": forgetting_scoring_recency_anchor,
        "scoring_alpha_recency": forgetting_scoring_alpha_recency,
        "scoring_alpha_importance": forgetting_scoring_alpha_importance,
        "scoring_alpha_relevance": forgetting_scoring_alpha_relevance,
        "retention_enabled": forgetting_retention_enabled,
        "retention_min_retention": forgetting_retention_min_retention,
        "retention_grace_days": forgetting_retention_grace_days,
    }
    retrieval_policy_value = _retrieval_policy_with_privacy(
        _retrieval_policy_with_forgetting(
            getattr(existing, "retrieval_policy", None), forgetting_form
        ),
        _parse_bool(sealed_conversations),
        entity_scope,
    )
    background_llm_config_value = _parse_background_model(background_model, llm_config)
    memory_consolidation_value = _memory_consolidation_value(
        memory_consolidation,
        consolidation_every_n_turns,
        consolidation_auto_apply,
        getattr(existing, "memory_consolidation", None),
    )
    persona_learning_value = _persona_learning_value(
        persona_learning,
        persona_learning_every_n_turns,
        persona_learning_auto_apply,
        getattr(existing, "persona_learning", None),
    )
    voice_enabled, voice_config_value = _voice_value(
        voice, voice_provider, voice_name, getattr(existing, "voice_config", None)
    )
    prospection_value = _prospection_value(
        prospection_form,
        prospection_level,
        prospection_tick_mode,
        prospection_clock_interval_minutes,
        prospection_token_budget_per_day,
        prospection_adaptive_budget,
        prospection_min_score,
        prospection_top_k_to_main_thread,
        prospection_default_expiry_hours,
        prospection_shadow,
        prospection_surface_to_main_thread,
        prospection_scan,
        prospection_allow_external_actions,
        prospection_predict,
        getattr(existing, "prospection", None) or getattr(existing, "proactive", None),
    )
    observability_enabled, observability_config_value = _observability_value(
        observability_form,
        observability,
        observability_provider,
        observability_org,
        observability_project,
        observability_include_content,
        existing,
    )
    if memory_models_form:  # an empty select posts nothing: it means none
        reranker, memory_routing = reranker or "", memory_routing or ""
        decision_model = decision_model or ""
        memory_manager = memory_manager or ""
    memory_manager_error = None
    try:
        memory_manager_value = _memory_manager_value(
            memory_manager,
            memory_manager_folder,
            getattr(existing, "memory_manager", None),
        )
    except ValueError as exc:
        memory_manager_value = getattr(existing, "memory_manager", None)
        memory_manager_error = str(exc)
    reranker_value = _reranker_value(reranker, getattr(existing, "reranker", None))
    memory_routing_value = _memory_routing_value(
        memory_routing,
        memory_routing_capture,
        getattr(existing, "memory_routing", None),
    )
    decision_model_value = _decision_model_value(
        decision_model, getattr(existing, "decision_model", None)
    )
    decision_features = await _decision_features_posted(request, memory_models_form)
    decision_update: Dict[str, Any] = {}
    if decision_features is not None:
        decision_values = _with_decision_features(
            decision_features,
            memory_routing=memory_routing_value,
            retrieval_policy=retrieval_policy_value,
            context_policy=getattr(existing, "context_policy", None),
            memory_consolidation=memory_consolidation_value,
            semantic_cache_config=getattr(existing, "semantic_cache_config", None),
        )
        memory_routing_value = decision_values["memory_routing"]
        retrieval_policy_value = decision_values["retrieval_policy"]
        memory_consolidation_value = decision_values["memory_consolidation"]
        decision_update = {
            "context_policy": decision_values["context_policy"],
            "semantic_cache_config": decision_values["semantic_cache_config"],
        }
    continual_learning_require_shadow_value = _parse_bool(
        continual_learning_require_shadow
    )
    continual_learning_shadow_evaluation_value = _parse_bool(
        continual_learning_shadow_evaluation
    )
    existing_continual_learning_config = getattr(
        existing, "continual_learning_config", None
    )
    (
        continual_learning_config_value,
        continual_learning_config_error,
    ) = _build_continual_learning_config(
        skill_injection_role=skill_injection_role,
        require_shadow=continual_learning_require_shadow_value,
        shadow_evaluation_enabled=continual_learning_shadow_evaluation_value,
        base_config=existing_continual_learning_config,
    )
    if not error and continual_learning_config_error:
        error = continual_learning_config_error
    enable_entity_memory_value = _parse_bool(enable_entity_memory)
    enable_workflow_memory_value = _parse_bool(enable_workflow_memory)
    self_aware_enabled_value = _parse_bool(self_aware)
    self_aware_allow_writes_value = _parse_bool(self_aware_allow_writes)
    self_aware_allow_deletes_value = _parse_bool(self_aware_allow_deletes)
    self_aware_root_paths_value = _parse_self_aware_root_paths(self_aware_root_paths)
    existing_self_aware_config = getattr(existing, "self_aware_config", None)
    if not isinstance(existing_self_aware_config, dict):
        existing_self_aware_config = None
    self_aware_config_value = _build_self_aware_config(
        root_paths=self_aware_root_paths_value,
        allow_writes=self_aware_allow_writes_value,
        allow_deletes=self_aware_allow_deletes_value,
        base_config=existing_self_aware_config,
    )
    automations_enabled_value = _parse_bool(automations_enabled)
    default_timezone_value, error = _parse_default_timezone(default_timezone, error)

    whatsapp_enabled_value, whatsapp_config_value = _whatsapp_form_values(
        whatsapp_enabled, whatsapp_welcome_message
    )

    memory_types_value = _build_memory_types_for_agent(
        application_mode=application_mode
        or getattr(existing, "application_mode", "assistant"),
        enable_entity_memory=enable_entity_memory_value,
        enable_workflow_memory=enable_workflow_memory_value,
        existing_memory_types=getattr(existing, "memory_types", None),
    )
    self_aware_validation_error = _validate_self_aware_config(self_aware_config_value)
    if skills_marketplace_provider is None:
        skills_marketplace_provider_value = (
            _normalize_skills_marketplace_provider_name(
                getattr(existing, "skills_marketplace_provider", None)
            )
            or ""
        )
    else:
        skills_marketplace_provider_value = (
            _normalize_skills_marketplace_provider_name(skills_marketplace_provider)
            or ""
        )

    skills_marketplace_value = skills_marketplace_provider_value or None
    existing_skills_provider = _normalize_skills_marketplace_provider_name(
        getattr(existing, "skills_marketplace_provider", None)
    )
    skills_marketplace_base_config = (
        getattr(existing, "skills_marketplace_config", None)
        if skills_marketplace_value
        and existing_skills_provider == skills_marketplace_value
        else None
    )
    skills_marketplace_config_value = _build_skills_marketplace_provider_config(
        skills_marketplace_value,
        skills_marketplace_base_config,
    )
    browser_control_provider_value = _normalize_browser_control_provider_name(
        browser_control_provider
    )
    existing_browser_control = getattr(existing, "browser_control", None)
    existing_browser_provider = _normalize_browser_control_provider_name(
        existing_browser_control
    )
    browser_control_config_value = _build_browser_control_config(
        browser_control_provider_value or None,
        existing_browser_control
        if browser_control_provider_value == existing_browser_provider
        and isinstance(existing_browser_control, dict)
        else None,
    )
    (
        meta_harness_mode_value,
        default_harness_value,
        harness_workspace_value,
        error,
    ) = _parse_harness_form_fields(
        meta_harness_mode, default_harness, harness_workspace, error
    )
    existing_harness_config = getattr(existing, "harness_config", None)
    harness_config_value = (
        dict(existing_harness_config)
        if isinstance(existing_harness_config, dict)
        else {}
    )
    if harness_workspace_value:
        harness_config_value["workspace"] = harness_workspace_value
        permissions_value = dict(harness_config_value.get("permissions") or {})
        permissions_value["allowed_roots"] = [harness_workspace_value]
        harness_config_value["permissions"] = permissions_value
    else:
        harness_config_value.pop("workspace", None)
        harness_config_value.pop("permissions", None)
    if _to_text(harness_model).strip():
        harness_config_value["model"] = _to_text(harness_model).strip()
    else:
        harness_config_value.pop("model", None)
    form_override_data = {
        "instruction": instruction,
        "application_mode": application_mode,
        "max_steps": max_steps,
        "tool_access": tool_access,
        "semantic_cache": semantic_cache_enabled,
        "voice": voice_enabled,
        "voice_provider": (voice_config_value or {}).get("provider") or "livekit",
        "voice_name": (voice_config_value or {}).get("voice") or "",
        **_prospection_form_values(SimpleNamespace(prospection=prospection_value)),
        "observability": observability_enabled,
        "observability_provider": (observability_config_value or {}).get("provider")
        or "memorizz",
        "observability_org": (observability_config_value or {}).get("org") or "",
        "observability_project": (observability_config_value or {}).get("project")
        or "",
        "observability_include_content": bool(
            (observability_config_value or {}).get("include_content")
        ),
        "tool_cache": tool_cache_enabled,
        "continual_learning": continual_learning_enabled,
        "learning_control_plane": learning_control_plane_enabled,
        "skill_injection_role": skill_injection_role,
        "continual_learning_require_shadow": (continual_learning_require_shadow_value),
        "continual_learning_shadow_evaluation": (
            continual_learning_shadow_evaluation_value
        ),
        "memory_ids_raw": memory_ids,
        "agent_name": agent_name,
        "persona_id": persona_id,
        "persona_name": persona_name,
        "persona_role": persona_role,
        "persona_goals": persona_goals,
        "persona_background": persona_background,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_config_json": llm_config_json,
        "sandbox_provider": sandbox_provider,
        "browser_control_provider": browser_control_provider_value,
        "meta_harness_mode": meta_harness_mode_value,
        "default_harness": default_harness_value,
        "harness_workspace": harness_workspace_value,
        "harness_model": _to_text(harness_model).strip(),
        "internet_provider": internet_provider,
        "skills_marketplace_provider": skills_marketplace_provider_value,
        "enable_entity_memory": enable_entity_memory_value,
        "enable_workflow_memory": enable_workflow_memory_value,
        "self_aware": self_aware_enabled_value,
        "self_aware_root_paths": self_aware_root_paths,
        "self_aware_allow_writes": self_aware_allow_writes_value,
        "self_aware_allow_deletes": self_aware_allow_deletes_value,
        "automations_enabled": automations_enabled_value,
        "default_timezone": default_timezone,
    }

    if decision_features is not None:
        form_override_data.update(
            decision_model=_to_text(decision_model).strip(),
            decision_features=list(decision_features),
            memory_manager=_to_text(memory_manager).strip(),
            memory_manager_folder=_to_text(memory_manager_folder).strip(),
        )

    def _render_error(message: str):
        # Saved values first, then what was just submitted, so the form shows
        # the user's input with the message.
        form_data = _build_agent_form_data(existing)
        form_data.update(form_override_data)
        return _render_agent_form(
            request, error=message, form_data=form_data, agent_id=agent_id
        )

    # Delegates (only when the form's Delegates section was posted).
    delegation_update: Dict[str, Any] = {}
    if delegation_form:
        (
            delegate_list,
            delegation_config_value,
            delegation_error,
        ) = _parse_delegation_form(
            agent_id,
            delegate_ids,
            enabled=_parse_bool(delegation_enabled),
            max_workers=delegation_max_workers,
            consolidation=delegation_consolidation,
            root_fallback=_parse_bool(delegation_root_fallback),
            existing_config=getattr(existing, "delegation_config", None),
        )
        form_override_data.update(
            _delegation_form_context(agent_id, delegate_list, delegation_config_value)
        )
        delegation_update = {
            "delegates": delegate_list or None,
            "delegation_config": delegation_config_value,
        }
        if not error and delegation_error:
            error = delegation_error

    error = error or memory_manager_error
    if error:
        return _render_error(error)

    instruction_value = instruction.strip() if instruction else ""
    browser_control_changed = (
        browser_control_provider_value != existing_browser_provider
    )
    if browser_control_changed:
        browser_control_validation_error = _validate_browser_control_choice(
            browser_control_provider_value, browser_control_config_value
        )
        if browser_control_validation_error:
            return _render_error(browser_control_validation_error)
    internet_value = _normalize_internet_provider_name(internet_provider) or None
    internet_config = _build_internet_provider_config(internet_value)
    internet_validation_error = _validate_internet_provider_choice(
        internet_value, internet_config
    )
    if internet_validation_error:
        return _render_error(internet_validation_error)

    skills_marketplace_validation_error = _validate_skills_marketplace_provider_choice(
        skills_marketplace_value,
        skills_marketplace_config_value,
    )
    if skills_marketplace_validation_error:
        return _render_error(skills_marketplace_validation_error)

    if self_aware_validation_error:
        return _render_error(self_aware_validation_error)

    sandbox_value = sandbox_provider.strip() if sandbox_provider else None
    if sandbox_value is None:
        sandbox_value = getattr(existing, "sandbox_provider", None)
    # Only validate sandbox when the user explicitly changed it;
    # carry forward the existing value without blocking unrelated edits.
    sandbox_changed = (
        sandbox_value
        and sandbox_value
        != _to_text(getattr(existing, "sandbox_provider", "") or "").strip()
    )
    if sandbox_changed:
        sandbox_validation_error = _validate_sandbox_provider_choice(sandbox_value)
        if sandbox_validation_error:
            return _render_error(sandbox_validation_error)

    # Reconcile persona with PERSONAS collection: updates become new
    # versions on the linked record (with change_trigger source_type='ui_form'),
    # new personas are stored so they appear in the saved-persona picker.
    persona_payload = _resolve_persona_for_agent(
        _state["provider"],
        persona_payload,
        persona_id,
        agent_id=agent_id,
    )

    updated = existing.model_copy(
        update={
            "agent_id": agent_id,
            "name": agent_name_value or getattr(existing, "name", None),
            "instruction": instruction_value
            or getattr(existing, "instruction", None)
            or DEFAULT_INSTRUCTION,
            "application_mode": application_mode
            or getattr(existing, "application_mode", "assistant"),
            "memory_types": memory_types_value,
            "max_steps": max_steps
            if max_steps is not None
            else getattr(existing, "max_steps", 20),
            "tool_access": tool_access or getattr(existing, "tool_access", "private"),
            "semantic_cache": semantic_cache_enabled,
            "tool_cache_config": (
                getattr(existing, "tool_cache_config", None)
                or ToolCacheConfig().to_dict()
            )
            if tool_cache_enabled
            else None,
            "memory_ids": memory_id_list or getattr(existing, "memory_ids", None),
            "persona": persona_payload,
            "llm_config": llm_config or getattr(existing, "llm_config", None),
            "internet_access_provider": internet_value,
            "internet_access_config": internet_config,
            "skills_marketplace_provider": skills_marketplace_value,
            "skills_marketplace_config": skills_marketplace_config_value,
            "sandbox_provider": sandbox_value,
            "browser_control": browser_control_config_value,
            "meta_harness": bool(meta_harness_mode_value),
            "meta_harness_mode": meta_harness_mode_value or None,
            "default_harness": default_harness_value,
            "harness_config": harness_config_value,
            "self_aware": self_aware_enabled_value,
            "self_aware_config": self_aware_config_value,
            "continual_learning": continual_learning_enabled,
            "continual_learning_config": continual_learning_config_value,
            "learning_control_plane": learning_control_plane_enabled,
            "learning_control_plane_config": learning_control_plane_config_value,
            "retrieval_policy": retrieval_policy_value,
            "background_llm_config": background_llm_config_value,
            "memory_consolidation": memory_consolidation_value,
            "persona_learning": persona_learning_value,
            "prospection": prospection_value,
            "proactive": None,
            "voice": voice_enabled,
            "voice_config": voice_config_value,
            "observability": observability_enabled,
            "observability_config": observability_config_value,
            "memory_routing": memory_routing_value,
            "reranker": reranker_value,
            "decision_model": decision_model_value,
            "memory_manager": memory_manager_value,
            **decision_update,
            "automations_enabled": automations_enabled_value,
            "default_timezone": default_timezone_value,
            "whatsapp_enabled": whatsapp_enabled_value,
            "whatsapp_config": whatsapp_config_value,
            **delegation_update,
        }
    )

    try:
        _state["provider"].store_memagent(updated)
        _persist_mcp_configs_to_toolbox(
            agent_id=agent_id,
            mcp_servers=updated.mcp_servers or [],
            memory_ids=updated.memory_ids or [],
        )
    except Exception as e:
        logger.error(f"Failed to update agent {agent_id}: {e}")
        return _render_agent_form(
            request,
            error=str(e),
            form_data=_build_agent_form_data(updated),
            agent_id=agent_id,
        )

    return RedirectResponse(url=f"/agents/{agent_id}/playground", status_code=302)


@router.get("/agents/{agent_id}")
def agent_detail(agent_id: str):
    """The standalone detail page has been retired — the playground is
    the canonical agent view. Redirect so bookmarks and legacy callers
    still land somewhere useful."""
    return RedirectResponse(url=f"/agents/{agent_id}/playground", status_code=302)


# ---------------------------------------------------------------------------
# Harnesses as delegates: an agent that runs every task it is given on one
# harness (meta-harness runtime mode), so a coordinator can hand it parts of
# a request like any other delegate.
# ---------------------------------------------------------------------------


@router.get("/api/harness-delegates/options")
async def api_harness_options():
    """Harnesses a delegate can run on, and each one's model choices."""
    if not _state.get("provider"):
        raise HTTPException(status_code=400, detail="Connect a memory provider first")
    options = await asyncio.to_thread(_harness_form_options)
    return {"ok": True, **options}


@router.post("/api/harness-delegates")
async def api_create_harness_delegate(request: Request):
    """Create and save an agent that runs each task it is given on a harness."""
    if not _state.get("provider"):
        raise HTTPException(status_code=400, detail="Connect a memory provider first")
    body = await _json_object(request)
    provider_name = _get_default_llm_provider()
    try:
        agent = await asyncio.to_thread(
            catalog.create_harness_delegate,
            _state["provider"],
            harness=_to_text(body.get("harness")),
            model=_to_text(body.get("model")),
            name=_to_text(body.get("name")),
            coordinator_id=_to_text(body.get("coordinator_id")).strip(),
            default_llm_config={
                "provider": provider_name,
                "model": _get_default_llm_model(provider_name),
            },
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc).strip("'")) from exc
    except Exception as exc:
        logger.exception("Could not save harness delegate")
        raise HTTPException(
            status_code=500, detail="Could not save the delegate"
        ) from exc
    return {"ok": True, "agent": agent}
