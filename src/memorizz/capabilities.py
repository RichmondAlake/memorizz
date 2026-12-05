"""Stable package feature report for deployment/runtime checks."""

from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict


def _dependency(name: str, import_name: str | None = None) -> Dict[str, Any]:
    module = import_name or name.replace("-", "_")
    installed = importlib.util.find_spec(module) is not None
    resolved = None
    if installed:
        try:
            resolved = version(name)
        except PackageNotFoundError:
            pass
    return {"installed": installed, "version": resolved}


def _browser_python(entry_point: str | None) -> str | None:
    if not entry_point:
        return None
    explicit = str(os.getenv("MEMORIZZ_BROWSER_USE_PYTHON_COMMAND", "")).strip()
    if explicit:
        if os.path.isabs(explicit):
            return (
                explicit
                if os.path.isfile(explicit) and os.access(explicit, os.X_OK)
                else None
            )
        return shutil.which(explicit)
    path = Path(entry_point).resolve()
    try:
        with path.open("r", encoding="utf-8") as entry_file:
            line = entry_file.readline().strip()
    except (OSError, UnicodeError):
        line = ""
    if line.startswith("#!"):
        try:
            parts = shlex.split(line[2:].strip())
        except ValueError:
            parts = []
        if parts and os.path.isabs(parts[0]) and os.access(parts[0], os.X_OK):
            return parts[0]
    for name in ("python", "python3", "python.exe"):
        candidate = path.parent / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


_MCP_SERVER_MODULE = "memorizz.mcp_server.server"


class _RegistryOnlyRuntime:
    """Stands in for a runtime while the server's tools are registered; the
    tool bodies are never called."""


def _is_tool_decorator(node: Any) -> bool:
    import ast

    target = node.func if isinstance(node, ast.Call) else node
    return isinstance(target, ast.Attribute) and target.attr == "tool"


def _mcp_tool_functions() -> int:
    """Count the ``memorizz_*`` tool functions the server registers under its
    default policy, from the module's source without importing it (the MCP SDK
    may not be installed). Tools nested under a policy ``if`` are optional and
    left out, matching a default-configured registry."""
    import ast

    try:
        origin = getattr(importlib.util.find_spec(_MCP_SERVER_MODULE), "origin", None)
        tree = ast.parse(Path(origin).read_text(encoding="utf-8")) if origin else None
    except (ImportError, OSError, SyntaxError, TypeError, UnicodeError, ValueError):
        return 0
    if tree is None:
        return 0
    factories = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "create_memorizz_mcp_server"
    ]
    return sum(
        1
        for factory in factories
        for node in factory.body
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name.startswith("memorizz_")
        and any(_is_tool_decorator(item) for item in node.decorator_list)
    )


def mcp_server_tool_count() -> int:
    """The number of tools the first-party MCP server registers: read from the
    live registry when the MCP SDK is installed, else counted from source."""
    try:
        from .mcp_server.config import MemorizzMCPServerConfig
        from .mcp_server.server import create_memorizz_mcp_server

        server = create_memorizz_mcp_server(
            MemorizzMCPServerConfig(), runtime=_RegistryOnlyRuntime()
        )
        tools = getattr(getattr(server, "_tool_manager", None), "_tools", None)
        if isinstance(tools, dict) and tools:
            return len(tools)
    except Exception:
        pass
    return _mcp_tool_functions()


def capabilities() -> Dict[str, Any]:
    """Return versioned feature states instead of relying on a version floor."""
    from . import __version__

    configured_graalpy = str(os.getenv("GRAALPY_PATH", "")).strip()
    graalpy_path = (
        configured_graalpy
        if configured_graalpy and os.path.isfile(configured_graalpy)
        else shutil.which("graalpy")
    )
    e2b = _dependency("e2b")
    e2b_code_interpreter = _dependency("e2b-code-interpreter", "e2b_code_interpreter")
    oracle = _dependency("oracledb")
    mcp = _dependency("mcp")
    cryptography = _dependency("cryptography")
    uvicorn = _dependency("uvicorn")
    mcp_client_ready = bool(mcp["installed"] and cryptography["installed"])
    mcp_server_ready = bool(mcp_client_ready and uvicorn["installed"])
    configured_browser_command = str(
        os.getenv("MEMORIZZ_BROWSER_USE_COMMAND", "browser-use")
    ).strip()
    browser_use_path = (
        configured_browser_command
        if os.path.isabs(configured_browser_command)
        and os.path.isfile(configured_browser_command)
        and os.access(configured_browser_command, os.X_OK)
        else shutil.which(configured_browser_command)
    )
    browser_python_path = _browser_python(browser_use_path)
    browser_llm_provider = (
        str(os.getenv("MEMORIZZ_BROWSER_USE_LLM_PROVIDER", "openai")).strip().lower()
    )
    browser_required_key = {
        "browseruse": "BROWSER_USE_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
    }.get(browser_llm_provider)
    browser_llm_key_configured = bool(
        browser_required_key and os.getenv(browser_required_key)
    )

    return {
        "package": "memorizz",
        "version": __version__,
        "capability_schema": 4,
        "features": {
            "memory_archives": {
                "available": True,
                "format": "memorizz.memory",
                "version": 1,
                "taxonomy_stores": 14,
                "interfaces": ["sdk", "cli", "ui", "mcp", "plugin"],
                "import_preview": True,
                "delegate_graphs": True,
            },
            "mcp_client": {
                "available": mcp_client_ready,
                "transports": ["stdio", "streamable-http", "sse"],
                "install_extra": "mcp",
            },
            "mcp_server": {
                "available": mcp_server_ready,
                "transports": ["stdio", "streamable-http"],
                "install_extra": "mcp",
                "tool_count": mcp_server_tool_count(),
                "strict_input_schemas": True,
                "resources": 4,
                "prompts": 1,
                "local_agent_lifecycle": [
                    "create",
                    "read",
                    "update",
                    "delete",
                    "execute",
                ],
                "tenant_scoped_operations": [
                    "memory",
                    "conversations",
                    "observability",
                    "semantic_cache",
                    "learning",
                    "compaction",
                ],
            },
            "agent_creation": {
                "available": True,
                "sdk": True,
                "cli": True,
                "ui": True,
                "mcp_local_stdio": mcp_server_ready,
                "mcp_remote_http": False,
            },
            "headless_runtime": {
                "available": True,
                "sdk": True,
                "cli": True,
                "mcp_stdio": mcp_server_ready,
                "display_server_required": False,
                "ui_dependency_required": False,
            },
            "meta_harness": {
                "available": True,
                "adapters": [
                    "memagent",
                    "codex",
                    "claude-code",
                    "openhands",
                    "deepseek",
                    "pi",
                    "hermes",
                    "droid",
                ],
                "routing": "deterministic_policy_and_outcome",
                "durable_runs": True,
                "durable_cancellation": True,
                "exact_envelope_approval": True,
                "workspace_leases": True,
                "host_verification": True,
                "memory_context_packs": True,
                "ranked_evidence_context": True,
                "workflow_context_snapshot_reuse": True,
                "dependency_context_propagation": True,
                "consolidation_strategies": ["model", "deterministic", "primary"],
                "verified_read_only_delegation_cache": True,
                "verified_continual_learning_evidence": True,
                "coordination_scope": "durable_single_node",
                "sdk": True,
                "cli": True,
                "ui": True,
                "mcp": mcp_server_ready,
            },
            "agent_surface_parity": {
                "available": mcp_server_ready,
                "common_operations": [
                    "create",
                    "read",
                    "update",
                    "delete",
                    "execute",
                    "memory",
                    "conversations",
                    "capabilities",
                    "observability",
                    "semantic_cache",
                    "learning",
                    "compaction",
                    "harness_execution",
                    "path_ingestion",
                ],
                "trusted_host_only": [
                    "credential_management",
                    "approval_decisions",
                    "outbound_mcp_configuration",
                ],
            },
            "thread_scoped_summaries": {"available": True},
            "retrieval_policy": {"available": True},
            "personalization_context": {
                "available": True,
                "provider_neutral": True,
                "explicit_cross_thread_recall": True,
                "natural_use_policy": True,
                "surfaces": ["sdk", "mcp", "observability", "ui"],
            },
            "concurrency_safe_run_state": {"available": True},
            "structured_context_provenance": {
                "available": True,
                "raw_request_content_persisted": False,
                "cache_decisions": True,
            },
            "memory_supply_observability": {
                "available": True,
                "stages": ["retrieved", "supplied", "referenced"],
                "raw_memory_content_persisted": False,
            },
            "logical_tool_trace_names": {"available": True},
            "semantic_cache_session_default": {"available": True},
            "durable_approvals": {"available": True, "single_use": True},
            "progressive_tool_disclosure": {"available": True},
            "tool_result_offloading": {"available": True, "size_aware": True},
            "structured_tool_outcomes": {
                "available": True,
                "statuses": [
                    "success",
                    "empty",
                    "degraded",
                    "fallback",
                    "provider_error",
                    "error",
                ],
                "surfaces": ["sdk", "cli", "mcp", "ui", "observability"],
            },
            "semantic_cache_governance": {"available": True},
            "entity_memory": {
                "available": True,
                "strict_tenant_scope": True,
                "bounded_exact_fallback": True,
                "explicit_legacy_migration": True,
                "control_plane_parity": True,
                "canonical_identity_keys": True,
                "dry_run_consolidation": True,
                "soft_supersede_rollback": True,
            },
            "canonical_entity_identity": {
                "available": True,
                "deterministic_ids": True,
                "identity_key_authority": "host_or_application",
                "dry_run_consolidation": True,
                "explicit_cross_name_selection": True,
                "soft_supersede_rollback": True,
            },
            "structured_entity_memory_tools": {
                "available": True,
                "nested_input_schema": True,
                "attribute_alias_normalization": True,
            },
            "background_model": {
                "available": True,
                "parameter": "background_llm_config",
                "runs": [
                    "summaries",
                    "compaction",
                    "reflection",
                    "consolidation",
                    "persona_learning",
                    "entity_capture",
                    "memory_routing",
                    "prospection",
                ],
            },
            "prospection": {
                "available": True,
                "parameter": "prospection",
                "default": False,
                "memory_type": "prospects",
                "levels": ["low", "medium", "high"],
                "tick_modes": ["event", "clock", "async"],
                "experimental": ["predict"],
                "off_turn": True,
                "shadow_mode": True,
                "acts_under": "deterministic reversibility risk tiers (0/1/2) and declared tool policies",
            },
            "proactive": {
                "available": True,
                "alias_for": "prospection",
                "parameter": "proactive",
                "levels": ["low", "medium", "high"],
                "experimental": ["predict"],
                "off_turn": True,
                "acts_under": "deterministic reversibility risk tiers (0/1/2) and declared tool policies",
            },
            "persona_learning": {
                "available": True,
                "parameter": "persona_learning",
                "off_turn": True,
                "learnable_fields": ["goals", "background"],
                "evidence": "quotes from three or more conversations by default",
                "undo": True,
            },
            "entity_capture": {
                "available": True,
                "after_turn": True,
                "switch": "with_entity_memory(capture=...)",
                "skips_chat_model_writes": True,
            },
            "canonical_entity_capture": {
                "available": True,
                "policy": "EntityPolicy(self_identity_key, subjects)",
                "write_paths": [
                    "entity_memory_upsert",
                    "entity_capture",
                    "memory_routing",
                    "capture_entity_facts",
                ],
                "subjects": ["all", "self"],
                "self_profile_read": "by identity key, no vector search",
            },
            "host_entity_capture": {
                "available": True,
                "method": "MemAgent.capture_entity_facts",
            },
            "entity_attribute_provenance": {
                "available": True,
                "thread_id": True,
                "history_limit": 5,
                "forget_thread": "EntityMemory.forget_thread",
                "forget_attributes": "EntityMemory.forget_attributes",
                "forget_sources": "EntityMemory.forget_sources",
            },
            "multi_tenant_agent": {
                "available": True,
                "parameter": "MemAgent(multi_tenant=True)",
                "explicit_memory_required": True,
                "no_memory_registration": True,
                "refuses": ["update_memory", "delete_memory"],
            },
            "memory_capture_switch": {
                "available": True,
                "run_argument": "memory_capture",
                "skips_trivial_messages": True,
            },
            "concurrent_memory_upkeep": {
                "available": True,
                "env": "MEMORIZZ_UPKEEP_WORKERS",
                "default_workers": 4,
                "off_turn": True,
            },
            "governed_memory_tools": {
                "available": True,
                "side_effecting": [
                    "entity_memory_upsert",
                    "remember",
                    "update_persona",
                    "summarize_conversation",
                ],
            },
            "always_visible_tools": {
                "available": True,
                "field": "ContextPolicy.always_visible_tools",
            },
            "workflow_thread_provenance": {
                "available": True,
                "field": "origin_thread_id",
                "embedded_when_stored": True,
            },
            "pinned_entity_facts": {
                "available": True,
                "inferred_writes_never_replace": True,
                "consolidation_never_retires": True,
            },
            "memory_routing": {
                "available": True,
                "routers": ["auto", "openai_decisions", "llm", "finetuned"],
            },
            "recall_budget": {
                "available": True,
                "fields": ["max_chars_per_item", "max_recall_chars"],
            },
            "host_completion_policy": {
                "available": True,
                "stream_buffered_until_acceptance": True,
                "cache_hits_revalidated": True,
                "runtime_validator_code_persisted": False,
            },
            "answer_streaming": {
                "available": True,
                "event_contract_version": 1,
                "sdk": ["run_stream_events", "arun_stream_events"],
                "default": True,
                "delivery_modes": ["final_stream", "buffered"],
                "gated_default": "buffered",
                "cli_opt_out": "--no-stream",
                "mcp_default": "progress",
                "mcp_answer_extension": "memorizz.events.v1",
                "mcp_extension_opt_in_required": True,
                "mcp_tested_sdk": "2.0.0",
                "resumption": False,
                "bounded_queue": True,
                "cancellation": "cooperative",
                "synchronous_compatibility_api": "run",
            },
            "evaluation_suite": {
                "available": True,
                "adapters": [
                    "terminal-bench-2.1",
                    "agentmembench",
                    "locomo-plus",
                    "longmemeval-v2",
                    "beam",
                    "memoryagentbench",
                    "swe-bench-lite",
                    "membench",
                ],
                "official_graders_preserved": True,
                "protocol_manifests": True,
                "comparability_gate": "fail_closed",
                "profiles": ["smoke", "regression", "paper"],
                "memory_providers": ["filesystem", "oracle"],
                "corpus_embedding_cache": True,
                "retrieval_reader_decomposition": True,
            },
            "learning_control_plane": {
                "available": True,
                "provider_neutral": True,
                "event_sourced": True,
                "bounded_evidence": True,
                "verified_outcomes": True,
                "reversible_forgetting": True,
                "providers": ["filesystem", "mongodb", "oracle"],
            },
            "sandbox_e2b_v2": {"available": True},
            "graalpy_untrusted_wrapper": {
                "available": True,
                "source_shipped": True,
                "prebuilt_jar": False,
                "requires_matching_graalvm_build_and_validation": True,
            },
            "multi_agent_orchestration": {"available": True},
            "oracle_summary_compaction": {"available": True, "atomic": True},
            "oracle_bootstrap_preflight": {"available": True},
            "governed_semantic_layer": {"available": True},
            "browser_control": {
                "available": True,
                "providers": ["browseruse"],
                "durable_approval_required": True,
                "arbitrary_model_code": False,
            },
        },
        "dependencies": {
            "mcp": mcp,
            "cryptography": cryptography,
            "uvicorn": uvicorn,
            "oracledb": oracle,
            "e2b": e2b,
            "e2b_code_interpreter": e2b_code_interpreter,
            "graalpy": {
                "installed": bool(graalpy_path),
                "version": None,
                "path": graalpy_path,
            },
            "browser_use_cli": {
                "installed": bool(browser_use_path),
                "version": None,
                "path": browser_use_path,
                "python_path": browser_python_path,
                "isolated_worker_process": True,
            },
        },
        "providers": {
            "mcp": {
                "ready": mcp_client_ready,
                "server_ready": mcp_server_ready,
                "install_extra": "mcp",
                **mcp,
            },
            "oracle": {"ready": bool(oracle["installed"]), **oracle},
            "notion": {
                "available": True,
                "configured": bool(
                    os.getenv("NOTION_TOKEN")
                    and os.getenv("MEMORIZZ_NOTION_DATA_SOURCE_ID")
                ),
                "live_connection_verified": False,
                "semantic_provider_separate": True,
                "atomic_shared_memory": False,
            },
            "e2b": {
                "ready": bool(
                    e2b["installed"]
                    and e2b_code_interpreter["installed"]
                    and os.getenv("E2B_API_KEY")
                ),
                "api_key_configured": bool(os.getenv("E2B_API_KEY")),
                "sdk": e2b,
                "code_interpreter_sdk": e2b_code_interpreter,
            },
            "graalpy": {
                "ready": bool(graalpy_path),
                "path": graalpy_path,
                "subprocess_security_boundary": "execution_provider_only",
            },
            "browseruse": {
                "ready": bool(
                    browser_use_path
                    and browser_python_path
                    and browser_llm_key_configured
                ),
                "path": browser_use_path,
                "python_path": browser_python_path,
                "llm_key_configured": browser_llm_key_configured,
                "llm_provider": browser_llm_provider,
                "required_key_env": browser_required_key,
                "execution_boundary": "isolated_browser_use_python",
                "durable_approval_required": True,
            },
        },
    }


__all__ = ["capabilities"]
