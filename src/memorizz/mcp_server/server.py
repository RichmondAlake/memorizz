# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Official-SDK MCP server exposing Memorizz as tools, resources, and prompts."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from mcp.server import MCPServer
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.context import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from .auth import StaticAPIKeyVerifier, current_identity
from .config import PERSONAL_MEMORY_ID, MemorizzMCPServerConfig
from .runtime import MemorizzRuntime, MemorizzServerError

logger = logging.getLogger(__name__)
DOCUMENTATION_URL = "https://richmondalake.github.io/memorizz/guides/mcp-server/"
SERVER_INSTRUCTIONS = (
    "Inspect server policy first. Use read tools freely. Agent execution, "
    "configuration changes, compilation, compaction, and memory writes may be "
    "disabled by server policy and should receive explicit user approval. "
    "Never claim a mutation succeeded unless the tool returned ok=true."
)
# For cloud apps such as Grok Bot and ChatGPT dots, which share the memory.
APP_INSTRUCTIONS = (
    "This is the user's MemoRizz memory, shared with their other apps and agents. "
    "Before answering questions about the user, their work or earlier "
    "conversations, search it (search or memorizz_search_memories). When the user "
    "asks you to remember something, or you learn a lasting fact, decision or "
    "preference, save it with memorizz_store_memory (memory_type knowledge_base). "
    "Leave memory_id out unless the user names one, so every app sees the same "
    "memories. Never claim a memory was saved unless the tool returned ok=true."
)


def _app_instructions(config: MemorizzMCPServerConfig) -> str:
    """What a connected app is told, naming the shared memory when the server
    keeps one other than ``personal``."""
    if config.app_memory_id == PERSONAL_MEMORY_ID:
        return APP_INSTRUCTIONS
    return (
        APP_INSTRUCTIONS
        + f" What you save goes to the memory `{config.app_memory_id}`, which the"
        " user's agents share; search it first."
    )


# The tools the "memory" tool set keeps.
MEMORY_TOOLS = frozenset(
    {
        "search",
        "fetch",
        "memorizz_server_info",
        "memorizz_search_memories",
        "memorizz_list_memories",
        "memorizz_get_memory",
        "memorizz_store_memory",
        "memorizz_update_memory",
        "memorizz_forget_memory",
        "memorizz_lookup_entities",
        "memorizz_upsert_entity",
        "memorizz_memory_status",
        "memorizz_list_conversations",
        "memorizz_get_conversation",
    }
)
# Cloud apps that may send an Origin header to the MCP endpoint.
_APP_ORIGINS = ("https://chatgpt.com", "https://grok.com", "https://agent.meta.ai")


class EntityRelationArgument(BaseModel):
    """One relation from the entity being written to another entity."""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(description="The related entity's name or entity ID.")
    relation_type: str = Field(
        description="How they relate, for example works_on, owns or depends_on."
    )


class ConnectorResult(BaseModel):
    """One search hit, in the shape ChatGPT's search tool expects."""

    id: str
    title: str
    url: str


class ConnectorResults(BaseModel):
    results: list[ConnectorResult]


class ConnectorDocument(BaseModel):
    """One fetched record, in the shape ChatGPT's fetch tool expects."""

    id: str
    title: str
    text: str
    url: str
    metadata: Optional[Dict[str, str]] = None


async def _tool_call(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    from ..memory_history import memory_change_context

    identity = current_identity()
    try:
        with memory_change_context(
            actor=identity.principal or "local-mcp",
            source="mcp:" + function.__name__,
            client=identity.client,
            harness_run_id=os.getenv("MEMORIZZ_HARNESS_RUN_ID"),
        ):
            # A server started for one memory stays inside it.
            owner = getattr(function, "__self__", None)
            runtime = owner if isinstance(owner, MemorizzRuntime) else None
            if runtime is None:
                # Tool groups that hold the runtime (fine-tuning) answer to
                # its scope too.
                held = getattr(owner, "runtime", None)
                runtime = held if isinstance(held, MemorizzRuntime) else None
            if runtime is not None:
                from .memory_scope import scoped_call

                return await asyncio.to_thread(
                    scoped_call, runtime, function, args, kwargs
                )
            return await asyncio.to_thread(function, *args, **kwargs)
    except MemorizzServerError as exc:
        raise ToolError(f"{exc.code}: {exc.message}") from exc
    except Exception as exc:
        logger.exception("Unexpected Memorizz MCP server failure")
        raise ToolError(
            "internal_error: Memorizz could not complete the operation"
        ) from exc


def _harden_tool_input_schemas(server: MCPServer) -> None:
    """Forbid undeclared MCP arguments in both JSON Schema and validation.

    The official SDK currently derives function argument models with Pydantic's
    default ``extra=ignore`` behavior. MemoRizz uses strict signatures, so make
    each registered model reject and advertise rejection of unknown fields.
    """
    manager = getattr(server, "_tool_manager", None)
    tools = getattr(manager, "_tools", None)
    if not isinstance(tools, dict):
        raise RuntimeError("The installed MCP SDK does not expose registered tools")
    for tool in tools.values():
        argument_model = tool.fn_metadata.arg_model
        argument_model.model_config = {
            **dict(argument_model.model_config),
            "extra": "forbid",
        }
        argument_model.model_rebuild(force=True)
        tool.parameters = argument_model.model_json_schema(by_alias=True)


def create_memorizz_mcp_server(
    config: Optional[MemorizzMCPServerConfig] = None,
    *,
    runtime: Optional[MemorizzRuntime] = None,
    oauth_store=None,
) -> MCPServer:
    """Create the server without starting a transport (useful for embedding/tests)."""
    from .. import __version__

    resolved = config or MemorizzMCPServerConfig.from_env()
    token_verifier = None
    auth = None
    oauth_provider = None
    if resolved.auth_required:
        resource_url = f"{resolved.public_url}{resolved.path}"
        token_verifier = (
            StaticAPIKeyVerifier(resolved.api_key_grants, resource_url)
            if resolved.api_key_grants
            else None
        )
        if resolved.oauth:
            from .oauth import MemorizzOAuthProvider, MemorizzTokenVerifier
            from .oauth_store import OAuthStore

            oauth_provider = MemorizzOAuthProvider(
                oauth_store or OAuthStore(),
                issuer=resolved.public_url,
                resource=resource_url,
                allow_local_agents=resolved.tool_set == "memory",
            )
            token_verifier = MemorizzTokenVerifier(token_verifier, oauth_provider)
        auth = AuthSettings(
            issuer_url=resolved.public_url,
            resource_server_url=resource_url,
            required_scopes=["memorizz:read"],
            service_documentation_url=DOCUMENTATION_URL,
        )

    service = runtime or MemorizzRuntime(resolved)
    server = MCPServer(
        "memorizz",
        title="Memorizz Memory and Agent Server",
        description=(
            "Tenant-scoped access to Memorizz agents, memory, conversations, and "
            "governed external agent harness runs."
        ),
        instructions=(
            _app_instructions(resolved)
            if resolved.oauth or resolved.tool_set == "memory"
            else SERVER_INSTRUCTIONS
        ),
        version=__version__,
        website_url=DOCUMENTATION_URL,
        auth=auth,
        token_verifier=token_verifier,
    )

    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    write = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    )
    destructive = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    )
    execute = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,
    )

    @server.tool(annotations=read_only)
    async def memorizz_server_info() -> Dict[str, Any]:
        """Return server version, caller scope, policy, and supported memory types."""
        return await _tool_call(service.server_info, current_identity())

    @server.tool(annotations=read_only)
    async def memorizz_list_agents() -> Dict[str, Any]:
        """List Memorizz agents exposed to this MCP caller."""
        return await _tool_call(service.list_agents, current_identity())

    @server.tool(annotations=read_only)
    async def memorizz_get_agent(agent_id: str) -> Dict[str, Any]:
        """Return secret-free metadata for one exposed Memorizz agent."""
        return await _tool_call(service.get_agent, agent_id, current_identity())

    @server.tool(annotations=read_only)
    async def memorizz_inspect_agent(
        agent_id: str,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        include_package_capabilities: bool = False,
    ) -> Dict[str, Any]:
        """Inspect capabilities, cache, learning, and scoped observability."""
        return await _tool_call(
            service.inspect_agent,
            agent_id,
            current_identity(),
            memory_id=memory_id,
            thread_id=thread_id,
            include_package_capabilities=include_package_capabilities,
        )

    if resolved.allow_trace_queries:

        @server.tool(annotations=read_only)
        async def memorizz_query_traces(
            agent_id: str,
            thread_id: Optional[str] = None,
            root_trace_id: Optional[str] = None,
            cursor: Optional[str] = None,
            limit: int = 250,
            explain: bool = False,
        ) -> Dict[str, Any]:
            """Query/explain a bounded metadata-only trace page in the caller's tenant."""
            return await _tool_call(
                service.query_traces,
                agent_id,
                current_identity(),
                thread_id=thread_id,
                root_trace_id=root_trace_id,
                cursor=cursor,
                limit=limit,
                explain=explain,
            )

    @server.tool(annotations=read_only)
    async def memorizz_preview_personalization(
        agent_id: str,
        query: str,
        memory_id: Optional[str] = None,
        exclude_thread_id: Optional[str] = None,
        include_conversation_recall: bool = False,
        min_relevance_score: float = 0.65,
        max_conversation_memories: int = 2,
        preferences: Optional[Dict[str, Any]] = None,
        writing_samples: Optional[list[Dict[str, Any]]] = None,
        include_content: bool = True,
    ) -> Dict[str, Any]:
        """Preview bounded memory personalization and content-safe evidence."""
        return await _tool_call(
            service.preview_personalization,
            agent_id,
            query,
            current_identity(),
            memory_id=memory_id,
            exclude_thread_id=exclude_thread_id,
            include_conversation_recall=include_conversation_recall,
            min_relevance_score=min_relevance_score,
            max_conversation_memories=max_conversation_memories,
            preferences=preferences,
            writing_samples=writing_samples,
            include_content=include_content,
        )

    @server.tool(annotations=write)
    async def memorizz_create_agent(
        name: str,
        instruction: Optional[str] = None,
        application_mode: str = "assistant",
        max_steps: int = 20,
        memory_ids: Optional[list[str]] = None,
        semantic_cache: bool = False,
        continual_learning: bool = False,
        learning_control_plane: bool = False,
        skill_retrieval: bool = False,
        skill_retrieval_top_k: int = 2,
        tool_access: str = "private",
        automations_enabled: bool = True,
        default_timezone: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        meta_harness_mode: Optional[str] = None,
        default_harness: str = "auto",
        harness_workspace: Optional[str] = None,
        persona_name: Optional[str] = None,
        persona_role: Optional[str] = None,
        persona_goals: Optional[str] = None,
        persona_background: Optional[str] = None,
        persona_learning: Optional[bool] = None,
        persona_learning_auto_apply: Optional[bool] = None,
        voice: Optional[bool] = None,
        voice_provider: Optional[str] = None,
        voice_name: Optional[str] = None,
        observability: Optional[bool] = None,
        observability_provider: Optional[str] = None,
        observability_org: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create and persist a local MemAgent after durable host approval.

        persona_learning lets the persona grow from conversations in the
        background and needs persona_name. With persona_learning_auto_apply
        false, each change waits for review in the CLI or the local UI.
        voice gives the agent a voice: voice_provider is livekit (the
        default), elevenlabs, vapi or openai, and voice_name a voice ID or
        name from that provider. Provider keys are never passed here; they
        are set in the environment or the local UI's Settings.
        observability false records no traces of the agent's turns (they are
        recorded by default). observability_provider is memorizz (the default:
        traces stay in MemoRizz) or sentry (each turn is also sent to Sentry,
        whose DSN is set in the environment); observability_org is the
        provider's organisation slug, used in links to the agent's traces.
        """
        return await _tool_call(
            service.create_agent,
            name,
            current_identity(),
            instruction=instruction,
            application_mode=application_mode,
            max_steps=max_steps,
            memory_ids=memory_ids,
            semantic_cache=semantic_cache,
            continual_learning=continual_learning,
            learning_control_plane=learning_control_plane,
            skill_retrieval=skill_retrieval,
            skill_retrieval_top_k=skill_retrieval_top_k,
            tool_access=tool_access,
            automations_enabled=automations_enabled,
            default_timezone=default_timezone,
            llm_provider=llm_provider,
            llm_model=llm_model,
            meta_harness_mode=meta_harness_mode,
            default_harness=default_harness,
            harness_workspace=harness_workspace,
            persona_name=persona_name,
            persona_role=persona_role,
            persona_goals=persona_goals,
            persona_background=persona_background,
            persona_learning=persona_learning,
            persona_learning_auto_apply=persona_learning_auto_apply,
            voice=voice,
            voice_provider=voice_provider,
            voice_name=voice_name,
            observability=observability,
            observability_provider=observability_provider,
            observability_org=observability_org,
        )

    @server.tool(annotations=write)
    async def memorizz_update_agent(
        agent_id: str,
        name: Optional[str] = None,
        instruction: Optional[str] = None,
        application_mode: Optional[str] = None,
        max_steps: Optional[int] = None,
        memory_ids: Optional[list[str]] = None,
        tool_access: Optional[str] = None,
        semantic_cache: Optional[bool] = None,
        continual_learning: Optional[bool] = None,
        learning_control_plane: Optional[bool] = None,
        skill_retrieval: Optional[bool] = None,
        skill_retrieval_top_k: Optional[int] = None,
        automations_enabled: Optional[bool] = None,
        default_timezone: Optional[str] = None,
        is_favorite: Optional[bool] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        clear_llm: bool = False,
        meta_harness_mode: Optional[str] = None,
        default_harness: Optional[str] = None,
        harness_workspace: Optional[str] = None,
        persona_name: Optional[str] = None,
        persona_role: Optional[str] = None,
        persona_goals: Optional[str] = None,
        persona_background: Optional[str] = None,
        persona_learning: Optional[bool] = None,
        persona_learning_auto_apply: Optional[bool] = None,
        holdout_rate: Optional[float] = None,
        voice: Optional[bool] = None,
        voice_provider: Optional[str] = None,
        voice_name: Optional[str] = None,
        observability: Optional[bool] = None,
        observability_provider: Optional[str] = None,
        observability_org: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update safe local agent configuration after host approval.

        voice turns the agent's voice on or off; voice_provider (livekit,
        elevenlabs, vapi, openai) and voice_name change it and turn it on.
        observability turns tracing of the agent's turns on or off;
        observability_provider (memorizz, sentry) says where the traces go
        and turns tracing on, and observability_org names the provider's
        organisation for links.

        Persona fields change the persona in place, keeping its version and
        history. persona_learning needs a persona. Reviewing or undoing what it
        changed stays in the CLI and the local UI. holdout_rate (0 to 1,
        default 0.1) is the share of matching threads that run without an
        active learned skill, so each skill has a with-and-without figure;
        0 turns it off.
        """
        return await _tool_call(
            service.update_agent,
            agent_id,
            current_identity(),
            name=name,
            instruction=instruction,
            application_mode=application_mode,
            max_steps=max_steps,
            memory_ids=memory_ids,
            tool_access=tool_access,
            semantic_cache=semantic_cache,
            continual_learning=continual_learning,
            learning_control_plane=learning_control_plane,
            skill_retrieval=skill_retrieval,
            skill_retrieval_top_k=skill_retrieval_top_k,
            automations_enabled=automations_enabled,
            default_timezone=default_timezone,
            is_favorite=is_favorite,
            llm_provider=llm_provider,
            llm_model=llm_model,
            clear_llm=clear_llm,
            meta_harness_mode=meta_harness_mode,
            default_harness=default_harness,
            harness_workspace=harness_workspace,
            persona_name=persona_name,
            persona_role=persona_role,
            persona_goals=persona_goals,
            persona_background=persona_background,
            persona_learning=persona_learning,
            persona_learning_auto_apply=persona_learning_auto_apply,
            holdout_rate=holdout_rate,
            voice=voice,
            voice_provider=voice_provider,
            voice_name=voice_name,
            observability=observability,
            observability_provider=observability_provider,
            observability_org=observability_org,
        )

    @server.tool(annotations=destructive)
    async def memorizz_delete_agent(
        agent_id: str, cascade: bool = False
    ) -> Dict[str, Any]:
        """Propose local agent deletion for durable operator approval."""
        return await _tool_call(
            service.delete_agent,
            agent_id,
            current_identity(),
            cascade=cascade,
        )

    @server.tool(annotations=execute)
    async def memorizz_execute_agent(
        message: str,
        ctx: Context,
        agent_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        event_format: Optional[str] = "progress",
        delivery_mode: Optional[str] = None,
        also_recall_from: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run a scoped turn. Opt into progress or memorizz.events.v1 notifications.

        The turn reads and writes one memory, ``memory_id``. ``also_recall_from``
        names other memories it may also read (a team's shared memory, say):
        their conversations and entity records are recalled, marked with the
        memory they came from, and nothing is written to them."""
        if event_format is not None:
            from ..memory_history import memory_change_context
            from .streaming import execute_stream

            identity = current_identity()
            try:
                # Same attribution as _tool_call: the streamed turn's memory
                # writes are journalled to the caller, not "unknown".
                with memory_change_context(
                    actor=identity.principal or "local-mcp",
                    source="mcp:execute_agent",
                    harness_run_id=os.getenv("MEMORIZZ_HARNESS_RUN_ID"),
                ):
                    return await execute_stream(
                        service,
                        message,
                        identity,
                        ctx,
                        event_format=event_format,
                        agent_id=agent_id,
                        memory_id=memory_id,
                        thread_id=thread_id,
                        context=context,
                        delivery_mode=delivery_mode,
                        also_recall_from=also_recall_from,
                    )
            except MemorizzServerError as exc:
                raise ToolError(f"{exc.code}: {exc.message}") from exc
        if delivery_mode is not None:
            raise ToolError("delivery_mode requires event_format")
        return await _tool_call(
            service.execute_agent,
            message,
            current_identity(),
            agent_id=agent_id,
            memory_id=memory_id,
            thread_id=thread_id,
            context=context,
            also_recall_from=also_recall_from,
        )

    @server.tool(annotations=write)
    async def memorizz_compile_memory(
        agent_id: str,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        mode: str = "fast",
    ) -> Dict[str, Any]:
        """Compile scoped continual-learning events into retrieval artifacts."""
        return await _tool_call(
            service.compile_agent_memory,
            agent_id,
            current_identity(),
            memory_id=memory_id,
            thread_id=thread_id,
            mode=mode,
        )

    @server.tool(annotations=execute)
    async def memorizz_refine(
        agent_id: str,
        memory_id: Optional[str] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Run one refine cycle: an agent's memory upkeep once, in a fixed order.

        The jobs are entities (merge duplicates, review facts), stated facts,
        skill staleness, promotion, skill review, persona learning and
        retention. Each keeps its own apply rule, so a change that needs a
        person's review is left waiting and listed under ``pending``. With
        ``dry_run`` every job only plans and nothing changes. Returns the
        stored report: per job its status, changes by kind and tokens used.
        A persona's guardrails are never changed by a cycle.
        """
        return await _tool_call(
            service.refine,
            agent_id,
            current_identity(),
            memory_id=memory_id,
            dry_run=dry_run,
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_refine_runs(
        agent_id: str, limit: int = 10
    ) -> Dict[str, Any]:
        """List an agent's stored refine cycles, newest first, with what each
        job changed, the tokens it used and the plans still waiting for review."""
        return await _tool_call(
            service.list_refine_runs, agent_id, current_identity(), limit=limit
        )

    @server.tool(annotations=execute)
    async def memorizz_compact_conversation(
        agent_id: str,
        memory_id: str,
        thread_id: Optional[str] = None,
        days_back: int = 7,
        max_memories_per_summary: int = 50,
    ) -> Dict[str, Any]:
        """Summarize and compact one tenant-scoped conversation."""
        return await _tool_call(
            service.compact_conversation,
            agent_id,
            memory_id,
            current_identity(),
            thread_id=thread_id,
            days_back=days_back,
            max_memories_per_summary=max_memories_per_summary,
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_harnesses() -> Dict[str, Any]:
        """List harness adapters (Codex, Claude Code, OpenHands, DeepSeek, pi,
        Hermes, native MemAgent) with readiness and setup guidance."""
        return await _tool_call(service.list_harnesses, current_identity())

    @server.tool(annotations=execute)
    async def memorizz_start_harness_run(
        task: str,
        workspace: Optional[str] = None,
        harness: str = "auto",
        model: Optional[str] = None,
        agent_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        write: bool = False,
        allow_dirty_workspace: bool = False,
        network: str = "none",
        mcp_access: str = "read_only",
        mcp_read_memory_ids: Optional[list[str]] = None,
        allowed_env: Optional[list[str]] = None,
        allowed_tools: Optional[list[str]] = None,
        denied_tools: Optional[list[str]] = None,
        output_schema: Optional[Dict[str, Any]] = None,
        execution_backend: str = "local",
        verification_command: Optional[str] = None,
        timeout_seconds: int = 900,
        max_steps: int = 80,
        max_cost_usd: Optional[float] = None,
        max_input_tokens: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        allow_subagents: bool = False,
    ) -> Dict[str, Any]:
        """Start a bounded harness run; risky envelopes pause for host approval.
        Omit workspace for a task that needs no project (a fresh empty folder).
        allow_subagents lets Claude Code use its Task tool and Codex start
        sub-agents. The run reads and writes memory_id only;
        mcp_read_memory_ids names up to 5 other memories it may read and
        never write."""
        return await _tool_call(
            service.start_harness_run,
            task,
            workspace,
            current_identity(),
            harness=harness,
            model=model,
            agent_id=agent_id,
            memory_id=memory_id,
            thread_id=thread_id,
            write=write,
            allow_dirty_workspace=allow_dirty_workspace,
            network=network,
            mcp_access=mcp_access,
            mcp_read_memory_ids=mcp_read_memory_ids,
            allowed_env=allowed_env,
            allowed_tools=allowed_tools,
            denied_tools=denied_tools,
            output_schema=output_schema,
            execution_backend=execution_backend,
            verification_command=verification_command,
            timeout_seconds=timeout_seconds,
            max_steps=max_steps,
            max_cost_usd=max_cost_usd,
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
            allow_subagents=allow_subagents,
        )

    @server.tool(annotations=execute)
    async def memorizz_retry_harness_run(run_id: str) -> Dict[str, Any]:
        """Start a finished run's exact task again; risky runs ask for approval again."""
        return await _tool_call(service.retry_harness_run, run_id, current_identity())

    @server.tool(annotations=execute)
    async def memorizz_start_harness_plan(
        task: str,
        stages: list[Dict[str, Any]],
        workspace: Optional[str] = None,
        memory_id: Optional[str] = None,
        network: str = "none",
        mcp_access: str = "read_only",
        mcp_read_memory_ids: Optional[list[str]] = None,
        allow_dirty_workspace: bool = False,
        allow_subagents: bool = False,
        timeout_seconds: int = 900,
        max_steps: int = 80,
    ) -> Dict[str, Any]:
        """Run stages in order, each on its own harness, with earlier stages'
        results passed on. Each stage: {name, harness, instruction?, write?,
        model?, agent_id?, verification_command?}. At most one stage may write;
        it waits for host approval. Poll memorizz_get_harness_workflow."""
        return await _tool_call(
            service.start_harness_plan,
            task,
            stages,
            workspace,
            current_identity(),
            memory_id=memory_id,
            network=network,
            mcp_access=mcp_access,
            mcp_read_memory_ids=mcp_read_memory_ids,
            allow_dirty_workspace=allow_dirty_workspace,
            allow_subagents=allow_subagents,
            timeout_seconds=timeout_seconds,
            max_steps=max_steps,
        )

    @server.tool(annotations=execute)
    async def memorizz_start_harness_comparison(
        task: str,
        harnesses: list[str],
        workspace: Optional[str] = None,
        memory_id: Optional[str] = None,
        model: Optional[str] = None,
        harness_models: Optional[Dict[str, str]] = None,
        network: str = "none",
        mcp_access: str = "read_only",
        mcp_read_memory_ids: Optional[list[str]] = None,
        allow_subagents: bool = False,
        verification_command: Optional[str] = None,
        timeout_seconds: int = 900,
        max_steps: int = 80,
    ) -> Dict[str, Any]:
        """Run one read-only task on two or more harnesses at once, with the
        same limits and memory. harness_models gives a harness its own model
        ({"claude-code": "claude-sonnet-5-5"}); model is the rest's. Poll
        memorizz_get_harness_workflow."""
        return await _tool_call(
            service.start_harness_comparison,
            task,
            harnesses,
            workspace,
            current_identity(),
            memory_id=memory_id,
            model=model,
            harness_models=harness_models,
            network=network,
            mcp_access=mcp_access,
            mcp_read_memory_ids=mcp_read_memory_ids,
            allow_subagents=allow_subagents,
            verification_command=verification_command,
            timeout_seconds=timeout_seconds,
            max_steps=max_steps,
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_harness_workflows(
        status: Optional[str] = None, limit: int = 20
    ) -> Dict[str, Any]:
        """List this tenant's recent staged plans and comparisons."""
        return await _tool_call(
            service.list_harness_workflows,
            current_identity(),
            status=status,
            limit=limit,
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_harness_workflow(workflow_id: str) -> Dict[str, Any]:
        """One plan or comparison with each step's run and result."""
        return await _tool_call(
            service.get_harness_workflow, workflow_id, current_identity()
        )

    @server.tool(annotations=execute)
    async def memorizz_cancel_harness_workflow(workflow_id: str) -> Dict[str, Any]:
        """Cancel a plan or comparison: stop its active runs, start no more."""
        return await _tool_call(
            service.cancel_harness_workflow, workflow_id, current_identity()
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_connected_tools(
        agent_id: Optional[str] = None, refresh: bool = False
    ) -> Dict[str, Any]:
        """List the tools on an agent's own MCP servers (Notion, Gmail and so
        on), whether each server is signed in, and which tools change data.
        A tool counts as read-only only when its server annotates it
        readOnlyHint, the server's read_only_tools policy names it, or its name
        starts with a read verb (get, list, search, find, ...); every other
        tool is treated as changing data. agent_id may be omitted when this
        server serves a single agent."""
        return await _tool_call(
            service.list_connected_tools,
            agent_id,
            current_identity(),
            refresh=refresh,
        )

    @server.tool(annotations=read_only)
    async def memorizz_read_connected_tool(
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Call a read-only tool on one of the agent's MCP servers (search,
        list, get). Credentials stay in MemoRizz. Any tool not annotated
        readOnlyHint, not in the server's read_only_tools policy and not named
        with a leading read verb is treated as changing data and refused here;
        use memorizz_call_connected_tool for those."""
        return await _tool_call(
            service.call_connected_tool,
            agent_id,
            server_name,
            tool_name,
            arguments,
            current_identity(),
            read_only=True,
        )

    @server.tool(annotations=write)
    async def memorizz_call_connected_tool(
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Call any tool on one of the agent's MCP servers, including ones that
        change data. Needs write access; changes return approval_required until
        a person approves them. Prefer memorizz_read_connected_tool for reads."""
        return await _tool_call(
            service.call_connected_tool,
            agent_id,
            server_name,
            tool_name,
            arguments,
            current_identity(),
        )

    @server.tool(annotations=write)
    async def memorizz_resume_connected_tool_call(
        proposal_id: str, agent_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Run a connected-tool call after a person approved its proposal."""
        return await _tool_call(
            service.resume_connected_tool_call,
            agent_id,
            proposal_id,
            current_identity(),
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_harness_run(
        run_id: str, include_events: bool = False
    ) -> Dict[str, Any]:
        """Read one tenant-scoped durable harness run and verification result."""
        return await _tool_call(
            service.get_harness_run,
            run_id,
            current_identity(),
            include_events=include_events,
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_harness_runs(
        status: Optional[str] = None, limit: int = 50
    ) -> Dict[str, Any]:
        """List durable harness runs visible to this tenant."""
        return await _tool_call(
            service.list_harness_runs,
            current_identity(),
            status=status,
            limit=limit,
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_harness_events(
        run_id: str, after: int = 0, limit: int = 100
    ) -> Dict[str, Any]:
        """Read normalized events after a durable per-run sequence cursor."""
        return await _tool_call(
            service.get_harness_events,
            run_id,
            current_identity(),
            after=after,
            limit=limit,
        )

    @server.tool(annotations=execute)
    async def memorizz_cancel_harness_run(run_id: str) -> Dict[str, Any]:
        """Request durable cancellation of one tenant-scoped harness run. A
        memagent run also stops the runs its delegates started."""
        return await _tool_call(service.cancel_harness_run, run_id, current_identity())

    @server.tool(annotations=execute)
    async def memorizz_rerun_harness_workflow(workflow_id: str) -> Dict[str, Any]:
        """Run a finished plan or comparison again with the same settings (a
        fresh scratch folder if it had one). Poll memorizz_get_harness_workflow."""
        return await _tool_call(
            service.rerun_harness_workflow, workflow_id, current_identity()
        )

    @server.tool(annotations=destructive)
    async def memorizz_delete_harness_runs(
        run_ids: list[str], keep_scratch: bool = False
    ) -> Dict[str, Any]:
        """Permanently delete finished harness runs with their traces and the
        runs their MemAgent delegates made. Runs still working and workflow
        steps are kept and listed with the reason. Files in project folders
        and answers saved to memory stay."""
        return await _tool_call(
            service.delete_harness_runs,
            run_ids,
            current_identity(),
            keep_scratch=keep_scratch,
        )

    @server.tool(annotations=destructive)
    async def memorizz_delete_harness_workflow(
        workflow_id: str, keep_scratch: bool = False
    ) -> Dict[str, Any]:
        """Permanently delete a finished plan or comparison with all its runs."""
        return await _tool_call(
            service.delete_harness_workflow,
            workflow_id,
            current_identity(),
            keep_scratch=keep_scratch,
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_harness_conversation(conversation: str) -> Dict[str, Any]:
        """A harness conversation's turns, oldest first. Pass its ID (hxc-…)
        or any of its runs."""
        return await _tool_call(
            service.get_harness_conversation, conversation, current_identity()
        )

    @server.tool(annotations=execute)
    async def memorizz_continue_harness_conversation(
        conversation: str,
        message: str,
        harness: Optional[str] = None,
        model: Optional[str] = None,
        write: Optional[bool] = None,
        network: Optional[str] = None,
        allow_subagents: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Send the next message in a harness conversation. The latest turn's
        setup carries over unless overridden; earlier turns go with it as
        context. Risky runs pause for host approval."""
        return await _tool_call(
            service.continue_harness_conversation,
            conversation,
            message,
            current_identity(),
            harness=harness,
            model=model,
            write=write,
            network=network,
            allow_subagents=allow_subagents,
        )

    @server.tool(annotations=read_only)
    async def memorizz_export_memories(
        memory_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        memory_types: Optional[list[str]] = None,
        include_delegates: bool = True,
        include_history: bool = True,
        include_context: bool = True,
    ) -> Dict[str, Any]:
        """Export a version-1 taxonomy-aligned memory archive for this tenant.

        Includes current records, explicit relationships and available history.
        Credentials/executable objects are omitted. For large archives use
        memorizz memory export FILE from the local CLI.
        """
        return await _tool_call(
            service.export_memories,
            current_identity(),
            memory_id=memory_id,
            agent_id=agent_id,
            memory_types=memory_types,
            include_delegates=include_delegates,
            include_history=include_history,
            include_context=include_context,
        )

    @server.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        )
    )
    async def memorizz_import_memories(
        archive: Dict[str, Any],
        dry_run: bool = True,
        conflict: str = "error",
        id_strategy: str = "preserve",
        target_memory_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate/preview or restore a memorizz.memory archive for this tenant.

        Defaults to dry_run=true (no writes). Set dry_run=false to apply.
        conflict: error/skip/replace; id_strategy: preserve/new (clone graph).
        Writes require the server's write policy and scope. No agent is executed.
        """
        return await _tool_call(
            service.import_memories,
            archive,
            current_identity(),
            dry_run=dry_run,
            conflict=conflict,
            id_strategy=id_strategy,
            target_memory_id=target_memory_id,
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_memories(
        memory_type: str = "knowledge_base",
        memory_id: Optional[str] = None,
        limit: int = 20,
        include_superseded: bool = False,
    ) -> Dict[str, Any]:
        """List tenant-scoped records from one Memorizz memory store.

        Superseded records are hidden unless include_superseded is true.
        """
        return await _tool_call(
            service.list_memories,
            memory_type,
            current_identity(),
            memory_id=memory_id,
            limit=limit,
            include_superseded=include_superseded,
        )

    @server.tool(annotations=read_only)
    async def memorizz_search_memories(
        query: str,
        memory_type: str = "knowledge_base",
        memory_id: Optional[str] = None,
        limit: int = 10,
        include_superseded: bool = False,
    ) -> Dict[str, Any]:
        """Search one tenant-scoped Memorizz memory store by meaning.

        Without a working embedding model it falls back to keyword matches;
        search_mode says which (semantic, keyword or hybrid). Superseded
        records are hidden unless include_superseded is true. A conversation
        message comes with the other half of its turn under turn: a request
        with turn.reply, a reply with turn.request.
        """
        return await _tool_call(
            service.search_memories,
            query,
            memory_type,
            current_identity(),
            memory_id=memory_id,
            limit=limit,
            include_superseded=include_superseded,
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_memory(
        record_id: str, memory_type: str = "knowledge_base"
    ) -> Dict[str, Any]:
        """Read one tenant-scoped memory record by ID."""
        return await _tool_call(
            service.get_memory, record_id, memory_type, current_identity()
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_memory_timeline(
        agent_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        run_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        action: Optional[str] = None,
        actor: Optional[str] = None,
        limit: int = 200,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Inspect tenant-scoped memory evolution, changed fields and explicit lineage.

        Versions contain hashes, not memory content. Pass next_cursor to continue
        through older changes; missing history is never invented.
        """
        return await _tool_call(
            service.memory_timeline,
            current_identity(),
            agent_id=agent_id,
            memory_id=memory_id,
            run_id=run_id,
            memory_type=memory_type,
            action=action,
            actor=actor,
            limit=limit,
            cursor=cursor,
        )

    @server.tool(annotations=write)
    async def memorizz_store_memory(
        content: str,
        memory_type: str = "knowledge_base",
        memory_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Store a tenant-scoped knowledge-base or short-term memory record.

        memory_type "auto" asks the active fine-tuned memory-routing model
        where it belongs (knowledge_base, short_term_memory, or not stored);
        the result's ``routing`` says what it decided and, when the memory
        belongs elsewhere (an entity, a conversation turn), which tool files it.
        """
        return await _tool_call(
            service.remember,
            content,
            memory_type,
            current_identity(),
            memory_id=memory_id,
            metadata=metadata,
        )

    @server.tool(annotations=destructive)
    async def memorizz_forget_memory(
        record_id: str,
        memory_type: str = "knowledge_base",
    ) -> Dict[str, Any]:
        """Propose permanent deletion for durable human-host approval."""
        return await _tool_call(
            service.forget,
            record_id,
            memory_type,
            current_identity(),
        )

    @server.tool(annotations=write)
    async def memorizz_record_turn(
        memory_id: str,
        thread_id: str,
        user_message: str,
        assistant_message: str,
        agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save one turn of a session (the request and the final answer) to
        conversation memory; secrets are removed first. For coding-agent
        plugins and other clients that keep episodic memory."""
        return await _tool_call(
            service.record_turn,
            memory_id,
            thread_id,
            user_message,
            assistant_message,
            current_identity(),
            agent_id=agent_id,
        )

    @server.tool(annotations=write)
    async def memorizz_summarize_session(
        memory_id: str, thread_id: str, agent_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Summarize a session's recorded turns into the summaries store with
        the server's default model (what was asked, what changed, decisions,
        next steps)."""
        return await _tool_call(
            service.summarize_session,
            memory_id,
            thread_id,
            current_identity(),
            agent_id=agent_id,
        )

    @server.tool(annotations=write)
    async def memorizz_update_memory(
        record_id: str,
        content: str = "",
        memory_type: str = "knowledge_base",
        reason: Optional[str] = None,
        duplicate_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Replace a memory's content without deleting anything.

        Stores a new record (supersedes=<old id>, supersede_reason) and marks
        the old one status=superseded with superseded_by=<new id>. To retire a
        duplicate, pass duplicate_of=<the memory to keep> instead of content:
        the duplicate is marked superseded by it and nothing new is stored.
        List and search hide superseded records unless include_superseded is true.
        """
        return await _tool_call(
            service.update_memory,
            record_id,
            content,
            current_identity(),
            memory_type=memory_type,
            reason=reason,
            duplicate_of=duplicate_of,
        )

    @server.tool(annotations=write)
    async def memorizz_ingest(
        paths: list[str],
        memory_id: str,
        recursive: bool = True,
        include: Optional[list[str]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Chunk local files and folders into the knowledge base under memory_id.

        Absolute paths inside the server's ingest folders only. Skips hidden,
        dependency and version-control folders and secret-looking files
        (.env, keys, credentials); include takes glob patterns such as
        "*.md". At most 500 files and 20 MB per call; unchanged files are
        skipped and a changed file's old chunks are marked superseded.
        """
        return await _tool_call(
            service.ingest,
            paths,
            memory_id,
            current_identity(),
            recursive=recursive,
            include=include,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    @server.tool(annotations=read_only)
    async def memorizz_lookup_entities(
        query: Optional[str] = None,
        name: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 10,
        include_superseded: bool = False,
    ) -> Dict[str, Any]:
        """Find entities (people, projects, services) by exact name or query.

        Give name for an exact match, query to search their facts, or both.
        A name also matches an alias (the name of a record merged into this
        one). Each attribute carries its source level (3 host or pinned, 2
        stated by the user, 1 inferred, tool or consolidation) and, when its
        value changed, a timeline of earlier values with the dates each held.
        """
        return await _tool_call(
            service.lookup_entities,
            current_identity(),
            query=query,
            name=name,
            memory_id=memory_id,
            limit=limit,
            include_superseded=include_superseded,
        )

    @server.tool(annotations=write)
    async def memorizz_upsert_entity(
        name: str,
        entity_type: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
        relations: Optional[list[EntityRelationArgument]] = None,
        memory_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create an entity or merge facts into the one with this name.

        attributes maps fact names to values, e.g. {"role": "tech lead"}.
        A relation target that doesn't exist yet is created by name. A value
        replaces the stored one only when the stored one does not come from
        a stronger source (the host, or pinned): such attributes are returned
        in not_applied and the offered value is kept in the history.
        """
        return await _tool_call(
            service.upsert_entity,
            name,
            current_identity(),
            entity_type=entity_type,
            attributes=attributes,
            relations=[item.model_dump() for item in relations or []],
            memory_id=memory_id,
        )

    @server.tool(annotations=write)
    async def memorizz_start_timer(
        minutes: float = 0, seconds: float = 0, label: str = ""
    ) -> Dict[str, Any]:
        """Start a countdown or short reminder: a pomodoro, tea, a call in 10 minutes.

        It counts down live in the MemoRizz CLI's status bar and in the local
        UI's chat, and alerts the user when it ends. Local stdio only. Put what
        to remember in label. A pomodoro with no length given is 25 minutes.
        """
        return await _tool_call(
            service.start_timer,
            current_identity(),
            minutes=minutes,
            seconds=seconds,
            label=label,
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_timers() -> Dict[str, Any]:
        """List this machine's timers with the time left on each."""
        return await _tool_call(service.list_timers, current_identity())

    @server.tool(annotations=write)
    async def memorizz_cancel_timer(timer_id: str = "") -> Dict[str, Any]:
        """Stop a timer. timer_id can be left out when only one is running."""
        return await _tool_call(
            service.cancel_timer, current_identity(), timer_id=timer_id
        )

    @server.tool(annotations=read_only)
    async def memorizz_memory_status(
        memory_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Report the backend, policy, embedding readiness and record counts.

        Embedding readiness comes from one short embedding call. Counts are
        for memory_id when given.
        """
        return await _tool_call(
            service.memory_status, current_identity(), memory_id=memory_id
        )

    @server.tool(annotations=read_only)
    async def memorizz_list_conversations(
        agent_id: str, limit: int = 20
    ) -> Dict[str, Any]:
        """List resumable tenant-scoped conversations for an exposed agent."""
        return await _tool_call(
            service.list_conversations,
            agent_id,
            current_identity(),
            limit=limit,
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_conversation(
        memory_id: str, thread_id: str, limit: int = 100
    ) -> Dict[str, Any]:
        """Read ordered messages from one tenant-scoped conversation."""
        return await _tool_call(
            service.get_conversation,
            memory_id,
            thread_id,
            current_identity(),
            limit=limit,
        )

    @server.resource("memorizz://server")
    async def server_resource() -> str:
        """Machine-readable public server capabilities and caller policy."""
        value = await _tool_call(service.server_info, current_identity())
        return json.dumps(value, ensure_ascii=False, indent=2)

    @server.resource("memorizz://agents/{agent_id}")
    async def agent_resource(agent_id: str) -> str:
        """Secret-free metadata for one exposed agent."""
        value = await _tool_call(service.get_agent, agent_id, current_identity())
        return json.dumps(value, ensure_ascii=False, indent=2)

    @server.resource("memorizz://agents/{agent_id}/conversations")
    async def conversations_resource(agent_id: str) -> str:
        """Recent tenant-scoped conversation summaries for an agent."""
        value = await _tool_call(
            service.list_conversations, agent_id, current_identity(), limit=50
        )
        return json.dumps(value, ensure_ascii=False, indent=2)

    @server.resource("memorizz://harness-runs/{run_id}")
    async def harness_run_resource(run_id: str) -> str:
        """Durable tenant-scoped harness run, result, and recent events."""
        value = await _tool_call(
            service.get_harness_run,
            run_id,
            current_identity(),
            include_events=True,
        )
        return json.dumps(value, ensure_ascii=False, indent=2)

    # -- fine-tuning: decision models, embedding models and rerankers -------
    from .finetune_tools import FineTuneTools

    finetune = FineTuneTools(service)

    @server.tool(annotations=read_only)
    async def memorizz_list_finetune_datasets(
        include_catalog: bool = False,
    ) -> Dict[str, Any]:
        """List fine-tuning datasets held in the memory provider and the active trained models. include_catalog adds the tasks (memory routing, relevance, retrieval…), base models and what this machine can train with."""
        return await _tool_call(
            finetune.list_datasets, current_identity(), include_catalog=include_catalog
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_finetune_dataset(
        dataset_id: str,
        status: Optional[str] = None,
        split: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Return a fine-tuning dataset: its task definition, label balance, a page of examples and its training runs."""
        return await _tool_call(
            finetune.get_dataset,
            dataset_id,
            current_identity(),
            status=status,
            split=split,
            limit=limit,
            offset=offset,
        )

    @server.tool(annotations=write)
    async def memorizz_create_finetune_dataset(
        kind: str,
        task: str,
        name: str = "",
        spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a dataset: kind decision (task memory_routing, relevance or custom), embedding (retrieval), reranker (relevance) or manager (memory_manager). spec overrides the task's question and options."""
        return await _tool_call(
            finetune.create_dataset,
            current_identity(),
            kind=kind,
            task=task,
            name=name,
            spec=spec,
        )

    @server.tool(annotations=write)
    async def memorizz_add_finetune_examples(
        dataset_id: str, examples: list[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Add labelled examples. Decision: {"input": {"state": ...}, "label": {question_id: {"choice": key}}}; retrieval: {"input": {"query", "positive", "negatives"}}."""
        return await _tool_call(
            finetune.add_examples, dataset_id, examples, current_identity()
        )

    @server.tool(annotations=write)
    async def memorizz_review_finetune_examples(
        dataset_id: str,
        accept: Optional[list[str]] = None,
        reject: Optional[list[str]] = None,
        accept_verified: bool = False,
    ) -> Dict[str, Any]:
        """Mark examples for training (accept) or leave them out (reject); accept_verified accepts every pending example a blind check agreed with."""
        return await _tool_call(
            finetune.review_examples,
            dataset_id,
            current_identity(),
            accept=accept,
            reject=reject,
            accept_verified=accept_verified,
        )

    @server.tool(annotations=execute)
    async def memorizz_generate_finetune_data(
        dataset_id: str,
        count: int = 40,
        teacher: Optional[str] = None,
        verifier: Optional[str] = None,
        context: str = "",
        topic: str = "",
        from_memory: bool = False,
        scenarios: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Write synthetic examples with a teacher LLM (provider/model) and check each blind (verifier, e.g. typesafe/jev-latest). Left pending for review. A memory manager dataset needs no teacher: code writes its examples from scenarios (all of them when none are named)."""
        return await _tool_call(
            finetune.generate,
            dataset_id,
            current_identity(),
            count=count,
            teacher=teacher,
            verifier=verifier,
            context=context,
            topic=topic,
            from_memory=from_memory,
            scenarios=scenarios,
        )

    @server.tool(annotations=execute)
    async def memorizz_start_finetune_run(
        dataset_id: str,
        base_model: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        from_run: Optional[str] = None,
        replay: Optional[list[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Start training on the accepted examples in the background; from_run continues an earlier run's model, replay mixes in earlier datasets' examples ([{"dataset_id", "fraction"}]). Follow it with memorizz_get_finetune_run."""
        return await _tool_call(
            finetune.start_training,
            dataset_id,
            current_identity(),
            base_model=base_model,
            params=params,
            from_run=from_run,
            replay=replay,
        )

    @server.tool(annotations=read_only)
    async def memorizz_get_finetune_run(run_id: str, after: int = 0) -> Dict[str, Any]:
        """Return a training run's status, metrics before and after, and its events after the cursor."""
        return await _tool_call(
            finetune.get_run, run_id, current_identity(), after=after
        )

    @server.tool(annotations=read_only)
    async def memorizz_finetune_decide(
        state: Any, run_id: Optional[str] = None, use: str = "memory_routing"
    ) -> Dict[str, Any]:
        """Ask a trained decision model about a state (default: the active memory-routing model, which picks the memory type to store it in)."""
        return await _tool_call(
            finetune.decide, current_identity(), state, run_id=run_id, use=use
        )

    @server.prompt()
    def memorizz_memory_assistant(objective: str) -> str:
        """Guide an MCP client through safe recall, agent execution, and storage."""
        return (
            "Use Memorizz to complete this objective: "
            f"{objective}\n\n"
            "1. Call memorizz_server_info to inspect policy and scopes.\n"
            "2. Discover and inspect an exposed agent, or search/list memories directly.\n"
            "3. On local stdio, create, update, or propose deletion of an agent only "
            "when the user asks; host approval resumes the exact call.\n"
            "4. Use memorizz_execute_agent only with user approval because the agent "
            "may call open-world tools and writes conversation memory.\n"
            "5. Compile learning memory or compact a conversation only in the caller's "
            "explicit memory/thread scope.\n"
            "6. Store or forget memory only when the user explicitly asks to change "
            "stored data.\n"
            "7. Preserve returned memory_id and thread_id values to resume a conversation."
            "\n8. For workspace tasks, inspect harness capabilities, start one bounded "
            "run, and poll its run or event record. Never invent approval or verification."
        )

    if resolved.transport != "stdio":
        # The two read-only tools ChatGPT's deep research and company
        # knowledge call (and a Pro plan's only tools for custom servers).

        @server.tool(annotations=read_only)
        async def search(query: str) -> ConnectorResults:
            """Search the user's memory (saved facts and known people, projects and things) and return matching records to fetch."""
            return ConnectorResults.model_validate(
                await _tool_call(service.connector_search, query, current_identity())
            )

        @server.tool(annotations=read_only)
        async def fetch(id: str) -> ConnectorDocument:
            """Read one record returned by search, with its full text."""
            return ConnectorDocument.model_validate(
                await _tool_call(service.connector_fetch, id, current_identity())
            )

    if resolved.tool_set == "memory":
        for tool in list(server._tool_manager.list_tools()):
            if tool.name not in MEMORY_TOOLS:
                server.remove_tool(tool.name)

    _harden_tool_input_schemas(server)
    server.memorizz_oauth_provider = oauth_provider
    return server


def _transport_security(config: MemorizzMCPServerConfig):
    """Host and Origin checks for a loopback bind, admitting the public URL."""
    from mcp.server.transport_security import TransportSecuritySettings

    if config.host not in ("127.0.0.1", "localhost", "::1"):
        return None
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]
    if config.public_url:
        public = urlparse(config.public_url)
        hosts += [public.netloc, f"{public.hostname}:*"]
        origins.append(f"{public.scheme}://{public.netloc}")
    if config.oauth:
        origins += list(_APP_ORIGINS)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )


def create_memorizz_http_app(
    config: Optional[MemorizzMCPServerConfig] = None,
    *,
    runtime: Optional[MemorizzRuntime] = None,
    oauth_store=None,
):
    """The Streamable HTTP app, with the OAuth sign-in routes when enabled."""
    resolved = config or MemorizzMCPServerConfig.from_env()
    server = create_memorizz_mcp_server(
        resolved, runtime=runtime, oauth_store=oauth_store
    )
    app = server.streamable_http_app(
        streamable_http_path=resolved.path,
        stateless_http=resolved.stateless_http,
        max_request_body_size=resolved.max_request_body_size,
        transport_security=_transport_security(resolved),
        host=resolved.host,
    )
    provider = server.memorizz_oauth_provider
    if provider is not None:
        from .oauth import oauth_routes

        # First, so its resource metadata (which lists the write scope too)
        # wins over the SDK's.
        app.router.routes[:0] = oauth_routes(
            provider, resource_path=resolved.path, documentation_url=DOCUMENTATION_URL
        )
    return app


def run_memorizz_mcp_server(
    config: Optional[MemorizzMCPServerConfig] = None,
) -> None:
    from ..cli.config import load_layered_env

    load_layered_env()
    resolved = config or MemorizzMCPServerConfig.from_env()
    if resolved.transport == "stdio":
        create_memorizz_mcp_server(resolved).run(transport="stdio")
        return
    import uvicorn

    uvicorn.run(
        create_memorizz_http_app(resolved),
        host=resolved.host,
        port=resolved.port,
        log_level="info",
    )
