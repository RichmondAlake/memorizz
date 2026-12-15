# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Data models for MemAgent configuration and state."""

from typing import Any, Dict, List, Mapping, Optional, Union

from pydantic import BaseModel, Field

from .constants import DEFAULT_INSTRUCTION, DEFAULT_MAX_STEPS, DEFAULT_TOOL_ACCESS


class MemAgentModel(BaseModel):
    """Data model for persisting and loading MemAgent configuration."""

    model: Optional[Any] = None
    llm_config: Optional[Dict[str, Any]] = None  # Configuration for the LLM
    # The model memory upkeep runs on (no credentials); None is the agent's.
    background_llm_config: Optional[Dict[str, Any]] = None
    agent_id: Optional[str] = None
    application_id: Optional[str] = None
    name: Optional[str] = None
    tools: Optional[Union[List, Any]] = None
    persona: Optional[Any] = None
    instruction: Optional[str] = Field(default=DEFAULT_INSTRUCTION)
    application_mode: Optional[str] = "assistant"
    memory_types: Optional[
        List[str]
    ] = None  # Custom memory types that override application_mode defaults
    max_steps: int = Field(default=DEFAULT_MAX_STEPS)
    memory_ids: Optional[List[str]] = None
    tool_access: Optional[str] = Field(default=DEFAULT_TOOL_ACCESS)
    knowledge_base_ids: Optional[List[str]] = None
    delegates: Optional[List[str]] = None  # Store delegate agent IDs
    embedding_provider: Optional[str] = None
    embedding_config: Optional[Dict[str, Any]] = None
    semantic_cache: Optional[bool] = False  # Enable semantic cache
    semantic_cache_config: Optional[
        Union[Any, Dict[str, Any]]
    ] = None  # Semantic cache configuration
    tool_result_policy: Optional[Dict[str, Any]] = None
    # Tool-call cache settings (``ToolCacheConfig.to_dict()``); None = off.
    tool_cache_config: Optional[Dict[str, Any]] = None
    context_policy: Optional[Dict[str, Any]] = None
    completion_policy: Optional[Dict[str, Any]] = None
    retrieval_policy: Optional[Dict[str, Any]] = None
    memory_consolidation: Optional[Dict[str, Any]] = None
    # Persona learning settings (PersonaLearningConfig); None = off.
    persona_learning: Optional[Dict[str, Any]] = None
    # Prospection loop settings (ProspectionPolicy); None = disabled.
    prospection: Optional[Dict[str, Any]] = None
    # Legacy alias from v0.17.29; migrated into ``prospection`` on load.
    proactive: Optional[Dict[str, Any]] = None
    # Voice: whether the agent speaks, and its VoiceConfig (provider, voice,
    # models). Never credentials: those come from the environment.
    voice: Optional[bool] = False
    voice_config: Optional[Dict[str, Any]] = None
    # Observability: whether turns are traced (None and True: yes), and the
    # ObservabilityConfig of where they go besides MemoRizz's own store
    # (None: nowhere else). Never credentials: those come from the environment.
    observability: Optional[bool] = None
    observability_config: Optional[Dict[str, Any]] = None
    # What persona learning has done: last review, a change waiting for review.
    persona_learning_state: Optional[Dict[str, Any]] = None
    # Memory routing of the agent's own writes (MemoryRoutingConfig); None = off.
    memory_routing: Optional[Dict[str, Any]] = None
    # The agent's own reranker (RerankerConfig); None follows the store's.
    reranker: Optional[Dict[str, Any]] = None
    # The decision model features switched on with True ask
    # (DecisionModelConfig); None: those features use "auto".
    decision_model: Optional[Dict[str, Any]] = None
    # The memory manager that writes memory operations after each turn and
    # in consolidation (MemoryManagerConfig); None: the background model.
    memory_manager: Optional[Dict[str, Any]] = None
    # Which record entity facts about the user land on (EntityPolicy); None
    # is the default (records found by name).
    entity_policy: Optional[Dict[str, Any]] = None
    delegation_config: Optional[Dict[str, Any]] = None
    skill_retrieval: bool = False
    skill_retrieval_config: Optional[Dict[str, Any]] = None
    semantic_layer_config: Optional[Dict[str, Any]] = None
    context_window_tokens: Optional[int] = None
    # "explicit" when context_window_tokens is a cap someone set. Records
    # without it come from releases that saved the effective budget instead.
    context_window_source: Optional[str] = None
    # Custom conversation names shown in the playground, by memory_id.
    thread_titles: Optional[Dict[str, str]] = None
    is_favorite: bool = False
    # One agent serving many users: every call names its memory and user.
    multi_tenant: bool = False
    internet_access_provider: Optional[str] = None
    internet_access_config: Optional[Dict[str, Any]] = None
    skills_marketplace_provider: Optional[str] = None
    skills_marketplace_config: Optional[Dict[str, Any]] = None
    sandbox_provider: Optional[Union[str, Dict[str, Any]]] = None
    browser_control: Optional[Union[str, Dict[str, Any]]] = None
    meta_harness: bool = False
    meta_harness_mode: Optional[str] = None
    default_harness: str = "auto"
    harness_config: Optional[Dict[str, Any]] = None
    skill_paths: Optional[List[str]] = None
    mcp_servers: Optional[List[Dict[str, Any]]] = None
    self_aware: bool = False
    self_aware_config: Optional[Dict[str, Any]] = None
    continual_learning: bool = False
    continual_learning_config: Optional[Dict[str, Any]] = None
    learning_control_plane: bool = False
    learning_control_plane_config: Optional[Dict[str, Any]] = None
    automations_enabled: bool = True
    capability_requests: bool = True
    default_timezone: Optional[str] = None
    whatsapp_enabled: bool = False
    whatsapp_config: Optional[Dict[str, Any]] = None

    model_config = {
        "arbitrary_types_allowed": True  # Allow arbitrary types like Toolbox
    }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "MemAgentModel":
        """Rebuild an agent from its stored document.

        Every model field the document holds is restored, so a field added to
        the model round-trips on every backend without another copy to update.
        A missing or null value keeps the model default.
        """
        values: Dict[str, Any] = {
            name: document[name]
            for name in cls.model_fields
            if name not in {"model", "persona"} and document.get(name) is not None
        }
        for name, field in cls.model_fields.items():
            if field.annotation is bool and name in values:
                values[name] = bool(values[name])
        stored_id = document.get("_id")
        values["agent_id"] = document.get("agent_id") or (
            str(stored_id) if stored_id is not None else None
        )
        values["memory_ids"] = document.get("memory_ids") or []
        if values.get("prospection") is None and values.get("proactive") is not None:
            values["prospection"] = values["proactive"]
        agent = cls(**values)
        persona = document.get("persona")
        if persona:
            from ..long_term.semantic.persona.persona import Persona

            # from_dict keeps stored goals and background from being merged
            # with role defaults a second time, and round-trips the version.
            agent.persona = Persona.from_dict(persona)
        return agent


class MemAgentConfig:
    """Configuration helper for MemAgent initialization."""

    def __init__(
        self,
        instruction: str = DEFAULT_INSTRUCTION,
        max_steps: int = DEFAULT_MAX_STEPS,
        tool_access: str = DEFAULT_TOOL_ACCESS,
        semantic_cache: bool = False,
        **kwargs,
    ):
        self.instruction = instruction
        self.max_steps = max_steps
        self.tool_access = tool_access
        self.semantic_cache = semantic_cache

        # Store additional configuration
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
