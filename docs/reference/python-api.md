# Python SDK API

This page covers the stable, high-value Python surface. Import public types from
`memorizz` unless a guide documents a provider-specific module.

## MemAgent

::: memorizz.memagent.core.MemAgent
    options:
      members:
        - run
        - run_stream_events
        - arun_stream_events
        - validate_configuration
        - capability_report
        - semantic_cache_stats
        - inspect_semantic_cache
        - invalidate_semantic_cache
        - tool_cache_stats
        - enable_tool_cache
        - disable_tool_cache
        - invalidate_tool_cache
        - generate_summaries
        - with_background_model
        - wait_for_memory_upkeep
        - describe_memory
        - with_memory_consolidation
        - with_persona_learning
        - with_voice
        - with_observability
        - observability_status
        - observability_url
        - flush_observability
        - voice_status
        - speak
        - listen
        - run_voice
        - start_voice_session
        - end_voice_session
        - enter_environment
        - leave_environment
        - review_persona
        - apply_persona_proposal
        - dismiss_persona_proposal
        - undo_persona_change
        - persona_learning_status
        - with_also_recall_from
        - with_prospection
        - prospect
        - prospects
        - accept_prospect
        - dismiss_prospect
        - defer_prospect
        - record_prospect_outcome
        - snooze_prospection
        - on_prospect
        - prospection_status
        - prospection_metrics
        - prospection_tick
        - start_prospection
        - stop_prospection
        - note_prospection_event
        - with_memory_routing
        - with_reranker
        - remember
        - add_knowledge
        - plan_memory_consolidation
        - apply_memory_consolidation
        - restore_memory_consolidation
        - pending_memory_consolidations
        - observability_summary
        - get_trace_context
        - trace_url
        - build_personalization_context
        - last_memory_context_evidence
        - last_tool_outcomes
        - last_turn_limits
        - record_feedback
        - record_task_outcome
        - has_automations
        - create_automation
        - list_automations
        - get_automation
        - pause_automation
        - resume_automation
        - trigger_automation
        - list_automation_runs
        - delete_automation
        - list_approval_proposals
        - approve
        - reject
        - cancel_approval
        - resume_approval
        - resume_rejection
        - discover_mcp_tools
        - close
        - lifecycle
      show_source: false
      show_root_heading: true

### Persistence

`agent.save()` stores the current definition in its configured memory provider.
`MemAgent.load(agent_id, memory_provider=provider, **overrides)` restores it;
omit `memory_provider` only when the definition lives in the default filesystem
provider. Tool code is not stored: pass the functions back with
`tools=[...]`, which also restores their `governed_tool` policies.

`MemAgentBuilder.with_knowledge_base(ids)` attaches knowledge bases by the ids
`ingest_knowledge` returns. Their chunks are recalled automatically whenever
`knowledge_base` is one of the agent's memory types (the `assistant`,
`workflow` and `deep_research` modes include it), whatever `memory_id` they
were ingested under. Rebuilding a named agent keeps its stored knowledge bases
unless `with_knowledge_base` is called.

## Personalization context

`PersonalizationContext` is the provider-neutral boundary between durable
memory and a host application's generation prompt. Cross-thread conversation
recall is disabled by default and becomes available only when the host opts in
with an exact `memory_id` and authenticated `user_id`.

```python
from memorizz import PersonalizationPolicy

personalization = agent.build_personalization_context(
    "Draft a LinkedIn post about memory observability",
    memory_id="workspace-7",
    user_id="user-42",
    exclude_thread_id="current-thread",
    preferences={"preferred_tone": "concise and technical"},
    policy=PersonalizationPolicy(
        conversation_recall=True,
        min_relevance_score=0.70,
        max_conversation_memories=2,
    ),
)

response = agent.run(
    "Draft the post.",
    memory_id="workspace-7",
    user_id="user-42",
    context={"personalization_context": personalization.to_dict()},
)
```

The rendered prompt tells the model to use memories only when they naturally
improve the current answer. `personalization.trace_summary()` and
`agent.last_memory_context_evidence()` contain counts, scores, attribute names,
and hashed references, not the underlying profile values or conversation text.
With continual learning on, recall arrives as one evidence pack: its items are
counted in `source_counts["evidence_items"]`, by source in
`evidence_source_counts`, and referenced in `evidence_refs`.
`learning_control_plane.explain_last_retrieval()` explains each choice.
For retrieval evaluation, `agent.last_memory_context_evidence(include_ids=True)`
also returns the plain record ids behind those references (see
[retrieved record ids](../guides/context-efficiency.md#retrieved-record-ids-for-evaluation)).

### Canonical user entities and duplicate cleanup

Use a stable application-owned `identity_key` for profile writes. Name changes
then update one deterministic entity instead of creating a second profile.
This field is deliberately absent from the model-facing `entity_memory_upsert`
tool: only a trusted host or application may bind a canonical identity.
Existing cross-name duplicates are never merged heuristically: preview an exact
selection first, inspect conflicts, and only then apply a reversible soft
supersession.

```python
from memorizz.long_term.semantic.entity_memory import EntityMemory

entities = EntityMemory(provider)
preview = entities.consolidate_duplicate_entities(
    memory_id="workspace-7",
    user_id="user-42",
    entity_ids=["reviewed-id-1", "reviewed-id-2"],
    canonical_identity_key="authenticated_user",
)

# After operator review of preview["groups"]:
applied = entities.consolidate_duplicate_entities(
    memory_id="workspace-7",
    user_id="user-42",
    entity_ids=["reviewed-id-1", "reviewed-id-2"],
    canonical_identity_key="authenticated_user",
    apply=True,
)
```

The apply path writes and verifies the merged canonical row before setting
`metadata.superseded_by` on aliases. It does not delete records. Anonymous
legacy rows require the separate explicit `migrate_legacy_scope` operator step;
authenticated runtime reads never adopt them automatically.

## MemAgentBuilder

::: memorizz.memagent.builders.agent_builder.MemAgentBuilder
    options:
      members:
        - with_name
        - with_instruction
        - with_model
        - with_llm_config
        - with_persona
        - with_favorite
        - with_memory_provider
        - with_memory_ids
        - with_application_mode
        - with_tools
        - with_tool
        - with_toolbox
        - with_mcp_servers
        - with_internet_access_provider
        - with_skills_marketplace
        - with_skill_paths
        - with_sandbox
        - with_sandbox_provider
        - with_browser_control
        - with_browser_control_provider
        - with_meta_harness
        - with_execution_harness
        - with_semantic_cache
        - with_tool_cache
        - with_embedding_provider
        - with_retrieval_policy
        - with_also_recall_from
        - with_background_model
        - with_memory_consolidation
        - with_memory_routing
        - with_reranker
        - with_context_policy
        - with_tool_result_policy
        - with_approval_store
        - with_skills
        - with_skill_retrieval
        - with_skillbox
        - with_continual_learning
        - with_learning_control_plane
        - with_workflow_outcome_evaluator
        - with_delegation
        - with_delegates
        - with_semantic_layer
        - with_completion_policy
        - with_automations_enabled
        - with_default_timezone
        - with_self_aware
        - with_prospection
        - with_entity_memory
        - with_tool_access
        - with_max_steps
        - with_verbose
        - with_oracle_from_env
        - with_e2b_from_env
        - build
        - build_and_save
      show_source: false
      show_root_heading: true

## Prospection loop

`MemAgent(prospection=...)` (off by default: `prospection=False`) and
`with_prospection(...)` take `True`, a level name (`"low"`, `"medium"`,
`"high"`, `"ultra"`), a dict of settings, or a `ProspectionPolicy`.
`agent.prospect()` writes and returns `Prospect` memory units persisted in
`MemoryType.PROSPECTS`. See the [prospection loop guide](../guides/prospection.md).

::: memorizz.prospection.ProspectionPolicy
    options:
      show_source: false
      show_root_heading: true

::: memorizz.prospection.Prospect
    options:
      show_source: false
      show_root_heading: true

## Publishing to a Simuground

`memorizz.cloud` publishes an agent's definition (name, instruction and
persona) to a hosted Simuground with a workshop key, and, if you add one, your
LinkedIn profile link (`publish(agent, linkedin=...)`), which goes only to the
owners of the agents yours meets. The copy's memory stays on the server;
`meetings()` and `chat()` read it back, and open only the agent that key
published. `meetings_tool()` gives a local agent a read-only
`simuground_meetings` tool, so prospection can scan who its copy met.

::: memorizz.cloud.connect
    options:
      show_source: false
      show_root_heading: true

::: memorizz.cloud.publish
    options:
      show_source: false
      show_root_heading: true

::: memorizz.cloud.status
    options:
      show_source: false
      show_root_heading: true

::: memorizz.cloud.meetings
    options:
      show_source: false
      show_root_heading: true

::: memorizz.cloud.chat
    options:
      show_source: false
      show_root_heading: true

::: memorizz.cloud.meetings_tool
    options:
      show_source: false
      show_root_heading: true

::: memorizz.cloud.CloudError
    options:
      show_source: false
      show_root_heading: true

## Meta-harness

::: memorizz.metaharness.service.MetaHarness
    options:
      members:
        - from_env
        - register
        - list_harnesses
        - probe
        - run
        - start
        - stream
        - approve
        - reject
        - resume_approval
        - resume_approval_start
        - cancel
        - retry
        - run_plan
        - compare
        - continue_conversation
        - refine_memory
        - recover_interrupted_runs
        - close
      show_source: false
      show_root_heading: true

::: memorizz.metaharness.models.HarnessTask
    options:
      show_source: false
      show_root_heading: true

::: memorizz.metaharness.models.HarnessPermissions
    options:
      show_source: false
      show_root_heading: true

A run reads and writes one memory, its task's `memory_id`. Two fields of
`HarnessPermissions` change that: `mcp_read_memory_ids` names up to 5 other
memories the run may read and never write, and `mcp_memory_scope="all"`
opens it to every memory of the user (`"run"` is the default). A run with no
`memory_id` is private: it starts with nothing from memory and its answer is
not saved.

::: memorizz.metaharness.memory_refine.HarnessMemoryRefine
    options:
      members:
        - answers
        - findings
        - plan
        - run
        - list_runs
        - maybe_start
      show_source: false
      show_root_heading: true

::: memorizz.metaharness.memory_refine.RefineSettings
    options:
      show_source: false
      show_root_heading: true

`meta.memory_refine` is the `HarnessMemoryRefine` of a `MetaHarness`, and
`meta.refine_memory(memory_id)` runs one cycle. Both classes are exported
from `memorizz.metaharness`.

::: memorizz.metaharness.base.AgentHarness
    options:
      show_source: false
      show_root_heading: true

See the [memory-first meta-harness guide](../guides/meta-harness.md) for the
adapter security matrix and complete SDK, CLI, UI, and MCP workflows.

## Runtime policies

::: memorizz.tooling.governed_tool
    options:
      show_source: false
      show_root_heading: true

::: memorizz.tooling.ToolPolicy
    options:
      show_source: false
      show_root_heading: true

::: memorizz.tool_cache.ToolCacheConfig
    options:
      show_source: false
      show_root_heading: true

::: memorizz.tooling.ToolResultPolicy
    options:
      show_source: false
      show_root_heading: true

::: memorizz.tool_outcomes.ToolOutcome
    options:
      show_source: false
      show_root_heading: true

::: memorizz.tool_outcomes.ToolOutcomeStatus
    options:
      show_source: false
      show_root_heading: true

::: memorizz.tool_outcomes.ToolResult
    options:
      show_source: false
      show_root_heading: true

::: memorizz.tooling.ContextPolicy
    options:
      show_source: false
      show_root_heading: true

::: memorizz.retrieval.RetrievalPolicy
    options:
      show_source: false
      show_root_heading: true

::: memorizz.learning.consolidation.ConsolidationConfig
    options:
      show_source: false
      show_root_heading: true

::: memorizz.memagent.memory_routing.MemoryRoutingConfig
    options:
      show_source: false
      show_root_heading: true

::: memorizz.reranking.RerankerConfig
    options:
      show_source: false
      show_root_heading: true

::: memorizz.learning.consolidation.ConsolidationPlan
    options:
      show_source: false
      show_root_heading: true

::: memorizz.completion.CompletionPolicy
    options:
      show_source: false
      show_root_heading: true

## Model providers

::: memorizz.llms.llm_provider.LLMProvider
    options:
      show_source: false
      show_root_heading: true
      members:
        - generate
        - generate_stream
        - get_config
        - get_last_usage
        - get_context_window_tokens

## Memory providers

::: memorizz.memory_provider.base.MemoryProvider
    options:
      show_source: false
      show_root_heading: true
      members:
        - store
        - retrieve_by_query
        - retrieve_by_id
        - list_all
        - retrieve_conversation_history_ordered_by_timestamp
        - query_observability_records
        - invalidate_semantic_cache
        - store_memagent
        - delete_memagent
        - list_memagents
        - delete_scope
        - close

See the [custom provider contract](../memory-providers/custom.md) before
implementing this interface, particularly the three-state `user_id` filter.
[Delete a scope](../memory-providers/scoped-cleanup.md) describes what
`delete_scope` removes, and keeps with `keep_traces=True`, on each provider.

## Memory evaluation

The normalized memory-suite SDK keeps diagnostic runs separate from exact
paper reproduction. Use `get_protocol_manifest()` before a run and inspect the
returned report's `comparison_label`, `paper_comparable`, and
`comparability_reasons` fields before publishing a comparison.

```python
from memorizz.benchmarks.memory_suite import (
    get_protocol_manifest,
    run_memory_suite,
    verify_dataset,
)

readiness = verify_dataset("longmemeval-v2", data_path="./datasets/lme-v2")
protocol = get_protocol_manifest("longmemeval-v2")

report = run_memory_suite(
    "longmemeval-v2",
    "./datasets/lme-v2",
    variant="standard-100",
    profile="smoke",
    workspace="./.memorizz-eval",
    memory_backend="filesystem",  # use "oracle" for Oracle AI Database
    candidate_pool_size=256,
    lexical_ratio=0.35,
    oracle_reader=True,
)
```

`MemorySuiteRunner` additionally accepts injected model, judge, embedding, and
memory-provider objects for deterministic tests. See the
[evaluation-suite guide](../evaluation-suite.md) for official-source sync,
strict comparability, CLI equivalents, and result interpretation.
