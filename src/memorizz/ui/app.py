# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""FastAPI application for Memorizz Local UI."""

import asyncio
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from .._env_io import apply_env_updates as _shared_apply_env_updates
from .._env_io import env_override_warnings
from .._env_io import load_layered_env as _load_layered_env
from .._env_io import resolve_env_file as _resolve_env_file
from .._env_io import validate_env_updates
from .connection import (
    CONNECT_FIELDS,
    PROVIDER_LABELS,
    READ_ONLY_ALLOWED_POSTS,
    SECRET_FIELDS,
    connect_at_startup,
    connect_provider,
    connection_target,
    disconnect_provider,
    format_connect_error,
    mask_uri,
    resolve_startup_connection,
)
from .helpers import (
    DEFAULT_LLM_MODEL_BY_PROVIDER,
    DEFAULT_LLM_PROVIDER,
    LLM_MODEL_CATALOG,
    _build_agent_nav_items,
    _extract_agent_identifier,
    _extract_agent_persona_name,
    _get_default_llm_model,
    _get_default_llm_provider,
    _list_agents,
    _parse_bool,
    _to_text,
    _validate_sandbox_provider_choice,
)
from .integrations_view import settings_summary
from .routers.agents_api import router as agents_api_router
from .routers.agents_crud import router as agents_crud_router
from .routers.capabilities import router as capabilities_router
from .routers.comparisons import router as comparisons_router
from .routers.comparisons import stop_comparison_workers
from .routers.connected_apps import connected_apps_context
from .routers.connected_apps import router as connected_apps_router
from .routers.connectors import router as connectors_router
from .routers.continual_learning import router as continual_learning_router
from .routers.evalground import router as evalground_router
from .routers.evalground import stop_active_eval_run_processes
from .routers.finetune import router as finetune_router
from .routers.harnesses import router as harnesses_router
from .routers.huggingface import router as huggingface_router
from .routers.knowledge_base import router as knowledge_base_router
from .routers.learning_control_plane import router as learning_control_plane_router
from .routers.mcp import router as mcp_router
from .routers.memory_pages import router as memory_pages_router
from .routers.memory_transfer import router as memory_transfer_router
from .routers.ollama import router as ollama_router
from .routers.oracle_docker import router as oracle_docker_router
from .routers.playground import router as playground_router
from .routers.traces import router as traces_router
from .routers.vercel_skills import router as vercel_skills_router
from .routers.whatsapp import router as whatsapp_router
from .security import UIAccessController, ui_read_only
from .state import STATIC_DIR, _state, close_meta_harness, templates

logger = logging.getLogger(__name__)


DEFAULT_GRAALPY_INTERNET_ACCESS = "0"

SETTINGS_SECTIONS = [
    {
        "title": "Memory provider & Notion",
        "description": "Saved defaults do not reconnect the current UI or migrate memory. Use Connect to switch this UI's provider. For guided Notion setup, run memorizz notion connect in a terminal.",
        "fields": [
            {
                "env": "MEMORIZZ_BACKEND",
                "label": "Default memory provider",
                "field_type": "select",
                "options": [{"value": "", "label": "Keep unchanged"}]
                + [
                    {"value": name, "label": name.title()}
                    for name in ("filesystem", "mongodb", "oracle", "notion")
                ],
                "hint": "Memory storage, not the LLM provider. Applies to new CLI / MCP processes.",
            },
            {
                "env": "NOTION_TOKEN",
                "label": "Notion connection token",
                "placeholder": "Leave blank to keep the configured token",
                "hint": "Share the exact parent page or library with this Notion connection. The token is never prefilled.",
            },
            {
                "env": "MEMORIZZ_NOTION_DATA_SOURCE_ID",
                "label": "Notion memory data source ID",
                "field_type": "text",
                "placeholder": "Data-source UUID (not the enclosing database ID)",
                "hint": "memorizz notion connect resolves database URLs and checks the managed memory columns.",
            },
            {
                "env": "MEMORIZZ_NOTION_SEMANTIC_BACKEND",
                "label": "Notion semantic / vector backend",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Keep unchanged (default: filesystem)"}
                ]
                + [
                    {"value": name, "label": name.title()}
                    for name in ("filesystem", "mongodb", "oracle", "none")
                ],
                "hint": "Notion stores documents; this provider stores vectors. None disables semantic search. Configure its credentials separately using the CLI wizard.",
            },
            {
                "env": "MEMORIZZ_NOTION_VECTOR_PATH",
                "label": "Notion filesystem vector directory",
                "field_type": "text",
                "placeholder": "Automatic separate directory per library when unset",
                "hint": "Requires the filesystem extra and a configured embedding provider/model.",
            },
        ],
    },
    {
        "title": "LLM & embeddings",
        "description": "Keys used by OpenAI, Anthropic, Google Gemini, Azure OpenAI, OpenRouter, Liquid AI, Ollama, Voyage AI, and Hugging Face integrations.",
        "fields": [
            {
                "env": "OPENAI_API_KEY",
                "label": "OpenAI API key",
                "placeholder": "sk-...",
                "hint": "Required for OpenAI LLM and embedding providers.",
            },
            {
                "env": "ANTHROPIC_API_KEY",
                "label": "Anthropic API key",
                "placeholder": "sk-ant-...",
                "hint": "Required for Anthropic Claude LLM provider.",
            },
            {
                "env": "GEMINI_API_KEY",
                "label": "Google Gemini API key",
                "placeholder": "Gemini API key",
                "hint": "Required for Gemini models. Create one at aistudio.google.com/apikey. GOOGLE_API_KEY is read too when this is not set. A key with no billing reaches only the models Google offers on its free tier.",
            },
            {
                "env": "AZURE_OPENAI_API_KEY",
                "label": "Azure OpenAI API key",
                "placeholder": "azure-...",
                "hint": "Used by Azure OpenAI LLM and embedding providers.",
            },
            {
                "env": "OPENROUTER_API_KEY",
                "label": "OpenRouter API key",
                "placeholder": "sk-or-...",
                "hint": "One key for the models OpenRouter serves.",
            },
            {
                "env": "LIQUID_API_KEY",
                "label": "Liquid AI API key",
                "placeholder": "liquid_...",
                "hint": "For Liquid's LFM3 models and its hosted d1 decision models. Create one in the Liquid Console.",
            },
            {
                "env": "OLLAMA_HOST",
                "label": "Ollama host URL",
                "placeholder": "http://localhost:11434",
                "hint": "Ollama server URL. Defaults to http://localhost:11434.",
            },
            {
                "env": "VOYAGE_API_KEY",
                "label": "Voyage AI API key",
                "placeholder": "pa-...",
                "hint": "Used by the Voyage AI embedding provider.",
            },
            {
                "env": "HF_TOKEN",
                "label": "Hugging Face token",
                "placeholder": "hf_...",
                "hint": "Optional token for private Hugging Face models.",
            },
            {
                "env": "MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER",
                "label": "Default embedding provider",
                "hint": "Default for filesystem, MongoDB, Oracle external embeddings, and Notion's separate vector store when not explicitly overridden.",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Not set"},
                    {"value": "openai", "label": "OpenAI"},
                    {"value": "azure", "label": "Azure OpenAI"},
                    {"value": "huggingface", "label": "Hugging Face"},
                    {"value": "voyageai", "label": "Voyage AI"},
                    {"value": "ollama", "label": "Ollama"},
                ],
            },
            {
                "env": "MEMORIZZ_DEFAULT_EMBEDDING_MODEL",
                "label": "Default embedding model",
                "field_type": "text",
                "placeholder": "text-embedding-3-small",
                "hint": "Optional model id used with the default embedding provider.",
            },
            {
                "env": "MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS",
                "label": "Default embedding dimensions",
                "field_type": "text",
                "placeholder": "1536",
                "hint": "Optional output dimensions; must match the selected model and vector index/schema. Changing dimensions may require a new index and sync.",
            },
            {
                "env": "MEMORIZZ_DEFAULT_EMBEDDING_BASE_URL",
                "label": "Embedding server URL",
                "field_type": "text",
                "placeholder": "http://localhost:11434/v1",
                "hint": "With the OpenAI provider: an OpenAI-compatible server such as Ollama, vLLM or LM Studio. Any model name works there.",
            },
            {
                "env": "MEMORIZZ_DEFAULT_EMBEDDING_API_KEY",
                "label": "Embedding server API key",
                "placeholder": "Only if the server needs one",
                "hint": "Sent only to the embedding server URL above. The OpenAI key is never sent to it.",
            },
            {
                "env": "MEMORIZZ_ORACLE_IN_DATABASE_EMBEDDING",
                "label": "Oracle embedding mode",
                "hint": "Use Oracle's ONNX model, or use the external embedding provider configured above.",
                "field_type": "select",
                "default_value": "true",
                "options": [
                    {"value": "true", "label": "Oracle in-database ONNX"},
                    {"value": "false", "label": "Configured external provider"},
                ],
            },
        ],
    },
    {
        "title": "Default agent model",
        "description": "Default provider/model used in Agent creation and Playground config when not explicitly set on an agent.",
        "fields": [
            {
                "env": "MEMORIZZ_DEFAULT_LLM_PROVIDER",
                "label": "Default LLM provider",
                "hint": "Applies to newly-created agents unless overridden.",
                "field_type": "select",
                "default_value": DEFAULT_LLM_PROVIDER,
                "options": [
                    {"value": "openai", "label": "OpenAI"},
                    {"value": "anthropic", "label": "Anthropic"},
                    {"value": "gemini", "label": "Google Gemini"},
                    {"value": "azure", "label": "Azure OpenAI"},
                    {"value": "ollama", "label": "Ollama (Local)"},
                    {"value": "huggingface", "label": "HuggingFace"},
                    {"value": "mlx", "label": "MLX (Apple Silicon)"},
                    {"value": "openrouter", "label": "OpenRouter"},
                    {"value": "liquid", "label": "Liquid AI"},
                    {
                        "value": "local-openai",
                        "label": "Local OpenAI-compatible (llama.cpp / LM Studio)",
                    },
                ],
            },
            {
                "env": "MEMORIZZ_DEFAULT_LLM_MODEL",
                "label": "Default model / deployment",
                "hint": "Provider-aware dropdown populated from the latest supported model catalog.",
                "field_type": "select",
                "default_value": DEFAULT_LLM_MODEL_BY_PROVIDER[DEFAULT_LLM_PROVIDER],
                "options": [],
            },
        ],
    },
    {
        "title": "Internet access",
        "description": "Keys for Tavily, Firecrawl, Exa, and other web browsing providers.",
        "fields": [
            {
                "env": "TAVILY_API_KEY",
                "label": "Tavily API key",
                "placeholder": "tvly-...",
                "hint": "Preferred default for Memorizz internet access.",
            },
            {
                "env": "FIRECRAWL_API_KEY",
                "label": "Firecrawl API key",
                "placeholder": "fc-...",
                "hint": "Fallback provider for web browsing workflows.",
            },
            {
                "env": "EXA_API_KEY",
                "label": "Exa API key",
                "placeholder": "Exa API key",
                "hint": "Search by meaning, with the passages that answer the query.",
            },
            {
                "env": "MEMORIZZ_DEFAULT_INTERNET_PROVIDER_API_KEY",
                "label": "Default internet provider API key",
                "placeholder": "provider-key",
                "hint": "Used when MEMORIZZ_DEFAULT_INTERNET_PROVIDER is set.",
            },
        ],
    },
    {
        "title": "Skills marketplace",
        "description": "API keys for skillsmp.com and Vercel Agent Skills (skills.sh) marketplace integrations.",
        "fields": [
            {
                "env": "SKILLSMP_API_KEY",
                "label": "SkillsMP API key",
                "placeholder": "sk_live_skillsmp_...",
                "hint": "Used for https://skillsmp.com/ API access in agent marketplace tools.",
            },
            {
                "env": "GITHUB_TOKEN",
                "label": "GitHub personal access token",
                "placeholder": "ghp_...",
                "hint": (
                    "Required for Vercel Agent Skills search (uses GitHub's code search API, which "
                    "requires authentication). Also raises GitHub API rate limits from 60 to 5,000 "
                    "requests/hour. Memorizz only reads public skills data, so "
                    "<strong>no scopes are required</strong> — create a classic token with every box "
                    "unchecked at "
                    '<a href="https://github.com/settings/tokens/new?description=Memorizz%20Vercel%20Skills" '
                    'target="_blank" rel="noopener noreferrer">github.com/settings/tokens</a>. '
                    "(If you need to tick something, <code>public_repo</code> is the safe minimum — "
                    "do <em>not</em> grant <code>repo</code>, which includes private-repo write access.) "
                    "See the "
                    '<a href="https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens" '
                    'target="_blank" rel="noopener noreferrer">GitHub docs</a> for step-by-step instructions.'
                ),
            },
        ],
    },
    {
        "title": "Voice",
        "description": "Keys for agents created with voice=True. An agent's voice provider is chosen on the agent (LiveKit unless it names another); only the keys of the providers you use are needed.",
        "fields": [
            {
                "env": "LIVEKIT_URL",
                "label": "LiveKit server URL",
                "field_type": "text",
                "placeholder": "wss://your-project.livekit.cloud",
                "hint": "LiveKit is the default voice provider. Speech models come from LiveKit Inference, a LiveKit Cloud service. Needs the voice extra.",
            },
            {
                "env": "LIVEKIT_API_KEY",
                "label": "LiveKit API key",
                "placeholder": "API...",
                "hint": "From the LiveKit Cloud project's settings.",
            },
            {
                "env": "LIVEKIT_API_SECRET",
                "label": "LiveKit API secret",
                "placeholder": "Leave blank to keep the configured secret",
                "hint": "Signs the tokens that let the browser and the agent join a call.",
            },
            {
                "env": "ELEVENLABS_API_KEY",
                "label": "ElevenLabs API key",
                "placeholder": "sk_...",
                "hint": "For agents whose voice provider is ElevenLabs (speech and transcription).",
            },
            {
                "env": "VAPI_API_KEY",
                "label": "Vapi private API key",
                "placeholder": "Leave blank to keep the configured key",
                "hint": "For agents whose voice provider is Vapi. Creates the assistant that calls this agent.",
            },
            {
                "env": "VAPI_PUBLIC_KEY",
                "label": "Vapi public key",
                "field_type": "text",
                "placeholder": "The key the browser starts a call with",
                "hint": "Safe to show: Vapi's public key is meant for the browser.",
            },
            {
                "env": "MEMORIZZ_PUBLIC_URL",
                "label": "Public address of this UI",
                "field_type": "text",
                "placeholder": "https://your-tunnel.example.com",
                "hint": "Vapi asks the agent for each reply from its own servers, so it needs an https address that reaches this UI (a tunnel or a deployment). LiveKit and ElevenLabs do not need it.",
            },
        ],
    },
    {
        "title": "Observability",
        "description": "Keys for agents whose traces are also sent to Sentry. Where an agent's traces go is chosen on the agent; without a provider they stay in MemoRizz and need nothing here.",
        "fields": [
            {
                "env": "SENTRY_DSN",
                "label": "Sentry DSN",
                "placeholder": "https://<key>@o<org>.ingest.sentry.io/<project>",
                "hint": "From the Sentry project's Client Keys. Each turn of an agent whose observability provider is Sentry is sent there as one trace. Needs the sentry extra.",
            },
            {
                "env": "SENTRY_ORG",
                "label": "Sentry organisation slug",
                "field_type": "text",
                "placeholder": "acme",
                "hint": "The name in your Sentry address (acme.sentry.io). Used for the link that opens an agent's traces in Sentry; an agent can name its own.",
            },
        ],
    },
    {
        "title": "Browser control",
        "description": (
            "Configure the isolated Browser Use provider. Browser tasks are "
            "always side-effecting and require durable operator approval."
        ),
        "fields": [
            {
                "env": "MEMORIZZ_BROWSER_CONTROL_PROVIDER",
                "label": "Default browser control provider",
                "hint": "Browser automation is opt-in; choose Browser Use or leave disabled.",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "None (disabled)"},
                    {"value": "browseruse", "label": "Browser Use (isolated tool)"},
                ],
            },
            {
                "env": "BROWSER_USE_API_KEY",
                "label": "Browser Use API key",
                "placeholder": "bu_...",
                "hint": "Only required when the Browser Use model provider is selected.",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_COMMAND",
                "label": "Browser Use entry point",
                "placeholder": "browser-use",
                "hint": "Entry point from an isolated Python 3.11+ Browser Use installation.",
                "field_type": "text",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_PYTHON_COMMAND",
                "label": "Browser Use Python path",
                "placeholder": "/absolute/path/to/browser-use/bin/python",
                "hint": "Optional override when the entry point does not expose an absolute interpreter shebang.",
                "field_type": "text",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_LLM_PROVIDER",
                "label": "Browser Use LLM provider",
                "field_type": "select",
                "options": [
                    {"value": "openai", "label": "OpenAI"},
                    {"value": "anthropic", "label": "Anthropic"},
                    {"value": "google", "label": "Google"},
                    {"value": "browseruse", "label": "Browser Use"},
                ],
                "default_value": "openai",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_MODEL",
                "label": "Browser Use model",
                "placeholder": "gpt-4.1-mini",
                "hint": "Optional model override for the selected provider.",
                "field_type": "text",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_ALLOWED_DOMAINS",
                "label": "Allowed domains",
                "placeholder": "calendar.google.com, *.notion.so",
                "hint": "Comma-separated navigation allowlist. Empty permits any public domain.",
                "field_type": "text",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_PROHIBITED_DOMAINS",
                "label": "Prohibited domains",
                "placeholder": "bank.example, admin.example",
                "hint": "Comma-separated denylist applied in addition to the allowlist.",
                "field_type": "text",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_HEADLESS",
                "label": "Headless browser",
                "field_type": "checkbox",
                "default_value": "1",
                "checkbox_label": "Run Chromium without a visible window",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_BLOCK_IP_ADDRESSES",
                "label": "Block direct IP navigation",
                "field_type": "checkbox",
                "default_value": "1",
                "checkbox_label": "Reject direct IP-address navigation (recommended)",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_MAX_STEPS",
                "label": "Maximum browser steps",
                "placeholder": "25",
                "hint": "Hard upper bound per task (1-100).",
                "field_type": "text",
            },
            {
                "env": "MEMORIZZ_BROWSER_USE_TASK_TIMEOUT",
                "label": "Browser task timeout (seconds)",
                "placeholder": "600",
                "hint": "Hard wall-clock limit per task (10-3600 seconds).",
                "field_type": "text",
            },
        ],
    },
    {
        "title": "Sandbox providers",
        "description": "Configure sandbox code execution providers. The default provider applies globally to all agents unless overridden per-agent in the Playground.",
        "fields": [
            {
                "env": "MEMORIZZ_DEFAULT_SANDBOX_PROVIDER",
                "label": "Default sandbox provider",
                "placeholder": "e2b",
                "hint": "Global default sandbox provider: e2b, daytona, or graalpy.",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "None (disabled)"},
                    {"value": "e2b", "label": "E2B (Cloud — Firecracker microVMs)"},
                    {
                        "value": "daytona",
                        "label": "Daytona (Cloud — Full dev environments)",
                    },
                    {
                        "value": "graalpy",
                        "label": "GraalPy (Local — No cloud required)",
                    },
                ],
            },
            {
                "env": "E2B_API_KEY",
                "label": "E2B API key",
                "placeholder": "e2b_...",
                "hint": "Required for the E2B sandbox provider. Manage it at e2b.dev.",
            },
            {
                "env": "DAYTONA_API_KEY",
                "label": "Daytona API key",
                "placeholder": "daytona_...",
                "hint": "Required for the Daytona sandbox provider. Manage it at daytona.io.",
            },
            {
                "env": "GRAALPY_PATH",
                "label": "GraalPy executable path",
                "placeholder": "/path/to/graalpy",
                "hint": "Optional absolute path to the graalpy executable (used when not on PATH).",
                "field_type": "text",
            },
            {
                "env": "MEMORIZZ_GRAALPY_MODE",
                "label": "GraalPy execution mode",
                "hint": (
                    "Subprocess is bounded trusted-code execution, not a security "
                    "sandbox. Java wrapper is the validated UNTRUSTED boundary."
                ),
                "field_type": "select",
                "default_value": "subprocess",
                "options": [
                    {
                        "value": "subprocess",
                        "label": "Subprocess (trusted code only)",
                    },
                    {
                        "value": "java_wrapper",
                        "label": "Java UNTRUSTED wrapper",
                    },
                ],
                "visible_if_sandbox_provider": "graalpy",
            },
            {
                "env": "MEMORIZZ_GRAALPY_INTERNET_ACCESS",
                "label": "GraalPy internet access",
                "hint": (
                    "Explicit egress opt-in for trusted subprocess mode. Network is "
                    "denied by default and Java UNTRUSTED mode always blocks guest IO."
                ),
                "field_type": "checkbox",
                "default_value": DEFAULT_GRAALPY_INTERNET_ACCESS,
                "checkbox_label": "Allow outbound internet access from GraalPy sandbox",
                "visible_if_sandbox_provider": "graalpy",
            },
            {
                "env": "GRAALPY_JAVA_WRAPPER_JAR",
                "label": "GraalPy Java wrapper JAR",
                "placeholder": "/path/to/graalpy-sandbox.jar",
                "hint": "Required only when GraalPy Execution Mode is Java UNTRUSTED wrapper.",
                "field_type": "text",
                "visible_if_sandbox_provider": "graalpy",
            },
        ],
    },
    {
        "title": "Automations",
        "description": "Settings for scheduled automations and message delivery.",
        "fields": [
            {
                "env": "MEMORIZZ_DEFAULT_TIMEZONE",
                "label": "Default timezone",
                "placeholder": "America/New_York",
                "hint": "Default IANA timezone used by automation tools/UI when timezone is omitted.",
                "field_type": "timezone",
            },
            {
                "env": "MEMORIZZ_AUTOMATIONS_UI_WORKER",
                "label": "UI automations worker",
                "hint": "When enabled, the UI process also runs an automations worker loop.",
                "field_type": "checkbox",
                "default_value": "0",
                "checkbox_label": "Run automations worker inside UI process",
            },
            {
                "env": "MEMORIZZ_AUTOMATIONS_POLL_INTERVAL_S",
                "label": "Automations poll interval (s)",
                "placeholder": "5",
                "hint": "Worker poll interval in seconds.",
            },
            {
                "env": "MEMORIZZ_AUTOMATIONS_LEASE_SECONDS",
                "label": "Automations lease seconds",
                "placeholder": "120",
                "hint": "Job lease duration in seconds to prevent duplicate runs across workers.",
            },
            {
                "env": "MEMORIZZ_AUTOMATIONS_CONCURRENCY",
                "label": "Automations concurrency",
                "placeholder": "2",
                "hint": "Max concurrent job executions per worker.",
            },
            {
                "env": "TWILIO_ACCOUNT_SID",
                "label": "Twilio account SID",
                "placeholder": "AC...",
                "hint": "Required for WhatsApp delivery via Twilio.",
            },
            {
                "env": "TWILIO_AUTH_TOKEN",
                "label": "Twilio auth token",
                "placeholder": "••••••••",
                "hint": "Required for WhatsApp delivery via Twilio.",
            },
            {
                "env": "TWILIO_WHATSAPP_FROM",
                "label": "Twilio WhatsApp sender",
                "placeholder": "whatsapp:+1415...",
                "hint": "WhatsApp-enabled Twilio sender. Format: whatsapp:+E164.",
            },
        ],
    },
    {
        "title": "Forgetting mechanism",
        "description": "How memories decay and are suppressed (Generative Agents: recency since last use, importance, relevance). These are global defaults for new processes; each agent can override the scoring and suppression values in its own settings.",
        "fields": [
            {
                "env": "MEMORIZZ_IMPORTANCE_RATER",
                "label": "Importance rater",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Inherit default (heuristic)"},
                    {"value": "heuristic", "label": "Heuristic (free, deterministic)"},
                    {
                        "value": "llm",
                        "label": "Model-rated (paper method, batched off the user path)",
                    },
                    {"value": "off", "label": "Off (store no rating)"},
                ],
                "hint": "How each new memory gets its 0 to 1 importance. Model-rated uses the model below, or the agent's own model.",
            },
            {
                "env": "MEMORIZZ_IMPORTANCE_MODEL",
                "label": "Importance rating model",
                "placeholder": "qwen2.5:3b",
                "hint": "Small or local model used only for importance ratings in model-rated mode.",
            },
            {
                "env": "MEMORIZZ_RECENCY_DECAY_PER_HOUR",
                "label": "Recency decay per hour",
                "placeholder": "0.995",
                "hint": "Exponential decay applied per hour since the memory was last used. 0.995 is the paper's value (half-life about 5.8 days).",
            },
            {
                "env": "MEMORIZZ_RECENCY_ANCHOR",
                "label": "Recency anchor",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Inherit default (last access)"},
                    {"value": "last_accessed", "label": "Last access (paper)"},
                    {"value": "created", "label": "Creation time"},
                ],
                "hint": "Measure recency from the last recall (memories that keep being used decay slowly) or from creation.",
            },
            {
                "env": "MEMORIZZ_ALPHA_RECENCY",
                "label": "Weight: recency",
                "placeholder": "1",
                "hint": "Relative weight of recency in the retrieval score.",
            },
            {
                "env": "MEMORIZZ_ALPHA_IMPORTANCE",
                "label": "Weight: importance",
                "placeholder": "1",
                "hint": "Relative weight of importance in the retrieval score.",
            },
            {
                "env": "MEMORIZZ_ALPHA_RELEVANCE",
                "label": "Weight: relevance",
                "placeholder": "1",
                "hint": "Relative weight of query relevance in the retrieval score.",
            },
            {
                "env": "MEMORIZZ_DEFAULT_IMPORTANCE",
                "label": "Default importance",
                "placeholder": "0.5",
                "hint": "Importance assumed for records that were stored without a rating.",
            },
            {
                "env": "MEMORIZZ_RETENTION_ENABLED",
                "label": "Suppression planner",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Inherit default (off)"},
                    {"value": "true", "label": "Enabled"},
                    {"value": "false", "label": "Disabled"},
                ],
                "hint": "Allows dry-run retention plans. Applying a plan still needs a named approver and only hides records from retrieval; nothing is deleted and every suppression can be restored.",
            },
            {
                "env": "MEMORIZZ_RETENTION_MIN_SCORE",
                "label": "Minimum retention score",
                "placeholder": "0.15",
                "hint": "Records whose retention (mean of importance, recall usage and recency) stays below this become suppression candidates.",
            },
            {
                "env": "MEMORIZZ_RETENTION_GRACE_DAYS",
                "label": "Grace period (days)",
                "placeholder": "30",
                "hint": "Records younger than this are never candidates.",
            },
            {
                "env": "MEMORIZZ_RETENTION_PROTECT_VERIFIED",
                "label": "Protect verified records",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Inherit default (protected)"},
                    {"value": "true", "label": "Protected"},
                    {"value": "false", "label": "Eligible"},
                ],
                "hint": "Verified outcomes are never suppressed unless you opt out.",
            },
            {
                "env": "MEMORIZZ_RETENTION_PROTECT_PINNED",
                "label": "Protect pinned records",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Inherit default (protected)"},
                    {"value": "true", "label": "Protected"},
                    {"value": "false", "label": "Eligible"},
                ],
                "hint": "Pinned records are never suppressed unless you opt out.",
            },
            {
                "env": "MEMORIZZ_RETENTION_MEMORY_TYPES",
                "label": "Memory types the planner considers",
                "placeholder": "conversation_memory, knowledge_base, entity_memory, summaries, workflow_memory",
                "hint": "Comma-separated memory types; unknown names are ignored.",
            },
            {
                "env": "MEMORIZZ_REFLECTION_ENABLED",
                "label": "Reflection trigger",
                "field_type": "select",
                "options": [
                    {"value": "", "label": "Inherit default (off)"},
                    {"value": "true", "label": "Enabled"},
                    {"value": "false", "label": "Disabled"},
                ],
                "hint": "When the summed importance of new memories in a conversation passes the threshold, run the summariser once (the paper's reflection step).",
            },
            {
                "env": "MEMORIZZ_REFLECTION_THRESHOLD",
                "label": "Reflection threshold",
                "placeholder": "15",
                "hint": "Sum of importance (0 to 1 scale) that triggers a reflection; the paper uses 150 on its 1 to 10 scale.",
            },
        ],
    },
]
SETTINGS_FIELDS = [
    field for section in SETTINGS_SECTIONS for field in section["fields"]
]


# Routes that authenticate every request themselves (by provider signature).
# They stay reachable without a UI session, in read-only mode, and without a
# browser Origin check, because no browser form ever reaches them.
_SIGNATURE_AUTHENTICATED_PATHS = frozenset({"/webhook/whatsapp/incoming"})
# The same, by prefix: a live voice call asks for each reply here, and the
# path carries a token only the configured assistant knows (routers/voice.py).
_SIGNATURE_AUTHENTICATED_PREFIXES = ("/webhook/voice/vapi/",)


def _authenticates_itself(path: str, extra_paths: Any = ()) -> bool:
    return (
        path in _SIGNATURE_AUTHENTICATED_PATHS
        or path in extra_paths
        or path.startswith(_SIGNATURE_AUTHENTICATED_PREFIXES)
    )


_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: A request slower than this (to its first byte) is logged with its route,
#: so a slow page names itself. MEMORIZZ_UI_SLOW_REQUEST_MS overrides it;
#: 0 turns the log off.
SLOW_REQUEST_MS = 2000


def _slow_request_ms() -> int:
    try:
        return int(os.environ.get("MEMORIZZ_UI_SLOW_REQUEST_MS") or SLOW_REQUEST_MS)
    except ValueError:
        return SLOW_REQUEST_MS


def _log_if_slow(request, status_code: int, started: float) -> None:
    """Warn about a request whose response took longer than the threshold.

    Logs the method, the path without its query string (which can carry
    search text) and the time to the response's headers; a stream's body
    is not counted.
    """
    threshold = _slow_request_ms()
    elapsed_ms = (time.perf_counter() - started) * 1000
    if threshold > 0 and elapsed_ms >= threshold:
        logger.warning(
            "Slow request: %s %s -> %s in %.0f ms",
            request.method,
            request.url.path[:200],
            status_code,
            elapsed_ms,
        )


def _static_cache_control(request) -> str:
    """How long a browser keeps a static file.

    Templates link most assets with ``?v=<n>`` and bump it when the file
    changes, so those are kept for a day without asking again. Not every
    change has bumped it, so not for longer, and not ``immutable``. An
    unversioned file is checked on every use (``no-cache`` with its ETag,
    a 304 when unchanged).
    """
    if request.query_params.get("v"):
        return "public, max-age=86400"
    return "no-cache"


def _request_is_cross_origin(request: Request) -> bool:
    """Whether a browser sent this request from another site.

    ``Origin`` is authoritative; ``Referer`` stands in when a browser omits
    it. Requests carrying neither (curl, scripts, navigations that strip the
    header) pass. Only host:port is compared, so a TLS-terminating proxy in
    front of the UI does not break its own forms.
    """
    source = request.headers.get("origin") or request.headers.get("referer")
    if not source:
        return False
    source = source.strip()
    if source.lower() == "null":
        return True
    parsed = urlsplit(source)
    if not parsed.scheme or not parsed.netloc:
        return True
    return parsed.netloc.lower() != request.url.netloc.lower()


#: Threads ``asyncio.to_thread`` may use in the console process. Python's
#: default is ``min(32, CPUs + 4)``, 6 on a two-CPU server: the Simuground's
#: concurrent agent turns (each waiting seconds on a model) filled it, and
#: every other ``to_thread`` call (a page's store read, a voice session)
#: queued behind them. Waiting threads cost memory, not CPU.
DEFAULT_EXECUTOR_THREADS = 64


#: The event loop serves every page, static file and health check; a stall
#: this long (seconds) is logged with what the loop was running.
#: MEMORIZZ_UI_LOOP_STALL_S overrides it; 0 turns the watch off.
LOOP_STALL_SECONDS = 1.0


def _watch_event_loop(loop, loop_thread_id: int, stop: threading.Event) -> None:
    """Log, once per stall, the stack of a loop that does not answer.

    Every second a no-op is queued on the loop; when it has not run after
    the threshold, the loop thread's current stack names the code holding
    it (synchronous work inside an ``async def`` handler, typically).
    """
    import sys
    import traceback

    try:
        threshold = float(
            os.environ.get("MEMORIZZ_UI_LOOP_STALL_S") or LOOP_STALL_SECONDS
        )
    except ValueError:
        threshold = LOOP_STALL_SECONDS
    if threshold <= 0:
        return
    while not stop.wait(1.0):
        answered = threading.Event()
        started = time.perf_counter()
        try:
            loop.call_soon_threadsafe(answered.set)
        except RuntimeError:
            return  # the loop has closed
        if answered.wait(threshold):
            continue
        frame = sys._current_frames().get(loop_thread_id)
        stack = "".join(traceback.format_stack(frame, limit=12)) if frame else ""
        answered.wait(60)  # measure the whole stall, once
        logger.warning(
            "Event loop blocked for %.1f s; it was running:\n%s",
            time.perf_counter() - started,
            stack.rstrip(),
        )


def _widen_default_executor() -> None:
    """Give the running loop a default executor with room for model waits
    (``MEMORIZZ_UI_THREADS`` overrides the size)."""
    from concurrent.futures import ThreadPoolExecutor

    try:
        size = int(os.environ.get("MEMORIZZ_UI_THREADS") or DEFAULT_EXECUTOR_THREADS)
    except ValueError:
        size = DEFAULT_EXECUTOR_THREADS
    try:
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(
                max_workers=max(8, min(size, 256)), thread_name_prefix="memorizz-ui"
            )
        )
    except RuntimeError:
        pass  # no running loop (an app built for a test client)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    logger.info("Memorizz UI starting...")
    _widen_default_executor()
    automations_stop_event = threading.Event()
    automations_thread: Optional[threading.Thread] = None

    if str(os.environ.get("MEMORIZZ_AUTOMATIONS_UI_WORKER", "")).strip() == "1":
        # Run a background worker in the UI process (off by default).
        def _automations_worker_loop() -> None:
            import time

            try:
                from ..automation.store.factory import get_automation_store
                from ..automation.worker import run_worker
            except Exception as exc:
                logger.error("Automations UI worker imports failed: %s", exc)
                return

            poll_interval = int(
                str(os.environ.get("MEMORIZZ_AUTOMATIONS_POLL_INTERVAL_S", "5") or "5")
            )
            lease_seconds = int(
                str(
                    os.environ.get("MEMORIZZ_AUTOMATIONS_LEASE_SECONDS", "120") or "120"
                )
            )
            concurrency = int(
                str(os.environ.get("MEMORIZZ_AUTOMATIONS_CONCURRENCY", "2") or "2")
            )

            while not automations_stop_event.is_set():
                provider = _state.get("provider")
                if not provider:
                    time.sleep(1)
                    continue

                store = None
                try:
                    store = get_automation_store(provider)
                except Exception:
                    store = None

                if store is None:
                    time.sleep(5)
                    continue

                try:
                    run_worker(
                        store=store,
                        memory_provider=provider,
                        poll_interval_s=poll_interval,
                        lease_seconds=lease_seconds,
                        max_concurrency=concurrency,
                        stop_event=automations_stop_event,
                    )
                except Exception as exc:
                    # If provider disconnects or the worker errors, retry after a pause.
                    logger.error("Automations UI worker crashed: %s", exc)
                    time.sleep(5)

        automations_thread = threading.Thread(
            target=_automations_worker_loop,
            name="memorizz-automations-ui-worker",
            daemon=True,
        )
        automations_thread.start()

    # Start WhatsApp worker if Twilio is configured
    if all(
        [
            os.environ.get("TWILIO_ACCOUNT_SID"),
            os.environ.get("TWILIO_AUTH_TOKEN"),
            os.environ.get("TWILIO_WHATSAPP_FROM"),
        ]
    ):
        try:
            from ..channels.whatsapp.worker import run_whatsapp_worker

            stop_event = threading.Event()
            worker_thread = threading.Thread(
                target=run_whatsapp_worker,
                kwargs={
                    "memory_provider": _state["provider"],
                    "stop_event": stop_event,
                },
                daemon=True,
                name="whatsapp-worker",
            )
            worker_thread.start()
            _state["whatsapp_worker_thread"] = worker_thread
            _state["whatsapp_worker_stop_event"] = stop_event
            logger.info("WhatsApp worker started")
        except Exception as e:
            logger.error(f"Failed to start WhatsApp worker: {e}", exc_info=True)

    startup = getattr(app.state, "startup_connect", None)
    if startup and _state.get("provider") is None:
        from starlette.concurrency import run_in_threadpool

        error = await run_in_threadpool(
            connect_at_startup,
            startup,
            read_only=bool(getattr(app.state, "read_only_mode", False)),
            port=getattr(app.state, "port", None),
        )
        if getattr(app.state, "announce_startup", False):
            _announce_startup_connection(error)

    # Failure alerts are checked here, so they reach people who aren't looking.
    from .failure_alerts import watch as watch_failure_alerts

    failure_alerts_stop = threading.Event()
    threading.Thread(
        target=watch_failure_alerts,
        args=(failure_alerts_stop,),
        name="memorizz-failure-alerts",
        daemon=True,
    ).start()
    loop_watch_stop = threading.Event()
    threading.Thread(
        target=_watch_event_loop,
        args=(asyncio.get_running_loop(), threading.get_ident(), loop_watch_stop),
        name="memorizz-loop-watch",
        daemon=True,
    ).start()
    yield
    failure_alerts_stop.set()
    loop_watch_stop.set()

    # Stop WhatsApp worker on shutdown
    if _state.get("whatsapp_worker_stop_event"):
        _state["whatsapp_worker_stop_event"].set()
        if _state.get("whatsapp_worker_thread"):
            try:
                _state["whatsapp_worker_thread"].join(timeout=5)
                logger.info("WhatsApp worker stopped")
            except Exception as e:
                logger.error(f"Error stopping WhatsApp worker: {e}")

    if automations_thread is not None:
        automations_stop_event.set()
        try:
            automations_thread.join(timeout=8)
        except Exception:
            pass

    from . import extensions as ui_extensions

    ui_extensions.shutdown(app)
    # Cleanup: stop any active Evalground benchmark subprocesses
    stop_active_eval_run_processes()
    stop_comparison_workers()
    close_meta_harness()
    # Cleanup: close provider connection
    if _state["provider"]:
        try:
            _state["provider"].close()
        except Exception:
            pass
    logger.info("Memorizz UI shutting down...")


def create_app(
    *,
    identity_resolver=None,
    artifact_resolver=None,
    resource_authorizer=None,
    usage_pricing=None,
    persona_evolution=None,
    persona_evolution_actions=False,
    startup_connect=None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    ``startup_connect`` connects when the app starts: ``"env"`` for the store
    the environment names (see ``resolve_startup_connection``), or
    ``{"provider_type": ..., "params": {...}}`` as ``memorizz ui`` builds
    from its flags. It uses the connect form's code path; a failure leaves
    the UI disconnected with the reason on the connect page.
    """
    # Load layered env (~/.memorizz/.env, then $CWD/.env) so the UI sees the
    # same keys the CLI configured. override=False keeps real env vars winning.
    _load_layered_env()
    if startup_connect == "env":
        startup_connect = resolve_startup_connection()
    app = FastAPI(
        title="Memorizz Local UI",
        description="Web interface for exploring Memorizz memory providers",
        version=__version__,
        lifespan=lifespan,
    )
    access = UIAccessController()
    app.state.ui_access = access
    if persona_evolution is not None and not access.enabled:
        raise ValueError(
            "Host-owned persona profiles require Memorizz UI authentication"
        )
    app.state.trace_identity_resolver = identity_resolver
    app.state.trace_artifact_resolver = artifact_resolver
    app.state.trace_resource_authorizer = resource_authorizer
    from .routers.rate_cards import effective_pricing

    # Prices set in code are the whole catalog; otherwise the cards saved on
    # the Rate cards page extend the built-in list prices.
    app.state.usage_pricing_in_code = usage_pricing is not None
    app.state.usage_pricing = (
        usage_pricing if usage_pricing is not None else effective_pricing()
    )
    app.state.persona_evolution = persona_evolution
    app.state.persona_evolution_actions = bool(
        persona_evolution and persona_evolution_actions
    )
    # The page's read-only guard lets through what the middleware accepts.
    _state["persona_evolution_actions"] = app.state.persona_evolution_actions
    read_only_mode = ui_read_only()
    app.state.read_only_mode = read_only_mode
    app.state.startup_connect = startup_connect

    from fastapi.exception_handlers import request_validation_exception_handler
    from fastapi.exceptions import RequestValidationError

    @app.exception_handler(RequestValidationError)
    async def trace_validation_error(request, exc):
        if request.url.path.startswith("/traces"):
            # Never echo transient account addresses or rejected secret values.
            return JSONResponse(
                {"detail": "Invalid trace request"},
                status_code=422,
                headers={"Cache-Control": "no-store"},
            )
        return await request_validation_exception_handler(request, exc)

    @app.middleware("http")
    async def secure_local_ui(request: Request, call_next):
        from .security import audit_trace_view
        from .trace_access import current_principal

        path = request.url.path
        ext_self_auth = getattr(app.state, "extension_self_auth_paths", ())
        self_auth = _authenticates_itself(path, ext_self_auth)
        public_path = (
            path in {"/login", "/healthz"} or path.startswith("/static/") or self_auth
        )
        principal = access.principal_for_request(request)

        def denied(detail, status_code=403):
            audit_token = (
                current_principal.set(principal) if principal is not None else None
            )
            try:
                audit_trace_view(
                    request, "trace_access_denied", content_mode="metadata"
                )
            finally:
                if audit_token is not None:
                    current_principal.reset(audit_token)
            return JSONResponse(
                {"detail": detail},
                status_code=status_code,
                headers={"Cache-Control": "no-store, max-age=0"},
            )

        # A guest of one agent's playground (an extension's own sign-in, such
        # as a workshop key) reaches that playground and nothing else, even
        # with the host's login in the same browser.
        guest_scope = None
        if not public_path:
            for resolve in getattr(app.state, "extension_guest_scopes", ()):
                try:
                    guest_scope = resolve(request)
                except Exception as exc:
                    logger.debug("Guest sign-in check failed: %s", exc)
                    guest_scope = None
                if guest_scope is not None:
                    break
        if guest_scope is not None:
            from .guest import allows as guest_allows

            if not guest_allows(
                guest_scope, request.method, path, request.query_params
            ):
                if (
                    request.method.upper() in _SAFE_METHODS
                    and "text/html" in request.headers.get("accept", "")
                ):
                    return RedirectResponse(url=guest_scope.home, status_code=303)
                return JSONResponse(
                    {"detail": guest_scope.tooltip},
                    status_code=403,
                    headers={"Cache-Control": "no-store, max-age=0"},
                )
        if (
            access.enabled
            and not public_path
            and guest_scope is None
            and not access.request_is_authenticated(request)
        ):
            accepts_html = "text/html" in request.headers.get("accept", "")
            if accepts_html:
                safe_next = (
                    path if path.startswith("/") and not path.startswith("//") else "/"
                )
                return RedirectResponse(url=f"/login?next={safe_next}", status_code=303)
            return JSONResponse(
                {"detail": "Memorizz UI authentication required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        # Deny cross-site submissions on every state-changing route. The
        # signature-authenticated webhooks check each request themselves. API
        # clients send a bearer token (a browser form never does; it would
        # need a CORS preflight this app does not grant), which exempts them
        # everywhere except the privileged trace and persona actions, which
        # stay same-site only.
        if (
            request.method.upper() not in _SAFE_METHODS
            and not self_auth
            and _request_is_cross_origin(request)
        ):
            if path.startswith("/traces") or path.startswith("/persona-evolution"):
                return denied("Cross-origin trace action denied")
            bearer_client = (
                request.headers.get("authorization", "").lower().startswith("bearer ")
            )
            if not bearer_client:
                return JSONResponse(
                    {"detail": "Cross-origin request denied"},
                    status_code=403,
                    headers={"Cache-Control": "no-store, max-age=0"},
                )
        if (
            read_only_mode
            and request.method.upper() not in _SAFE_METHODS
            and path not in READ_ONLY_ALLOWED_POSTS
            and not self_auth
            and not (
                path == "/persona-evolution/action"
                and app.state.persona_evolution_actions
            )
        ):
            return denied("This Memorizz UI is running in read-only mode")
        principal = access.principal_for_request(request)
        if guest_scope is not None:
            # Only what the guest's own agent holds, and never the host's
            # standing: the routes it reaches were checked above.
            from .trace_access import TracePrincipal

            principal = TracePrincipal(principal_id=guest_scope.actor, role="viewer")
        if principal is not None and path.startswith("/traces"):
            from dataclasses import replace

            from ..observability.privacy import validate_opaque

            updates = {}
            for key in ("application_id", "user_id"):
                if key not in request.query_params:
                    continue
                value = request.query_params[key]
                try:
                    validate_opaque(value)
                    if not value or len(value) > 240:
                        raise ValueError()
                except ValueError:
                    return denied("Invalid trace scope", 400)
                if key in principal.filters() and principal.filters()[key] != value:
                    return denied("Requested trace scope is not authorized")
                updates[key] = value
                if key == "user_id":
                    updates["user_bound"] = True
            if updates:
                principal = replace(principal, **updates)
        if (
            principal is not None
            and principal.restricted
            and not public_path
            and guest_scope is None
        ):
            allowed_posts = {
                "/traces/account/resolve",
                "/traces/reveal",
                "/traces/replays",
            }
            if not path.startswith("/traces") or (
                request.method not in {"GET", "HEAD", "OPTIONS"}
                and path not in allowed_posts
            ):
                return denied("This account is restricted to trace inspection")
        token = current_principal.set(principal) if principal is not None else None
        from .guest import current_guest

        guest_token = current_guest.set(guest_scope)
        from ..memory_history import enable_memory_history, memory_change_context

        if _state.get("provider") is not None and not read_only_mode:
            enable_memory_history(_state["provider"])
        history_scope = memory_change_context(
            actor=principal.principal_id if principal else "local",
            source="ui",
            **(principal.filters() if principal else {}),
        )
        started = time.perf_counter()
        try:
            with history_scope:
                response = await call_next(request)
            _log_if_slow(request, response.status_code, started)
            if request.method.upper() not in _SAFE_METHODS:
                from .activity import record as record_activity

                record_activity(request, response.status_code, principal)
            if path.startswith("/traces") and response.status_code in {401, 403}:
                audit_trace_view(
                    request, "trace_access_denied", content_mode="metadata"
                )
        finally:
            current_guest.reset(guest_token)
            if token is not None:
                current_principal.reset(token)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        if path.startswith("/traces"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        elif path.startswith("/static/") and response.status_code in {200, 304}:
            response.headers.setdefault("Cache-Control", _static_cache_control(request))
        return response

    # Mount static files
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(ollama_router)
    app.include_router(huggingface_router)
    app.include_router(oracle_docker_router)
    app.include_router(agents_api_router)
    from .failure_alerts import router as failure_alerts_router
    from .routers.timers import router as timers_router

    app.include_router(timers_router)
    from .routers.proactive import router as proactive_router
    from .routers.prospection import router as prospection_router

    app.include_router(prospection_router)
    app.include_router(proactive_router)
    from .routers.exa import router as exa_router

    app.include_router(exa_router)
    from .routers.shell_api import router as shell_api_router

    app.include_router(shell_api_router)

    from .routers.failures import router as failures_router

    app.include_router(failures_router)
    app.include_router(failure_alerts_router)
    app.include_router(traces_router)
    from .routers.memory_history import router as memory_history_router

    app.include_router(memory_history_router)
    from .routers.usage import router as usage_router

    app.include_router(usage_router)
    from .routers.rate_cards import router as rate_cards_router

    app.include_router(rate_cards_router)
    from .usage_budget import router as usage_budget_router

    app.include_router(usage_budget_router)
    from .routers.trace_tools import router as trace_tools_router

    app.include_router(trace_tools_router)
    from .routers.persona_evolution import router as persona_evolution_router

    app.include_router(persona_evolution_router)
    app.include_router(continual_learning_router)
    app.include_router(learning_control_plane_router)
    app.include_router(finetune_router)
    app.include_router(harnesses_router)
    app.include_router(capabilities_router)
    app.include_router(memory_pages_router)
    app.include_router(memory_transfer_router)
    app.include_router(connectors_router)
    app.include_router(mcp_router)
    app.include_router(connected_apps_router)
    app.include_router(vercel_skills_router)
    app.include_router(knowledge_base_router)
    app.include_router(whatsapp_router)
    app.include_router(evalground_router)
    app.include_router(comparisons_router)
    app.include_router(agents_crud_router)
    app.include_router(playground_router)
    from .routers.voice import router as voice_router

    app.include_router(voice_router)
    from .routers.self_source import router as self_source_router

    app.include_router(self_source_router)
    # Optional pages that are not part of the published package (none in a
    # normal install); see ui/extensions.py.
    from . import extensions as ui_extensions

    ui_extensions.install(app, templates)

    # Configure the shared template engine (imported from ui.state)
    templates.env.globals["llm_model_catalog"] = LLM_MODEL_CATALOG
    templates.env.globals[
        "default_llm_model_by_provider"
    ] = DEFAULT_LLM_MODEL_BY_PROVIDER
    try:
        from zoneinfo import available_timezones

        timezone_options = sorted(
            tz for tz in available_timezones() if tz and "build/" not in tz
        )
    except Exception:
        timezone_options = []

    templates.env.globals["timezone_options"] = timezone_options

    # -------------------------------------------------------------------------
    # Page Routes
    # -------------------------------------------------------------------------

    @app.get("/healthz")
    async def healthz(request: Request):
        """Unauthenticated liveness probe; pool metrics require auth when enabled."""
        provider = _state.get("provider")
        raw_provider = getattr(provider, "wrapped_provider", provider)
        payload: Dict[str, Any] = {
            "ok": True,
            "provider_connected": provider is not None,
        }
        if not access.enabled or access.request_is_authenticated(request):
            payload["provider_type"] = _state.get("provider_type")
            pool = getattr(raw_provider, "pool", None)
            if pool is not None:
                opened = getattr(pool, "opened", None)
                busy = getattr(pool, "busy", None)
                maximum = getattr(pool, "max", None)
                if any(v is not None for v in (opened, busy, maximum)):
                    payload["pool"] = {
                        "open": opened,
                        "busy": busy,
                        "max": maximum,
                    }
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = "/"):
        if not access.enabled or access.request_is_authenticated(request):
            return RedirectResponse(url="/", status_code=303)
        next_path = next if next.startswith("/") and not next.startswith("//") else "/"
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": None, "next_path": next_path},
        )

    @app.post("/login", response_class=HTMLResponse)
    async def login_submit(request: Request):
        form = await request.form()
        candidate = str(form.get("access_token") or "")
        next_value = str(form.get("next") or "/")
        next_path = (
            next_value
            if next_value.startswith("/") and not next_value.startswith("//")
            else "/"
        )
        if not access.token_matches(candidate):
            return templates.TemplateResponse(
                "login.html",
                {
                    "request": request,
                    "error": "Invalid access token.",
                    "next_path": next_path,
                },
                status_code=401,
            )
        response = RedirectResponse(url=next_path, status_code=303)
        response.set_cookie(
            access.cookie_name,
            access.issue_session(token=candidate),
            max_age=access.ttl_seconds,
            httponly=True,
            secure=os.getenv("MEMORIZZ_UI_COOKIE_SECURE", "").strip().lower()
            in {"1", "true", "yes", "on"},
            samesite="strict",
            path="/",
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        """Home is the playground: a composer and every agent to pick from.
        Not connected, the connect page."""
        if _state["provider"]:
            return RedirectResponse(url="/playground", status_code=302)
        return RedirectResponse(url="/connect", status_code=302)

    def _connect_context(
        request: Request,
        provider_type: Optional[str],
        error: Optional[str],
        fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The connect page's fields, pre-filled from the environment and
        from the FileSystem stores found on this computer."""
        from .local_databases import detect_local_databases
        from .local_stores import detect_local_stores

        startup = _state.get("startup_connect") or {}
        if error is None and startup.get("error"):
            # Connecting at startup failed: say why, and keep what it tried.
            error = startup["error"]
            provider_type = provider_type or startup.get("provider_type")
            fields = {**(startup.get("fields") or {}), **(fields or {})}
        connected = _state.get("provider") is not None and _state.get("provider_type")
        if connected and not fields and error is None:
            # Start from the current connection's non-secret details.
            info = _state.get("connection_info") or {}
            fields = {
                "oracle": {
                    "oracle_user": info.get("user"),
                    "oracle_dsn": info.get("dsn"),
                    "oracle_schema": info.get("schema"),
                },
                "mongodb": {"mongodb_db_name": info.get("db_name")},
                "filesystem": {"filesystem_path": info.get("path")},
                "notion": {"notion_data_source_id": info.get("data_source_id")},
            }.get(str(_state.get("provider_type")), {})
            provider_type = provider_type or _state.get("provider_type")
        fields = fields or {}
        env_mongodb_uri = os.environ.get("MONGODB_URI", "")
        stores = detect_local_stores()
        default_store = next((store for store in stores if store["default"]), None)
        if not provider_type:
            provider_type = os.environ.get("MEMORIZZ_BACKEND", "").strip()
        if not provider_type:
            # A database configured in the environment comes first. Otherwise
            # a local store with agents (where the CLI keeps memory unless told
            # otherwise) beats guessing Oracle.
            oracle_configured = all(
                os.environ.get(key) for key in ("ORACLE_USER", "ORACLE_DSN")
            )
            if env_mongodb_uri:
                provider_type = "mongodb"
            elif not oracle_configured and any(store["agents"] for store in stores):
                provider_type = "filesystem"
            else:
                provider_type = "oracle"
        current_target, current_title = (
            connection_target(
                _state.get("provider_type"), _state.get("connection_info") or {}
            )
            if connected
            else ("", "")
        )
        return {
            "request": request,
            "error": error,
            "provider_type": provider_type,
            # Pre-fill from env vars so users don't have to re-type
            "env_oracle_user": fields.get("oracle_user")
            or os.environ.get("ORACLE_USER", ""),
            "has_env_oracle_password": bool(os.environ.get("ORACLE_PASSWORD", "")),
            "env_oracle_dsn": fields.get("oracle_dsn")
            or os.environ.get("ORACLE_DSN", ""),
            "env_oracle_schema": fields.get("oracle_schema")
            or os.environ.get("ORACLE_SCHEMA", ""),
            "has_env_mongodb_uri": bool(env_mongodb_uri),
            "env_mongodb_db_name": fields.get("mongodb_db_name")
            or os.environ.get("MONGODB_DB_NAME", ""),
            "env_notion_data_source_id": fields.get("notion_data_source_id")
            or os.environ.get("MEMORIZZ_NOTION_DATA_SOURCE_ID", ""),
            "env_filesystem_path": fields.get("filesystem_path")
            or os.environ.get("MEMORIZZ_MEMORY_ROOT", "")
            or (default_store["display"] if default_store else ""),
            "default_filesystem_path": default_store["display"]
            if default_store
            else "~/.memorizz/memory",
            "local_stores": stores,
            "local_databases": detect_local_databases(
                current=_state.get("connection_info") if connected else None
            ),
            "has_env_notion_token": bool(os.environ.get("NOTION_TOKEN")),
            "env_notion_semantic_backend": fields.get("notion_semantic_backend")
            or os.environ.get("MEMORIZZ_NOTION_SEMANTIC_BACKEND", "filesystem"),
            "ui_read_only": read_only_mode,
            "current_connection": {
                "provider_type": _state.get("provider_type"),
                "label": PROVIDER_LABELS.get(str(_state.get("provider_type")), ""),
                "target": current_target,
                "title": current_title,
            }
            if connected
            else None,
            "embedding_check": _state.get("embedding_check") if connected else None,
            "schema_note": _state.get("schema_note") if connected else None,
            "startup_failed": bool(startup.get("error")),
        }

    @app.get("/connect", response_class=HTMLResponse)
    def connect_page(request: Request):
        """Show the connection page."""
        return templates.TemplateResponse(
            "connect.html", _connect_context(request, None, None)
        )

    @app.post("/connect", response_class=HTMLResponse)
    async def connect_submit(request: Request, provider_type: str = Form(...)):
        """Handle connection form submission."""
        from starlette.concurrency import run_in_threadpool

        form = await request.form()
        params = {key: form.get(key) for key in CONNECT_FIELDS}
        try:
            # Same path as connecting at startup: validation, the read-only
            # proxy and the client record are identical.
            await run_in_threadpool(
                connect_provider,
                provider_type,
                params,
                read_only=read_only_mode,
                port=request.url.port,
            )
            return RedirectResponse(url="/", status_code=302)
        except Exception as e:
            error = format_connect_error(provider_type, e)
            logger.error("Connection failed: %s", error)
            # Keep what was typed, except the secrets.
            fields = {
                key: value
                for key, value in params.items()
                if value and key not in SECRET_FIELDS
            }
            context = _connect_context(request, provider_type, error, fields)
            return templates.TemplateResponse("connect.html", context)

    @app.get("/activity", response_class=HTMLResponse)
    @app.get("/activity.csv")
    def activity_page(request: Request):
        """Changes made through this UI, newest first."""
        from . import activity
        from . import dashboard as dash
        from .trace_access import current_principal

        if current_principal.get().restricted:
            raise HTTPException(status_code=403, detail="Not available")
        rows = activity.recent(activity.MAX_READ)
        if request.url.path.endswith(".csv"):
            import csv
            import io

            from fastapi.responses import Response

            out = io.StringIO()
            writer = csv.writer(out)
            writer.writerow(["timestamp", "actor", "area", "action", "target", "path"])
            for row in rows:
                writer.writerow(
                    [
                        row.get(key, "")
                        for key in (
                            "timestamp",
                            "actor",
                            "area",
                            "action",
                            "target",
                            "path",
                        )
                    ]
                )
            return Response(
                out.getvalue(),
                media_type="text/csv",
                headers={
                    "Content-Disposition": 'attachment; filename="memorizz-activity.csv"'
                },
            )
        return templates.TemplateResponse(
            "activity.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "rows": rows,
                "log_path": str(activity.log_path()),
                "areas": sorted({row.get("area", "Other") for row in rows}),
                "actors": sorted({row["actor"] for row in rows}),
                "active_page": "activity",
                **dash.template_helpers(),
            },
        )

    @app.get("/disconnect")
    def disconnect():
        """Disconnect from the current provider."""
        disconnect_provider()
        return RedirectResponse(url="/connect", status_code=302)

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard(
        request: Request,
        window: str = "7d",
        load: bool = False,
        start: Optional[str] = None,
        end: Optional[str] = None,
        compare: str = "previous",
    ):
        """Show live run health for the platform, then its inventory."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        from starlette.concurrency import run_in_threadpool

        from . import dashboard as dash

        stats = await run_in_threadpool(_get_memory_stats)
        context = await run_in_threadpool(
            dash.build_dashboard_context,
            request,
            window,
            automation_store=_get_automation_store_for_ui(),
            load=load,
            start=start,
            end=end,
            compare_to=compare,
        )
        from . import activity

        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "embedding_check": _state.get("embedding_check") or {},
                "schema_note": _state.get("schema_note"),
                "stats": stats,
                "getting_started": dash.getting_started(stats),
                "recent_activity": activity.recent(6),
                "active_page": "dashboard",
                **context,
                **dash.template_helpers(),
            },
        )

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        """Show API key settings page."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        return templates.TemplateResponse(
            "settings.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "settings_sections": (sections := _build_settings_sections()),
                "settings_summary": settings_summary(sections),
                "env_file_path": str(_resolve_env_file().expanduser().absolute()),
                "config_warnings": [],
                "message": None,
                "error": None,
                "active_page": "settings",
                "connected_apps": connected_apps_context(),
            },
        )

    @app.post("/settings", response_class=HTMLResponse)
    async def settings_submit(request: Request):
        """Handle API key settings submission."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        form = await request.form()
        updates: Dict[str, str] = {}
        for field in SETTINGS_FIELDS:
            env_key = field["env"]
            raw_value = form.get(env_key)
            if raw_value is None:
                continue
            value = str(raw_value).strip()
            if value:
                updates[env_key] = value

        message = None
        error = None
        config_warnings = []
        if updates:
            try:
                validate_env_updates(updates)
                for key in ("MEMORIZZ_BACKEND", "MEMORIZZ_NOTION_SEMANTIC_BACKEND"):
                    if key in updates:
                        field = next(
                            field for field in SETTINGS_FIELDS if field["env"] == key
                        )
                        if updates[key] not in {
                            option["value"] for option in field["options"]
                        }:
                            raise ValueError(
                                "Choose a supported memory/vector backend from the dropdown."
                            )
                if "MEMORIZZ_NOTION_DATA_SOURCE_ID" in updates:
                    try:
                        updates["MEMORIZZ_NOTION_DATA_SOURCE_ID"] = str(
                            uuid.UUID(updates["MEMORIZZ_NOTION_DATA_SOURCE_ID"])
                        )
                    except ValueError:
                        raise ValueError(
                            "Enter a Notion data-source UUID; use memorizz notion connect to resolve database URLs."
                        ) from None
                config_warnings = env_override_warnings(updates)
            except ValueError as exc:
                error = str(exc)
            if error is None:
                env_error = _apply_env_updates(updates)
                if env_error:
                    message = f"Applied {len(updates)} setting(s) to this process, but NOT saved. Existing connections are unchanged."
                    error = f"Failed to update .env: {env_error}"
                else:
                    message = f"Saved {len(updates)} setting(s). Reconnect existing clients to use changed credentials; restart CLI/MCP processes to load saved defaults."
        else:
            message = "No changes to save."

        sandbox_default_provider = _to_text(
            os.environ.get("MEMORIZZ_DEFAULT_SANDBOX_PROVIDER", "")
        ).strip()
        sandbox_validation_error = _validate_sandbox_provider_choice(
            sandbox_default_provider
        )
        if sandbox_validation_error:
            if error:
                error = f"{error} | Sandbox: {sandbox_validation_error}"
            else:
                error = sandbox_validation_error

        return templates.TemplateResponse(
            "settings.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "settings_sections": (sections := _build_settings_sections()),
                "settings_summary": settings_summary(sections),
                "env_file_path": str(_resolve_env_file().expanduser().absolute()),
                "config_warnings": config_warnings,
                "message": message,
                "error": error,
                "active_page": "settings",
                "connected_apps": connected_apps_context(),
            },
        )

    # ------------------------------------------------------------------
    # Automations UI
    # ------------------------------------------------------------------

    def _parse_whatsapp_recipients(value: Any) -> List[str]:
        text = _to_text(value)
        if not text.strip():
            return []
        import re

        raw_lines = text.replace(",", "\n").splitlines()
        recipients: List[str] = []
        seen = set()
        for raw in raw_lines:
            token = _to_text(raw).strip()
            if not token:
                continue
            if token.lower().startswith("whatsapp:"):
                token = token.split(":", 1)[1].strip()
            token = re.sub(r"[\s\-()]", "", token)
            if token and not token.startswith("+") and token.isdigit():
                token = f"+{token}"
            if not (token.startswith("+") and token[1:].isdigit()):
                continue
            normalized = f"whatsapp:{token}"
            if normalized in seen:
                continue
            seen.add(normalized)
            recipients.append(normalized)
        return recipients

    def _automation_agent_options() -> List[Dict[str, str]]:
        """Saved agents an automation can run, for the form's picker."""
        try:
            agents = _list_agents()
        except Exception:
            agents = []
        options = []
        for agent in agents:
            aid = _extract_agent_identifier(agent)
            if aid:
                options.append(
                    {"agent_id": aid, "label": _extract_agent_persona_name(agent)}
                )
        return options

    def _parse_automation_form(form: Any, *, require_agent: bool) -> Dict[str, Any]:
        """The automation form's values, the next run time, and the first
        validation error (None when valid)."""
        from ..automation.schedule import (
            compute_next_run_at,
            utcnow,
            validate_timezone_name,
        )

        values: Dict[str, Any] = {
            "agent_id": _to_text(form.get("agent_id")).strip(),
            "name": _to_text(form.get("name")).strip(),
            "enabled": _parse_bool(form.get("enabled")),
            "schedule_type": _to_text(form.get("schedule_type")).strip().lower(),
            "cron_expr": _to_text(form.get("cron_expr")).strip(),
            "interval_seconds_raw": _to_text(form.get("interval_seconds")).strip(),
            "interval_seconds": None,
            "timezone": _to_text(form.get("timezone")).strip(),
            "query_template": _to_text(form.get("query_template")),
            "memory_id": _to_text(form.get("memory_id")).strip(),
            "whatsapp_to": _parse_whatsapp_recipients(form.get("whatsapp_to")),
            "delivery_channel": _to_text(form.get("delivery_channel")).strip()
            or "in_chat",
            "now_utc": utcnow(),
            "next_run_at": None,
        }
        error: Optional[str] = None
        if require_agent and not values["agent_id"]:
            error = "agent_id is required."
        elif not values["name"]:
            error = "name is required."
        elif not values["timezone"]:
            error = "timezone is required."
        else:
            try:
                validate_timezone_name(values["timezone"])
            except Exception as exc:
                error = str(exc)

        if not error and values["schedule_type"] == "interval":
            try:
                values["interval_seconds"] = int(values["interval_seconds_raw"] or "0")
            except Exception:
                values["interval_seconds"] = 0
            if not values["interval_seconds"] or values["interval_seconds"] <= 0:
                error = "interval_seconds must be a positive integer."

        if not error and values["schedule_type"] == "cron" and not values["cron_expr"]:
            error = "cron_expr is required for cron schedules."

        if not error and not values["query_template"].strip():
            error = "query_template is required."

        if not error:
            try:
                values["next_run_at"] = compute_next_run_at(
                    schedule_type=values["schedule_type"],
                    cron_expr=values["cron_expr"] or None,
                    interval_seconds=values["interval_seconds"],
                    tz_name=values["timezone"],
                    after_utc=values["now_utc"],
                )
            except Exception as exc:
                error = str(exc)

        if not values["memory_id"]:
            values["memory_id"] = str(uuid.uuid4())
        values["error"] = error
        # Delivery goes to WhatsApp only with recipients; in-chat otherwise.
        whatsapp = (
            values["delivery_channel"] == "whatsapp_twilio" and values["whatsapp_to"]
        )
        values["delivery_type"] = (
            "whatsapp_twilio"
            if whatsapp
            else "in_chat"
            if values["delivery_channel"] == "in_chat"
            else None
        )
        values["delivery_config"] = (
            {"whatsapp_to": values["whatsapp_to"]} if whatsapp else {}
        )
        return values

    def _automation_form_error(
        request: Request,
        values: Dict[str, Any],
        *,
        agent_id: str,
        active_agent_id: Optional[str],
        job_id: str = "",
    ):
        """Show the automation form again with what was entered and why it
        was refused."""
        return templates.TemplateResponse(
            "automation_form.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "agents_nav": _build_agent_nav_items(active_agent_id=active_agent_id),
                "active_agent_id": active_agent_id,
                "active_page": "automations",
                "form_title": "Edit Automation" if job_id else "Create Automation",
                "form_action": f"/automations/{job_id}/edit"
                if job_id
                else "/automations",
                "is_edit": bool(job_id),
                "error": values["error"],
                "job_id": job_id,
                "agent_options": _automation_agent_options(),
                "agent_id": agent_id,
                "name": values["name"],
                "enabled": values["enabled"],
                "schedule_type": values["schedule_type"],
                "cron_expr": values["cron_expr"],
                "interval_seconds": values["interval_seconds_raw"],
                "timezone": values["timezone"],
                "query_template": values["query_template"],
                "memory_id": values["memory_id"],
                "whatsapp_to": "\n".join(values["whatsapp_to"]),
            },
        )

    @app.get("/automations", response_class=HTMLResponse)
    def automations_page(request: Request, agent_id: Optional[str] = None):
        """List automation jobs for the connected provider."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        from datetime import datetime, timezone

        from . import dashboard as dash
        from .execution_view import AUTOMATION_RECENT_RUNS, build_automation_monitor

        selected_agent_id = _to_text(agent_id).strip() or None
        store = _get_automation_store_for_ui()
        jobs: List[Dict[str, Any]] = []
        error: Optional[str] = None

        if store is None:
            error = "Automations are unavailable for the current provider."
        else:
            try:
                rows = store.list_jobs(agent_id=selected_agent_id, enabled=None)
                jobs = [job.model_dump() for job in rows]
                # Convert next_run_at from UTC to the job's configured timezone
                for job_dict in jobs:
                    try:
                        tz_name = job_dict.get("timezone")
                        nra = job_dict.get("next_run_at")
                        if tz_name and nra and ZoneInfo is not None:
                            tz = ZoneInfo(tz_name)
                            if hasattr(nra, "astimezone"):
                                job_dict["next_run_at"] = nra.astimezone(tz)
                    except Exception:
                        pass
                # Attach latest run to each job for inline preview
                for job_dict in jobs:
                    try:
                        runs = store.list_runs(
                            job_dict["job_id"], limit=AUTOMATION_RECENT_RUNS
                        )
                        job_dict["recent_runs"] = [
                            run.model_dump(mode="json") for run in runs
                        ]
                        if runs:
                            run_dict = runs[0].model_dump(mode="json")
                            # Convert run timestamps to the job's timezone
                            tz_name = job_dict.get("timezone")
                            if tz_name and ZoneInfo is not None:
                                try:
                                    tz = ZoneInfo(tz_name)
                                    for ts_field in (
                                        "finished_at",
                                        "started_at",
                                        "scheduled_for",
                                    ):
                                        val = getattr(runs[0], ts_field, None)
                                        if val and hasattr(val, "astimezone"):
                                            run_dict[ts_field] = val.astimezone(
                                                tz
                                            ).isoformat()
                                except Exception:
                                    pass
                            job_dict["latest_run"] = run_dict
                        else:
                            job_dict["latest_run"] = None
                    except Exception:
                        job_dict["latest_run"] = None
            except Exception as exc:
                message = str(exc)
                if "ORA-00942" in message and "AUTOMATION_JOBS" in message:
                    message = (
                        message
                        + " Hint: run `memorizz oracle setup-schema` "
                        + "to apply schema updates without dropping your user."
                    )
                error = message

        agent_options = _automation_agent_options()

        now = datetime.now(timezone.utc)
        return templates.TemplateResponse(
            "automations.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "agents_nav": _build_agent_nav_items(active_agent_id=selected_agent_id),
                "active_agent_id": selected_agent_id,
                "active_page": "automations",
                "error": error,
                "jobs": jobs,
                "selected_agent_id": selected_agent_id or "",
                "agent_options": agent_options,
                "monitor": build_automation_monitor(
                    jobs,
                    agent_names={o["agent_id"]: o["label"] for o in agent_options},
                    now=now,
                    runs_per_job=AUTOMATION_RECENT_RUNS,
                ),
                "generated_at": now,
                **dash.template_helpers(),
            },
        )

    @app.get("/automations/new", response_class=HTMLResponse)
    def automations_create_page(request: Request, agent_id: Optional[str] = None):
        """Render create automation form."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)

        agent_options = _automation_agent_options()

        default_agent_id = _to_text(agent_id).strip() if agent_id else ""
        if default_agent_id and not any(
            opt["agent_id"] == default_agent_id for opt in agent_options
        ):
            default_agent_id = ""

        default_timezone = _to_text(
            os.environ.get("MEMORIZZ_DEFAULT_TIMEZONE", "")
        ).strip()

        return templates.TemplateResponse(
            "automation_form.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "agents_nav": _build_agent_nav_items(
                    active_agent_id=default_agent_id or None
                ),
                "active_agent_id": default_agent_id or None,
                "active_page": "automations",
                "form_title": "Create Automation",
                "form_action": "/automations",
                "is_edit": False,
                "error": None,
                "job_id": "",
                "agent_options": agent_options,
                "agent_id": default_agent_id,
                "name": "",
                "enabled": True,
                "schedule_type": "cron",
                "cron_expr": "",
                "interval_seconds": "",
                "timezone": default_timezone,
                "query_template": "",
                "memory_id": "",
                "whatsapp_to": "",
                "delivery_channel": "in_chat",
            },
        )

    @app.post("/automations", response_class=HTMLResponse)
    async def automations_create_submit(request: Request):
        """Create an automation job."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)

        from ..automation.models import AutomationJob

        values = _parse_automation_form(await request.form(), require_agent=True)
        if values["error"]:
            return _automation_form_error(
                request,
                values,
                agent_id=values["agent_id"],
                active_agent_id=values["agent_id"] or None,
            )

        job = AutomationJob(
            job_id=str(uuid.uuid4()),
            agent_id=values["agent_id"],
            name=values["name"],
            enabled=values["enabled"],
            schedule_type=values["schedule_type"],  # type: ignore[arg-type]
            cron_expr=values["cron_expr"] or None,
            interval_seconds=values["interval_seconds"],
            timezone=values["timezone"],
            start_at=values["now_utc"],
            next_run_at=values["next_run_at"],  # type: ignore[arg-type]
            action_type="agent_query",
            action_config={
                "query_template": values["query_template"],
                "memory_id": values["memory_id"],
            },
            delivery_type=values["delivery_type"],
            delivery_config=values["delivery_config"],
        )

        created = store.create_job(job)
        return RedirectResponse(url=f"/automations/{created.job_id}", status_code=302)

    @app.get("/automations/{job_id}/edit", response_class=HTMLResponse)
    def automations_edit_page(request: Request, job_id: str):
        """Render edit automation form."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)

        job = store.get_job(_to_text(job_id).strip())
        if not job:
            raise HTTPException(status_code=404, detail="Automation job not found")

        agent_options = _automation_agent_options()

        query_template_value = _to_text(job.action_config.get("query_template"))
        memory_id_value = _to_text(job.action_config.get("memory_id")).strip()
        whatsapp_list = job.delivery_config.get("whatsapp_to") or []
        if isinstance(whatsapp_list, str):
            whatsapp_lines = whatsapp_list
        elif isinstance(whatsapp_list, list):
            whatsapp_lines = "\n".join(
                _to_text(item).strip()
                for item in whatsapp_list
                if _to_text(item).strip()
            )
        else:
            whatsapp_lines = ""

        return templates.TemplateResponse(
            "automation_form.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "agents_nav": _build_agent_nav_items(active_agent_id=job.agent_id),
                "active_agent_id": job.agent_id,
                "active_page": "automations",
                "form_title": "Edit Automation",
                "form_action": f"/automations/{job.job_id}/edit",
                "is_edit": True,
                "error": None,
                "job_id": job.job_id,
                "agent_options": agent_options,
                "agent_id": job.agent_id,
                "name": job.name,
                "enabled": bool(job.enabled),
                "schedule_type": job.schedule_type,
                "cron_expr": _to_text(job.cron_expr).strip(),
                "interval_seconds": _to_text(job.interval_seconds).strip(),
                "timezone": job.timezone,
                "query_template": query_template_value,
                "memory_id": memory_id_value,
                "whatsapp_to": whatsapp_lines,
                "delivery_channel": job.delivery_type
                if job.delivery_type in ("in_chat", "whatsapp_twilio")
                else "in_chat",
            },
        )

    @app.post("/automations/{job_id}/edit", response_class=HTMLResponse)
    async def automations_edit_submit(request: Request, job_id: str):
        """Update an automation job."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)

        existing = store.get_job(_to_text(job_id).strip())
        if not existing:
            raise HTTPException(status_code=404, detail="Automation job not found")

        values = _parse_automation_form(await request.form(), require_agent=False)
        if values["error"]:
            return _automation_form_error(
                request,
                values,
                agent_id=existing.agent_id,
                active_agent_id=existing.agent_id,
                job_id=existing.job_id,
            )

        patch = {
            "name": values["name"],
            "enabled": values["enabled"],
            "schedule_type": values["schedule_type"],
            "cron_expr": values["cron_expr"] or None,
            "interval_seconds": values["interval_seconds"],
            "timezone": values["timezone"],
            "next_run_at": values["next_run_at"],
            "action_type": "agent_query",
            "action_config": {
                "query_template": values["query_template"],
                "memory_id": values["memory_id"],
            },
            "delivery_type": values["delivery_type"],
            "delivery_config": values["delivery_config"],
            "locked_by": None,
            "lock_expires_at": None,
        }
        store.update_job(existing.job_id, patch)
        return RedirectResponse(url=f"/automations/{existing.job_id}", status_code=302)

    @app.get("/automations/{job_id}", response_class=HTMLResponse)
    def automations_detail_page(request: Request, job_id: str):
        """Show automation job detail + run history."""
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)

        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)

        job = store.get_job(_to_text(job_id).strip())
        if not job:
            raise HTTPException(status_code=404, detail="Automation job not found")

        runs = []
        error = None
        try:
            runs = store.list_runs(job.job_id, limit=50)
        except Exception as exc:
            error = str(exc)
            runs = []

        error_param = _to_text(request.query_params.get("error")).strip().lower()
        if error_param == "confirm_required":
            error = error or "Confirmation is required to delete this automation."
        elif error_param == "job_locked":
            error = error or (
                "This automation is currently locked by another worker. "
                "If it's actively running, wait a moment and try Run now again."
            )

        return templates.TemplateResponse(
            "automation_detail.html",
            {
                "request": request,
                "provider_type": _state["provider_type"],
                "connection_info": _state["connection_info"],
                "agents_nav": _build_agent_nav_items(active_agent_id=job.agent_id),
                "active_agent_id": job.agent_id,
                "active_page": "automations",
                "error": error,
                "job": job.model_dump(),
                "runs": [run.model_dump() for run in runs],
            },
        )

    @app.post("/automations/{job_id}/pause")
    async def automations_pause(job_id: str):
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)
        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)
        store.pause_job(_to_text(job_id).strip())
        return RedirectResponse(url=f"/automations/{job_id}", status_code=302)

    @app.post("/automations/{job_id}/resume")
    async def automations_resume(job_id: str):
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)
        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)
        store.resume_job(_to_text(job_id).strip())
        return RedirectResponse(url=f"/automations/{job_id}", status_code=302)

    @app.post("/automations/{job_id}/run-now")
    async def automations_run_now(job_id: str):
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)
        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)
        from ..automation.schedule import utcnow
        from ..automation.worker import execute_claimed_job

        safe_job_id = _to_text(job_id).strip()
        now_utc = utcnow()
        lease_seconds = int(
            str(os.environ.get("MEMORIZZ_AUTOMATIONS_LEASE_SECONDS", "120") or "120")
        )
        worker_id = f"ui-run-now:{os.getpid()}:{uuid.uuid4().hex[:8]}"

        if not hasattr(store, "claim_job"):
            # Fallback behavior: enqueue immediate execution for an external worker.
            store.update_job(
                safe_job_id,
                {
                    "next_run_at": now_utc,
                    "enabled": True,
                    "locked_by": None,
                    "lock_expires_at": None,
                },
            )
            return RedirectResponse(url=f"/automations/{safe_job_id}", status_code=302)

        # Lease the job as it is: a paused automation runs once and stays
        # paused, it is not silently re-enabled.
        job = store.claim_job(
            safe_job_id,
            worker_id=worker_id,
            now_utc=now_utc,
            lease_seconds=lease_seconds,
        )
        if job is None:
            return RedirectResponse(
                url=f"/automations/{safe_job_id}?error=job_locked", status_code=302
            )

        run = store.start_run(job, now_utc, worker_id)

        def _run_in_background() -> None:
            execute_claimed_job(
                job,
                run,
                scheduled_for=now_utc,
                memory_provider=_state["provider"],
                store=store,
            )

        threading.Thread(
            target=_run_in_background,
            name=f"memorizz-automation-run-now:{safe_job_id[:8]}",
            daemon=True,
        ).start()

        return RedirectResponse(url=f"/automations/{safe_job_id}", status_code=302)

    @app.post("/automations/{job_id}/delete")
    async def automations_delete(request: Request, job_id: str):
        if not _state["provider"]:
            return RedirectResponse(url="/connect", status_code=302)
        store = _get_automation_store_for_ui()
        if store is None:
            return RedirectResponse(url="/automations", status_code=302)
        form = await request.form()
        confirm = _parse_bool(form.get("confirm"))
        if not confirm:
            return RedirectResponse(
                url=f"/automations/{job_id}?error=confirm_required", status_code=302
            )
        store.delete_job(_to_text(job_id).strip())
        return RedirectResponse(url="/automations", status_code=302)

    # -------------------------------------------------------------------------
    # API Routes (for AJAX/HTMX)
    # -------------------------------------------------------------------------

    @app.get("/api/persona-presets")
    def api_persona_presets():
        """Return the built-in persona presets sourced from RoleType + PREDEFINED_INFO.

        Used by the agent config UI to populate the "Load built-in preset"
        dropdown. The shape is intentionally minimal so the frontend can
        fill the form fields directly.
        """
        from ..long_term.semantic.persona.role_type import PREDEFINED_INFO, RoleType

        presets = []
        for role_type in RoleType:
            info = PREDEFINED_INFO.get(role_type, {})
            presets.append(
                {
                    "key": role_type.name,
                    "role": role_type.value,
                    "goals": info.get("goals", ""),
                    "background": info.get("background", ""),
                }
            )
        return {"presets": presets}

    @app.get("/api/personas")
    def api_list_personas():
        """List saved personas from the PERSONAS collection.

        Powers the "Load saved persona" dropdown in the agent config UI.
        Returns a compact serialization (no embeddings) that the form can
        use to pre-fill the persona fields and carry the ``persona_id``
        forward via a hidden input.
        """
        if not _state["provider"]:
            raise HTTPException(status_code=400, detail="Not connected")

        from ..enums.memory_type import MemoryType

        try:
            raw = _state["provider"].list_all(memory_store_type=MemoryType.PERSONAS)
        except Exception as exc:
            logger.error("Failed to list personas: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

        personas = []
        for doc in raw or []:
            if not isinstance(doc, dict):
                continue
            storage_id = doc.get("_id") or doc.get("id") or doc.get("storage_id")
            if storage_id is not None:
                storage_id = str(storage_id)
            history = doc.get("evolution_history") or []
            personas.append(
                {
                    "id": storage_id,
                    "persona_id": doc.get("persona_id"),
                    "name": doc.get("name", ""),
                    "role": doc.get("role", ""),
                    "goals": doc.get("goals", ""),
                    "background": doc.get("background", ""),
                    "version": int(doc.get("version") or 1),
                    "created_at": doc.get("created_at"),
                    "updated_at": doc.get("updated_at"),
                    "history_count": len(history) if isinstance(history, list) else 0,
                }
            )
        personas.sort(
            key=lambda p: (p.get("updated_at") or p.get("created_at") or ""),
            reverse=True,
        )
        return {"personas": personas, "count": len(personas)}

    @app.get("/api/automations/{job_id}/runs")
    def api_automation_runs(job_id: str, limit: int = 50):
        """JSON endpoint for polling automation run history."""
        if not _state["provider"]:
            raise HTTPException(status_code=400, detail="Not connected")
        store = _get_automation_store_for_ui()
        if store is None:
            raise HTTPException(status_code=400, detail="Automation store unavailable")
        job = store.get_job(_to_text(job_id).strip())
        if not job:
            raise HTTPException(status_code=404, detail="Automation job not found")
        runs = store.list_runs(job.job_id, limit=min(limit, 50))
        return {
            "job": job.model_dump(mode="json"),
            "runs": [r.model_dump(mode="json") for r in runs],
        }

    @app.get("/api/agents/{agent_id}/automation-runs")
    def api_agent_automation_runs(agent_id: str):
        """JSON endpoint returning recent automation runs and jobs for an agent."""
        if not _state["provider"]:
            raise HTTPException(status_code=400, detail="Not connected")
        store = _get_automation_store_for_ui()
        if store is None:
            return {"runs": [], "jobs": []}
        try:
            jobs = store.list_jobs(agent_id=_to_text(agent_id).strip(), enabled=None)
        except Exception:
            return {"runs": [], "jobs": []}
        result = []
        jobs_result = []
        for job in jobs[:10]:
            schedule_label = ""
            if job.schedule_type == "interval" and job.interval_seconds:
                schedule_label = f"interval {job.interval_seconds}s"
            elif job.schedule_type == "cron" and job.cron_expr:
                schedule_label = f"cron {job.cron_expr}"
            next_run_local = None
            if job.next_run_at:
                try:
                    if ZoneInfo is not None and job.timezone:
                        next_run_local = job.next_run_at.astimezone(
                            ZoneInfo(job.timezone)
                        ).isoformat()
                    else:
                        next_run_local = job.next_run_at.isoformat()
                except Exception:
                    next_run_local = job.next_run_at.isoformat()
            jobs_result.append(
                {
                    "job_id": job.job_id,
                    "name": job.name,
                    "enabled": job.enabled,
                    "schedule": schedule_label,
                    "next_run_at": next_run_local,
                }
            )
            try:
                runs = store.list_runs(job.job_id, limit=5)
            except Exception:
                continue
            for run in runs:
                payload = run.result_payload or {}
                result.append(
                    {
                        "job_id": job.job_id,
                        "job_name": job.name,
                        "run_id": run.run_id,
                        "status": run.status,
                        "scheduled_for": run.scheduled_for.isoformat()
                        if run.scheduled_for
                        else None,
                        "finished_at": run.finished_at.isoformat()
                        if run.finished_at
                        else None,
                        "memory_id": payload.get("memory_id", ""),
                        "response_snippet": (str(payload.get("response", ""))[:120])
                        if payload.get("response")
                        else "",
                    }
                )
        result.sort(key=lambda r: r.get("scheduled_for") or "", reverse=True)
        return {"runs": result[:20], "jobs": jobs_result}

    return app


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------


# Kept for imports from earlier releases; the logic lives in ui.connection.
_mask_uri = mask_uri
_format_connect_error = format_connect_error


def _announce_startup_connection(error: Optional[str]) -> None:
    """One line in the terminal saying what the UI connected to at startup."""
    if error:
        print(f"   Not connected: {error}")
        print("   Open the UI to connect from the form.\n", flush=True)
        return
    from .connection import connection_header

    header = connection_header()
    access = ", read-only" if header["read_only"] else ""
    print(f"   Connected to {header['label']} {header['target']}{access}\n", flush=True)
    warning = header.get("embedding_warning")
    if warning:
        print(f"   Warning: {warning}\n", flush=True)


def _build_settings_sections() -> List[Dict[str, Any]]:
    """Attach env status to settings sections for rendering."""
    sections: List[Dict[str, Any]] = []
    for section in SETTINGS_SECTIONS:
        fields = []
        for field in section["fields"]:
            env_key = field["env"]
            current_value = _to_text(os.environ.get(env_key, "")).strip()
            if not current_value:
                if env_key == "MEMORIZZ_DEFAULT_LLM_PROVIDER":
                    current_value = _get_default_llm_provider()
                elif env_key == "MEMORIZZ_DEFAULT_LLM_MODEL":
                    current_value = _get_default_llm_model(_get_default_llm_provider())
                else:
                    current_value = _to_text(field.get("default_value", "")).strip()
            is_set = bool(os.environ.get(env_key))
            if field.get("field_type") == "checkbox":
                checked = _parse_bool(current_value)
                current_value = "1" if checked else "0"
                is_set = True
            enriched = {
                **field,
                "is_set": is_set,
                "current_value": current_value
                if field.get("field_type") in {"text", "timezone", "checkbox", "select"}
                else "",
            }
            if field.get("field_type") == "checkbox":
                enriched["checkbox_checked"] = current_value == "1"
            fields.append(enriched)
        enriched_section = {**section, "fields": fields}
        if str(section.get("title") or "").lower() == "sandbox providers":
            enriched_section["provider_checks"] = _build_sandbox_provider_checks()
        sections.append(enriched_section)
    return sections


def _build_sandbox_provider_checks() -> List[Dict[str, Any]]:
    """Build readiness checks for sandbox providers shown in Settings."""
    checks: List[Dict[str, Any]] = []

    graalpy_error = _validate_sandbox_provider_choice("graalpy")
    checks.append(
        {
            "provider": "graalpy",
            "label": "GraalPy (Local)",
            "ready": graalpy_error is None,
            "message": (
                "GraalPy executable detected and ready."
                if graalpy_error is None
                else graalpy_error
            ),
        }
    )

    return checks


def _apply_env_updates(updates: Dict[str, str]) -> Optional[str]:
    """Apply updates to process env and persist to the canonical .env.

    Delegates to memorizz._env_io so the UI and CLI write the exact same file.
    """
    err = _shared_apply_env_updates(updates)
    if err:
        logger.warning(f"Failed to update .env: {err}")
    return err


def _get_automation_store_for_ui():
    """Return the automation store for the connected provider, if supported."""
    if not _state["provider"]:
        return None
    try:
        from ..automation.store.factory import get_automation_store

        return get_automation_store(_state["provider"])
    except Exception:
        return None


def _get_memory_stats() -> Dict[str, int]:
    """Get counts for each memory type."""
    from ..enums.memory_type import MemoryType

    stats = {}
    if not _state["provider"]:
        return stats

    if _state.get("provider_type") == "notion":
        # Notion has no cheap COUNT endpoint. Display explicitly labelled local
        # journal counts, not thirteen full remote scans on every page load.
        return _state["provider"].index_status()["tracked_by_memory_type"]

    # Database providers count from collection metadata; loading every record
    # of every memory type on each page view is not safe on production stores.
    estimate = getattr(_state["provider"], "estimate_count", None)
    for mem_type in MemoryType:
        try:
            if callable(estimate):
                stats[mem_type.value] = int(estimate(mem_type) or 0)
                continue
            items = _state["provider"].list_all(mem_type)
            stats[mem_type.value] = len(items) if items else 0
        except Exception:
            stats[mem_type.value] = 0

    # Automation jobs use a separate store; count them independently.
    try:
        store = _get_automation_store_for_ui()
        if store is not None:
            stats["automations"] = len(store.list_jobs(enabled=None))
        else:
            stats["automations"] = 0
    except Exception:
        stats["automations"] = 0

    return stats


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    startup_connect="env",
    open_browser: Optional[bool] = None,
):
    """Run the Memorizz UI server.

    ``startup_connect`` is what to connect to before the first page loads:
    ``"env"`` (the default) for the store the environment names, a dict from
    ``memorizz ui`` flags, or None to start on the connect page.
    ``open_browser`` opens the UI in the browser once it is listening; None
    does so unless ``MEMORIZZ_UI_OPEN_BROWSER=false``, over SSH, in CI or on
    a Linux machine without a display (see :mod:`memorizz.ui.shutdown`).
    """
    from .shutdown import browser_url, browser_wanted, serve

    app = create_app(startup_connect=startup_connect)
    app.state.port = port
    app.state.announce_startup = True
    opening = browser_wanted(open_browser)
    print("\n🧠 Memorizz Local UI")
    print(f"   Running at: {browser_url(host, port)}")
    if app.state.read_only_mode:
        print("   Read-only: changes are turned off")
    if opening:
        print("   Opening it in your browser (memorizz ui --no-open to skip)")
    print("   Press Ctrl+C to stop\n", flush=True)
    serve(app, host, port, open_browser=opening)
