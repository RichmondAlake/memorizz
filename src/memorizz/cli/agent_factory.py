# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Build a session MemAgent from the environment, defaulting to a local stack.

The detection order favors an explicit choice, then cloud keys, then a fully
local Ollama + FileSystem stack so that ``memorizz`` works with zero API keys
when an Ollama daemon is running.

All heavy imports (``memorizz`` core, providers) are deferred into functions so
the CLI's ``--help`` / ``init`` / ``--version`` paths never pay for them.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .._env_io import env_text as _env
from .._env_io import resolve_oracle_in_database_embedding_from_env
from . import config as cfg
from . import ollama_probe


class NoProviderConfigured(Exception):
    """Raised when no LLM provider can be auto-detected (no key, no Ollama)."""


class NeedsOllamaPull(Exception):
    """Raised when Ollama is reachable but has no models pulled."""

    def __init__(self, host: str):
        self.host = host
        super().__init__(
            f"Ollama is running at {host} but has no models pulled. "
            f"Try: ollama pull {cfg.DEFAULT_OLLAMA_LLM}"
        )


@dataclass
class Session:
    """Mutable state for one interactive (or one-shot) CLI session."""

    agent: Any
    provider: Any
    llm_config: Dict[str, Any]
    code_mode: bool = False
    memory_id: Optional[str] = None
    thread_id: Optional[str] = None
    user_id: Optional[str] = None
    console: Any = None
    warnings: Optional[List[str]] = None
    # The launch's --browser-control choice, applied to each agent opened.
    browser_control: Optional[bool] = None
    # Session-scoped harness routing (``/harness``); never saved on the agent.
    harness: Optional[str] = None
    harness_backup: Optional[Dict[str, Any]] = None
    harness_model: Optional[str] = None
    harness_model_source: Optional[str] = None
    harness_models_cache: Optional[Dict[str, Any]] = None
    # A newer release found by the update check: {latest, command}.
    update_notice: Optional[Dict[str, Any]] = None
    # Capabilities already offered after a turn (``connect.offer``).
    offered_capabilities: Set[str] = field(default_factory=set)

    @property
    def provider_name(self) -> str:
        return str(self.llm_config.get("provider", "?"))

    @property
    def model_name(self) -> str:
        return str(
            self.llm_config.get("model")
            or self.llm_config.get("deployment_name")
            or "?"
        )

    def sync_ids(self) -> None:
        """Pull the active memory/thread ids off the agent after a turn."""
        try:
            self.memory_id = self.agent.get_current_memory_id() or self.memory_id
            self.thread_id = self.agent.get_current_thread_id() or self.thread_id
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# LLM detection
# --------------------------------------------------------------------------- #


def _default_model(provider: str) -> str:
    override = _env("MEMORIZZ_DEFAULT_LLM_MODEL")
    if override:
        return override
    return {
        "openai": cfg.DEFAULT_OPENAI_MODEL,
        "anthropic": cfg.DEFAULT_ANTHROPIC_MODEL,
        "azure": cfg.DEFAULT_AZURE_MODEL,
        "ollama": cfg.DEFAULT_OLLAMA_LLM,
        "openrouter": cfg.DEFAULT_OPENROUTER_MODEL,
        "gemini": cfg.DEFAULT_GEMINI_MODEL,
        "liquid": cfg.DEFAULT_LIQUID_MODEL,
    }.get(provider, cfg.DEFAULT_OPENAI_MODEL)


def _pick_ollama_model(models: List[str]) -> Optional[str]:
    """Choose a chat model from the daemon's tags, avoiding embedding models."""
    preferred = _env("MEMORIZZ_DEFAULT_LLM_MODEL")
    if preferred:
        # Ollama Cloud models (e.g. "glm-5.2:cloud") are routed by the daemon and
        # never appear in local /api/tags — honor an explicit choice as-is.
        if preferred.endswith(":cloud"):
            return preferred
        if preferred in models:
            return preferred
        for m in models:
            if m.split(":")[0] == preferred.split(":")[0]:
                return m
    chat = [m for m in models if "embed" not in m.lower()]
    pool = chat or models

    def _rank(name: str) -> int:
        base = name.split(":")[0].lower()
        # Prefer reliable tool-capable instruct families (the agent always sends
        # tools, so the default must support tool-calling).
        order = [
            "llama3.1",
            "llama3.2",
            "llama3",
            "qwen2.5",
            "qwen2",
            "mistral",
            "mixtral",
            "command-r",
            "firefunction",
        ]
        for i, fav in enumerate(order):
            if base == fav or base.startswith(fav):
                return i
        # Deprioritize families that don't support tools in Ollama (gemma) or are
        # reasoning-first (r1/qwq) — poor zero-config defaults for a tool agent.
        if (
            "gemma" in base
            or "r1" in base
            or base.startswith("qwq")
            or "deepseek-r1" in base
        ):
            return 100
        return 50

    pool = sorted(pool, key=_rank)
    return pool[0] if pool else None


def config_for_provider(provider: str) -> Dict[str, Any]:
    """Build an llm_config dict for an explicitly chosen provider."""
    provider = provider.lower()
    if provider == "ollama":
        host = ollama_probe.resolve_host()
        models = ollama_probe.list_models(host)
        model = _pick_ollama_model(models or []) or _default_model("ollama")
        return {"provider": "ollama", "model": model, "host": host}
    if provider == "azure":
        return {
            "provider": "azure",
            "deployment_name": _env("AZURE_OPENAI_DEPLOYMENT")
            or _default_model("azure"),
        }
    return {"provider": provider, "model": _default_model(provider)}


def detect_llm_config() -> Dict[str, Any]:
    """Auto-detect an llm_config from the environment.

    Order: explicit ``MEMORIZZ_DEFAULT_LLM_PROVIDER`` > Anthropic key > OpenAI key
    > Azure key > Gemini key > OpenRouter key > Liquid key > local Ollama. Raises :class:`NeedsOllamaPull` or
    :class:`NoProviderConfigured` when nothing is usable.
    """
    explicit = _env("MEMORIZZ_DEFAULT_LLM_PROVIDER")
    if explicit:
        return config_for_provider(explicit)

    if _env("ANTHROPIC_API_KEY"):
        return {"provider": "anthropic", "model": _default_model("anthropic")}
    if _env("OPENAI_API_KEY"):
        return {"provider": "openai", "model": _default_model("openai")}
    if _env("AZURE_OPENAI_API_KEY"):
        return config_for_provider("azure")
    if _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY"):
        return config_for_provider("gemini")
    if _env("OPENROUTER_API_KEY"):
        return config_for_provider("openrouter")
    if _env("LIQUID_API_KEY"):
        return config_for_provider("liquid")

    # No cloud key — probe a local Ollama daemon.
    host = ollama_probe.resolve_host()
    result = ollama_probe.probe(host)
    if result["reachable"]:
        models = list(result["models"])  # type: ignore[arg-type]
        if models:
            model = _pick_ollama_model(models) or _default_model("ollama")
            return {"provider": "ollama", "model": model, "host": host}
        raise NeedsOllamaPull(host)

    raise NoProviderConfigured()


# --------------------------------------------------------------------------- #
# Memory provider detection
# --------------------------------------------------------------------------- #


def _choose_embedding(llm_config: Dict[str, Any]) -> Dict[str, Any]:
    """Pick an embedding provider for the FileSystem store.

    Returns kwargs for ``FileSystemConfig`` (``embedding_provider`` /
    ``embedding_config``). Falls back to no embeddings (FAISS/brute-force) when
    nothing local or cloud is available.
    """
    explicit = _env("MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER")
    if explicit:
        from ..embeddings import embedding_settings_from_env

        # Keep the configured model and size (a fine-tuned model folder, a
        # reduced dimension), not just the provider's default model.
        _, config = embedding_settings_from_env()
        return {"embedding_provider": explicit, "embedding_config": config}

    # Fully-local: if the LLM is Ollama (or Ollama is reachable) and the embed
    # model is pulled, use Ollama embeddings so nothing hits the network.
    host = llm_config.get("host") if llm_config.get("provider") == "ollama" else None
    host = host or ollama_probe.resolve_host()
    models = ollama_probe.list_models(host)
    if models is not None:
        embed_model = (
            _env("MEMORIZZ_DEFAULT_EMBEDDING_MODEL") or cfg.DEFAULT_OLLAMA_EMBED_MODEL
        )
        has_embed = any(m.split(":")[0] == embed_model.split(":")[0] for m in models)
        if has_embed:
            return {
                "embedding_provider": "ollama",
                "embedding_config": {"model": embed_model, "host": host},
            }

    # Cloud fallback: OpenAI embeddings if a key is present.
    if _env("OPENAI_API_KEY"):
        return {
            "embedding_provider": "openai",
            "embedding_config": {"model": "text-embedding-3-small"},
        }

    # Last resort: no embeddings; FileSystem degrades to brute-force / no vector.
    return {"embedding_provider": None, "embedding_config": None}


def detect_memory_provider(llm_config: Dict[str, Any], warnings: List[str]) -> Any:
    """The memory provider the environment names (see ``_detect_memory_provider``),
    recorded so other MemoRizz processes can see this one uses it."""
    import sys

    try:
        provider = _detect_memory_provider(llm_config, warnings)
    except ImportError as exc:
        # A missing driver becomes an instruction: which extra to install.
        from ..extras import missing_extra_message

        hint = missing_extra_message(exc, with_ui=False)
        if not hint:
            raise
        raise type(exc)(hint, name=getattr(exc, "name", None)) from exc
    if provider is not None:
        from ..finetune import clients

        args = " ".join(sys.argv[1:3])
        clients.register("mcp" if "mcp" in args else "cli", provider)
    return provider


def _detect_memory_provider(llm_config: Dict[str, Any], warnings: List[str]) -> Any:
    """Build a MemoryProvider, defaulting to a local FileSystem store."""
    backend = (_env("MEMORIZZ_BACKEND") or "").lower()
    if backend not in {"", "filesystem", "mongodb", "oracle", "notion"}:
        raise ValueError(
            "Unknown MEMORIZZ_BACKEND. Run 'memorizz memory configure' to choose a supported provider."
        )

    if backend == "notion":
        from ..memory_provider.notion.factory import create_notion_provider_from_env

        embed = _choose_embedding(llm_config)
        return create_notion_provider_from_env(
            embedding_provider=embed.get("embedding_provider"),
            embedding_config=embed.get("embedding_config"),
        )

    if backend == "mongodb":
        if not _env("MONGODB_URI"):
            raise ValueError(
                "MONGODB_URI is required for the selected MongoDB backend. Run 'memorizz memory configure mongodb'."
            )
        from ..memory_provider.mongodb import MongoDBConfig, MongoDBProvider

        embed = (
            _choose_embedding(llm_config)
            if _env("MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER")
            else {}
        )
        return MongoDBProvider(
            MongoDBConfig(
                uri=_env("MONGODB_URI"),
                db_name=_env("MONGODB_DB_NAME") or "memorizz",
                embedding_provider=embed.get("embedding_provider"),
                embedding_config=embed.get("embedding_config"),
            )
        )

    if backend == "oracle":
        if not all(
            _env(key) for key in ("ORACLE_DSN", "ORACLE_USER", "ORACLE_PASSWORD")
        ):
            raise ValueError(
                "ORACLE_DSN, ORACLE_USER and ORACLE_PASSWORD are required for the selected Oracle backend. Run 'memorizz memory configure oracle'."
            )
        from ..memory_provider.oracle import OracleConfig, OracleProvider

        in_database = resolve_oracle_in_database_embedding_from_env()
        embed = (
            _choose_embedding(llm_config)
            if not in_database and _env("MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER")
            else {}
        )
        return OracleProvider(
            OracleConfig(
                user=_env("ORACLE_USER"),
                password=_env("ORACLE_PASSWORD"),
                dsn=_env("ORACLE_DSN"),
                schema=_env("ORACLE_SCHEMA"),
                lazy_vector_indexes=True,
                in_database_embedding=in_database,
                embedding_provider=embed.get("embedding_provider"),
                embedding_config=embed.get("embedding_config"),
            )
        )

    # Default: zero-config local FileSystem store under ~/.memorizz/memory.
    from ..memory_provider import FileSystemConfig, FileSystemProvider

    embed = _choose_embedding(llm_config)
    if embed.get("embedding_provider") is None:
        warnings.append(
            "No embedding model available — semantic recall is degraded "
            "(brute-force). Run `ollama pull nomic-embed-text` or set OPENAI_API_KEY."
        )
    else:
        # Point the GLOBAL embedding manager at the same provider so personas,
        # knowledge-base ingestion, and other components that call the
        # module-level get_embedding() don't fall back to the OpenAI default
        # (which fails on a keyless local stack).
        try:
            from ..embeddings import configure_embeddings

            configure_embeddings(
                embed["embedding_provider"], embed.get("embedding_config") or {}
            )
        except Exception:
            pass
    root = cfg.memory_root()
    return FileSystemProvider(
        FileSystemConfig(
            root_path=root,
            embedding_provider=embed.get("embedding_provider"),
            embedding_config=embed.get("embedding_config"),
        )
    )


# --------------------------------------------------------------------------- #
# Internet provider
# --------------------------------------------------------------------------- #


def make_internet_provider():
    """Build an internet provider from env, or None if no key is configured.

    Uses CLI-tuned defaults: Tavily runs at ``advanced`` search depth so
    internet_search returns much richer content (~5x). The model rarely chains
    to open_web_page, so the depth has to come from search itself.
    """
    from ..internet_access import (
        create_internet_access_provider,
        get_default_internet_access_provider,
    )

    tavily_key = _env("TAVILY_API_KEY")
    if tavily_key:
        return create_internet_access_provider(
            "tavily", {"api_key": tavily_key, "search_depth": "advanced"}
        )
    firecrawl_key = _env("FIRECRAWL_API_KEY")
    if firecrawl_key:
        return create_internet_access_provider("firecrawl", {"api_key": firecrawl_key})
    exa_key = _env("EXA_API_KEY")
    if exa_key:
        return create_internet_access_provider("exa", {"api_key": exa_key})
    if _env("MEMORIZZ_DEFAULT_INTERNET_PROVIDER"):
        try:
            prov = get_default_internet_access_provider()
            if getattr(prov, "provider_name", None) != "offline":
                return prov
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------- #
# Browser control
# --------------------------------------------------------------------------- #


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_list(name: str) -> List[str]:
    value = _env(name)
    if not value:
        return []
    return [
        item.strip()
        for line in value.splitlines()
        for item in line.split(",")
        if item.strip()
    ]


def make_browser_control_config(
    provider_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build a secret-free browser-control config from environment settings.

    Browser control is opt-in. It is enabled by an explicit provider argument
    or ``MEMORIZZ_BROWSER_CONTROL_PROVIDER=browseruse``; merely setting an LLM
    API key never exposes browser automation to the model.
    """
    provider = (
        str(provider_name).strip().lower()
        if provider_name is not None
        else (_env("MEMORIZZ_BROWSER_CONTROL_PROVIDER") or "").lower()
    )
    if not provider or provider in {"none", "off", "disabled"}:
        return None
    if provider.replace("-", "") != "browseruse":
        raise ValueError(
            f"Unknown browser-control provider '{provider}'. Supported: browseruse"
        )

    llm_provider = (_env("MEMORIZZ_BROWSER_USE_LLM_PROVIDER") or "openai").lower()
    # ``auto`` sends a screenshot only when the browser agent asks for one;
    # the page's text and element tree come with every step either way.
    vision = (_env("MEMORIZZ_BROWSER_USE_VISION") or "auto").lower()
    config: Dict[str, Any] = {
        "provider": "browseruse",
        "command": _env("MEMORIZZ_BROWSER_USE_COMMAND") or "browser-use",
        "llm_provider": llm_provider,
        "headless": _env_bool("MEMORIZZ_BROWSER_USE_HEADLESS", True),
        "use_vision": (
            "auto"
            if vision == "auto"
            else _env_bool("MEMORIZZ_BROWSER_USE_VISION", True)
        ),
        "allowed_domains": _env_list("MEMORIZZ_BROWSER_USE_ALLOWED_DOMAINS"),
        "prohibited_domains": _env_list("MEMORIZZ_BROWSER_USE_PROHIBITED_DOMAINS"),
        "block_ip_addresses": _env_bool(
            "MEMORIZZ_BROWSER_USE_BLOCK_IP_ADDRESSES", True
        ),
        "use_cloud": _env_bool("MEMORIZZ_BROWSER_USE_CLOUD", False),
        "max_steps": _env_int("MEMORIZZ_BROWSER_USE_MAX_STEPS", 25),
        "task_timeout": _env_int("MEMORIZZ_BROWSER_USE_TASK_TIMEOUT", 600),
    }
    python_command = _env("MEMORIZZ_BROWSER_USE_PYTHON_COMMAND")
    if python_command:
        config["python_command"] = python_command
    model = _env("MEMORIZZ_BROWSER_USE_MODEL")
    if model:
        config["model"] = model
    cdp_url_env = _env("MEMORIZZ_BROWSER_USE_CDP_URL_ENV")
    if cdp_url_env:
        config["cdp_url_env"] = cdp_url_env
    return config


# --------------------------------------------------------------------------- #
# Agent assembly
# --------------------------------------------------------------------------- #

# Auto-registered lookup/utility tools that small local models compulsively call
# (and loop on, hitting the tool-iteration cap). Memory — conversation history
# AND knowledge base — is injected into the prompt by MemAgent._build_context, so
# dropping these for plain chat keeps recall intact while preventing tool loops.
# Code mode keeps its full tool set. Two stay because taking them breaks what the
# model is told it can do: retrieve_tool_log_entry, since long tool output is
# replaced by a pointer to it, and entity_memory_upsert, the only way to save a
# fact, without which it says "I'll remember that" and nothing is stored.
_CHAT_NOISE_TOOLS = (
    "knowledge_base_lookup",
    "entity_memory_lookup",
    "context_window_stats_tool",
    "list_summary_registry_tool",
    "expand_summary",
    "summarize_conversation",
    "list_recent_tool_logs",
)


def _slim_chat_tools(agent) -> None:
    """Remove loop-prone lookup/utility tools so plain chat stays snappy."""
    tm = getattr(agent, "tool_manager", None)
    if tm is None:
        return
    try:
        registered = set(tm.list_tools())
    except Exception:
        return
    for name in _CHAT_NOISE_TOOLS:
        if name in registered:
            try:
                tm.remove_tool(name)
            except Exception:
                pass


# What a launch changes on a loaded agent for the session. The CLI's own
# assistant saves these; any other agent keeps what it was given.
_SESSION_ONLY_FIELDS = (
    "browser_control",
    "internet_access_config",
    "internet_access_provider",
    "self_aware",
    "self_aware_config",
    "tools",
)
_MODEL_FIELDS = ("context_window_source", "context_window_tokens", "llm_config")


def _has_cli_instruction(agent) -> bool:
    opening = cfg.MEMORY_ASSISTANT_INSTRUCTION.splitlines()[0]
    return str(getattr(agent, "instruction", None) or "").startswith(opening)


def _is_cli_assistant(agent) -> bool:
    """True for the assistant the CLI built for itself: nobody named it or gave
    it a prompt, so each launch brings it up to date."""
    name = getattr(agent, "name", None)
    return not (isinstance(name, str) and name.strip()) and _has_cli_instruction(agent)


def _own_llm_config(agent) -> Optional[Dict[str, Any]]:
    config = getattr(agent, "llm_config", None)
    return dict(config) if isinstance(config, dict) and config.get("provider") else None


def use_agent_model(
    agent,
    default_llm: Dict[str, Any],
    warnings: List[str],
    explicit: bool = False,
) -> Dict[str, Any]:
    """Put ``agent`` on the model this session runs on and return its config.

    An agent keeps the model it was given. The CLI's assistant follows
    ``default_llm``, re-pointed here because the saved llm_config may be stale
    or omit secrets. ``explicit`` (``--model``) borrows ``default_llm`` for the
    session, and so does an agent whose own model can't be set up here.
    """
    from ..llms.llm_factory import create_llm_provider
    from ..memagent.persistence import keep_stored_fields

    own = None if _is_cli_assistant(agent) else _own_llm_config(agent)
    if own:
        usable = getattr(agent, "model", None) is not None and not getattr(
            agent, "_llm_init_error", None
        )
        if usable and not explicit:
            return own
        if not explicit:
            warnings.append(
                f"{own.get('provider')}/{own.get('model')} is not available here; "
                f"this session uses {default_llm.get('provider')}/"
                f"{default_llm.get('model') or default_llm.get('deployment_name')}."
            )
        keep_stored_fields(agent, *_MODEL_FIELDS)
    try:
        agent.model = create_llm_provider(default_llm)
        agent.llm_config = dict(default_llm)
        agent._context_window_tokens = agent._initialize_context_window_tokens(
            None, default_llm
        )
        agent._llm_init_error = None
    except Exception as exc:
        agent._llm_init_error = f"{type(exc).__name__}: {exc}"
    return default_llm


def build_agent(
    provider: Any, llm_config: Dict[str, Any], instruction: Optional[str] = None
):
    """A new agent on the CLI's defaults; the caller saves it."""
    from ..memagent.builders.agent_builder import MemAgentBuilder

    return (
        MemAgentBuilder()
        .with_instruction(instruction or cfg.MEMORY_ASSISTANT_INSTRUCTION)
        .with_application_mode("assistant")
        .with_llm_config(llm_config)
        .with_memory_provider(provider)
        .with_max_steps(20)
        .build()
    )


def prepare_agent(
    agent,
    warnings: List[str],
    code_mode: bool = False,
    instruction: Optional[str] = None,
    fresh: bool = False,
    browser_control_enabled: Optional[bool] = None,
    adopt_bootstrap_mcp: bool = False,
) -> None:
    """Set ``agent`` up for a CLI session. A launch and ``/agent`` both come
    through here, so an agent behaves the same however it was opened."""
    from ..memagent.persistence import keep_stored_fields

    if not _is_cli_assistant(agent):
        keep_stored_fields(agent, *_SESSION_ONLY_FIELDS)

    # Keep the CLI's own instruction current — a loaded agent may carry an older
    # one. The guidance steers even small models to use memory and chain web
    # tools (search -> open_web_page) instead of guessing.
    try:
        if instruction:
            agent.instruction = instruction
        elif _has_cli_instruction(agent):
            agent.instruction = cfg.MEMORY_ASSISTANT_INSTRUCTION
    except Exception:
        pass

    # 2b. Record what each request sends, for the UI's Context tab. Not saved on
    # the agent.
    agent.capture_context_snapshots = True

    # 3. Coding tools track the requested mode deterministically.
    agent.with_self_aware(
        bool(code_mode), {"allow_writes": True} if code_mode else None
    )

    # 3b. Keep plain chat snappy on small local models by dropping the
    # auto-registered lookup/utility tools they loop on (memory is still injected
    # via context). Code mode keeps its full tool set.
    if not code_mode:
        _slim_chat_tools(agent)

    # 3b2. The person asking sits at this computer, so the agent may read
    # its drives' sizes and free space. Not saved on the agent.
    try:
        agent.with_this_computer(True)
    except Exception:
        pass

    # 3c. Internet access: attach a real provider when a key is configured
    # (Tavily/Firecrawl/Exa), else detach so the offline placeholder tools aren't
    # exposed. make_internet_provider() returns None when no key is set.
    try:
        agent.with_internet_access_provider(make_internet_provider())
    except Exception:
        pass

    # 3d. Browser automation is never inferred from an API key. The CLI flag
    # or an explicit provider environment setting is required. A persisted
    # agent configuration is otherwise left intact.
    browser_setting = _env("MEMORIZZ_BROWSER_CONTROL_PROVIDER")
    browser_changed = False
    if browser_control_enabled is False:
        agent.with_browser_control(None)
        browser_changed = True
    elif browser_control_enabled is True or browser_setting is not None:
        requested_provider = (
            "browseruse" if browser_control_enabled is True else browser_setting
        )
        if str(requested_provider or "").strip().lower() in {
            "",
            "none",
            "off",
            "disabled",
        }:
            agent.with_browser_control(None)
            browser_changed = True
        else:
            try:
                browser_config = make_browser_control_config(requested_provider)
                if browser_config:
                    agent.with_browser_control(browser_config)
                    browser_changed = True
            except Exception as exc:
                if browser_control_enabled is True:
                    raise
                warnings.append(f"Browser control could not be enabled: {exc}")

    if browser_changed and not fresh and getattr(agent, "memory_provider", None):
        try:
            agent.save()
        except Exception as exc:
            warnings.append(f"Browser-control configuration was not saved: {exc}")

    # The CLI and local UI share a secret-free per-agent MCP configuration.
    # Agent persistence remains the portable source of truth; once the shared
    # file exists it reflects explicit CLI/UI edits and is applied at startup.
    try:
        from . import mcp_config

        owner_id = str(getattr(agent, "agent_id", None) or "cli-default")
        config_owner = owner_id
        if (
            adopt_bootstrap_mcp
            and not mcp_config.has_server_config(owner_id)
            and mcp_config.has_server_config("cli-default")
        ):
            # `memorizz mcp add ...` is valid before the very first chat has
            # created an agent ID. Adopt that bootstrap configuration once the
            # persistent default agent exists.
            config_owner = "cli-default"
        if mcp_config.has_server_config(config_owner):
            if config_owner != owner_id:
                mcp_config.adopt_tool_cache(config_owner, owner_id)
            agent.with_mcp_servers(mcp_config.load_servers(config_owner))
            if config_owner != owner_id:
                mcp_config.save_servers(agent.mcp_servers, owner_id)
            if getattr(agent, "memory_provider", None) is not None:
                agent.save()
        else:
            mcp_config.save_servers(
                list(getattr(agent, "mcp_servers", None) or []), owner_id
            )
    except Exception as exc:
        warnings.append(f"MCP configuration could not be loaded: {exc}")


def build_session_agent(
    code_mode: bool = False,
    llm_config: Optional[Dict[str, Any]] = None,
    memory_provider: Optional[Any] = None,
    instruction: Optional[str] = None,
    fresh: bool = False,
    browser_control_enabled: Optional[bool] = None,
    resume: bool = True,
) -> Session:
    """Detect config and return a ready-to-run :class:`Session`.

    Reuses ONE persistent MemAgent across launches: the default agent id and the
    active memory/thread pair are stored in ``~/.memorizz/state.json``. With
    ``resume`` the exact conversation carries over between `memorizz` invocations;
    ``resume=False`` opens a new conversation in the same memory, and the saved
    one stays in place until the first message replaces it. Pass ``fresh=True``
    to ignore saved state and start a brand-new agent + memory.
    """
    from ..memagent import MemAgent

    warnings: List[str] = []
    resolved_llm = llm_config or detect_llm_config()
    provider = memory_provider or detect_memory_provider(resolved_llm, warnings)

    state = {} if fresh else cfg.load_state()
    agent = None

    # 1. Reuse the persistent default agent if one was saved.
    saved_agent_id = state.get("agent_id")
    if saved_agent_id:
        try:
            agent = MemAgent.load(saved_agent_id, memory_provider=provider)
        except Exception:
            agent = None  # not found / unreadable -> create a fresh one below

    if agent is not None:
        resolved_llm = use_agent_model(
            agent, resolved_llm, warnings, explicit=bool(llm_config)
        )
    else:
        # 2. First run (or fresh): build and persist a new default agent.
        agent = build_agent(provider, resolved_llm, instruction)
        if not fresh:
            try:
                agent.save()
            except Exception:
                pass
            if saved_agent_id:
                # The saved agent is gone, and its conversation with it.
                cfg.set_active_agent(getattr(agent, "agent_id", None))
                state = {}
            else:
                cfg.save_state({"agent_id": getattr(agent, "agent_id", None)})

    prepare_agent(
        agent,
        warnings,
        code_mode=code_mode,
        instruction=instruction,
        fresh=fresh,
        browser_control_enabled=browser_control_enabled,
        adopt_bootstrap_mcp=not saved_agent_id,
    )

    # 4. Reuse the exact rolling conversation so a relaunch resumes the same
    # memory/thread pair. Older state files only stored memory_id; migrate
    # those to the most recently active stored thread when possible.
    memory_id = None if fresh else state.get("memory_id")
    thread_id = None if fresh or not resume else state.get("thread_id")
    agent_memories = [str(m) for m in getattr(agent, "memory_ids", None) or []]
    if memory_id and agent_memories and str(memory_id) not in agent_memories:
        # Another agent's conversation, left by a switch before switches saved.
        memory_id = thread_id = None
    if resume and memory_id and not thread_id:
        try:
            from .conversations import latest_thread_id

            thread_id = latest_thread_id(
                provider,
                str(memory_id),
                user_id=None,
                agent_id=getattr(agent, "agent_id", None),
            )
        except Exception:
            thread_id = None

    if memory_id and thread_id:
        try:
            agent.resume_thread(str(memory_id), str(thread_id))
        except Exception:
            pass

    return Session(
        agent=agent,
        provider=provider,
        llm_config=resolved_llm,
        code_mode=bool(code_mode),
        memory_id=memory_id,
        thread_id=thread_id,
        warnings=warnings,
        browser_control=browser_control_enabled,
    )
