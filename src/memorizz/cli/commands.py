# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""Slash-command registry for the interactive REPL.

A single ``COMMANDS`` table feeds both the REPL dispatcher and the
prompt_toolkit completer. Each handler has the signature
``handler(session, args: str) -> Optional[bool]`` and returns ``False`` to end
the REPL (any other value continues).
"""

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from rich.markup import escape

from . import agent_factory
from . import config as cfg
from . import conversations, ollama_probe


@dataclass
class Command:
    handler: Callable
    help: str
    usage: str = ""


def _con(session):
    """Return the session console, creating a fallback if needed."""
    if getattr(session, "console", None) is not None:
        return session.console
    from rich.console import Console

    session.console = Console()
    return session.console


# --------------------------------------------------------------------------- #
# Model / provider switching
# --------------------------------------------------------------------------- #


def _carry_api_key(existing, new_config: Dict[str, object]) -> None:
    """Copy the API key off the current provider into ``new_config`` in place.

    Saved/derived configs deliberately omit secrets; when changing only the
    model within the same provider we reuse the live key (mirrors ui/app.py).
    """
    if existing is None or "api_key" in new_config:
        return
    for attr in ("api_key", "_api_key"):
        key = getattr(existing, attr, None)
        if key:
            new_config["api_key"] = key
            return
    client = getattr(existing, "client", None)
    if client is not None:
        key = getattr(client, "api_key", None)
        if key:
            new_config["api_key"] = key


def _swap_model(session, new_config: Dict[str, object], carry_key: bool) -> None:
    from ..llms.llm_factory import create_llm_provider

    agent = session.agent
    if carry_key and new_config.get("provider") != "ollama":
        _carry_api_key(getattr(agent, "model", None), new_config)
    agent.model = create_llm_provider(new_config)
    agent.llm_config = dict(new_config)
    agent._context_window_tokens = agent._initialize_context_window_tokens(
        None, new_config
    )
    agent._llm_init_error = None
    session.llm_config = dict(new_config)


def _model_choices(provider: str) -> List[Dict[str, str]]:
    """Models to offer for a cloud provider: the built-in list (the UI's),
    then any newer ones the provider lists for this key."""
    from ..llms.model_catalog import LLM_MODEL_CATALOG
    from ..llms.model_lists import latest_models

    choices = [
        {
            "value": m["value"],
            "label": f"{m.get('label') or m['value']}  ·  {m['value']}"
            + (f"  ({m['group']})" if m.get("group") else ""),
        }
        for m in LLM_MODEL_CATALOG.get(provider, [])
    ]
    known = {m["value"] for m in choices}
    for value in latest_models(provider):
        if value not in known:
            known.add(value)
            choices.append({"value": value, "label": f"{value}  (listed for your key)"})
    return choices


def _provider_models(provider: str, current: bool) -> List[Dict[str, str]]:
    """One provider's models as picker rows. The provider the chat is on also
    gets what it lists for this key; the others, the built-in list (no call)."""
    if provider == "ollama":
        models = [str(m) for m in ollama_probe.list_models() or []]
        # An embedding model cannot hold a conversation.
        chat = [m for m in models if "embed" not in m.lower()]
        return [{"value": m, "label": m} for m in chat or models]
    if current:
        return _model_choices(provider)
    from ..llms.model_catalog import LLM_MODEL_CATALOG

    return [
        {
            "value": m["value"],
            "label": f"{m.get('label') or m['value']}  ·  {m['value']}"
            + (f"  ({m['group']})" if m.get("group") else ""),
        }
        for m in LLM_MODEL_CATALOG.get(provider, [])
    ]


def _switchable_models(session) -> List[Dict[str, str]]:
    """Every model the chat can switch to: its own provider's first, then the
    other providers ready here (a key is set, or Ollama is running)."""
    from ..llms.model_lists import available_providers

    own = session.provider_name
    providers = [own] + [name for name in available_providers() if name != own]
    rows: List[Dict[str, str]] = []
    for provider in providers:
        for model in _provider_models(provider, provider == own):
            rows.append({**model, "provider": provider})
    return rows


def cmd_model(session, args: str):
    console = _con(session)
    name = args.strip()
    if not name:
        console.print(
            f"Model: [cyan]{session.model_name}[/cyan]  (provider: {session.provider_name})"
        )
        own = session.provider_name
        rows = _switchable_models(session)
        providers = list(dict.fromkeys(row["provider"] for row in rows))
        from . import picker

        if rows and picker.picker_available(console):
            several = len(providers) > 1
            chosen = picker.pick(
                rows,
                title=(
                    "Switch model (" + ", ".join(providers) + ")"
                    if several or own != "ollama"
                    else "Switch model (installed Ollama models)"
                ),
                render=lambda m: (
                    f"{m['provider']}  ·  {m['label']}" if several else m["label"]
                ),
                search_text=lambda m: f"{m['provider']} {m['label']} {m['value']}",
                is_current=lambda m: (
                    m["provider"] == own and m["value"] == session.model_name
                ),
                verb="use",
            )
            if chosen is None or (
                chosen["provider"] == own and chosen["value"] == session.model_name
            ):
                console.print("[dim]No change.[/dim]")
                return
            cmd_model(
                session,
                chosen["value"]
                if chosen["provider"] == own
                else f"{chosen['provider']}:{chosen['value']}",
            )
            return
        for provider in providers:
            models = [row["value"] for row in rows if row["provider"] == provider]
            if provider != own:
                console.print(
                    f"Models for {provider} (switch with /models {provider}:<model-name>):"
                )
            elif provider == "ollama":
                console.print("Available Ollama models:")
            else:
                console.print(f"Models for {provider}:")
            for model in models:
                console.print(f"  • {model}")
        console.print(
            "Usage: /models <model-name>, or /models <provider>:<model-name> "
            "for another provider's"
        )
        return
    from .memory_upkeep import LLM_PROVIDERS, llm_config_for

    head, _, rest = name.partition(":")
    if head.lower() in LLM_PROVIDERS and rest.strip():
        if head.lower() != session.provider_name:
            # Another provider's model: its own settings and key, as with
            # /provider, and then the model asked for.
            new_config = llm_config_for(session, name)
            _swap_model(session, new_config, carry_key=False)
            console.print(
                f"[green]Model →[/green] {rest.strip()}  (provider: {head.lower()})"
            )
            return
        name = rest.strip()
    new_config = dict(session.llm_config)
    new_config["model"] = name
    _swap_model(session, new_config, carry_key=True)
    console.print(f"[green]Model →[/green] {name}")


def cmd_provider(session, args: str):
    console = _con(session)
    name = args.strip().lower()
    if not name:
        console.print(f"Provider: [cyan]{session.provider_name}[/cyan]")
        console.print("Available providers:")
        for prov in (
            "openai",
            "anthropic",
            "gemini",
            "ollama",
            "azure",
            "huggingface",
            "mlx",
            "openrouter",
            "liquid",
        ):
            console.print(f"  • {prov}")
        console.print("Usage: /provider <name>")
        return
    new_config = agent_factory.config_for_provider(name)
    _swap_model(session, new_config, carry_key=False)
    console.print(
        f"[green]Provider →[/green] {new_config.get('provider')} "
        f"({new_config.get('model') or new_config.get('deployment_name')})"
    )


def cmd_ollama(session, args: str):
    console = _con(session)
    parts = args.split(maxsplit=1)
    sub = parts[0].lower() if parts else "list"
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub == "host":
        if not rest:
            console.print(f"OLLAMA_HOST: [cyan]{ollama_probe.resolve_host()}[/cyan]")
            return
        os.environ["OLLAMA_HOST"] = rest
        cfg.apply_env_updates({"OLLAMA_HOST": rest})
        console.print(f"[green]OLLAMA_HOST →[/green] {rest}")
        return

    if sub == "pull":
        if not rest:
            console.print("Usage: /ollama pull <model-tag>")
            return
        console.print(f"Pulling [cyan]{rest}[/cyan] … (this can take a while)")
        ok, msg = ollama_probe.pull(rest)
        console.print(
            ("[green]" + msg + "[/green]") if ok else ("[red]" + msg + "[/red]")
        )
        return

    # default: list
    result = ollama_probe.probe()
    if not result["reachable"]:
        console.print(
            f"[red]Ollama not reachable[/red] at {escape(str(result['host']))}: {escape(str(result['error']))}"
        )
        return
    models = result["models"] or []
    if not models:
        console.print(
            f"Ollama is up at {escape(str(result['host']))} but has no models. Try /ollama pull llama3.1"
        )
        return
    console.print(f"[bold]Ollama models[/bold] ({escape(str(result['host']))}):")
    for m in models:
        console.print(f"  • {m}")


# --------------------------------------------------------------------------- #
# Internet access
# --------------------------------------------------------------------------- #


def cmd_web(session, args: str):
    console = _con(session)
    agent = session.agent
    parts = args.strip().split(maxsplit=1)
    sub = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""  # preserve URL case

    if not sub:
        try:
            name = agent.get_internet_access_provider_name()
        except Exception:
            name = None
        console.print(f"Internet access: [cyan]{name or 'off'}[/cyan]")
        console.print("Usage: /web on | off | tavily | firecrawl | exa | open <url>")
        return

    if sub in ("off", "false", "no", "0"):
        try:
            agent.with_internet_access_provider(None)
            console.print("[yellow]Internet access OFF[/yellow]")
        except Exception as exc:
            console.print(f"[red]Failed:[/red] {escape(str(exc))}")
        return

    if sub == "open":
        if not rest:
            console.print("Usage: /web open <url>")
            return
        try:
            current = agent.get_internet_access_provider_name()
        except Exception:
            current = None
        mgr = getattr(agent, "internet_access_manager", None)
        if mgr is None or not current or current == "offline":
            console.print("[yellow]Enable internet first:[/yellow] /web tavily")
            return
        try:
            page = mgr.fetch_url(url=rest)
            title = (
                page.get("title")
                if isinstance(page, dict)
                else getattr(page, "title", None)
            )
            content = (
                page.get("content")
                if isinstance(page, dict)
                else getattr(page, "content", None)
            )
            console.print(f"[bold]{title or rest}[/bold]")
            console.print(str(content or page)[:1500])
        except Exception as exc:
            console.print(f"[red]Could not open page:[/red] {escape(str(exc))}")
        return

    try:
        if sub in ("on", "true", "yes"):
            provider = agent_factory.make_internet_provider()
        else:
            from ..internet_access import create_internet_access_provider

            key = os.environ.get(f"{sub.upper()}_API_KEY")
            config = {"api_key": key} if key else {}
            if sub == "tavily":
                config["search_depth"] = "advanced"
            provider = create_internet_access_provider(sub, config)
        if provider is None or getattr(provider, "provider_name", None) == "offline":
            console.print(
                "[yellow]No internet key configured.[/yellow] Add one with "
                "/login tavily (or /login firecrawl, /login exa)."
            )
            return
        agent.with_internet_access_provider(provider)
        name = agent.get_internet_access_provider_name() or sub
        console.print(f"[green]Internet access →[/green] {name}")
    except Exception as exc:
        console.print(
            f"[red]Could not enable internet access:[/red] {escape(str(exc))}"
        )
        console.print(
            "Add a key first with /login tavily (or /login firecrawl, /login exa)."
        )


# --------------------------------------------------------------------------- #
# Browser control
# --------------------------------------------------------------------------- #


def _save_live_agent(session) -> None:
    agent = getattr(session, "agent", None)
    if agent is not None and getattr(agent, "memory_provider", None) is not None:
        agent.save()


def _save_browser_choice(session) -> None:
    """A launch's browser setting lasts for the session; /browser is meant to stay."""
    from ..memagent.persistence import release_stored_fields

    release_stored_fields(session.agent, "browser_control")
    _save_live_agent(session)


def cmd_browser(session, args: str):
    """Configure or directly invoke the governed Browser Use provider."""
    console = _con(session)
    agent = session.agent
    parts = args.strip().split(maxsplit=1)
    sub = parts[0].lower() if parts else "status"
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in {"status", "show"}:
        name = agent.get_browser_control_provider_name()
        configured = getattr(agent, "browser_control_config", None)
        error = getattr(agent, "_browser_control_init_error", None)
        console.print(f"Browser control: [cyan]{name or 'off'}[/cyan]")
        if configured:
            console.print_json(json.dumps(configured, default=str))
        if error:
            console.print(f"[yellow]Configuration error:[/yellow] {escape(str(error))}")
        console.print(
            "Usage: /browser on | off | status | run <task>  "
            "[dim](model calls still require durable approval)[/dim]"
        )
        return

    if sub in {"off", "false", "no", "0"}:
        agent.with_browser_control(None)
        _save_browser_choice(session)
        console.print("[yellow]Browser control OFF[/yellow]")
        return

    if sub == "run":
        if not rest:
            console.print("Usage: /browser run <complete browser task>")
            return
        if not agent.has_browser_control():
            console.print("[yellow]Enable browser control first:[/yellow] /browser on")
            return
        console.print("[cyan]Running approved host browser task…[/cyan]")
        result = json.loads(agent.run_browser_task(rest))
        console.print_json(json.dumps(result, ensure_ascii=False, default=str))
        return

    provider_name = "browseruse" if sub in {"on", "true", "yes", "1"} else sub
    try:
        config = agent_factory.make_browser_control_config(provider_name)
        if config is None:
            raise ValueError("Browser-control provider is disabled")
        agent.with_browser_control(config)
        _save_browser_choice(session)
        console.print(
            "[green]Browser control →[/green] "
            f"{agent.get_browser_control_provider_name()}"
        )
        console.print(
            "[dim]The browser_control tool is side-effecting and pauses for "
            "durable host approval before every model-initiated task.[/dim]"
        )
    except Exception as exc:
        console.print(
            f"[red]Could not enable browser control:[/red] {escape(str(exc))}"
        )


def cmd_desktop(session, args: str):
    """Turn computer use (the desktop tools) on or off for this agent."""
    from . import desktop_commands

    _con(session)
    desktop_commands.chat_command(session, args)


def cmd_approvals(session, args: str):
    """Operate the generic durable approval lifecycle for this agent."""
    console = _con(session)
    agent = session.agent
    parts = args.strip().split()
    sub = parts[0].lower() if parts else "pending"

    if sub in {"pending", "approved", "rejected", "expired", "consumed", "all"}:
        status = None if sub == "all" else sub
        proposals = agent.list_approval_proposals(status=status, limit=100)
        console.print_json(
            json.dumps(
                {"ok": True, "status": status or "all", "approvals": proposals},
                ensure_ascii=False,
                default=str,
            )
        )
        return

    if sub == "auto":
        # The tools answered "always" at the chat's approval question.
        from . import inline_approvals

        allowed = inline_approvals.allowed_tools(session)
        if len(parts) > 1 and parts[1].lower() == "off":
            allowed.clear()
            console.print("Every tool call that needs approval asks again.")
            return
        mine = sorted(
            tool
            for agent_id, tool in allowed
            if agent_id == str(getattr(agent, "agent_id", None) or "")
        )
        if not mine:
            console.print(
                "No tool runs without asking. Answer [bold]a[/bold] at an "
                "approval question to allow that tool for the rest of the chat."
            )
            return
        console.print("Running without asking for the rest of this chat:")
        for tool in mine:
            console.print(f"  • {escape(tool)}")
        console.print("[dim]/approvals auto off asks again.[/dim]")
        return

    if sub == "resume":
        if len(parts) not in {2, 3} or (len(parts) == 3 and parts[2] != "--no-model"):
            console.print("Usage: /approvals resume <proposal-id> [--no-model]")
            return
        result = (
            agent.resume_approval(parts[1], continue_model=False)
            if "--no-model" in parts[2:]
            else agent.resume_approval(parts[1])
        )
        try:
            payload = result.to_dict() if hasattr(result, "to_dict") else result
            console.print_json(
                payload
                if isinstance(payload, str)
                else json.dumps(payload, default=str)
            )
        except Exception:
            console.print(result)
        return

    if sub in {"approve", "reject", "cancel"}:
        if len(parts) < 3:
            console.print(
                f"Usage: /approvals {sub} <proposal-id> <approver-id> [reason]"
            )
            return
        proposal_id, approver_id = parts[1], parts[2]
        reason = " ".join(parts[3:]).strip() or None
        if sub == "approve":
            result = agent.approve(proposal_id, approver_id=approver_id, reason=reason)
        elif sub == "reject":
            result = agent.reject(proposal_id, approver_id=approver_id, reason=reason)
        else:
            result = agent.cancel_approval(
                proposal_id, approver_id=approver_id, reason=reason
            )
        console.print_json(json.dumps(result, ensure_ascii=False, default=str))
        return

    console.print(
        "Usage: /approvals [pending|approved|rejected|expired|consumed|all] "
        "| approve|reject|cancel <id> <approver-id> [reason] "
        "| resume <id> [--no-model] | auto [off]"
    )


# --------------------------------------------------------------------------- #
# Coding mode
# --------------------------------------------------------------------------- #


def cmd_code(session, args: str):
    console = _con(session)
    arg = args.strip().lower()
    turn_on = arg not in ("off", "false", "no", "0")
    session.agent.with_self_aware(turn_on, {"allow_writes": True} if turn_on else None)
    session.code_mode = turn_on
    if turn_on:
        try:
            scoped = session.agent.get_self_aware_config().get("root_paths") or [
                os.getcwd()
            ]
        except Exception:
            scoped = [os.getcwd()]
        console.print(
            "[green]Coding mode ON[/green] — file read/write + bounded commands enabled."
        )
        console.print(f"  scoped to: {', '.join(scoped)}  (deletes stay off)")
    else:
        console.print("[yellow]Coding mode OFF[/yellow]")


# --------------------------------------------------------------------------- #
# Memory / threads / agents
# --------------------------------------------------------------------------- #


def cmd_memory(session, args: str):
    console = _con(session)
    mid = args.strip()
    if not mid:
        console.print(
            f"memory_id: [cyan]{session.memory_id or '(new on first turn)'}[/cyan]"
        )
        console.print(
            f"thread_id: [cyan]{session.thread_id or '(new on first turn)'}[/cyan]"
        )
        console.print(
            "[dim]Usage: /memory <id> · /memory project \\[path] uses the folder's "
            "project memory, the one the Codex and Claude Code plugins write to[/dim]"
        )
        return
    parts = mid.split(None, 1)
    if parts[0].lower() == "project":
        from .plugin_commands import project_memory_id

        target = parts[1].strip() if len(parts) > 1 else os.getcwd()
        mid = project_memory_id(target)
        console.print(
            f"Project memory for [cyan]{os.path.abspath(os.path.expanduser(target))}"
            f"[/cyan]: {mid}  [dim](shared with the coding-agent plugins)[/dim]"
        )
    session.memory_id = mid
    session.thread_id = conversations.latest_thread_id(
        session.provider,
        mid,
        user_id=session.user_id,
        agent_id=getattr(session.agent, "agent_id", None),
    )
    if session.thread_id:
        try:
            session.agent.resume_thread(mid, session.thread_id)
        except Exception:
            pass
    else:
        try:
            session.thread_id = session.agent.start_new_thread(mid)
        except Exception:
            session.thread_id = None
    try:
        history = (
            session.agent.load_conversation_history(
                mid,
                thread_id=session.thread_id,
                user_id=session.user_id,
            )
            or []
        )
        console.print(
            f"[green]Switched to memory[/green] {mid}"
            + (
                f"  [dim](thread {session.thread_id}, {len(history)} entries)[/dim]"
                if session.thread_id
                else "  [dim](no active thread)[/dim]"
            )
        )
    except Exception as exc:
        console.print(
            f"[green]Switched to memory[/green] {mid}  (history unavailable: {escape(str(exc))})"
        )
    try:
        if session.thread_id:
            cfg.save_state({"memory_id": mid, "thread_id": session.thread_id})
        else:
            cfg.save_state({"memory_id": mid})
            cfg.clear_state(["thread_id"])
    except Exception:
        pass


def _thread_messages(session, memory_id: str, thread_id: str) -> List[dict]:
    return conversations.thread_messages(
        session.provider,
        memory_id,
        thread_id,
        user_id=session.user_id,
        agent_id=getattr(session.agent, "agent_id", None),
    )


def cmd_history(session, args: str):
    """Print the current thread in full, the way its turns looked."""
    console = _con(session)
    if not session.memory_id or not session.thread_id:
        console.print("[dim]No conversation history yet.[/dim]")
        return
    try:
        messages = _thread_messages(session, session.memory_id, session.thread_id)
    except Exception as exc:
        console.print(f"[red]Could not load history:[/red] {escape(str(exc))}")
        return
    if not messages:
        console.print("[dim]No conversation history yet.[/dim]")
        return
    _print_transcript(
        session, console, messages, f"Conversation history · {len(messages)} messages"
    )


# How many of a resumed thread's messages are replayed into the terminal.
TRANSCRIPT_MESSAGES = 30


def _show_transcript(session, console, selected) -> None:
    """Replay the end of a resumed thread above the prompt."""
    try:
        messages = _thread_messages(session, selected.memory_id, selected.thread_id)
    except Exception:
        return
    if not messages:
        return
    title = "Earlier in this conversation"
    if selected.updated_at is not None:
        title += f" · {conversations.human_age(selected.updated_at)}"
    _print_transcript(session, console, messages, title, limit=TRANSCRIPT_MESSAGES)


def _print_transcript(
    session, console, messages: List[dict], title: str, limit: Optional[int] = None
) -> None:
    """Print turns the way they looked when they ran: the question after the
    prompt, the tools it used, the answer as Markdown."""
    from rich.markdown import Markdown
    from rich.rule import Rule
    from rich.text import Text

    shown = messages[-limit:] if limit else messages
    console.print(Rule(title, style="dim"))
    if len(messages) > len(shown):
        console.print(
            f"[dim]… {len(messages) - len(shown)} earlier messages · "
            f"/history prints them all[/dim]"
        )
    # The prompt's colours (ui.STYLE), without the harness: a turn may have
    # run on a different one.
    prompt = "code" if getattr(session, "code_mode", False) else "memorizz"
    for message in shown:
        if message["role"] == "user":
            console.print(
                Text.assemble(
                    (prompt, "bold #7dd3fc"), ("> ", "#9ca3af"), message["text"]
                )
            )
            continue
        if message["tools"]:
            console.print(
                Text("Tools: " + ", ".join(message["tools"]), style="dim cyan")
            )
        console.print(Markdown(message["text"]))
        console.print()
    console.print(Rule(style="dim"))


def cmd_conversations(session, args: str):
    """Search saved conversation threads and resume the selected pair."""

    console = _con(session)
    agent = session.agent
    raw_memory_ids = getattr(agent, "memory_ids", None) or []
    memory_ids = (
        [raw_memory_ids] if isinstance(raw_memory_ids, str) else list(raw_memory_ids)
    )
    if session.memory_id and session.memory_id not in memory_ids:
        memory_ids.append(session.memory_id)

    available = conversations.discover_conversations(
        session.provider,
        memory_ids,
        user_id=session.user_id,
        agent_id=getattr(agent, "agent_id", None),
    )
    if not available:
        console.print("[dim]No saved conversations yet.[/dim]")
        return

    from . import picker

    query = args.strip()
    if query == "list" or not picker.picker_available(console):
        # Like /agents list and /sessions list: a plain list, no picker.
        shown = conversations.filter_conversations(
            available, "" if query == "list" else query
        )
        console.print(f"[bold]Conversations[/bold] ({len(shown)} of {len(available)})")
        for item in shown[:30]:
            current = (item.memory_id, item.thread_id) == (
                session.memory_id,
                session.thread_id,
            )
            when = item.updated_at.strftime("%Y-%m-%d %H:%M") if item.updated_at else ""
            console.print(
                f"{'▶ ' if current else '  '}[cyan]{escape(item.title[:60])}[/cyan]  "
                f"[dim]{item.message_count} messages · {when} · "
                f"thread {escape(item.thread_id[:8])}[/dim]"
            )
        console.print(
            "[dim]Resume one with /conversations <search> in a terminal.[/dim]"
        )
        return

    selected = conversations.pick_conversation(
        available,
        current_memory_id=session.memory_id,
        current_thread_id=session.thread_id,
        initial_query=query,
    )
    if selected is None:
        console.print("[dim]Conversation selection cancelled.[/dim]")
        return

    agent.resume_thread(selected.memory_id, selected.thread_id)
    session.memory_id = selected.memory_id
    session.thread_id = selected.thread_id
    try:
        cfg.save_state(
            {
                "memory_id": selected.memory_id,
                "thread_id": selected.thread_id,
            }
        )
    except Exception:
        pass
    _show_transcript(session, console, selected)
    console.print(
        f"[green]Resumed conversation[/green] {escape(selected.title[:80])}\n"
        f"[dim]memory {escape(selected.memory_id)} · "
        f"thread {escape(selected.thread_id)} · "
        f"{selected.message_count} messages[/dim]"
    )


def cmd_consolidate(session, args: str):
    from . import memory_upkeep

    memory_upkeep.cmd_consolidate(session, args)


def cmd_refine(session, args: str):
    from . import memory_upkeep

    memory_upkeep.cmd_refine(session, args)


def cmd_timer(session, args: str):
    """Show, start or stop a countdown."""
    from . import timer_commands

    timer_commands.cmd_timer(session, args)


def cmd_persona_learning(session, args: str):
    """Let the persona grow from conversations."""
    from . import memory_upkeep

    memory_upkeep.cmd_persona_learning(session, args)


def cmd_background_model(session, args: str):
    from . import memory_upkeep

    memory_upkeep.cmd_background_model(session, args)


def cmd_forget(session, args: str):
    console = _con(session)
    target = args.strip()
    if not target:
        console.print("Usage: /forget <id>   (a stored memory or knowledge-base id)")
        return
    provider = getattr(session, "provider", None)
    if provider is None:
        console.print("[yellow]No memory provider.[/yellow]")
        return

    from ..enums.memory_type import MemoryType

    skip = {MemoryType.MEMAGENT, MemoryType.PERSONAS, MemoryType.TOOLBOX}
    deleted_from = None
    for memory_type in MemoryType:
        if memory_type in skip:
            continue
        try:
            if provider.delete_by_id(target, memory_type):
                deleted_from = memory_type.value
                break
        except Exception:
            pass

    if deleted_from:
        console.print(f"[green]Forgot[/green] {target}  [dim]({deleted_from})[/dim]")
    else:
        console.print(f"[yellow]No memory found with id[/yellow] {target}")


def cmd_agents(session, args: str):
    from . import picker

    console = _con(session)
    try:
        agents = session.provider.list_memagents() or []
    except Exception as exc:
        console.print(f"[red]Could not list agents:[/red] {escape(str(exc))}")
        return
    if not agents:
        console.print("[dim]No saved agents. /agent new makes one.[/dim]")
        return
    if args.strip() != "list" and picker.picker_available(console):
        current = getattr(session.agent, "agent_id", None)

        def _id(a):
            return str(getattr(a, "agent_id", None) or getattr(a, "id", "") or "")

        chosen = picker.pick(
            list(agents),
            title="Switch agent",
            render=lambda a: (
                f"{'★ ' if getattr(a, 'is_favorite', False) else ''}"
                f"{getattr(a, 'name', None) or '(unnamed)'}  {_id(a)[:8]}  "
                f"{getattr(a, 'application_mode', None) or ''}"
            ),
            detail=lambda a: f"agent {_id(a)}",
            search_text=lambda a: f"{getattr(a, 'name', '') or ''} {_id(a)}",
            is_current=lambda a: _id(a) == current,
            verb="load",
        )
        if chosen is None:
            console.print("[dim]No change.[/dim]")
            return
        if _id(chosen) == current:
            console.print(f"[dim]Already on[/dim] {_id(chosen)}")
            return
        cmd_agent(session, _id(chosen))
        return
    console.print(f"[bold]Saved agents[/bold] ({len(agents)}):")
    for a in agents:
        agent_id = getattr(a, "agent_id", None) or getattr(a, "id", "?")
        name = getattr(a, "name", None) or ""
        mode = getattr(a, "application_mode", None) or ""
        fav = "★ " if getattr(a, "is_favorite", False) else ""
        console.print(f"  {fav}{agent_id}  [cyan]{name}[/cyan] [dim]{mode}[/dim]")


def _switch_agent(session, agent) -> None:
    """Put ``agent`` in this session on a new conversation, set up as a launch
    sets it up, and make it the agent `memorizz` opens next."""

    from . import harness_session

    console = _con(session)
    warnings: List[str] = []
    try:
        default_llm = agent_factory.detect_llm_config()
    except (agent_factory.NoProviderConfigured, agent_factory.NeedsOllamaPull):
        default_llm = dict(session.llm_config)
    llm_config = agent_factory.use_agent_model(agent, default_llm, warnings)
    agent_factory.prepare_agent(
        agent,
        warnings,
        code_mode=session.code_mode,
        browser_control_enabled=session.browser_control,
    )
    session.llm_config = llm_config
    session.memory_id = None
    session.thread_id = None
    cfg.set_active_agent(agent.agent_id)
    try:
        harness_session.replace_agent(session, agent)
    except ValueError as exc:
        console.print(f"[yellow]Harness not kept:[/yellow] {escape(str(exc))}")
    for warning in warnings:
        console.print(f"[yellow]{escape(warning)}[/yellow]")


def _named_model(session, word: str) -> Optional[Dict[str, object]]:
    """The llm_config of a model named on a command line, or None when ``word``
    isn't one. Any provider's model counts, not just the current provider's."""
    from ..llms.model_catalog import LLM_MODEL_CATALOG
    from .memory_upkeep import LLM_PROVIDERS, llm_config_for

    if word.partition(":")[0].lower() in LLM_PROVIDERS:
        return llm_config_for(session, word)
    if any(m["value"] == word for m in _model_choices(session.provider_name)):
        return llm_config_for(session, word)
    for provider in LLM_PROVIDERS:
        if any(m["value"] == word for m in LLM_MODEL_CATALOG.get(provider, [])):
            return llm_config_for(session, f"{provider}:{word}")
    if word in (ollama_probe.list_models() or []):
        return llm_config_for(session, f"ollama:{word}")
    return None


def _parse_new_agent(session, text: str) -> tuple:
    """``[model] [prompt]`` as (llm_config or None, prompt). One unknown word
    is a mistyped model, not a prompt."""
    from .memory_upkeep import LLM_PROVIDERS

    first, *rest = text.split(maxsplit=1)
    # "ollama expert who debugs models" is a prompt; "ollama" alone is a provider.
    in_prompt = rest and first.lower() in LLM_PROVIDERS
    llm_config = None if in_prompt else _named_model(session, first)
    if llm_config is not None:
        return llm_config, rest[0] if rest else ""
    if not rest:
        raise ValueError(f"Unknown model: {first}")
    return None, text


def _ask_new_agent(session) -> Optional[tuple]:
    """Ask for the model, the prompt, then the name; None when cancelled.
    Without a terminal there is nobody to ask, so the agent gets the
    defaults."""
    from . import picker

    console = _con(session)
    if not picker.picker_available(console):
        return None, "", ""
    provider = session.provider_name
    # Every provider ready here, as /models offers: the chat's own first.
    choices = _switchable_models(session)
    providers = list(dict.fromkeys(row["provider"] for row in choices))
    llm_config = None
    if choices:
        several = len(providers) > 1
        chosen = picker.pick(
            choices,
            title="New agent: choose a model (" + ", ".join(providers) + ")",
            render=lambda m: (
                f"{m['provider']}  ·  {m['label']}" if several else m["label"]
            ),
            search_text=lambda m: f"{m['provider']} {m['label']} {m['value']}",
            is_current=lambda m: (
                m["provider"] == provider and m["value"] == session.model_name
            ),
            verb="use",
        )
        if chosen is None:
            return None
        from .memory_upkeep import llm_config_for

        llm_config = llm_config_for(
            session,
            chosen["value"]
            if chosen["provider"] == provider
            else f"{chosen['provider']}:{chosen['value']}",
        )
    try:
        prompt = input(
            "Prompt: what this agent should do (Enter for the default): "
        ).strip()
        # Asked for by itself: the name used to be cut from the prompt with
        # nothing to say so, which read as the prompt having been the name.
        usual = _agent_name_from(prompt) or _model_of(llm_config)
        name = input(
            f'Name (Enter for "{usual}"): '
            if usual
            else "Name (Enter to leave it unnamed): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return llm_config, prompt, name


def _model_of(llm_config: Optional[Dict]) -> Optional[str]:
    return (llm_config or {}).get("model") or (llm_config or {}).get("deployment_name")


def _agent_name_from(prompt: str) -> str:
    """A short name for /agents: the prompt's first sentence, less "You are a"."""
    sentence = re.split(r"[.!?\n]", prompt, maxsplit=1)[0]
    role = re.sub(r"^\s*you are\s+(an?\s+|the\s+)?", "", sentence, flags=re.IGNORECASE)
    role = " ".join(role.split())
    if len(role) <= 40:
        return role
    # Whole words: a name cut mid-word reads as a typing mistake.
    return role[:41].rsplit(" ", 1)[0][:40].rstrip()


def _new_agent(session, text: str) -> None:
    """``/agent new [model] [prompt]``: make an agent and switch to it."""

    from ..llms.llm_factory import create_llm_provider
    from . import harness_session, ui

    console = _con(session)
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    name = ""
    if text:
        try:
            llm_config, prompt = _parse_new_agent(session, text)
        except ValueError as exc:
            console.print(
                f"[yellow]{escape(str(exc))}.[/yellow] /models lists the models; "
                "a prompt needs more than one word."
            )
            return
    else:
        asked = _ask_new_agent(session)
        if asked is None:
            console.print("[dim]No new agent.[/dim]")
            return
        llm_config, prompt, name = asked
    config = llm_config or dict(session.llm_config)
    model = _model_of(llm_config)
    try:
        create_llm_provider(config)
    except Exception as exc:
        console.print(
            f"[red]Could not set up {escape(str(model or session.model_name))}:"
            f"[/red] {escape(str(exc))}"
        )
        return
    agent = agent_factory.build_agent(session.provider, config, prompt)
    # Named after the build: a name given to the builder would derive the id
    # from it, and a second agent with that name would replace the first.
    from_prompt = _agent_name_from(prompt)
    agent.name = name or from_prompt or model or None
    agent.save()
    _switch_agent(session, agent)
    # Say where a name nobody typed came from.
    named_after = (
        ""
        if name or not agent.name
        else f"named after its {'prompt' if from_prompt else 'model'} · "
    )
    console.print(
        f"[green]Created agent[/green] [bold cyan]{escape(ui.agent_label(session))}[/]  "
        f"[dim]{escape(session.provider_name)}/{escape(session.model_name)} · "
        f"{agent.agent_id[:8]} · {named_after}/name to rename[/dim]"
    )
    harness = harness_session.active_harness(session)
    if harness and model:
        console.print(
            f"[dim]Turns still run on {escape(harness)}; "
            "/harness off uses the agent's model.[/dim]"
        )


def cmd_agent(session, args: str):
    console = _con(session)
    target = args.strip()
    if not target:
        console.print(
            "Usage: /agent <agent-id>   (see /agents)\n"
            "       /agent new [model] [prompt]",
            markup=False,
        )
        return
    word, *rest = target.split(maxsplit=1)
    if word.lower() == "new":
        _new_agent(session, rest[0].strip() if rest else "")
        return
    from ..memagent import MemAgent

    _switch_agent(session, MemAgent.load(target, memory_provider=session.provider))
    console.print(f"[green]Loaded agent[/green] {target}")


# The longest agent name /name keeps; the UI's header field allows the same.
AGENT_NAME_MAX = 80


def _stored_agent(session):
    provider = getattr(session, "provider", None)
    agent_id = getattr(session.agent, "agent_id", None)
    if provider is None or not agent_id:
        return provider, None
    return provider, provider.retrieve_memagent(agent_id)


def save_agent_fields(session, **fields) -> None:
    """Write only ``fields`` to the stored agent, so nothing else the running
    agent holds (the CLI's slimmer tool set, a newer instruction) is saved."""
    provider, record = _stored_agent(session)
    if provider is None:
        return
    if record is None:
        session.agent.save()
        return
    if hasattr(record, "model_copy"):
        record = record.model_copy(update=fields)
    else:
        for key, value in fields.items():
            setattr(record, key, value)
    if hasattr(provider, "update_memagent"):
        provider.update_memagent(record)
    else:
        provider.store_memagent(record)


def _save_agent_name(session, name: str) -> None:
    save_agent_fields(session, name=name)


def refresh_agent_name(session) -> None:
    """Pick up a rename made elsewhere (the UI, another session) before a
    turn, so the status bar is current and a later save cannot undo it."""
    try:
        _, record = _stored_agent(session)
    except Exception:
        return
    name = getattr(record, "name", None)
    if isinstance(name, str) and name.strip():
        session.agent.name = name


def cmd_name(session, args: str):
    """Show or set the active agent's name; it is saved with the agent."""

    from . import ui

    console = _con(session)
    agent_id = getattr(session.agent, "agent_id", None) or "?"
    name = " ".join(args.split())[:AGENT_NAME_MAX]
    if not name:
        current = getattr(session.agent, "name", None)
        if isinstance(current, str) and current.strip():
            console.print(
                f"Agent name: [bold cyan]{escape(current)}[/]  [dim]agent {agent_id}[/dim]"
            )
        else:
            console.print(
                f"This agent has no name; it shows as "
                f"[cyan]{escape(ui.agent_label(session))}[/cyan]  "
                f"[dim]agent {agent_id}[/dim]"
            )
        console.print("[dim]Usage: /name <new name>[/dim]")
        return
    previous = getattr(session.agent, "name", None)
    session.agent.name = name
    try:
        _save_agent_name(session, name)
    except Exception as exc:
        session.agent.name = previous
        console.print(f"[red]Could not rename the agent:[/red] {escape(str(exc))}")
        return
    console.print(f"[green]Agent renamed →[/green] {escape(name)}")


def _persona_usage(console):
    console.print("[dim]Usage:[/dim]   /persona <name> [| goals | background]")
    console.print(
        "[dim]Example:[/dim] /persona Ada | tutor me in mathematics | "
        "a patient senior engineer"
    )
    console.print(
        "[dim](separate name, goals, and background with the | character)[/dim]"
    )


def cmd_connect(session, args: str):
    """Connect Notion, Gmail or Google Calendar, or sign in to one attached."""
    from . import connect

    connect.command(session, args)


def cmd_persona(session, args: str):
    console = _con(session)
    pm = getattr(session.agent, "persona_manager", None)
    text = args.strip()

    if not text:
        cur = getattr(pm, "current_persona", None) if pm else None
        if not cur:
            console.print("[dim]No persona set.[/dim]")
            _persona_usage(console)
            return
        console.print("[bold]Persona[/bold]")
        console.print(f"  name: [cyan]{getattr(cur, 'name', '?')}[/cyan]")
        console.print(f"  role: {getattr(cur, 'role', '?')}")
        goals = str(getattr(cur, "goals", "") or "").strip()
        background = str(getattr(cur, "background", "") or "").strip()
        if goals:
            console.print(f"  goals: {goals[:300]}")
        if background:
            console.print(f"  background: {background[:300]}")
        console.print()
        _persona_usage(console)
        return

    parts = [p.strip() for p in text.split("|")]
    name = parts[0]
    goals = parts[1] if len(parts) > 1 else ""
    background = parts[2] if len(parts) > 2 else ""

    from ..long_term.semantic.persona import Persona

    persona = getattr(pm, "configuration_persona", None) if pm else None
    if persona is None:
        persona = Persona(name=name, goals=goals, background=background)
        if not session.agent.set_persona(persona):
            console.print("[red]Failed to set persona.[/red]")
            return
    else:
        # A new persona would throw away its versions and what it learned.
        updates = {"name": name, "goals": goals, "background": background}
        result = pm.apply_update(
            {key: value for key, value in updates.items() if value},
            {"reason": "Set with /persona", "source_type": "manual"},
        )
        if result.get("error"):
            console.print(f"[red]{escape(str(result['error']))}[/red]")
            return
    try:
        save_agent_fields(session, persona=persona)
    except Exception as exc:
        console.print(
            "[yellow]Persona set for this session, but it could not be saved:"
            f"[/yellow] {escape(str(exc))}"
        )
        return
    console.print(f"[green]Persona set →[/green] {escape(name)}")


def cmd_persona_reset(session, args: str):
    console = _con(session)
    agent = session.agent
    pm = getattr(agent, "persona_manager", None)
    cur = getattr(pm, "current_persona", None) if pm else None
    storage_id = None
    if cur is not None:
        storage_id = getattr(cur, "_storage_id", None) or getattr(
            cur, "persona_id", None
        )

    try:
        agent.set_persona(None)
    except Exception as exc:
        console.print(f"[red]Failed to clear persona:[/red] {escape(str(exc))}")
        return

    # Best-effort: drop the saved persona doc and persist the cleared state.
    provider = getattr(session, "provider", None)
    if storage_id and provider is not None:
        try:
            from ..enums.memory_type import MemoryType

            provider.delete_by_id(storage_id, MemoryType.PERSONAS)
        except Exception:
            pass
    try:
        if provider is not None:
            agent.save()
    except Exception:
        pass

    console.print(
        "[green]Persona reset.[/green] The agent reverts to its default persona."
    )


def cmd_new(session, args: str):
    console = _con(session)
    session.thread_id = session.agent.start_new_thread(session.memory_id)
    session.memory_id = session.agent.get_current_memory_id()
    try:
        cfg.save_state(
            {
                "memory_id": session.memory_id,
                "thread_id": session.thread_id,
            }
        )
    except Exception:
        pass
    console.print("[green]Started a fresh conversation thread.[/green]")


def cmd_tools(session, args: str):
    console = _con(session)
    manager = getattr(session.agent, "tool_manager", None)
    if manager is None or not hasattr(manager, "list_tools"):
        console.print("[dim]No tool manager available.[/dim]")
        return
    try:
        tools = manager.list_tools() or []
    except Exception as exc:
        console.print(f"[red]Could not list tools:[/red] {escape(str(exc))}")
        return
    if not tools:
        console.print("[dim]No tools registered.[/dim]")
        return
    console.print(f"[bold]Tools[/bold] ({len(tools)}):")
    for t in tools:
        if isinstance(t, dict):
            name = t.get("name") or t.get("function", {}).get("name") or "?"
            desc = (
                t.get("description") or t.get("function", {}).get("description") or ""
            )
        else:
            name = getattr(t, "name", str(t))
            desc = getattr(t, "description", "")
        desc = str(desc).strip().replace("\n", " ")
        console.print(f"  • [cyan]{name}[/cyan] [dim]{desc[:80]}[/dim]")


def cmd_ingest(session, args: str):
    console = _con(session)
    target = args.strip().strip('"').strip("'")
    if not target:
        console.print("Usage: /ingest <path-to-file>")
        return
    path = Path(target).expanduser()
    if not path.exists():
        console.print(f"[red]File not found:[/red] {path}")
        return
    from ..long_term.semantic import KnowledgeBase

    kb = KnowledgeBase(memory_provider=session.provider)
    kb_id = kb.ingest_file(str(path))
    console.print(f"[green]Ingested[/green] {path.name} → knowledge_base_id {kb_id}")
    # Recall only searches the knowledge bases attached to the agent; attach
    # it (and save the agent) as the UI ingest does.
    if kb.attach_to_agent(session.agent, kb_id):
        console.print("[dim]Attached to this agent; recall can use it now.[/dim]")
    else:
        console.print(
            "[yellow]Not attached to this agent[/yellow] (the file produced no "
            "chunks, or the agent could not be saved)."
        )


# --------------------------------------------------------------------------- #
# UI / config / session
# --------------------------------------------------------------------------- #


def cmd_ui(session, args: str):
    console = _con(session)
    host, port = "127.0.0.1", 8765
    tokens = args.split()
    i = 0
    while i < len(tokens):
        if tokens[i] == "--port" and i + 1 < len(tokens):
            try:
                port = int(tokens[i + 1])
            except ValueError:
                console.print(f"[red]Invalid port:[/red] {tokens[i + 1]}")
                return
            i += 2
        elif tokens[i] == "--host" and i + 1 < len(tokens):
            host = tokens[i + 1]
            i += 2
        else:
            i += 1

    existing = getattr(session, "ui_proc", None)
    if existing is not None and existing.poll() is None:
        console.print("[yellow]UI already running.[/yellow]")
        return

    import subprocess

    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "memorizz",
                "ui",
                "--host",
                host,
                "--port",
                str(port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        console.print(f"[red]Failed to launch UI:[/red] {escape(str(exc))}")
        return
    session.ui_proc = proc
    console.print(
        f"[green]Local UI →[/green] http://{host}:{port}  (stops when you /exit)"
    )


_LOGIN_PROVIDERS = [
    ("openai", "OPENAI_API_KEY", "OpenAI — LLM + embeddings"),
    ("anthropic", "ANTHROPIC_API_KEY", "Anthropic — LLM"),
    ("gemini", "GEMINI_API_KEY", "Google Gemini — LLM"),
    ("azure", "AZURE_OPENAI_API_KEY", "Azure OpenAI"),
    ("openrouter", "OPENROUTER_API_KEY", "OpenRouter — many models, one key"),
    ("liquid", "LIQUID_API_KEY", "Liquid AI — LFM3 models and d1 decisions"),
    ("ollama", "", "Ollama Cloud — sign in for ':cloud' models (e.g. glm-5.2:cloud)"),
    ("tavily", "TAVILY_API_KEY", "Tavily — internet search"),
    ("firecrawl", "FIRECRAWL_API_KEY", "Firecrawl — internet search"),
    ("exa", "EXA_API_KEY", "Exa — internet search"),
    ("browseruse", "BROWSER_USE_API_KEY", "Browser Use — browser-control model"),
    ("voyage", "VOYAGE_API_KEY", "Voyage AI — embeddings"),
    ("notion", "NOTION_TOKEN", "Notion — memory documents and agent views"),
]


def _login_ollama(console) -> None:
    """Authenticate Ollama Cloud for ':cloud' models (e.g. glm-5.2:cloud).

    Local Ollama models need no login. Cloud models are routed by the local
    daemon using credentials from ``ollama signin`` (a device/browser flow), so
    this shells out to it rather than storing a pasted key.
    """
    import shutil
    import subprocess

    console.print(
        "[dim]Local Ollama models need no login. This runs 'ollama signin' so "
        "you can use ':cloud' models (e.g. glm-5.2:cloud).[/dim]"
    )
    if shutil.which("ollama") is None:
        console.print(
            "[yellow]The 'ollama' CLI was not found.[/yellow] Install it from "
            "https://ollama.com/download, then run [cyan]ollama signin[/cyan]."
        )
        return
    console.print("Running [cyan]ollama signin[/cyan] …")
    try:
        result = subprocess.run(["ollama", "signin"])
    except Exception as exc:  # pragma: no cover - environment dependent
        console.print(
            f"[yellow]Could not run 'ollama signin':[/yellow] {escape(str(exc))}"
        )
        return
    if result.returncode == 0:
        console.print(
            "[green]Signed in to Ollama Cloud.[/green] Try "
            "[cyan]/models glm-5.2:cloud[/cyan]."
        )
    else:
        console.print(
            "[yellow]'ollama signin' didn't complete.[/yellow] You can run it "
            "directly in another terminal."
        )


def cmd_login(session, args: str):
    console = _con(session)
    from .._env_io import env_override_warnings, validate_env_updates
    from .settings_commands import secret_prompt, setting_key

    by_name = {p[0]: p for p in _LOGIN_PROVIDERS}
    choice = args.strip().lower()

    # No provider given -> list the platforms and let the user pick.
    if not choice:
        console.print("[bold]Log in to a platform[/bold]")
        for i, (name, env_var, desc) in enumerate(_LOGIN_PROVIDERS, 1):
            status = (
                " [green]✓ set[/green]" if env_var and os.environ.get(env_var) else ""
            )
            console.print(f"  [cyan]{i}[/cyan]. {name:<10} [dim]{desc}[/dim]{status}")
        try:
            choice = input("Select a platform [number or name]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Cancelled.[/yellow]")
            return
        if not choice:
            console.print("[yellow]Cancelled.[/yellow]")
            return

    # Resolve selection: number, known name, or an arbitrary KEY name.
    selected_name = None
    if choice.isdigit():
        idx = int(choice) - 1
        if not (0 <= idx < len(_LOGIN_PROVIDERS)):
            console.print(f"[yellow]Invalid selection:[/yellow] {choice}")
            return
        selected_name = _LOGIN_PROVIDERS[idx][0]
        key_name = _LOGIN_PROVIDERS[idx][1]
    elif choice in by_name:
        selected_name = choice
        key_name = by_name[choice][1]
    else:
        key_name = choice.upper()

    # Ollama Cloud uses `ollama signin` (a device flow), not a pasted key.
    if selected_name == "ollama":
        _login_ollama(console)
        return

    try:
        key_name = setting_key(key_name)
        console.print(f"Save target: {cfg.resolve_env_file()}", markup=False)
        value = secret_prompt(f"Paste {key_name}").strip()
        validate_env_updates({key_name: value})
    except (EOFError, KeyboardInterrupt):
        console.print("\n[yellow]Cancelled.[/yellow]")
        return
    except ValueError as exc:
        console.print(str(exc), markup=False)
        return
    if not value:
        console.print("[yellow]No value entered; nothing saved.[/yellow]")
        return
    for warning in env_override_warnings({key_name: value}):
        console.print("Warning: " + warning, markup=False)
    err = cfg.apply_env_updates({key_name: value})
    if err:
        console.print(
            f"[yellow]Set for this session, but failed to persist:[/yellow] {escape(str(err))}"
        )
    else:
        console.print(f"Saved {key_name} → {cfg.resolve_env_file()}", markup=False)
    console.print(
        "Restart to reconnect existing clients with the new credential. Memory providers are not switched by /login."
    )
    if key_name == "NOTION_TOKEN":
        console.print(
            "Next: /memory-provider notion to choose a library and vector store. /login notion saves NOTION_TOKEN only."
        )

    # Internet keys take effect immediately: attach the provider to the live
    # agent so the user doesn't also have to run /web.
    if key_name in ("TAVILY_API_KEY", "FIRECRAWL_API_KEY", "EXA_API_KEY"):
        try:
            provider = agent_factory.make_internet_provider()
            if provider is not None:
                session.agent.with_internet_access_provider(provider)
                console.print(
                    "[green]Internet access enabled →[/green] "
                    f"{session.agent.get_internet_access_provider_name()}"
                )
        except Exception:
            console.print(
                "[yellow]Credential saved for this session, but enabling web failed. Check the provider configuration.[/yellow]"
            )


def cmd_config(session, args: str):
    console = _con(session)
    if args.strip():
        from .settings_commands import config_app, run_repl_command

        run_repl_command(config_app, args, "/config", console)
        return
    from dotenv import dotenv_values

    provider_type = type(session.provider).__name__ if session.provider else "(none)"

    from . import ui

    console.print("[bold]memorizz config[/bold]")
    console.print(
        f"  agent name:    {escape(ui.agent_label(session))}  [dim](/name to change)[/dim]"
    )
    console.print(f"  home:          {cfg.memorizz_home()}")
    console.print(f"  env file:      {cfg.resolve_env_file()}")
    console.print(f"  memory root:   {cfg.memory_root()}")
    console.print(f"  llm provider:  {session.provider_name}")
    console.print(f"  llm model:     {session.model_name}")
    console.print(f"  active memory store: {provider_type}")
    saved_path = cfg.resolve_env_file()
    saved = dotenv_values(saved_path, interpolate=False) if saved_path.is_file() else {}
    # Restrict labels rather than rendering arbitrary .env contents as markup.
    saved_backend = saved.get("MEMORIZZ_BACKEND")
    if saved_backend not in {"filesystem", "mongodb", "oracle", "notion"}:
        saved_backend = "not set or invalid"
    console.print(f"  saved default backend: {saved_backend}")
    console.print(f"  coding mode:   {'on' if session.code_mode else 'off'}")
    semantic_provider = getattr(session.provider, "semantic_provider", None)
    provider_config = getattr(semantic_provider or session.provider, "config", None)
    if hasattr(session.provider, "semantic_provider"):
        console.print(
            f"  active vector store: {type(semantic_provider).__name__ if semantic_provider else 'none (semantic search disabled)'}"
        )
    if getattr(provider_config, "in_database_embedding", False):
        embedding_label = "Oracle in-database ONNX"
    else:
        embedding_provider = getattr(provider_config, "embedding_provider", None)
        embedding_config = getattr(provider_config, "embedding_config", None) or {}
        embedding_label = str(embedding_provider or "not configured")
        dimensions = embedding_config.get("dimensions")
        if dimensions:
            embedding_label += f" ({dimensions} dimensions)"
    console.print(f"  embedding:      {embedding_label}")
    continual_learning = bool(
        getattr(session.agent, "continual_learning_manager", None)
    )
    console.print(
        f"  continual learning: {'enabled' if continual_learning else 'disabled'}"
    )
    try:
        net = session.agent.get_internet_access_provider_name()
    except Exception:
        net = None
    console.print(f"  internet:      {net or 'off'}")
    try:
        browser = session.agent.get_browser_control_provider_name()
    except Exception:
        browser = None
    console.print(f"  browser control: {browser or 'off'}")
    console.print(
        "Precedence: process exports > project .env > Memorizz .env. Saved defaults require restart and do not migrate memory."
    )
    console.print(
        "Use /config get KEY for effective/saved values, /config set KEY [VALUE] to edit, or /memory-provider for guided setup."
    )


def cmd_memory_provider(session, args: str):
    import typer

    from .memory_commands import configure
    from .settings_commands import run_repl_command

    # Keep REPL help accurate: /memory-provider notion, without "configure".
    memory_repl_app = typer.Typer(pretty_exceptions_show_locals=False)
    memory_repl_app.command()(configure)
    run_repl_command(memory_repl_app, args, "/memory-provider", _con(session))


_DOCS_BASE = "https://richmondalake.github.io/memorizz"
_DOCS_PAGES = {
    "": "/",
    "cli": "/getting-started/cli/",
    "ui": "/getting-started/local-ui/",
    "quickstart": "/getting-started/python-sdk-quickstart/",
    "concepts": "/getting-started/concepts/",
}


def cmd_docs(session, args: str):
    console = _con(session)
    key = args.strip().lower()
    url = _DOCS_BASE + _DOCS_PAGES.get(key, "/")

    import webbrowser

    try:
        opened = webbrowser.open(url)
    except Exception:
        opened = False

    if opened:
        console.print(f"[green]Opening docs →[/green] {url}")
    else:
        console.print(f"[bold]Docs:[/bold] {url}")
    if not key:
        console.print(
            "[dim]Jump to a page: /docs cli · /docs ui · /docs quickstart[/dim]"
        )


def cmd_cls(session, args: str):
    _con(session).clear()


def cmd_clear(session, args: str):
    """Erase the agent's stored memory after a typed confirmation."""
    console = _con(session)
    provider = getattr(session, "provider", None)
    if provider is None:
        console.print("[yellow]No memory provider; nothing to clear.[/yellow]")
        return

    console.print(
        "[red bold]This permanently erases this agent's stored memory[/red bold] "
        "— conversations, knowledge base, entities, summaries, workflows, caches "
        "and tool logs. The agent itself (persona + tools) is kept."
    )
    try:
        answer = (
            input("Type 'wipe' to confirm (anything else cancels): ").strip().lower()
        )
    except (EOFError, KeyboardInterrupt):
        console.print("\n[yellow]Cancelled.[/yellow]")
        return
    if answer != "wipe":
        console.print("[yellow]Cancelled.[/yellow]")
        return

    from ..enums.memory_type import MemoryType

    keep = {MemoryType.PERSONAS, MemoryType.TOOLBOX, MemoryType.MEMAGENT}
    cleared = 0
    for memory_type in MemoryType:
        if memory_type in keep:
            continue
        try:
            if provider.delete_all(memory_type):
                cleared += 1
        except Exception:
            pass

    try:
        session.agent.reset_thread_state()
    except Exception:
        pass
    session.memory_id = None
    session.thread_id = None
    try:
        cfg.clear_state(["memory_id", "thread_id"])
    except Exception:
        pass
    console.print(
        f"[green]Memory wiped.[/green] Cleared {cleared} memory store(s); "
        "the agent starts fresh."
    )


def cmd_exit(session, args: str):
    console = _con(session)
    agent = getattr(session, "agent", None)
    try:
        session.sync_ids()
        cfg.save_state(
            {
                "memory_id": session.memory_id,
                "thread_id": session.thread_id,
            }
        )
    except Exception:
        pass
    if agent is not None and getattr(agent, "memory_provider", None) is not None:
        try:
            agent.save()
        except Exception:
            pass
    proc = getattr(session, "ui_proc", None)
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass
    console.print("[dim]Goodbye.[/dim]")
    return False


def cmd_harnesses(session, args: str):
    """List configured harnesses and whether each is ready to run."""
    from . import harness_session, ui

    console = _con(session)
    try:
        with ui.busy(console, "Checking which harnesses are ready…"):
            rows = harness_session.list_harness_status(session)
            defaults = _harness_defaults(session, rows)
    except Exception as exc:
        console.print(f"[red]Could not list harnesses:[/red] {escape(str(exc))}")
        return
    if not rows:
        console.print(
            "[dim]No harnesses configured. See `memorizz harness doctor`.[/dim]"
        )
        return
    active = harness_session.active_harness(session)
    from . import picker

    if args.strip() != "list" and picker.picker_available(console):
        choices = list(rows) + [
            {
                "name": "delegate",
                "ready": True,
                "reason": "your model stays in charge; harness delegates do the parts",
            },
            {"name": "off", "ready": True, "reason": "native execution"},
        ]

        def _state(row):
            if row["name"] in {"delegate", "off"}:
                return row.get("reason") or ""
            if row["ready"] is True:
                return "ready"
            if row["ready"] is False:
                return f"not ready · {row.get('reason') or ''}"
            return "unknown"

        chosen = picker.pick(
            choices,
            title="Run the next turns on",
            render=lambda r: (
                f"{r['name']:<12} {(defaults.get(r['name']) or ''):<22} "
                f"{(r.get('version') or ''):<28} {_state(r)}"
            ),
            search_text=lambda r: f"{r['name']} {_state(r)}",
            is_current=lambda r: r["name"] == (active or "off"),
            verb="choose",
        )
        if chosen is None:
            console.print("[dim]No change.[/dim]")
            return
        cmd_harness(session, chosen["name"])
        return
    console.print(f"[bold]Harnesses[/bold] (active: {active or 'off'})")
    for row in rows:
        if row["ready"] is True:
            state = "[green]ready[/green]"
        elif row["ready"] is False:
            state = f"[red]not ready[/red] [dim]{row.get('reason') or ''}[/dim]"
        else:
            state = "[dim]unknown[/dim]"
        marker = "▶ " if row["name"] == active else "  "
        version = f" [dim]{row['version']}[/dim]" if row.get("version") else ""
        default = defaults.get(row["name"])
        model = f"  [dim]model {default}[/dim]" if default else ""
        console.print(f"{marker}[cyan]{row['name']}[/cyan]{version}{model}  {state}")
    console.print("Usage: /harness <name|auto|off>")


def _harness_defaults(session, rows) -> dict:
    """Each harness's default model, for the list and the picker; quiet on failure."""
    from . import harness_session

    defaults = {}
    for row in rows:
        try:
            defaults[row["name"]] = harness_session.harness_model_choices(
                session, row["name"]
            )["default"]
        except Exception:
            defaults[row["name"]] = None
    return defaults


def cmd_harness(session, args: str):
    """Route the following turns through an external harness, or back to native."""
    from . import harness_session, ui

    console = _con(session)
    parts = args.strip().split()
    name = parts[0].lower() if parts else ""
    model = parts[1] if len(parts) > 1 else None
    if name == "model":
        _harness_model(session, console, model)
        return
    if not name:
        active = harness_session.active_harness(session)
        saved = harness_session.saved_harness(session)
        if active == harness_session.DELEGATE:
            rows = harness_session.harness_delegates(session)
            console.print(
                "Harness: [cyan]delegate[/cyan] (your model stays in charge; it can "
                f"hand work to {len(rows)} harness delegate(s) and call harnesses as tools)"
            )
        elif getattr(session, "harness", None):
            console.print(
                f"Harness: [cyan]{active}[/cyan] (runtime mode, session only; "
                "memory, traces and approvals stay in MemoRizz)"
            )
            console.print(_harness_model_line(session))
        elif active:
            console.print(
                f"Harness: [cyan]{active}[/cyan] (the saved agent runs turns on it; "
                "/harness off runs this session natively)"
            )
        elif saved["mode"] == "runtime":
            console.print(
                "Harness: [dim]off for this session[/dim] (turns run natively); "
                f"the saved agent runs turns on '{saved['harness']}'."
            )
        elif saved["mode"] == "delegate":
            console.print(
                "Harness: [dim]off[/dim] (your model runs turns; the saved agent "
                "can hand work to harness delegates)"
            )
        else:
            console.print("Harness: [dim]off[/dim] (native MemAgent execution)")
        console.print(
            "Usage: /harness <name> [model] · /harness model [name] · "
            "/harness auto|delegate|off   (see /harnesses)"
        )
        return
    if name in {"off", "none", "native"}:
        result = harness_session.clear_harness(session)
        previous = result.get("previous")
        line = "[green]Harness off[/green]" + (f" (was {previous})" if previous else "")
        kept = result.get("saved_harness")
        if kept:
            console.print(line + "; turns run natively for this session.")
            agent_id = getattr(session.agent, "agent_id", None) or "<agent-id>"
            console.print(
                f"[dim]The saved agent still runs turns on {kept} in new sessions. "
                "To turn that off, leave this session and run "
                f"`memorizz agents update {agent_id} --harness-mode off`.[/dim]"
            )
        elif result.get("mode") == harness_session.DELEGATE:
            console.print(
                line + "; your model runs turns (the saved agent can still hand "
                "work to harness delegates)."
            )
        else:
            console.print(line + "; turns run natively again.")
        return
    try:
        with ui.busy(console, f"Starting {name}…"):
            result = harness_session.apply_harness(session, name, model=model)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return
    except Exception as exc:
        console.print(f"[red]Could not attach harness:[/red] {escape(str(exc))}")
        return
    if result["harness"] == harness_session.DELEGATE:
        _print_delegate_mode(console, session, result)
        return
    console.print(
        f"[green]Harness →[/green] {escape(str(result['harness']))}  "
        "[dim](this session only; /harness off to return to native execution)[/dim]"
    )
    if result["harness"] == "auto":
        console.print("[dim]MemoRizz picks a ready harness per turn.[/dim]")
    else:
        console.print(_harness_model_line(session))


_MODEL_SOURCES = {
    "chosen": "chosen for this session",
    "carried": "carried over from the chat",
    "agent": "from the agent's harness settings",
    "default": "the harness's default",
}


def _harness_model_line(session) -> str:
    from . import harness_session

    model = harness_session.harness_model_label(session)
    source = _MODEL_SOURCES.get(
        getattr(session, "harness_model_source", None) or "", ""
    )
    if not model:
        return "[dim]model: the harness's own default[/dim]"
    return f"model: [cyan]{model}[/cyan] [dim]({source}; /harness model <name> to change)[/dim]"


def _harness_model(session, console, name) -> None:
    """``/harness model [name]``: show, pick or set the active harness's model."""
    from . import harness_session, picker, ui

    active = harness_session.active_harness(session)
    if not active or active in {harness_session.DELEGATE, "auto"}:
        console.print(
            "[red]Pick a harness first:[/red] /harness <codex|claude-code|...> [model]"
        )
        return
    if name:
        try:
            result = harness_session.set_harness_model(session, name)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Model →[/green] {escape(str(result['model']))} on {escape(str(result['harness']))}"
        )
        return
    try:
        with ui.busy(console, f"Reading {active}'s models…"):
            choices = harness_session.harness_model_choices(session, active)
    except Exception as exc:
        console.print(
            f"[red]Could not read {active}'s models:[/red] {escape(str(exc))}"
        )
        return
    models = list(choices.get("models") or [])
    current = harness_session.harness_model_label(session)
    if models and picker.picker_available(console):
        chosen = picker.pick(
            models,
            title=f"Model for {active} (default {choices.get('default') or '-'})",
            render=lambda m: str(m),
            is_current=lambda m: str(m) == current,
            verb="use",
        )
        if chosen is None or str(chosen) == current:
            console.print("[dim]No change.[/dim]")
            return
        result = harness_session.set_harness_model(session, str(chosen))
        console.print(
            f"[green]Model →[/green] {escape(str(result['model']))} on {escape(str(result['harness']))}"
        )
        return
    console.print(_harness_model_line(session))
    if models:
        console.print(
            f"Models {active} can run (default {choices.get('default') or '-'}):"
        )
        for m in models:
            marker = "▶ " if str(m) == current else "  "
            console.print(f"{marker}{m}")
    else:
        console.print(
            f"[dim]{active} publishes no model list; it runs its own default.[/dim]"
        )
    console.print("Usage: /harness model <name>")


def _print_delegate_mode(console, session, result) -> None:
    console.print(
        "[green]Harness → delegate[/green]  [dim](this session only; your model "
        "plans, harnesses do the parts; /harness off to return)[/dim]"
    )
    rows = result.get("delegates") or []
    if rows:
        state = "on" if result.get("delegation_enabled") else "off"
        console.print(f"Harness delegates ({len(rows)}, delegation {state}):")
        for row in rows:
            model = f" [dim]{row['model']}[/dim]" if row.get("model") else ""
            console.print(
                f"  [cyan]{row['name']}[/cyan] ({row['harness']}){model}  {row['id']}"
            )
        if not result.get("delegation_enabled"):
            console.print(
                "  [yellow]Delegation is off for this agent[/yellow]; enable it in the "
                "agent's Delegates section for the model to fan work out."
            )
    else:
        agent_id = getattr(session.agent, "agent_id", None) or "<agent-id>"
        console.print(
            "No harness delegates yet. Create one with:\n"
            f"  [cyan]memorizz harness delegate create --harness codex "
            f"--coordinator {agent_id} --attach[/cyan]"
        )
    console.print(
        "Tools added for this session: "
        + ", ".join(f"[cyan]{name}[/cyan]" for name in result.get("tools") or [])
        + "  [dim](see /tools)[/dim]"
    )
    console.print(
        "[dim]Delegates work in a scratch folder with no web access unless the "
        "playground grants them a workspace.[/dim]"
    )


def cmd_compare(session, args: str):
    """Run one read-only task on two or more harnesses side by side."""
    from rich.text import Text

    from . import harness_session, ui

    console = _con(session)
    try:
        names, task, options = harness_session.parse_compare_args(session, args)
    except ValueError as exc:
        console.print(str(exc))
        return
    except Exception as exc:
        console.print(f"[red]Could not read the harness list:[/red] {escape(str(exc))}")
        return
    console.print(
        f"[bold]Comparing[/bold] {' vs '.join(names)} on: {task}\n"
        "[dim]Read-only, in the current folder. Ctrl-C cancels.[/dim]"
    )
    try:
        with ui.quiet_keys():
            report = harness_session.run_compare(
                session,
                names,
                task,
                on_progress=lambda line: console.print(f"[dim]{line}[/dim]"),
                # Each harness's own output, every line named, as it works.
                on_output=lambda lines: console.print(
                    Text("\n").join(lines), overflow="fold"
                ),
                **options,
            )
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return
    except Exception as exc:
        console.print(f"[red]Comparison failed:[/red] {escape(str(exc))}")
        return
    _print_compare_report(console, report)


def _print_compare_report(console, report) -> None:
    from rich.table import Table

    table = Table(title=f"Comparison {report['workflow_id']} · {report.get('status')}")
    table.add_column("Harness", style="cyan", no_wrap=True)
    table.add_column("Status")
    table.add_column("Verified")
    table.add_column("Cost", justify="right")
    table.add_column("Time", justify="right")
    table.add_column("Answer")
    for row in report.get("rows") or []:
        cost = row.get("cost_usd")
        latency = row.get("latency_ms")
        answer = " ".join(str(row.get("answer") or "").split())
        if row.get("error") and not answer:
            answer = f"error: {row['error']}"
        if len(answer) > 220:
            answer = answer[:217] + "…"
        table.add_row(
            str(row.get("harness")),
            str(row.get("status")),
            "yes" if row.get("verified") else "-",
            f"${cost:.4f}" if isinstance(cost, (int, float)) else "-",
            f"{latency / 1000:.1f}s" if isinstance(latency, (int, float)) else "-",
            escape(answer) or "-",
        )
    console.print(table)
    console.print(
        f"Saved as workflow [cyan]{report['workflow_id']}[/cyan]: "
        f"[dim]memorizz harness show-workflow {report['workflow_id']}[/dim] "
        "or the Agent Harnesses page."
    )


def cmd_sessions(session, args: str):
    """List the Codex and Claude Code sessions the MemoRizz plugins recorded."""
    from . import harness_session

    console = _con(session)
    try:
        harness, limit = harness_session.parse_sessions_args(
            args.replace("list", "", 1) if args.strip().startswith("list") else args
        )
        rows = harness_session.plugin_sessions(session, harness=harness, limit=limit)
    except ValueError as exc:
        console.print(str(exc))
        return
    except Exception as exc:
        console.print(
            f"[red]Could not read the harness ledger:[/red] {escape(str(exc))}"
        )
        return
    if not rows:
        what = f"{harness} " if harness else ""
        console.print(
            f"[dim]No {what}plugin sessions recorded yet. Install the plugin with "
            "`memorizz plugin install codex|claude-code`; each session is recorded "
            "as it runs.[/dim]"
        )
        return
    from rich.table import Table

    from . import picker

    if not args.strip().startswith("list") and picker.picker_available(console):
        chosen = picker.pick(
            rows,
            title="Coding-agent sessions (newest first)",
            render=lambda r: (
                f"{str(r['created_at'])[:16].replace('T', ' ')}  {r['harness']:<12} "
                f"{str(r['memory_id'] or '-'):<32} {r['title'] or '-'}"
            ),
            detail=lambda r: f"run {r['run_id']} · {r['turns'] or '?'} turns · {r['workspace'] or ''}",
            search_text=lambda r: f"{r['harness']} {r['memory_id']} {r['title']} {r['workspace_name']}",
            verb="open",
        )
        if chosen is None:
            console.print("[dim]Nothing opened.[/dim]")
            return
        cmd_session(session, str(chosen["run_id"])[:8])
        return
    compact = int(getattr(console, "width", 120) or 120) < 130
    table = Table(title=f"Coding-agent sessions ({len(rows)} newest)", expand=False)
    table.add_column("When", no_wrap=True)
    table.add_column("Agent", style="cyan", no_wrap=True)
    table.add_column("Project memory", overflow="fold", min_width=16)
    table.add_column("Turns", justify="right", no_wrap=True)
    if not compact:
        table.add_column("Folder", overflow="ellipsis", max_width=22)
    table.add_column(
        "Started with", overflow="ellipsis", max_width=36 if compact else 48
    )
    table.add_column("Run", no_wrap=True)
    for row in rows:
        when = str(row["created_at"])[:16].replace("T", " ")
        cells = [
            when,
            row["harness"] or "?",
            escape(str(row["memory_id"] or "-")),
            str(row["turns"] or "-"),
        ]
        if not compact:
            cells.append(escape(row["workspace_name"] or "-"))
        cells.extend([escape(row["title"] or "-"), str(row["run_id"] or "")[:8]])
        table.add_row(*cells)
    console.print(table)
    console.print(
        "[dim]Open one here with [cyan]/session <run>[/cyan] (its turns) or "
        "[cyan]/memory <project memory>[/cyan] (chat over it); in a shell, "
        "`memorizz harness show <run> --events` takes the same short run id.[/dim]"
    )


def cmd_session(session, args: str):
    """Show one recorded coding-agent session: header and its last turns."""

    from . import harness_session

    console = _con(session)
    parts = args.split()
    if not parts:
        console.print(
            "Usage: /session <run> [N]   (run ids from /sessions; N = last turns, default 20)"
        )
        return
    last = 20
    if len(parts) > 1 and parts[1].isdigit():
        last = int(parts[1])
    try:
        view = harness_session.session_turns(session, parts[0], last=last)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return
    except Exception as exc:
        console.print(f"[red]Could not read the session:[/red] {escape(str(exc))}")
        return
    console.print(
        f"[bold]{view['harness']}[/bold] session [cyan]{view['run_id'][:8]}[/cyan] · "
        f"{view['created_at']} · {view['status']} · memory "
        f"{escape(str(view['memory_id'] or '-'))} · folder {escape(view['workspace_name'] or '-')} · "
        f"{view['total_turns']} turns, {view['tool_calls']} tool calls"
    )
    if view["omitted"]:
        console.print(
            f"[dim]… {view['omitted']} earlier turn(s) omitted; /session {view['run_id'][:8]} {view['total_turns']} shows all[/dim]"
        )
    for turn in view["turns"]:
        if turn["tools_before"]:
            console.print(f"[dim]   · {turn['tools_before']} tool call(s)[/dim]")
        text = turn["text"]
        if len(text) > 400:
            text = text[:397] + "…"
        if turn["role"] == "user":
            label = "[bold green]you[/bold green]"
        elif turn["role"] == "host":
            label = "[dim]host[/dim]"
        else:
            label = f"[bold cyan]{escape(turn['role'])}[/bold cyan]"
        console.print(f"{label} [dim]{turn['at'][11:16]}[/dim]  {escape(text)}")
    if view["trailing_tools"]:
        console.print(f"[dim]   · {view['trailing_tools']} tool call(s)[/dim]")
    console.print(
        f"[dim]Chat over this memory: /memory {escape(str(view['memory_id'] or ''))} · full record: "
        f"memorizz harness show {view['run_id'][:8]} --events[/dim]"
    )


def cmd_update(session, args: str):
    """Check PyPI now and show how to upgrade; never installs anything."""

    from .. import __version__
    from . import updates

    console = _con(session)
    if updates._disabled():
        console.print(
            "[dim]Update checks are off (MEMORIZZ_NO_UPDATE_CHECK or CI is set).[/dim]"
        )
        return
    with console.status("Checking PyPI…", spinner="dots"):
        update = updates.latest_update(__version__, force=True)
    if update:
        session.update_notice = update
        console.print(
            f"[bold yellow]⬆ Update available:[/bold yellow] memorizz {__version__} → "
            f"{update['latest']}\n  Upgrade: [cyan]{escape(update['command'])}[/cyan]"
        )
        return
    session.update_notice = None
    console.print(f"[green]memorizz {__version__} is the latest release.[/green]")


def cmd_menu(session, args: str):
    """Quick actions: the hotkeys and the commands people reach for most."""
    from rich.table import Table

    from . import harness_session, ui

    console = _con(session)
    from . import picker

    actions = [
        ("/agents", "switch agent", "←"),
        ("/agent new", "make a new agent", ""),
        ("/name", "rename this agent", ""),
        ("/connect", "connect Notion, Gmail or Calendar", ""),
        ("/harnesses", "run turns on a harness", "→"),
        ("/sessions", "what Codex and Claude Code did (plugin sessions)", ""),
        ("/memory project", "chat over this folder's project memory", ""),
        ("/models", "show or switch the model", ""),
        ("/conversations", "resume a saved conversation", ""),
        ("/update", "check for a newer release", ""),
        ("/help", "every command", ""),
    ]
    if args.strip() != "list" and picker.picker_available(console):
        chosen = picker.pick(
            actions,
            title="Quick actions",
            render=lambda a: [
                (f"fg:{ui.command_colour(a[0])} bold", f"{a[0]:<18} "),
                ("", a[1]),
                ("class:meta", f"   ({a[2]} on an empty line)" if a[2] else ""),
            ],
            search_text=lambda a: f"{a[0]} {a[1]}",
            verb="run",
        )
        if chosen is None:
            return
        dispatch(chosen[0], session)
        return
    table = Table(title="Quick actions", show_header=False, box=None, padding=(0, 2))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column()
    rows = [(key, command, what) for key, command, what in ui.HOTKEYS]
    rows.append(("Tab", "/…", "complete a command"))
    rows += [
        ("", "/agent new [model] [prompt]", "make a new agent"),
        ("", "/sessions", "what Codex and Claude Code did (plugin sessions)"),
        ("", "/memory project", "chat over this folder's project memory"),
        ("", "/models", "show or switch the model"),
        ("", "/harness <name|auto|delegate|off>", "route turns through a harness"),
        ("", "/compare <a> <b> <task>", "one task on several harnesses"),
        ("", "/conversations", "resume a saved conversation"),
        ("", "/update", "check for a newer release"),
        ("", "/help", "every command"),
    ]
    for key, command, what in rows:
        colour = "bold" if command == "/…" else ui.command_colour(command)
        table.add_row(
            f"[bold {colour}]{key}[/]" if key else "",
            f"[{colour}]{escape(command)}[/]",
            what,
        )
    console.print(table)
    harness = harness_session.active_harness(session) or "off"
    colour = ui.provider_colour(session.provider_name)
    console.print(
        f"[dim]now:[/dim] [{colour}]{session.provider_name}/{session.model_name}[/] "
        f"[dim]· memory {ui.memory_label(session)} · harness {harness}[/dim]",
        highlight=False,
    )


def cmd_help(session, args: str):
    from . import ui

    console = _con(session)
    console.print("[bold]Slash commands[/bold]")
    for name in sorted(COMMANDS):
        cmd = COMMANDS[name]
        usage = cmd.usage or f"/{name}"
        colour = ui.command_colour(name)
        console.print(f"  [{colour}]{escape(usage.ljust(26))}[/] {cmd.help}")
    console.print(
        "\nType plain text to chat. Ctrl-C / Ctrl-D / /exit quits; "
        "Ctrl-C during a reply aborts just that reply."
    )


def _automation_print_jobs(console, jobs):
    for j in jobs:
        state = "on" if getattr(j, "enabled", False) else "off"
        console.print(
            f"  [cyan]{j.job_id}[/cyan]  {j.name}  "
            f"[dim]({j.schedule_type}, {state}, next {j.next_run_at})[/dim]"
        )


def _automation_run_job(console, store, agent, job):
    from ..automation.runner import run_job_once
    from ..automation.schedule import utcnow

    now = utcnow()
    worker_id = f"cli-run-now:{os.getpid()}"
    console.print(f"[cyan]Running automation[/cyan] '{job.name}' …")
    run = None
    try:
        run = store.start_run(job, now, worker_id)
        result = run_job_once(
            job,
            run_id=run.run_id,
            scheduled_for_utc=now,
            memory_provider=agent.memory_provider,
            store=store,
        )
        store.finish_run(
            run.run_id,
            status="succeeded",
            error=None,
            result_summary=None,
            result_payload=result if isinstance(result, dict) else {},
            attempt=1,
        )
        resp = result.get("response") if isinstance(result, dict) else None
        console.print(resp or "[dim](automation produced no text output)[/dim]")
        ds = result.get("delivery_summary") if isinstance(result, dict) else None
        if ds:
            console.print(
                f"[dim]deliveries: {ds.get('sent', 0)} sent / "
                f"{ds.get('failed', 0)} failed[/dim]"
            )
    except Exception as exc:
        console.print(f"[red]Automation failed:[/red] {escape(str(exc))}")
        if run is not None:
            try:
                store.finish_run(
                    run.run_id,
                    status="failed",
                    error=str(exc),
                    result_summary=None,
                    result_payload={},
                    attempt=1,
                )
            except Exception:
                pass


def cmd_automation(session, args: str):
    """List or run an automation attached to the current agent.

    Automations are scheduled ``agent.run(query)`` jobs persisted by the
    configured filesystem, MongoDB, or Oracle provider.
    """
    console = _con(session)
    agent = session.agent

    from ..automation.store.factory import get_automation_store

    store = get_automation_store(getattr(agent, "memory_provider", None))
    if store is None:
        console.print(
            "[yellow]This agent's memory provider does not support automations.[/yellow]"
        )
        console.print(
            "Use the filesystem, MongoDB, or Oracle provider, then create "
            "automations via the web UI or SDK."
        )
        return

    agent_id = getattr(agent, "agent_id", None)
    parts = args.strip().split(maxsplit=1)
    sub = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    try:
        jobs = store.list_jobs(agent_id=agent_id, enabled=None)
    except Exception as exc:
        console.print(f"[red]Could not read automations:[/red] {escape(str(exc))}")
        return

    if sub == "run":
        if rest:
            job = store.get_job(rest)
            if job is None or job.agent_id != agent_id:
                console.print(f"[red]No automation '{rest}' on this agent.[/red]")
                return
        elif len(jobs) == 1:
            job = jobs[0]
        elif not jobs:
            console.print("[dim]No automations attached to this agent.[/dim]")
            return
        else:
            console.print("Multiple automations — specify one: /automation run <id>")
            _automation_print_jobs(console, jobs)
            return
        _automation_run_job(console, store, agent, job)
        return

    if not jobs:
        console.print("[dim]No automations attached to this agent.[/dim]")
        console.print(
            "Create one via the web UI (Automations) or the SDK, then: "
            "/automation run <id>"
        )
        return
    console.print(f"[bold]Automations for this agent[/bold] ({len(jobs)}):")
    _automation_print_jobs(console, jobs)
    console.print("Run one now:  [cyan]/automation run <id>[/cyan]")


# --------------------------------------------------------------------------- #
# Registry + dispatch
# --------------------------------------------------------------------------- #

COMMANDS: Dict[str, Command] = {
    "help": Command(cmd_help, "Show this help.", "/help"),
    "models": Command(
        cmd_model,
        "Show the current model, list installed Ollama models, or switch models.",
        "/models [name]",
    ),
    "provider": Command(cmd_provider, "Switch the LLM provider.", "/provider [name]"),
    "ollama": Command(
        cmd_ollama,
        "List/pull Ollama models or set host.",
        "/ollama [list|pull <t>|host <u>]",
    ),
    "web": Command(
        cmd_web,
        "Enable/disable internet access; open a URL.",
        "/web [on|off|tavily|firecrawl|exa|open <url>]",
    ),
    "browser": Command(
        cmd_browser,
        "Configure or run governed browser control.",
        "/browser [on|off|status|run <task>]",
    ),
    "desktop": Command(
        cmd_desktop,
        "Computer use: let the agent open, read and operate apps on this Mac.",
        "/desktop [on|off|status|doctor]",
    ),
    "approvals": Command(
        cmd_approvals,
        "List, decide, or resume durable tool approvals.",
        "/approvals [pending|approve|reject|cancel|resume|auto]",
    ),
    "code": Command(
        cmd_code, "Toggle coding tools (file edits + commands).", "/code [on|off]"
    ),
    "memory": Command(
        cmd_memory,
        "Show or switch the active memory id; project = this folder's plugin memory.",
        "/memory [id|project [path]]",
    ),
    "memory-provider": Command(
        cmd_memory_provider,
        "Set up a memory backend for the next launch (does not migrate memory).",
        "/memory-provider [filesystem|mongodb|oracle|notion] [--project]",
    ),
    "history": Command(
        cmd_history, "Print the current conversation in full.", "/history"
    ),
    "conversations": Command(
        cmd_conversations,
        "Search and resume a saved conversation thread.",
        "/conversations [search]",
    ),
    "forget": Command(
        cmd_forget, "Delete a single stored memory by id.", "/forget <id>"
    ),
    "consolidate": Command(
        cmd_consolidate,
        "Tidy this memory: merge duplicates, retire stale facts, add missed ones.",
        "/consolidate [kb] · /consolidate undo <plan id>",
    ),
    "refine": Command(
        cmd_refine,
        "Run memory upkeep once, in order: entities, facts, skills, persona, retention.",
        "/refine [dry] · /refine runs · /refine on|off",
    ),
    "background-model": Command(
        cmd_background_model,
        "Show or set the model summaries and /consolidate run on.",
        "/background-model [model|provider:model|off]",
    ),
    "agents": Command(cmd_agents, "Switch to a saved agent.", "/agents"),
    "agent": Command(
        cmd_agent,
        "Load a saved agent by id, or make a new one.",
        "/agent <id> · /agent new [model] [prompt]",
    ),
    "name": Command(cmd_name, "Show or change the agent's name.", "/name [new name]"),
    "connect": Command(
        cmd_connect,
        "Connect Notion, Gmail or Google Calendar; sign in in the browser.",
        "/connect [notion|gmail|google-calendar|server]",
    ),
    "automation": Command(
        cmd_automation,
        "List/run an automation attached to this agent.",
        "/automation [run <id>]",
    ),
    "new": Command(cmd_new, "Start a fresh conversation thread.", "/new"),
    "tools": Command(cmd_tools, "List the agent's tools.", "/tools"),
    "ingest": Command(
        cmd_ingest, "Ingest a file into the knowledge base.", "/ingest <file>"
    ),
    "ui": Command(cmd_ui, "Launch the local web UI.", "/ui [--port N]"),
    "login": Command(
        cmd_login,
        "Log in / save an API key (lists platforms if none given).",
        "/login [provider|ENV_VARIABLE]",
    ),
    "config": Command(
        cmd_config,
        "Inspect or save defaults; credentials use hidden input.",
        "/config [get|set|path|keys]",
    ),
    "docs": Command(
        cmd_docs, "Open the documentation in your browser.", "/docs [cli|ui]"
    ),
    "persona": Command(
        cmd_persona,
        "Show or set the agent's persona.",
        "/persona [name | goals | background]",
    ),
    "timer": Command(
        cmd_timer,
        "Start a countdown in the status bar, or list and cancel them.",
        "/timer [length [label]] · /timer cancel [id]",
    ),
    "persona-learning": Command(
        cmd_persona_learning,
        "Let the persona grow from conversations, on the background model.",
        "/persona-learning [on [review]|off|now|approve|dismiss|undo [version]]",
    ),
    "persona-reset": Command(
        cmd_persona_reset,
        "Clear the agent's persona (revert to default).",
        "/persona-reset",
    ),
    "clear": Command(
        cmd_clear,
        "Erase the agent's stored memory (asks to confirm).",
        "/clear",
    ),
    "menu": Command(
        cmd_menu, "Quick actions: hotkeys and the most used commands.", "/menu"
    ),
    "update": Command(
        cmd_update, "Check for a newer release and show the upgrade command.", "/update"
    ),
    "session": Command(
        cmd_session,
        "Show one recorded Codex or Claude Code session: header and last turns.",
        "/session <run> [N]",
    ),
    "sessions": Command(
        cmd_sessions,
        "List the Codex and Claude Code sessions the MemoRizz plugins recorded.",
        "/sessions [codex|claude-code] [N]",
    ),
    "harnesses": Command(
        cmd_harnesses,
        "List external harnesses (Codex, Claude Code, ...) and readiness.",
        "/harnesses",
    ),
    "harness": Command(
        cmd_harness,
        "Run the next turns on a harness with MemoRizz memory (optionally on a "
        "model); delegate keeps your model in charge; off returns to native.",
        "/harness <name [model]|model [name]|auto|delegate|off>",
    ),
    "compare": Command(
        cmd_compare,
        "Run one read-only task on two or more harnesses side by side.",
        "/compare <harness> <harness> <task>",
    ),
    "cls": Command(cmd_cls, "Clear the terminal screen.", "/cls"),
    "exit": Command(cmd_exit, "Save and quit.", "/exit"),
}

ALIASES: Dict[str, str] = {
    "rename": "name",
    "mcp": "connect",
    "computer-use": "desktop",
    "computer": "desktop",
    # Unambiguous before /name was introduced.
    "n": "new",
    # These were unambiguous before /memory-provider was introduced.
    "mem": "memory",
    "memo": "memory",
    "memor": "memory",
    "quit": "exit",
    "q": "exit",
    "h": "help",
    "?": "help",
    "model": "models",
    "conversation": "conversations",
    "converstations": "conversations",
    "convos": "conversations",
    "threads": "conversations",
}


def command_completions() -> List[str]:
    """Return ``/name`` strings for the prompt_toolkit completer."""
    from .settings_commands import PUBLIC_SETTINGS

    return (
        [f"/{name}" for name in sorted(COMMANDS)]
        + ["/agent new"]
        + [f"/config {verb}" for verb in ("get", "set", "path", "keys")]
        + [
            f"/config {verb} {key}"
            for verb in ("get", "set")
            for key in sorted(
                PUBLIC_SETTINGS
                | {"NOTION_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
            )
        ]
        + [f"/login {name}" for name, _, _ in _LOGIN_PROVIDERS]
        + [
            f"/memory-provider {name}"
            for name in ("filesystem", "mongodb", "oracle", "notion")
        ]
    )


def dispatch(line: str, session) -> bool:
    """Dispatch a ``/command`` line. Returns False to end the REPL."""
    console = _con(session)
    body = line[1:] if line.startswith("/") else line
    parts = body.split(maxsplit=1)
    name = parts[0].lower() if parts else ""
    args = parts[1] if len(parts) > 1 else ""
    name = ALIASES.get(name, name)

    cmd = COMMANDS.get(name)
    if cmd is None:
        # Resolve unambiguous abbreviations: /lo -> /login, /mo -> /models.
        matches = sorted(n for n in COMMANDS if n.startswith(name))
        if len(matches) == 1:
            name = matches[0]
            cmd = COMMANDS[name]
        elif len(matches) > 1:
            console.print(
                f"[yellow]Ambiguous command:[/yellow] /{name} → "
                + ", ".join("/" + m for m in matches)
            )
            return True
        else:
            console.print(f"[yellow]Unknown command:[/yellow] /{name}  (try /help)")
            return True
    try:
        result = cmd.handler(session, args)
    except Exception as exc:
        console.print(f"[red]/{name} failed:[/red] {escape(str(exc))}")
        return True
    return result is not False
