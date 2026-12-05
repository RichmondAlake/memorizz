# Copyright (c) 2024 Richmond Alake. All rights reserved.
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE file in the project root for full license information.

"""The ``memorizz`` Typer application and ``main()`` entry point.

Lazy-import discipline: only ``typer`` and the light ``cli.config`` module are
imported at module load. Everything that pulls in ``memorizz`` core (agent
factory, REPL, providers) is imported inside the command handlers so that
``memorizz --help`` / ``--version`` / ``init`` stay sub-second.
"""

import json
import os
import sys
from typing import List, Optional

import typer
from rich.markup import escape

from .._env_io import env_bool, resolve_oracle_in_database_embedding_from_env
from . import config as cfg
from .agent_commands import agents_app
from .connectors_commands import connectors_app
from .desktop_commands import desktop_app
from .eval_commands import eval_app
from .finetune_commands import finetune_app
from .harness_commands import harness_app
from .learning_commands import learning_app
from .mcp_commands import mcp_app
from .memory_commands import memory_app
from .notion_commands import notion_app
from .plugin_commands import plugin_app
from .settings_commands import config_app

app = typer.Typer(
    name="memorizz",
    help="memorizz — a local agent CLI with persistent memory.",
    no_args_is_help=False,
    add_completion=True,
    pretty_exceptions_show_locals=False,
)

app.add_typer(connectors_app, name="connectors")
app.add_typer(mcp_app, name="mcp")
app.add_typer(notion_app, name="notion")
app.add_typer(memory_app, name="memory")
app.add_typer(config_app, name="config")
app.add_typer(learning_app, name="learning")
app.add_typer(finetune_app, name="finetune")
app.add_typer(agents_app, name="agents")
app.add_typer(harness_app, name="harness")
app.add_typer(eval_app, name="eval")
app.add_typer(plugin_app, name="plugin")
app.add_typer(desktop_app, name="desktop")


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr)


def _deprecate(msg: str) -> None:
    _eprint(f"note: {msg}")


def _make_console():
    from rich.console import Console

    return Console()


def _print_version() -> None:
    # Use the package source of truth.  Distribution metadata can describe an
    # older globally installed wheel when this command is run from a checkout
    # through ``PYTHONPATH=src``.
    from .. import __version__

    print(f"memorizz {__version__}")


# --------------------------------------------------------------------------- #
# Root callback: --version and the no-subcommand REPL launch
# --------------------------------------------------------------------------- #


@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", "-V", help="Show the installed version and exit."
    ),
):
    if version:
        _print_version()
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        _launch_repl(code_mode=False)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@app.command(help="Start the interactive REPL (this is also the default).")
def chat(
    code: bool = typer.Option(
        False, "--code", help="Enable coding tools (file edits + commands)."
    ),
    provider: Optional[str] = typer.Option(
        None, "--provider", help="Force an LLM provider."
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Force a model."),
    browser_control: Optional[bool] = typer.Option(
        None,
        "--browser-control/--no-browser-control",
        help="Enable or disable the governed Browser Use tool.",
    ),
    harness: Optional[str] = typer.Option(
        None,
        "--harness",
        help="Run turns on an external harness (codex, claude-code, auto) with MemoRizz memory; session only.",
    ),
):
    _launch_repl(
        code_mode=code,
        provider=provider,
        model=model,
        browser_control=browser_control,
        harness=harness,
    )


@app.command(
    help='Run a single prompt and print the reply (e.g. memorizz run "hello").'
)
def run(
    prompt: Optional[List[str]] = typer.Argument(None),
    code: bool = typer.Option(False, "--code", help="Enable coding tools."),
    stream: bool = typer.Option(
        True,
        "--stream/--no-stream",
        help="Stream by default; --no-stream waits for the complete reply.",
    ),
    output: str = typer.Option(
        "text", "--output", help="Streaming output: text or jsonl."
    ),
    browser_control: Optional[bool] = typer.Option(
        None,
        "--browser-control/--no-browser-control",
        help="Enable or disable the governed Browser Use tool.",
    ),
    harness: Optional[str] = typer.Option(
        None,
        "--harness",
        help="Run the turn on an external harness (codex, claude-code, auto) with MemoRizz memory.",
    ),
):
    if not prompt:
        _eprint('Usage: memorizz run "<prompt>"')
        raise typer.Exit(2)
    if output not in {"text", "jsonl"} or (output != "text" and not stream):
        _eprint("--output must be text or jsonl; jsonl requires --stream")
        raise typer.Exit(2)
    if stream:
        _run_oneshot(
            " ".join(prompt),
            code_mode=code,
            browser_control=browser_control,
            stream=True,
            output=output,
            harness=harness,
        )
        return
    _run_oneshot(
        " ".join(prompt),
        code_mode=code,
        browser_control=browser_control,
        harness=harness,
    )


@app.command(
    help=(
        "Launch the local web UI (requires the optional UI dependencies). It "
        "connects at startup to the store named by --backend and its flags, "
        "else by MEMORIZZ_BACKEND and that provider's own variables."
    )
)
def ui(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    backend: Optional[str] = typer.Option(
        None,
        "--backend",
        help="Connect at startup: oracle, mongodb, filesystem or notion.",
    ),
    user: Optional[str] = typer.Option(None, "--user", help="Oracle user."),
    dsn: Optional[str] = typer.Option(
        None, "--dsn", help="Oracle DSN, such as host:1521/FREEPDB1."
    ),
    schema: Optional[str] = typer.Option(
        None, "--schema", help="Oracle schema (default: the user)."
    ),
    password_env: str = typer.Option(
        "ORACLE_PASSWORD",
        "--password-env",
        help="Variable holding the Oracle password; asked for when unset.",
    ),
    uri_env: str = typer.Option(
        "MONGODB_URI",
        "--uri-env",
        help="Variable holding the MongoDB URI; asked for when unset.",
    ),
    db: Optional[str] = typer.Option(
        None, "--db", help="MongoDB database (default: memorizz)."
    ),
    path: Optional[str] = typer.Option(
        None, "--path", help="FileSystem store folder (default: the CLI's store)."
    ),
    data_source_id: Optional[str] = typer.Option(
        None, "--data-source-id", help="Notion memory data source ID."
    ),
    read_only: bool = typer.Option(
        False,
        "--read-only",
        help="Refuse every change, as MEMORIZZ_UI_READ_ONLY=true does.",
    ),
    no_connect: bool = typer.Option(
        False,
        "--no-connect",
        help="Start on the connect page even when the environment names a store.",
    ),
    open_browser: Optional[bool] = typer.Option(
        None,
        "--open/--no-open",
        help=(
            "Open the UI in your browser once it is running (the default, "
            "except over SSH, in CI or with MEMORIZZ_UI_OPEN_BROWSER=false)."
        ),
    ),
):
    from .operations import run_local, ui_startup_from_flags

    cfg.load_layered_env()
    try:
        startup = ui_startup_from_flags(
            backend,
            user=user,
            dsn=dsn,
            schema=schema,
            password_env=password_env,
            uri_env=uri_env,
            db=db,
            path=path,
            data_source_id=data_source_id,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--backend")
    if no_connect:
        startup = None
    elif startup is None:
        startup = "env"
    ok = run_local(
        host=host,
        port=port,
        startup_connect=startup,
        read_only=read_only,
        open_browser=open_browser,
    )
    raise typer.Exit(0 if ok else 1)


@app.command(
    help="Check this install: which optional extras are installed, and how to add one."
)
def doctor(
    raw_json: bool = typer.Option(False, "--json", help="Emit JSON."),
):
    from .doctor import print_doctor

    raise typer.Exit(print_doctor(raw_json=raw_json))


@app.command("update", help="Check for a newer release and show how to upgrade.")
def update_check():
    from . import updates

    if updates._disabled():
        typer.echo("Update checks are off (MEMORIZZ_NO_UPDATE_CHECK or CI is set).")
        return
    typer.echo(
        updates.check_for_update(updates.__version__, force=True)
        or f"memorizz {updates.__version__} is the latest release."
    )


@app.command(help="Set up ~/.memorizz (API keys or the local Ollama stack).")
def init(
    local: bool = typer.Option(
        False, "--local", help="Configure the fully-local Ollama stack."
    ),
    force: bool = typer.Option(False, "--force"),
):
    _init(local=local, force=force)


@app.command(help="Print the installed MemoRizz capability report.")
def capabilities(
    pretty: bool = typer.Option(True, "--pretty/--compact"),
    raw_json: bool = typer.Option(False, "--json", help="Emit compact JSON."),
):
    """Report feature and optional-provider availability as JSON."""
    from ..capabilities import capabilities as capability_report

    print(
        json.dumps(
            capability_report(),
            indent=2 if pretty and not raw_json else None,
            sort_keys=True,
        )
    )


# --- Oracle sub-app (legacy commands preserved) ---
oracle_app = typer.Typer(help="Oracle database helpers.")
app.add_typer(oracle_app, name="oracle")


@oracle_app.command("install", help="Install the Oracle container.")
def oracle_install(image: Optional[str] = typer.Option(None, "--image", "-i")):
    from .operations import install_oracle

    raise typer.Exit(0 if install_oracle(image=image) else 1)


@oracle_app.command("setup", help="Set up the Oracle user/schema.")
def oracle_setup():
    from .operations import setup_oracle

    raise typer.Exit(0 if setup_oracle() else 1)


@oracle_app.command("setup-schema", help="Apply Oracle schema updates (no user drop).")
def oracle_setup_schema():
    from .operations import setup_oracle_schema

    raise typer.Exit(0 if setup_oracle_schema() else 1)


@oracle_app.command("teardown", help="Teardown the Oracle installation.")
def oracle_teardown(
    mode: Optional[str] = typer.Option(
        None, "--mode", help="drop-user|remove-container|full"
    ),
    force: bool = typer.Option(False, "--force"),
):
    from .operations import teardown_oracle

    raise typer.Exit(0 if teardown_oracle(mode=mode, force=force) else 1)


@oracle_app.command("preflight", help="Inspect Oracle readiness and vector policy.")
def oracle_preflight(
    provision_if_missing: bool = typer.Option(False, "--provision-if-missing"),
    index_policy: str = typer.Option("lazy", "--index-policy"),
    raw_json: bool = typer.Option(False, "--json", help="Emit compact JSON."),
):
    """Run the package-owned structured Oracle preflight report."""
    cfg.load_layered_env()
    from ..memory_provider.oracle import OracleProvider

    provider = OracleProvider.from_env(
        provision_if_missing=provision_if_missing,
        index_policy=index_policy,
    )
    try:
        report = provider.preflight()
    finally:
        provider.close()
    print(
        json.dumps(
            report,
            indent=None if raw_json else 2,
            sort_keys=True,
            default=str,
        )
    )
    raise typer.Exit(0 if report.get("ok") else 1)


# --- Automations sub-app (legacy command preserved) ---
automations_app = typer.Typer(help="Automations worker.")
app.add_typer(automations_app, name="automations")


@automations_app.command(
    "run", help="Run the always-on worker for the configured memory backend."
)
def automations_run(
    poll_interval: int = typer.Option(5, "--poll-interval"),
    lease_seconds: int = typer.Option(120, "--lease-seconds"),
    concurrency: int = typer.Option(2, "--concurrency"),
):
    from .operations import run_automations

    ok = run_automations(
        poll_interval=poll_interval,
        lease_seconds=lease_seconds,
        concurrency=concurrency,
    )
    raise typer.Exit(0 if ok else 1)


prospection_app = typer.Typer(
    help="Prospection loop: run background passes for saved agents."
)
app.add_typer(prospection_app, name="prospection")


@prospection_app.command(
    "run",
    help="Run scheduled prospection ticks for saved agents with prospection enabled.",
)
def prospection_run(
    poll_interval: int = typer.Option(30, "--poll-interval"),
    once: bool = typer.Option(False, "--once", help="Run what is due, then exit."),
    agent: Optional[List[str]] = typer.Option(
        None, "--agent", help="Only this agent ID (repeatable)."
    ),
):
    from .operations import run_prospection

    ok = run_prospection(poll_interval=poll_interval, once=once, agent_ids=agent)
    raise typer.Exit(0 if ok else 1)


proactive_app = typer.Typer(help="Alias for `memorizz prospection`.", hidden=True)
app.add_typer(proactive_app, name="proactive", hidden=True)


@proactive_app.command("run", help="Alias for `memorizz prospection run`.")
def proactive_run(
    poll_interval: int = typer.Option(30, "--poll-interval"),
    once: bool = typer.Option(False, "--once", help="Run what is due, then exit."),
    agent: Optional[List[str]] = typer.Option(
        None, "--agent", help="Only this agent ID (repeatable)."
    ),
):
    from .operations import run_prospection

    ok = run_prospection(poll_interval=poll_interval, once=once, agent_ids=agent)
    raise typer.Exit(0 if ok else 1)


# --------------------------------------------------------------------------- #
# Build / wizard helpers
# --------------------------------------------------------------------------- #


def _load_env() -> None:
    cfg.load_layered_env()


def _resolve_llm_config(provider, model):
    from . import agent_factory

    if provider:
        c = agent_factory.config_for_provider(provider)
        if model:
            c["model"] = model
        return c
    if model:
        c = agent_factory.detect_llm_config()  # may raise; caller handles
        c["model"] = model
        return c
    return None


def _build_or_wizard(
    code_mode,
    provider=None,
    model=None,
    console=None,
    browser_control=None,
    resume=True,
):
    from . import agent_factory

    console = console or _make_console()
    try:
        llm_config = _resolve_llm_config(provider, model)
        session = agent_factory.build_session_agent(
            code_mode=code_mode,
            llm_config=llm_config,
            browser_control_enabled=browser_control,
            resume=resume,
        )
        session.console = console
        return session
    except agent_factory.NeedsOllamaPull as exc:
        console.print(
            f"[yellow]Ollama is running at {exc.host} but has no models.[/yellow]"
        )
        console.print(
            f"Run:  [cyan]ollama pull {cfg.DEFAULT_OLLAMA_LLM}[/cyan]  then try again."
        )
        return _wizard(
            console, code_mode, browser_control=browser_control, resume=resume
        )
    except agent_factory.NoProviderConfigured:
        return _wizard(
            console, code_mode, browser_control=browser_control, resume=resume
        )
    except Exception as exc:
        console.print(f"[red]Could not start agent:[/red] {escape(str(exc))}")
        return None


def _wizard(console, code_mode, depth: int = 0, browser_control=None, resume=True):
    from rich.panel import Panel

    from . import agent_factory, ollama_probe

    if depth > 3:
        return None

    console.print(
        Panel(
            "No LLM provider is configured yet. Choose one:\n\n"
            "  [1] Paste an OpenAI API key\n"
            "  [2] Paste an Anthropic API key\n"
            "  [3] Use local Ollama (free, no key)\n"
            "  [q] Quit",
            title="Welcome to memorizz",
            border_style="green",
            expand=False,
        )
    )
    try:
        choice = input("Choose [1/2/3/q]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None

    from .settings_commands import secret_prompt

    def save_login(values):
        from .._env_io import env_override_warnings

        for warning in env_override_warnings(values):
            console.print("Warning: " + warning, markup=False)
        error = cfg.apply_env_updates(values)
        if error:
            console.print("Not saved: " + error, markup=False)
        else:
            console.print(f"Saved to {cfg.resolve_env_file()}", markup=False)

    if choice == "1":
        key = secret_prompt("OPENAI_API_KEY").strip()
        if key:
            save_login({"OPENAI_API_KEY": key})
    elif choice == "2":
        key = secret_prompt("ANTHROPIC_API_KEY").strip()
        if key:
            save_login({"ANTHROPIC_API_KEY": key})
    elif choice == "3":
        host = ollama_probe.resolve_host()
        if not ollama_probe.reachable(host):
            console.print(
                f"[yellow]No Ollama daemon at {host}.[/yellow] Install from "
                f"https://ollama.com, run `ollama serve`, then "
                f"`ollama pull {cfg.DEFAULT_OLLAMA_LLM}`."
            )
            return None
        save_login({"MEMORIZZ_DEFAULT_LLM_PROVIDER": "ollama"})
    else:
        return None

    try:
        session = agent_factory.build_session_agent(
            code_mode=code_mode,
            browser_control_enabled=browser_control,
            resume=resume,
        )
        session.console = console
        return session
    except agent_factory.NeedsOllamaPull:
        console.print(
            f"[yellow]Pull a model first:[/yellow] ollama pull {cfg.DEFAULT_OLLAMA_LLM}"
        )
        return None
    except agent_factory.NoProviderConfigured:
        return _wizard(
            console,
            code_mode,
            depth + 1,
            browser_control=browser_control,
            resume=resume,
        )
    except Exception as exc:
        console.print(f"[red]Could not start agent:[/red] {escape(str(exc))}")
        return None


def _apply_session_harness(session, harness, console) -> None:
    """Honour ``--harness`` exactly like ``/harness <name>`` would."""
    from . import harness_session

    try:
        result = harness_session.apply_harness(session, harness)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(1) from None
    console.print(
        f"[green]Harness →[/green] {escape(str(result['harness']))} "
        "[dim](session only; memory, traces and approvals stay in MemoRizz)[/dim]"
    )


def _launch_repl(
    code_mode=False,
    provider=None,
    model=None,
    browser_control=None,
    harness=None,
):
    _load_env()
    console = _make_console()
    # The chat opens on a new conversation; /conversations resumes an old one.
    session = _build_or_wizard(
        code_mode,
        provider,
        model,
        console,
        browser_control,
        resume=False,
    )
    if session is None:
        raise typer.Exit(1)
    if harness:
        _apply_session_harness(session, harness, console)
    from .repl import run_repl

    run_repl(session)


def _run_oneshot(
    text,
    code_mode=False,
    browser_control=None,
    *,
    stream=False,
    output="text",
    harness=None,
):
    if stream:
        from contextlib import redirect_stdout

        from rich.console import Console

        from .streaming import consume_stream

        destination = sys.stdout
        with redirect_stdout(sys.stderr):
            _load_env()
            err_console = Console(stderr=True)
            session = _build_or_wizard(
                code_mode, console=err_console, browser_control=browser_control
            )
            if session is None:
                raise typer.Exit(1)
            if harness:
                _apply_session_harness(session, harness, err_console)
            code = consume_stream(session, text, output=output, stdout=destination)
        if code:
            raise typer.Exit(code)
        return
    _load_env()
    console = _make_console()
    session = _build_or_wizard(
        code_mode,
        console=console,
        browser_control=browser_control,
    )
    if session is None:
        raise typer.Exit(1)
    if harness:
        _apply_session_harness(session, harness, console)
    from ..llms.streaming import ProviderStreamError

    try:
        result = session.agent.run(
            text,
            memory_id=session.memory_id,
            thread_id=session.thread_id,
            user_id=session.user_id,
        )
    except ProviderStreamError as exc:
        print(str(exc), file=sys.stderr)
        raise typer.Exit(1) from None
    print(result)
    outcome_labels = {
        "empty": "completed with no results",
        "degraded": "completed with limitations",
        "fallback": "completed via fallback",
        "provider_error": "provider error",
        "error": "failed",
    }
    for outcome in getattr(session.agent, "last_tool_outcomes", []) or []:
        status = str(outcome.get("status") or "success").lower()
        if status == "success":
            continue
        tool_name = str(outcome.get("tool_name") or "tool")
        console.print(
            f"[yellow]tool outcome[/yellow] {tool_name}: "
            f"{outcome_labels.get(status, status.replace('_', ' '))}"
        )
    session.sync_ids()
    try:
        cfg.save_state(
            {
                "memory_id": session.memory_id,
                "thread_id": session.thread_id,
            }
        )
        if getattr(session.agent, "memory_provider", None) is not None:
            session.agent.save()
    except Exception:
        pass


def _init(local, force):
    _load_env()
    console = _make_console()
    home = cfg.ensure_home()
    console.print(f"[green]memorizz home:[/green] {home}")
    if local:
        from .._env_io import env_override_warnings

        values = {"MEMORIZZ_DEFAULT_LLM_PROVIDER": "ollama"}
        for warning in env_override_warnings(values):
            console.print("Warning: " + warning, markup=False)
        error = cfg.apply_env_updates(values)
        if error:
            console.print("Not saved: " + error, markup=False)
            raise typer.Exit(1)
        console.print("Configured the fully-local Ollama stack. Next steps:")
        console.print("  • install Ollama: https://ollama.com")
        console.print("  • ollama serve")
        console.print(f"  • ollama pull {cfg.DEFAULT_OLLAMA_LLM}")
        console.print(f"  • ollama pull {cfg.DEFAULT_OLLAMA_EMBED_MODEL}")
    else:
        if _wizard(console, code_mode=False) is None:
            console.print(
                "Setup did not finish. Use memorizz config path to inspect the save target."
            )
            return
    console.print(f"Config file: {cfg.resolve_env_file()}", markup=False)
    console.print(
        "Next: memorizz memory configure to choose a memory provider; memorizz config set KEY to edit a setting."
    )


def _show_config():
    _load_env()
    console = _make_console()
    console.print("[bold]memorizz config[/bold]")
    console.print(f"  home:        {cfg.memorizz_home()}")
    console.print(f"  env file:    {cfg.resolve_env_file()}")
    console.print(f"  memory root: {cfg.memory_root()}")
    backend = os.environ.get("MEMORIZZ_BACKEND", "").strip().lower() or "filesystem"
    console.print(f"  memory backend: [green]{backend}[/green]")
    from .settings_commands import describe_target

    describe_target(cfg.resolve_env_file().expanduser().absolute())
    console.print(
        "Use memorizz config get KEY for effective/saved values, config set KEY [VALUE] to edit, or memorizz memory configure for guided setup."
    )
    if backend == "notion":
        console.print(
            "  Notion vector backend: "
            + os.environ.get("MEMORIZZ_NOTION_SEMANTIC_BACKEND", "filesystem"),
            markup=False,
        )

    embedding_provider = os.environ.get(
        "MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER", ""
    ).strip()
    embedding_model = os.environ.get("MEMORIZZ_DEFAULT_EMBEDDING_MODEL", "").strip()
    embedding_dimensions = os.environ.get(
        "MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS", ""
    ).strip()
    oracle_in_database = False
    oracle_mode_error = None
    if backend == "oracle":
        try:
            oracle_in_database = resolve_oracle_in_database_embedding_from_env()
        except ValueError as exc:
            oracle_mode_error = str(exc)

    if oracle_mode_error:
        console.print(f"  embedding:   [red]{escape(str(oracle_mode_error))}[/red]")
    elif oracle_in_database:
        console.print("  embedding:   [green]Oracle in-database ONNX[/green]")
    elif embedding_provider:
        embedding_summary = embedding_provider
        if embedding_model:
            embedding_summary += f" / {embedding_model}"
        if embedding_dimensions:
            embedding_summary += f" ({embedding_dimensions} dimensions)"
        console.print(f"  embedding:   [green]{embedding_summary}[/green]")
    elif backend == "oracle":
        console.print(
            "  embedding:   [yellow]external provider not configured[/yellow]"
        )
    else:
        console.print("  embedding:   [yellow]auto-detect[/yellow]")

    continual_learning = env_bool("MEMORIZZ_CONTINUAL_LEARNING")
    continual_label = "enabled" if continual_learning else "disabled"
    console.print(f"  continual learning: {continual_label}")
    try:
        from . import agent_factory

        llm = agent_factory.detect_llm_config()
        model = llm.get("model") or llm.get("deployment_name")
        console.print(f"  detected llm: [green]{llm.get('provider')}[/green] / {model}")
    except Exception as exc:
        console.print(f"  detected llm: [yellow]none[/yellow] ({type(exc).__name__})")


# --------------------------------------------------------------------------- #
# Back-compat argv shim + entry point
# --------------------------------------------------------------------------- #

_LEGACY_ORACLE = {
    "install-oracle": ["oracle", "install"],
    "setup-oracle": ["oracle", "setup"],
    "setup-oracle-schema": ["oracle", "setup-schema"],
    "teardown-oracle": ["oracle", "teardown"],
}


def _rewrite_argv(argv: List[str]) -> List[str]:
    """Map the old space-separated commands onto the new Typer tree."""
    if not argv:
        return argv
    first = argv[0]
    if first == "run" and len(argv) >= 2 and argv[1] in ("local", "automations"):
        if argv[1] == "local":
            _deprecate("`memorizz run local` is now `memorizz ui`")
            return ["ui", *argv[2:]]
        _deprecate("`memorizz run automations` is now `memorizz automations run`")
        return ["automations", "run", *argv[2:]]
    if first in _LEGACY_ORACLE:
        mapped = _LEGACY_ORACLE[first]
        _deprecate(f"`memorizz {first}` is now `memorizz {' '.join(mapped)}`")
        return [*mapped, *argv[1:]]
    return argv


def main():
    """Console-script entry point (``memorizz`` / ``python -m memorizz``)."""
    os.environ.setdefault("MEMORIZZ_LOG_LEVEL", "WARNING")
    argv = _rewrite_argv(sys.argv[1:])
    app(args=argv, prog_name="memorizz")


if __name__ == "__main__":
    main()
