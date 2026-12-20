"""The CLI's default models match the UI's, and /models offers current ones."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from memorizz.cli import agent_factory, commands
from memorizz.llms.model_catalog import DEFAULT_LLM_MODEL_BY_PROVIDER

pytestmark = pytest.mark.unit


def test_cli_defaults_are_the_ui_defaults(monkeypatch):
    monkeypatch.delenv("MEMORIZZ_DEFAULT_LLM_MODEL", raising=False)
    assert agent_factory._default_model("openai") == "gpt-6.1-sol"
    assert agent_factory._default_model("anthropic") == "claude-opus-5-5"
    for provider in ("openai", "anthropic", "azure"):
        assert (
            agent_factory._default_model(provider)
            == DEFAULT_LLM_MODEL_BY_PROVIDER[provider]
        )
    monkeypatch.setenv("MEMORIZZ_DEFAULT_LLM_MODEL", "gpt-6-luna")
    assert agent_factory._default_model("openai") == "gpt-6-luna"


def test_models_lists_the_catalog_then_newer_models_for_the_key(monkeypatch):
    monkeypatch.setattr(
        "memorizz.llms.model_lists.latest_models",
        lambda provider: ["gpt-7-preview", "gpt-6.1-sol"],
    )
    monkeypatch.setattr(
        "memorizz.llms.model_lists.available_providers", lambda: ["openai"]
    )
    out = io.StringIO()
    session = SimpleNamespace(
        console=Console(file=out, force_terminal=False, width=120),
        provider_name="openai",
        model_name="gpt-6.1-sol",
        llm_config={"provider": "openai", "model": "gpt-6.1-sol"},
    )
    commands.cmd_model(session, "")
    text = out.getvalue()
    assert "Models for openai:" in text
    listed = [line.strip("• ").strip() for line in text.splitlines() if "•" in line]
    assert listed[:3] == ["gpt-6.2-sol", "gpt-6.3-astra", "gpt-6.1-terra"]
    assert listed[-1] == "gpt-7-preview" and listed.count("gpt-6.1-sol") == 1
    assert "gpt-4o" not in listed


def test_anthropic_choices_lead_with_the_5_5_models(monkeypatch):
    monkeypatch.setattr("memorizz.llms.model_lists.latest_models", lambda provider: [])
    values = [row["value"] for row in commands._model_choices("anthropic")]
    assert values[:4] == [
        "claude-fable-5-2",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ]


def _models_session(out, provider="openai", model="gpt-6.1-sol"):
    config = {"provider": provider, "model": model}
    agent = SimpleNamespace(
        model=object(),
        llm_config=dict(config),
        _initialize_context_window_tokens=lambda *a, **k: 1000,
        _llm_init_error=None,
    )
    return SimpleNamespace(
        console=Console(file=out, force_terminal=False, width=160),
        provider_name=provider,
        model_name=model,
        llm_config=config,
        agent=agent,
    )


def test_models_also_lists_the_other_providers_ready_on_this_machine(monkeypatch):
    monkeypatch.setattr("memorizz.llms.model_lists.latest_models", lambda provider: [])
    monkeypatch.setattr(
        "memorizz.llms.model_lists.available_providers",
        lambda: ["anthropic", "openai", "ollama"],
    )
    monkeypatch.setattr(
        commands.ollama_probe,
        "list_models",
        lambda: ["qwen3.5:latest", "nomic-embed-text:latest"],
    )
    out = io.StringIO()
    commands.cmd_model(_models_session(out), "")
    text = out.getvalue()
    # The chat's own provider first, then the rest with how to switch to them.
    assert text.index("Models for openai:") < text.index("Models for anthropic")
    assert "/models anthropic:<model-name>" in text
    assert "claude-opus-5-5" in text and "claude-fable-5-2" in text
    assert "Models for ollama" in text and "qwen3.5:latest" in text
    assert "nomic-embed-text" not in text  # not a chat model
    rows = commands._switchable_models(_models_session(io.StringIO()))
    assert [row["provider"] for row in rows][0] == "openai"
    assert {"anthropic", "ollama"} <= {row["provider"] for row in rows}


def test_a_model_of_another_provider_switches_the_provider_with_it(monkeypatch):
    from memorizz.llms import llm_factory

    made = []
    monkeypatch.setattr(
        llm_factory,
        "create_llm_provider",
        lambda config: made.append(config) or object(),
    )
    out = io.StringIO()
    session = _models_session(out)
    session.llm_config["api_key"] = "sk-openai-only"
    commands.cmd_model(session, "anthropic:claude-sonnet-5-5")
    # Anthropic's own settings: the OpenAI key must not travel with the model.
    assert made == [{"provider": "anthropic", "model": "claude-sonnet-5-5"}]
    assert session.llm_config == made[0]
    assert "Model → claude-sonnet-5-5  (provider: anthropic)" in out.getvalue()

    # Naming the chat's own provider is the same as naming the model alone.
    session.provider_name = "anthropic"
    commands.cmd_model(session, "anthropic:claude-haiku-5-5")
    assert made[-1]["provider"] == "anthropic"
    assert made[-1]["model"] == "claude-haiku-5-5"
