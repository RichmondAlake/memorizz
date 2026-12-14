"""Liquid AI as a model provider: the key, the request, the reasoning LFM3
writes before an answer, where the console and CLI offer it, its hosted
decision models and LFM3 as a base model to fine-tune."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from memorizz import Liquid
from memorizz import decision_models as dm
from memorizz.decision_models import Decider, DecisionModelConfig
from memorizz.finetune import bases
from memorizz.llms import model_lists
from memorizz.llms.liquid import MIN_OUTPUT_TOKENS
from memorizz.llms.llm_factory import create_llm_provider
from memorizz.llms.model_catalog import (
    DEFAULT_LLM_MODEL_BY_PROVIDER,
    LFM3_ELSEWHERE,
    LIQUID_MODELS,
    LLM_MODEL_CATALOG,
)
from memorizz.llms.thinking import ThinkingSplitter, split_thinking, without_thinking
from memorizz.observability.pricing import DEFAULT_PRICING

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("LIQUID_API_KEY", "liquid_test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    model_lists.clear_cache()
    yield
    model_lists.clear_cache()


def _answer(text="hello", tool_calls=None):
    message = SimpleNamespace(content=text, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
        model="lfm3-1.7b",
    )


def _chunk(content=None, finish=None, reasoning=None):
    delta = SimpleNamespace(
        content=content, tool_calls=None, refusal=None, reasoning=reasoning
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=None)


# -- the provider ---------------------------------------------------------------


def test_the_factory_builds_liquid_on_its_own_endpoint_with_its_own_key():
    model = create_llm_provider(
        {"provider": "liquid", "model": "lfm3-1.7b", "temperature": 0.1}
    )

    assert isinstance(model, Liquid)
    assert str(model.client.base_url).startswith("https://api.liquid.ai/openai/v1")
    assert model.client.api_key == "liquid_test-key"
    assert model.api_mode == "chat_completions"
    assert model.get_context_window_tokens() == 262_144
    # What is saved holds the provider and the model, never the key.
    saved = model.get_config()
    assert saved["provider"] == "liquid" and saved["model"] == "lfm3-1.7b"
    assert "api_key" not in saved and "base_url" not in saved
    assert isinstance(create_llm_provider(saved), Liquid)
    # No model means LFM3; another model keeps its own context window.
    assert create_llm_provider({"provider": "liquid"}).model == "lfm3-1.7b"
    assert Liquid("lfm3-vl-2b").get_context_window_tokens() == 128_000
    assert Liquid("a-model-liquid-adds-later").get_context_window_tokens() == 128_000


def test_the_key_is_liquids_own_and_never_openais(monkeypatch):
    monkeypatch.delenv("LIQUID_API_KEY")
    with pytest.raises(ValueError, match="LIQUID_API_KEY"):
        Liquid()
    assert Liquid(api_key="given").client.api_key == "given"


def test_liquids_sampling_options_ride_in_the_request_body():
    model = Liquid(top_k=50, repetition_penalty=1.1, temperature=0.1)
    model.client = MagicMock()
    model.client.chat.completions.create.return_value = _answer()

    assert model.generate([{"role": "user", "content": "hi"}]) == "hello"

    sent = model.client.chat.completions.create.call_args.kwargs
    assert sent["model"] == "lfm3-1.7b" and sent["temperature"] == 0.1
    # top_k and repetition_penalty are not OpenAI parameters.
    assert sent["extra_body"] == {"top_k": 50, "repetition_penalty": 1.1}
    saved = model.get_config()
    assert saved["top_k"] == 50 and saved["repetition_penalty"] == 1.1
    again = create_llm_provider(saved)
    assert again.top_k == 50 and again.repetition_penalty == 1.1


def test_an_output_limit_leaves_room_for_the_reasoning():
    # LFM3 reasons before every answer; a small limit would end mid-thought.
    assert Liquid(max_tokens=256)._request_options["max_tokens"] == MIN_OUTPUT_TOKENS
    assert Liquid(max_tokens=8000)._request_options["max_tokens"] == 8000
    saved = Liquid(additional_config={"max_tokens": 100})
    assert saved._request_options["max_tokens"] == MIN_OUTPUT_TOKENS
    assert "max_tokens" not in Liquid()._request_options


def test_reasoning_written_inline_is_kept_out_of_the_answer():
    model = Liquid()
    model.client = MagicMock()
    model.client.chat.completions.create.return_value = _answer(
        "<think>\n17 * 20 is 340, plus 51.\n</think>\n\n391"
    )
    assert model.generate([{"role": "user", "content": "17 * 23?"}]) == "391"

    # Beside a tool call too: that text is written into the history.
    call = SimpleNamespace(
        id="c1", function=SimpleNamespace(name="lookup", arguments="{}")
    )
    model.client.chat.completions.create.return_value = _answer(
        "<think>I should look it up.</think>", tool_calls=[call]
    )
    reply = model.generate([{"role": "user", "content": "look it up"}], tools=[{}])
    assert reply.choices[0].message.content is None
    assert reply.choices[0].message.tool_calls == [call]


def test_a_streamed_answer_separates_reasoning_and_asks_for_token_counts():
    model = Liquid()
    model.client = MagicMock()
    model.client.chat.completions.create.return_value = iter(
        [
            _chunk("<thi"),
            _chunk("nk>add the"),
            _chunk(" parts</th"),
            _chunk("ink>\n\n39"),
            _chunk("1", finish="stop"),
        ]
    )

    events = list(model.generate_stream([{"role": "user", "content": "17 * 23?"}]))

    assert [e["content"] for e in events if e["type"] == "reasoning"] == [
        "add the",
        " parts",
    ]
    content = [e["content"] for e in events if e["type"] == "content"]
    assert content == ["39", "1"]
    # The deltas add up to the final text, as every provider's must.
    assert events[-1] == {"type": "done", "content": "391"}
    sent = model.client.chat.completions.create.call_args.kwargs
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}


def test_reasoning_a_server_already_separated_passes_through():
    model = Liquid()
    model.client = MagicMock()
    model.client.chat.completions.create.return_value = iter(
        [_chunk(reasoning="add the parts"), _chunk("391", finish="stop")]
    )
    events = list(model.generate_stream([{"role": "user", "content": "17 * 23?"}]))
    assert {"type": "reasoning", "content": "add the parts"} in events
    assert events[-1] == {"type": "done", "content": "391"}


# -- inline reasoning -----------------------------------------------------------


def test_split_thinking_reads_a_whole_reply():
    assert split_thinking("plain answer") == ("", "plain answer")
    assert split_thinking("<think>why</think>\nanswer") == ("why", "answer")
    # A chat template that opened the block leaves only the closing tag.
    assert split_thinking("why</think>answer") == ("why", "answer")
    assert split_thinking("why</think>answer", opened=True) == ("why", "answer")
    # The reply ran out while still reasoning: there is no answer.
    assert split_thinking("<think>still going") == ("still going", "")
    assert split_thinking(None) == ("", "")
    # A tag mentioned later in an answer is not a reasoning block.
    assert split_thinking("Use <think> tags") == ("", "Use <think> tags")


def test_the_splitter_holds_a_tag_cut_across_chunks():
    splitter = ThinkingSplitter()
    assert splitter.feed("  <th") == []
    assert splitter.feed("ink>a") == [("reasoning", "a")]
    assert splitter.feed("b</") == [("reasoning", "b")]
    assert splitter.feed("think>") == []
    assert splitter.feed("\n\nanswer") == [("content", "answer")]
    assert splitter.feed(" more") == [("content", " more")]
    assert splitter.flush() == []
    # An answer with no reasoning is passed on whole, spaces included.
    plain = ThinkingSplitter()
    assert plain.feed(" hello") == [("content", " hello")]
    # A stream that ends inside a held piece gives it up.
    cut = ThinkingSplitter()
    assert cut.feed("<th") == [] and cut.flush() == [("content", "<th")]


def test_without_thinking_cleans_the_text_beside_a_streamed_tool_call():
    message = SimpleNamespace(content="<think>look it up</think>", tool_calls=["c"])
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    events = list(
        without_thinking(
            [
                {"type": "content", "content": "<think>look it up</think>"},
                {"type": "usage", "usage": {"total_tokens": 9}},
                {"type": "tool_calls", "response": response},
            ]
        )
    )
    assert events[0] == {"type": "reasoning", "content": "look it up"}
    assert events[1]["type"] == "usage"
    assert events[-1]["response"].choices[0].message.content is None


# -- the catalogue, live list and prices ------------------------------------------


def test_the_catalogue_lists_liquid_models_and_lfm3_on_other_providers():
    values = [row["value"] for row in LLM_MODEL_CATALOG["liquid"]]

    assert values[0] == "lfm3-1.7b" == DEFAULT_LLM_MODEL_BY_PROVIDER["liquid"]
    assert set(values) == set(LIQUID_MODELS)
    # The decision models are not chat models.
    assert not [v for v in values if v.startswith("d1")]
    # The same model where a Liquid key is not needed.
    for provider, name in LFM3_ELSEWHERE.items():
        assert name in [row["value"] for row in LLM_MODEL_CATALOG[provider]]
    assert LFM3_ELSEWHERE["ollama"] == "lfm3:1.7b"
    assert LFM3_ELSEWHERE["openrouter"] == "liquid/lfm-3-1.7b"


def test_lfm3_on_ollama_runs_with_its_reasoning_reported_apart():
    pytest.importorskip("ollama")
    from memorizz.llms.ollama import OllamaLLM

    with patch("memorizz.llms.ollama._auto_context_window", return_value=8192):
        assert OllamaLLM(model="lfm3:1.7b").think is True
        assert OllamaLLM(model="lfm3:1.7b", think=False).think is False


def test_the_live_list_leaves_out_the_decision_models(monkeypatch):
    asked = {}

    def listing(url, headers, timeout=4.0):
        asked.update(url=url, headers=headers)
        return {
            "data": [
                {"id": "d1.2", "created": 5},
                {"id": "lfm2.5-24b-a2b", "created": 1},
                {"id": "lfm3-1.7b", "created": 3},
                {"id": "d1.3-ultra", "created": 6},
                {"id": "lfm3-vl-2b", "created": 4},
            ]
        }

    monkeypatch.setattr(model_lists, "_get_json", listing)

    assert model_lists.latest_models("liquid") == [
        "lfm3-vl-2b",
        "lfm3-1.7b",
        "lfm2.5-24b-a2b",
    ]
    assert asked["url"] == "https://api.liquid.ai/openai/v1/models"
    assert asked["headers"] == {"Authorization": "Bearer liquid_test-key"}
    assert "liquid" in model_lists.available_providers()
    # No key: nothing is asked and nothing is offered.
    model_lists.clear_cache()
    monkeypatch.delenv("LIQUID_API_KEY")
    monkeypatch.setattr(model_lists, "_get_json", lambda *a, **k: 1 / 0)
    assert model_lists.latest_models("liquid") == []
    assert "liquid" not in model_lists.available_providers()


def test_liquid_runs_are_priced_from_liquids_list():
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cached_tokens": 500_000,
        "cache_write_tokens": 0,
    }
    quote = DEFAULT_PRICING.quote({"provider": "liquid", "model": "lfm3-1.7b", **usage})
    # Half the input at $0.08, half cached at $0.02, the output at $0.20.
    assert Decimal(quote["cost_usd"]) == Decimal("0.25")
    assert quote["pricing_source"] == "www.liquid.ai/pricing"
    unknown = DEFAULT_PRICING.quote(
        {"provider": "liquid", "model": "not-listed", **usage}
    )
    assert unknown["cost_usd"] is None


# -- the CLI and the console -------------------------------------------------------


def test_the_cli_picks_liquid_when_its_key_is_the_one_set(monkeypatch):
    from memorizz.cli import agent_factory

    for name in (
        "MEMORIZZ_DEFAULT_LLM_PROVIDER",
        "MEMORIZZ_DEFAULT_LLM_MODEL",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    assert agent_factory.detect_llm_config() == {
        "provider": "liquid",
        "model": "lfm3-1.7b",
    }
    from memorizz.cli.agent_commands import _LLM_PROVIDERS
    from memorizz.cli.commands import _LOGIN_PROVIDERS
    from memorizz.cli.memory_upkeep import LLM_PROVIDERS
    from memorizz.mcp_server.runtime import _CREATABLE_LLM_PROVIDERS

    assert ("liquid", "LIQUID_API_KEY") in [row[:2] for row in _LOGIN_PROVIDERS]
    assert "liquid" in _CREATABLE_LLM_PROVIDERS
    assert "liquid" in _LLM_PROVIDERS and "liquid" in LLM_PROVIDERS


@pytest.fixture()
def console(tmp_path: Path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from memorizz.memory_provider import FileSystemConfig, FileSystemProvider
    from memorizz.ui import state
    from memorizz.ui.app import create_app

    monkeypatch.setenv("MEMORIZZ_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEMORIZZ_ENV_FILE", str(tmp_path / "home" / ".env"))
    provider = FileSystemProvider(
        FileSystemConfig(root_path=tmp_path / "memory", lazy_vector_indexes=True)
    )
    values = {
        "provider": provider,
        "provider_type": "filesystem",
        "connection_info": {"path": str(tmp_path / "memory")},
        "read_only": False,
    }
    try:
        with patch.dict(state._state, values):
            yield TestClient(create_app(), follow_redirects=False), provider
    finally:
        provider.close()


def test_settings_take_the_liquid_key_and_offer_it_as_the_default(console):
    client, _ = console
    from memorizz.ui.app import _build_settings_sections

    fields = {
        field["env"]: field
        for section in _build_settings_sections()
        for field in section["fields"]
    }
    key = fields["LIQUID_API_KEY"]
    assert key["label"] == "Liquid AI API key" and key["is_set"] is True
    # A key is never sent back to the page.
    assert key["current_value"] == ""
    providers = fields["MEMORIZZ_DEFAULT_LLM_PROVIDER"]["options"]
    assert {"value": "liquid", "label": "Liquid AI"} in providers

    html = client.get("/settings").text
    assert 'name="LIQUID_API_KEY"' in html
    assert "liquid_test-key" not in html
    # The default-model dropdown is filled from the same catalogue.
    assert '"lfm3-1.7b"' in html


def test_an_agent_is_created_on_liquid_from_the_form(console):
    client, provider = console

    form = client.get("/agents/new").text
    assert '<option value="liquid" >Liquid AI (LFM3)</option>' in form
    assert '<option value="liquid">Liquid AI (LFM3)</option>' in form
    assert "lfm3:1.7b" in form  # the hint names the routes that need no key

    created = client.post(
        "/agents/new",
        data={
            "agent_name": "Liq",
            "instruction": "Be brief.",
            "llm_provider": "liquid",
            "llm_model": "lfm3-1.7b",
            "background_model": "liquid:lfm3-1.7b",
            "memory_models_form": "1",
            "decision_model": "liquid:d1.3",
            "application_mode": "assistant",
        },
    )
    assert created.status_code in (302, 303), created.text[:300]
    (agent,) = provider.list_memagents()
    assert agent.name == "Liq"
    assert agent.llm_config == {"provider": "liquid", "model": "lfm3-1.7b"}
    assert agent.background_llm_config == {"provider": "liquid", "model": "lfm3-1.7b"}
    assert agent.decision_model == {"backend": "liquid", "model": "d1.3"}
    # The playground's settings panel offers the provider too.
    page = client.get(f"/agents/{agent.agent_id}/playground").text
    assert '<option value="liquid" selected>Liquid AI (LFM3)</option>' in page


def test_a_first_agent_on_liquid_needs_its_key(console, monkeypatch):
    from memorizz.ui.helpers import first_agent_model

    monkeypatch.setenv("MEMORIZZ_DEFAULT_LLM_PROVIDER", "liquid")
    monkeypatch.delenv("MEMORIZZ_DEFAULT_LLM_MODEL", raising=False)
    chosen = first_agent_model()
    assert chosen["provider_title"] == "Liquid AI"
    assert chosen["model"] == "lfm3-1.7b" and chosen["ready"] is True

    monkeypatch.delenv("LIQUID_API_KEY")
    assert first_agent_model()["ready"] is False
    assert first_agent_model()["key_env"] == "LIQUID_API_KEY"


# -- decision models ---------------------------------------------------------------


def test_the_hosted_decision_model_is_the_one_liquid_still_supports(monkeypatch):
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, json=json)
        return SimpleNamespace(
            ok=True,
            status_code=200,
            json=lambda: {"answers": {"q": {"type": "noul", "noul": 0.989}}},
        )

    monkeypatch.setattr("requests.post", post)

    answers = Decider(DecisionModelConfig("liquid")).decide("s", {"q": dm.KEEP})

    assert answers["q"] == {"type": "noul", "noul": 0.989}
    assert sent["url"] == "https://api.liquid.ai/decisions/v1/systemone"
    assert sent["headers"]["Authorization"] == "Bearer liquid_test-key"
    # d1 and d1.1 are deprecated; d1.2 replaces them.
    assert sent["json"]["model"] == "d1.2" == dm.SYSTEM_ONE["liquid"]["model"]
    # Another hosted model is named after the backend.
    Decider(DecisionModelConfig.from_value("liquid:d1.3-ultra")).decide(
        "s", {"q": dm.KEEP}
    )
    assert sent["json"]["model"] == "d1.3-ultra"
    assert dm.HOSTED_MODELS["liquid"][0] == dm.SYSTEM_ONE["liquid"]["model"]
    # A saved agent that names the old model is still sent it.
    assert DecisionModelConfig.from_value("liquid:d1.1").model_name == "d1.1"


# -- fine-tuning --------------------------------------------------------------------


def test_lfm3_is_a_base_model_for_a_fine_tuned_decision_model():
    listed = {m.model_id: m for m in bases.base_models("decision")}
    lfm = listed["LiquidAI/LFM3-1.7B"]
    assert lfm.backbone == "lm" and lfm.family == "lfm3"
    # It is not offered for the jobs a chat model cannot be trained for.
    assert "LiquidAI/LFM3-1.7B" not in [
        m.model_id for m in bases.base_models("embedding")
    ]
    assert "LiquidAI/LFM3-1.7B" not in [
        m.model_id for m in bases.base_models("reranker")
    ]
    # The default stays the small embedding model.
    assert bases.default_base("decision").model_id == "Qwen/Qwen3-Embedding-0.6B"
    # Your own LFM3 checkpoint, or a folder, is read the same way.
    own = bases.resolve_base("acme/support-lfm3-tuned", "decision")
    assert (own.family, own.backbone) == ("lfm3", "lm")
    # It reads the letter prompt every small LM reads.
    spec = {
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Which store?",
                "criteria": {"kb": "a fact", "none": "nothing"},
            }
        }
    }
    described = bases.describe_format(lfm, "decision", spec)
    assert "letter" in described["style"]


def test_an_old_transformers_names_the_upgrade_lfm3_needs(monkeypatch):
    transformers = pytest.importorskip("transformers")

    monkeypatch.setattr(transformers, "__version__", "5.19.0")
    problem = bases.load_problem("LiquidAI/LFM3-1.7B")
    assert "transformers 5.23 or later" in problem and "5.19.0" in problem
    assert "pip install 'transformers>=5.23,<5.25'" in problem
    # Other base models load on what MemoRizz already requires.
    assert bases.load_problem("Qwen/Qwen3-0.6B") is None

    monkeypatch.setattr(transformers, "__version__", "5.23.0")
    assert bases.load_problem("LiquidAI/LFM3-1.7B") is None
    monkeypatch.setattr(transformers, "__version__", "6.0.1.dev0")
    assert bases.load_problem("LiquidAI/LFM3-1.7B-Base") is None


def test_d1_on_this_machine_names_the_transformers_it_loads_on(monkeypatch):
    transformers = pytest.importorskip("transformers")

    # Its own code fails from 5.25 with an error that does not say why.
    monkeypatch.setattr(transformers, "__version__", "5.27.1")
    problem = dm._d1_version_problem(dm.D1_MODEL)
    assert "5.27.1" in problem and "pip install 'transformers>=5.19,<5.25'" in problem
    # Another model's failure is its own, and so is one on a release it loads on.
    assert dm._d1_version_problem("acme/other-decider") is None
    monkeypatch.setattr(transformers, "__version__", "5.24.1")
    assert dm._d1_version_problem(dm.D1_MODEL) is None
    # LFM3 as a fine-tuning base and d1 share 5.23 and 5.24.
    assert bases.load_problem("LiquidAI/LFM3-1.7B") is None
