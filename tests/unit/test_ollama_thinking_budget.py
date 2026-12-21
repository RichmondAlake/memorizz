"""A thinking model's reasoning must not use up the room for its answer."""

import logging
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from memorizz.llms.ollama import THINKING_ALLOWANCE_TOKENS, OllamaLLM
from memorizz.llms.streaming import ProviderStreamError, provider_error_message

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_ollama(monkeypatch):
    monkeypatch.setitem(sys.modules, "ollama", NS(Client=Mock()))
    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr("memorizz.llms.ollama._MODEL_PROFILES", {})


def _chunk(content="", thinking="", done=False, reason=None, tool_calls=None):
    return NS(
        message=NS(content=content, thinking=thinking, tool_calls=tool_calls),
        done=done,
        done_reason=reason,
        prompt_eval_count=10 if done else None,
        eval_count=20 if done else None,
    )


def _stream(provider, chunks):
    provider.client.chat = Mock(return_value=iter(chunks))
    return list(provider.generate_stream([{"role": "user", "content": "hi there"}]))


def test_a_thinking_model_gets_room_to_reason_on_top_of_its_answer():
    thinker = OllamaLLM(model="lfm3:1.7b")
    assert thinker.think is True
    sent = thinker._chat_kwargs()["options"]["num_predict"]
    assert sent == 4096 + THINKING_ALLOWANCE_TOKENS

    plain = OllamaLLM(model="qwen2.5:7b")
    assert plain._chat_kwargs()["options"]["num_predict"] == 4096
    off = OllamaLLM(model="lfm3:1.7b", think=False)
    assert off._chat_kwargs()["options"]["num_predict"] == 4096


def test_the_allowance_can_be_set_and_is_never_sent_as_a_daemon_option():
    for config in (
        {"thinking_tokens": 1000},
        {"additional_config": {"thinking_tokens": 1000}},
    ):
        provider = OllamaLLM(model="lfm3:1.7b", num_predict=500, **config)
        options = provider._chat_kwargs()["options"]
        assert options["num_predict"] == 1500
        assert "thinking_tokens" not in options

    assert (
        OllamaLLM(model="lfm3:1.7b", thinking_tokens=0)._chat_kwargs()["options"][
            "num_predict"
        ]
        == 4096
    )


@pytest.mark.parametrize("value", [-1, "many", True, 1.5])
def test_an_allowance_that_is_not_a_count_is_refused(value):
    with pytest.raises(ValueError, match="thinking_tokens"):
        OllamaLLM(model="lfm3:1.7b", thinking_tokens=value)


def test_saving_and_reloading_does_not_stack_the_allowance():
    provider = OllamaLLM(model="lfm3:1.7b")
    saved = provider.get_config()
    # The answer's own limit is what is saved, and a default allowance is not
    # pinned onto the agent.
    assert saved["additional_config"]["num_predict"] == 4096
    assert "thinking_tokens" not in saved
    again = OllamaLLM(**OllamaLLM(**saved).get_config())
    assert again._chat_kwargs()["options"]["num_predict"] == (
        4096 + THINKING_ALLOWANCE_TOKENS
    )

    chosen = OllamaLLM(model="lfm3:1.7b", thinking_tokens=2000).get_config()
    assert chosen["thinking_tokens"] == 2000
    assert OllamaLLM(**chosen).thinking_tokens == 2000


def test_a_request_with_no_output_limit_is_left_alone():
    provider = OllamaLLM(model="lfm3:1.7b", num_predict=-1)
    assert provider._chat_kwargs()["options"]["num_predict"] == -1


def test_running_out_while_reasoning_says_that_no_answer_was_written():
    provider = OllamaLLM(model="lfm3:1.7b")
    with pytest.raises(ProviderStreamError) as caught:
        _stream(
            provider,
            [
                _chunk(thinking="The user sent a block of tool outputs. "),
                _chunk(thinking="Maybe they expect me to act on it?"),
                _chunk(done=True, reason="length"),
            ],
        )
    error = caught.value
    assert error.code == "provider_length"
    assert "reasoning and wrote no answer" in error.detail
    assert "8,192 tokens" in error.detail
    assert "thinking_tokens" in error.detail


def test_an_answer_cut_short_keeps_the_usual_message():
    provider = OllamaLLM(model="lfm3:1.7b")
    with pytest.raises(ProviderStreamError) as caught:
        _stream(
            provider,
            [
                _chunk(thinking="Plan the table."),
                _chunk(content="Here is the first row"),
                _chunk(done=True, reason="length"),
            ],
        )
    assert caught.value.detail == provider_error_message("provider_length")


def test_a_reply_after_long_reasoning_arrives_whole():
    provider = OllamaLLM(model="lfm3:1.7b")
    events = _stream(
        provider,
        [
            _chunk(thinking="A greeting. Answer briefly."),
            _chunk(content="Hi! "),
            _chunk(content="What can I do for you?"),
            _chunk(done=True, reason="stop"),
        ],
    )
    text = "".join(e["content"] for e in events if e["type"] == "content")
    assert text == "Hi! What can I do for you?"
    assert [e["type"] for e in events][0] == "reasoning"


def test_a_named_stream_error_is_not_logged_with_a_traceback(caplog):
    from memorizz import MemAgent

    agent = MemAgent(memory_provider=False, auto_register=False)

    def out_of_room(*args, **kwargs):
        raise ProviderStreamError("provider_length")
        yield

    agent.model = NS(
        generate_stream=out_of_room,
        get_config=lambda: {"provider": "ollama", "model": "lfm3:1.7b"},
    )
    try:
        with caplog.at_level(logging.INFO, logger="memorizz"):
            with pytest.raises(ProviderStreamError):
                list(agent.run_stream("hi there"))
    finally:
        agent.close()
    rows = [r for r in caplog.records if "streaming" in r.getMessage()]
    assert rows, "the stop is still logged"
    assert all(r.exc_info is None for r in rows)
    assert all(r.levelno < logging.WARNING for r in rows)
