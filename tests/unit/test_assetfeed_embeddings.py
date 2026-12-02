"""AssetFeed embedding provider. HTTP is mocked, no API key or network."""

from unittest.mock import Mock

import pytest

from memorizz.embeddings import EmbeddingManager, embedding_settings_from
from memorizz.embeddings.assetfeed.provider import (
    DEFAULT_BASE_URL,
    MAX_BATCH_SIZE,
    AssetFeedEmbeddingProvider,
)

pytestmark = pytest.mark.unit


def _reply(count, size=3, status=200, reverse=False):
    rows = [{"index": i, "embedding": [float(i)] * size} for i in range(count)]
    response = Mock(ok=status < 400, status_code=status)
    response.json.return_value = {"data": rows[::-1] if reverse else rows}
    return response


@pytest.fixture
def post(monkeypatch):
    mock = Mock(side_effect=lambda url, json, **kw: _reply(len(json["input"])))
    monkeypatch.setattr("requests.post", mock)
    return mock


def test_request_shape(post):
    provider = AssetFeedEmbeddingProvider({"api_key": "secret"})
    assert provider.get_embedding("a\nb", input_type="query") == [0.0, 0.0, 0.0]

    args, kwargs = post.call_args
    assert args[0] == f"{DEFAULT_BASE_URL}/embeddings"
    assert kwargs["headers"]["Authorization"] == "Bearer secret"
    assert kwargs["headers"]["User-Agent"] == "memorizz-assetfeed-embeddings"
    assert kwargs["json"] == {
        "model": "assetfeed/assetfeed-embed-v1",
        "input": ["a b"],
        "input_type": "query",
    }
    assert provider.get_dimensions() == 1024


def test_dimensions_sent_only_when_configured(post):
    AssetFeedEmbeddingProvider({"api_key": "k", "dimensions": 512}).get_embedding("x")
    assert post.call_args.kwargs["json"]["dimensions"] == 512
    assert "input_type" not in post.call_args.kwargs["json"]
    with pytest.raises(ValueError, match="not supported"):
        AssetFeedEmbeddingProvider({"api_key": "k", "dimensions": 768})


def test_batches_are_split_at_64_and_ordered(post):
    provider = AssetFeedEmbeddingProvider({"api_key": "k"})
    vectors = provider.get_embeddings(
        [str(i) for i in range(130)], input_type="document"
    )

    assert [len(call.kwargs["json"]["input"]) for call in post.call_args_list] == [
        64,
        64,
        2,
    ]
    assert all(
        call.kwargs["json"]["input_type"] == "document" for call in post.call_args_list
    )
    assert len(vectors) == 130


def test_response_order_follows_index(monkeypatch):
    monkeypatch.setattr("requests.post", Mock(return_value=_reply(3, reverse=True)))
    vectors = AssetFeedEmbeddingProvider({"api_key": "k"}).get_embeddings(
        ["a", "b", "c"]
    )
    assert [v[0] for v in vectors] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "status,message", [(401, "rejected"), (402, "credits"), (429, "rate limit")]
)
def test_error_statuses(monkeypatch, status, message):
    monkeypatch.setattr("requests.post", Mock(return_value=_reply(1, status=status)))
    with pytest.raises(RuntimeError, match=message):
        AssetFeedEmbeddingProvider({"api_key": "k"}).get_embedding("x")


def test_api_key_from_env_or_error(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        AssetFeedEmbeddingProvider({})
    monkeypatch.setenv("ASSETFEED_API_KEY", "from-env")
    assert AssetFeedEmbeddingProvider({}).api_key == "from-env"


def test_manager_creates_provider_and_passes_query_type(post):
    manager = EmbeddingManager("assetfeed", {"api_key": "k"})
    assert manager.get_dimensions() == 1024
    manager.get_embedding("hello", input_type="query")
    assert post.call_args.kwargs["json"]["input_type"] == "query"


def test_env_settings_use_dimensions_key():
    name, config = embedding_settings_from(
        {
            "MEMORIZZ_DEFAULT_EMBEDDING_PROVIDER": "assetfeed",
            "MEMORIZZ_DEFAULT_EMBEDDING_DIMENSIONS": "256",
        }
    )
    assert (name, config) == ("assetfeed", {"dimensions": 256})
