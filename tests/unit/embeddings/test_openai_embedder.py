#  Copyright (c) "Neo4j"
#  Neo4j Sweden AB [https://neo4j.com]
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#      https://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import openai
import pytest
from tenacity import RetryError
from neo4j_graphrag.embeddings.openai import (
    AzureOpenAIEmbeddings,
    BaseOpenAIEmbeddings,
    OpenAIEmbeddings,
)
from neo4j_graphrag.exceptions import EmbeddingsGenerationError
from neo4j_graphrag.utils.rate_limit import RetryRateLimitHandler


def get_mock_openai() -> MagicMock:
    mock = MagicMock()
    mock.OpenAIError = openai.OpenAIError
    return mock


@patch("builtins.__import__", side_effect=ImportError)
def test_openai_embedder_missing_dependency(mock_import: Mock) -> None:
    with pytest.raises(ImportError):
        OpenAIEmbeddings()


@patch("builtins.__import__")
def test_openai_embedder_happy_path(mock_import: Mock) -> None:
    mock_openai = get_mock_openai()
    mock_import.return_value = mock_openai

    mock_openai.OpenAI.return_value.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[1.0, 2.0])],
    )
    embedder = OpenAIEmbeddings(api_key="my key")
    res = embedder.embed_query("my text")
    assert isinstance(res, list)
    assert res == [1.0, 2.0]


@patch("builtins.__import__", side_effect=ImportError)
def test_azure_openai_embedder_missing_dependency(mock_import: Mock) -> None:
    with pytest.raises(ImportError):
        AzureOpenAIEmbeddings()


@patch("builtins.__import__")
def test_azure_openai_embedder_happy_path(mock_import: Mock) -> None:
    mock_openai = get_mock_openai()
    mock_import.return_value = mock_openai

    mock_openai.AzureOpenAI.return_value.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[1.0, 2.0])],
    )
    embedder = AzureOpenAIEmbeddings(
        model_name="gpt",
        azure_endpoint="https://test.openai.azure.com/",
        api_key="my key",
        api_version="version",
    )
    res = embedder.embed_query("my text")
    assert isinstance(res, list)
    assert res == [1.0, 2.0]


def test_azure_openai_embedder_does_not_call_openai_client() -> None:
    from unittest.mock import patch

    mock_openai = get_mock_openai()

    with patch.dict("sys.modules", {"openai": mock_openai}):
        AzureOpenAIEmbeddings(
            model="text-embedding-ada-002",
            azure_endpoint="https://test.openai.azure.com/",
            api_key="my_key",
            api_version="2023-05-15",
        )

        mock_openai.OpenAI.assert_not_called()
        mock_openai.AsyncOpenAI.assert_not_called()
        mock_openai.AzureOpenAI.assert_called_once_with(
            azure_endpoint="https://test.openai.azure.com/",
            api_key="my_key",
            api_version="2023-05-15",
        )
        mock_openai.AsyncAzureOpenAI.assert_called_once_with(
            azure_endpoint="https://test.openai.azure.com/",
            api_key="my_key",
            api_version="2023-05-15",
        )


@patch("builtins.__import__")
def test_openai_embedder_non_retryable_error_handling(mock_import: Mock) -> None:
    """Test that non-retryable errors fail immediately without retries."""
    mock_openai = get_mock_openai()
    mock_import.return_value = mock_openai

    # Generic API error that doesn't match rate limit patterns - should not be retried
    mock_embeddings = mock_openai.OpenAI.return_value.embeddings.create
    mock_embeddings.side_effect = Exception("API Error")
    embedder = OpenAIEmbeddings(api_key="my key")

    with pytest.raises(
        EmbeddingsGenerationError, match="Failed to generate embedding with OpenAI"
    ):
        embedder.embed_query("my text")

    # Verify the API was called only once (no retries for non-rate-limit errors)
    assert mock_embeddings.call_count == 1


@patch("builtins.__import__")
def test_openai_embedder_rate_limit_error_retries(mock_import: Mock) -> None:
    """Test that rate limit errors are retried the expected number of times."""
    mock_openai = get_mock_openai()
    mock_import.return_value = mock_openai

    # Rate limit error that should trigger retries (matches "429" pattern)
    # Create separate exception instances for each retry attempt
    mock_embeddings = mock_openai.OpenAI.return_value.embeddings.create
    mock_embeddings.side_effect = [
        Exception("Error code: 429 - Too many requests"),
        Exception("Error code: 429 - Too many requests"),
        Exception("Error code: 429 - Too many requests"),
    ]
    embedder = OpenAIEmbeddings(api_key="my key")

    # After exhausting retries, tenacity raises RetryError
    with pytest.raises(RetryError):
        embedder.embed_query("my text")

    # Verify the API was called 3 times (default max_attempts for RetryRateLimitHandler)
    assert mock_embeddings.call_count == 3


@patch("builtins.__import__")
def test_openai_embedder_rate_limit_error_eventual_success(mock_import: Mock) -> None:
    """Test that rate limit errors eventually succeed after retries."""
    mock_openai = get_mock_openai()
    mock_import.return_value = mock_openai

    # First two calls fail with rate limit, third succeeds
    mock_embeddings = mock_openai.OpenAI.return_value.embeddings.create
    mock_embeddings.side_effect = [
        Exception("Error code: 429 - Too many requests"),
        Exception("Error code: 429 - Too many requests"),
        MagicMock(data=[MagicMock(embedding=[1.0, 2.0])]),
    ]
    embedder = OpenAIEmbeddings(api_key="my key")

    result = embedder.embed_query("my text")

    # Verify successful result
    assert result == [1.0, 2.0]
    # Verify the API was called 3 times before succeeding
    assert mock_embeddings.call_count == 3


@patch("builtins.__import__")
def test_openai_embedding_model_name_is_string(mock_import: Mock) -> None:
    embedder = OpenAIEmbeddings(api_key="my key")
    assert isinstance(embedder.embedding_model_name, str)
    assert embedder.embedding_model_name == "text-embedding-ada-002"


@pytest.mark.asyncio
async def test_openai_embedder_async_happy_path() -> None:
    mock_openai = get_mock_openai()
    mock_async_create = AsyncMock(
        return_value=MagicMock(data=[MagicMock(embedding=[1.0, 2.0])])
    )
    mock_openai.AsyncOpenAI.return_value.embeddings.create = mock_async_create

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = OpenAIEmbeddings(api_key="my key", model="text-embedding-3-small")
        res = await embedder.async_embed_query("my text", dimensions=2)

    assert res == [1.0, 2.0]
    mock_async_create.assert_awaited_once_with(
        input="my text",
        model="text-embedding-3-small",
        dimensions=2,
    )
    mock_openai.OpenAI.return_value.embeddings.create.assert_not_called()


@pytest.mark.asyncio
async def test_azure_openai_embedder_async_happy_path() -> None:
    mock_openai = get_mock_openai()
    mock_async_create = AsyncMock(
        return_value=MagicMock(data=[MagicMock(embedding=[3.0, 4.0])])
    )
    mock_openai.AsyncAzureOpenAI.return_value.embeddings.create = mock_async_create

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = AzureOpenAIEmbeddings(
            model="my-deployment",
            azure_endpoint="https://test.openai.azure.com/",
            api_key="my key",
            api_version="2023-05-15",
        )
        res = await embedder.async_embed_query("my text")

    assert res == [3.0, 4.0]
    mock_async_create.assert_awaited_once_with(
        input="my text",
        model="my-deployment",
    )
    mock_openai.AzureOpenAI.return_value.embeddings.create.assert_not_called()


@pytest.mark.asyncio
async def test_openai_embedder_async_non_retryable_error_handling() -> None:
    """Test that non-retryable errors fail immediately without retries in async mode."""
    mock_openai = get_mock_openai()
    mock_async_create = AsyncMock(side_effect=Exception("API Error"))
    mock_openai.AsyncOpenAI.return_value.embeddings.create = mock_async_create

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = OpenAIEmbeddings(api_key="my key")
        with pytest.raises(
            EmbeddingsGenerationError, match="Failed to generate embedding with OpenAI"
        ):
            await embedder.async_embed_query("my text")

    assert mock_async_create.await_count == 1


@pytest.mark.asyncio
async def test_openai_embedder_async_rate_limit_error_retries() -> None:
    """Test that rate limit errors are retried asynchronously."""
    mock_openai = get_mock_openai()
    mock_async_create = AsyncMock(
        side_effect=[
            Exception("Error code: 429 - Too many requests"),
            Exception("Error code: 429 - Too many requests"),
            Exception("Error code: 429 - Too many requests"),
        ]
    )
    mock_openai.AsyncOpenAI.return_value.embeddings.create = mock_async_create
    handler = RetryRateLimitHandler(
        max_attempts=3, min_wait=0.0, max_wait=0.0, jitter=False
    )

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = OpenAIEmbeddings(api_key="my key", rate_limit_handler=handler)
        with pytest.raises(RetryError):
            await embedder.async_embed_query("my text")

    assert mock_async_create.await_count == 3


@pytest.mark.asyncio
async def test_openai_embedder_async_rate_limit_error_eventual_success() -> None:
    """Test that async rate limit errors succeed once a retry returns."""
    mock_openai = get_mock_openai()
    mock_async_create = AsyncMock(
        side_effect=[
            Exception("Error code: 429 - Too many requests"),
            Exception("Error code: 429 - Too many requests"),
            MagicMock(data=[MagicMock(embedding=[5.0, 6.0])]),
        ]
    )
    mock_openai.AsyncOpenAI.return_value.embeddings.create = mock_async_create
    handler = RetryRateLimitHandler(
        max_attempts=3, min_wait=0.0, max_wait=0.0, jitter=False
    )

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = OpenAIEmbeddings(api_key="my key", rate_limit_handler=handler)
        result = await embedder.async_embed_query("my text")

    assert result == [5.0, 6.0]
    assert mock_async_create.await_count == 3


@pytest.mark.asyncio
async def test_openai_embedder_async_concurrent_execution() -> None:
    """Verify concurrent async_embed_query calls overlap without blocking."""
    mock_openai = get_mock_openai()
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()

    async def fake_create(input: str, model: str, **kwargs: Any) -> MagicMock:
        if input == "first":
            first_entered.set()
            await asyncio.wait_for(second_entered.wait(), timeout=2.0)
            return MagicMock(data=[MagicMock(embedding=[1.0])])
        second_entered.set()
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        return MagicMock(data=[MagicMock(embedding=[2.0])])

    mock_openai.AsyncOpenAI.return_value.embeddings.create = AsyncMock(
        side_effect=fake_create
    )

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = OpenAIEmbeddings(api_key="my key")
        res1, res2 = await asyncio.gather(
            embedder.async_embed_query("first"),
            embedder.async_embed_query("second"),
        )

    assert res1 == [1.0]
    assert res2 == [2.0]


def test_openai_embedder_routes_sync_http_client() -> None:
    """Sync httpx.Client must only be passed to the sync OpenAI client."""
    httpx = pytest.importorskip("httpx")
    mock_openai = get_mock_openai()
    with httpx.Client() as http_client:
        with patch.dict("sys.modules", {"openai": mock_openai}):
            OpenAIEmbeddings(api_key="my key", http_client=http_client)

    assert mock_openai.OpenAI.call_args.kwargs.get("http_client") is http_client
    assert "http_client" not in mock_openai.AsyncOpenAI.call_args.kwargs


@pytest.mark.asyncio
async def test_openai_embedder_routes_async_http_client() -> None:
    """Async httpx.AsyncClient must only be passed to the async OpenAI client."""
    httpx = pytest.importorskip("httpx")
    mock_openai = get_mock_openai()
    async with httpx.AsyncClient() as async_http_client:
        with patch.dict("sys.modules", {"openai": mock_openai}):
            OpenAIEmbeddings(api_key="my key", http_client=async_http_client)

    assert "http_client" not in mock_openai.OpenAI.call_args.kwargs
    assert (
        mock_openai.AsyncOpenAI.call_args.kwargs.get("http_client") is async_http_client
    )


@pytest.mark.asyncio
async def test_openai_embedder_aclose() -> None:
    """aclose() must close both sync and async clients."""
    mock_openai = get_mock_openai()
    mock_async_close = AsyncMock()
    mock_openai.AsyncOpenAI.return_value.close = mock_async_close

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = OpenAIEmbeddings(api_key="my key")
        await embedder.aclose()

    mock_openai.OpenAI.return_value.close.assert_called_once()
    mock_async_close.assert_awaited_once()


@pytest.mark.asyncio
async def test_openai_embedder_aclose_closes_async_when_sync_raises() -> None:
    """aclose() must still close the async client even if sync close raises."""
    mock_openai = get_mock_openai()
    mock_openai.OpenAI.return_value.close.side_effect = RuntimeError("sync close boom")
    mock_async_close = AsyncMock()
    mock_openai.AsyncOpenAI.return_value.close = mock_async_close

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = OpenAIEmbeddings(api_key="my key")
        with pytest.raises(RuntimeError, match="sync close boom"):
            await embedder.aclose()

    mock_async_close.assert_awaited_once()


@pytest.mark.asyncio
async def test_base_openai_embedder_subclass_without_async_client() -> None:
    """External subclasses overriding only _initialize_client remain compatible."""
    mock_openai = get_mock_openai()
    mock_openai.OpenAI.return_value.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[7.0, 8.0])]
    )

    class LegacyCustomEmbeddings(BaseOpenAIEmbeddings):
        def _initialize_client(self, **kwargs: Any) -> Any:
            return self.openai.OpenAI(**kwargs)

    with patch.dict("sys.modules", {"openai": mock_openai}):
        embedder = LegacyCustomEmbeddings(api_key="my key")
        res = await embedder.async_embed_query("my text")
        await embedder.aclose()

    assert res == [7.0, 8.0]
    mock_openai.OpenAI.return_value.close.assert_called_once()
