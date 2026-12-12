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
import builtins
from typing import Any, Callable
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import openai
import pytest
from tenacity import RetryError
from neo4j_graphrag.embeddings.openai import (
    AzureOpenAIEmbeddings,
    OpenAIEmbeddings,
)
from neo4j_graphrag.exceptions import EmbeddingsGenerationError

# Save the original __import__ before any patches are applied
_original_import = builtins.__import__


def create_selective_import_mock(mock_openai: MagicMock) -> Callable[..., Any]:
    """Create a mock that only intercepts 'openai' imports, letting others pass
    through (tenacity and httpx lazily import modules at call time, and mocking
    those breaks them)."""

    def selective_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "openai":
            return mock_openai
        return _original_import(name, *args, **kwargs)

    return selective_import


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
        mock_openai.AzureOpenAI.assert_called_once_with(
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


OPENAI_EMBEDDER_PARAMS = [
    pytest.param(OpenAIEmbeddings, "AsyncOpenAI", {"api_key": "my key"}, id="openai"),
    pytest.param(
        AzureOpenAIEmbeddings,
        "AsyncAzureOpenAI",
        {
            "azure_endpoint": "https://test.openai.azure.com/",
            "api_key": "my key",
            "api_version": "2023-05-15",
        },
        id="azure",
    ),
]


def mock_async_create(
    mock_openai: MagicMock, async_client_name: str, return_value: Any
) -> AsyncMock:
    create = AsyncMock(return_value=return_value)
    getattr(mock_openai, async_client_name).return_value.embeddings.create = create
    return create


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("embedder_cls", "async_client_name", "client_kwargs"),
    OPENAI_EMBEDDER_PARAMS,
)
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_query_uses_native_async_client(
    mock_import: Mock,
    embedder_cls: type,
    async_client_name: str,
    client_kwargs: dict[str, Any],
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    create = mock_async_create(
        mock_openai,
        async_client_name,
        MagicMock(data=[MagicMock(embedding=[1.0, 2.0])]),
    )

    embedder = embedder_cls(**client_kwargs)
    res = await embedder.async_embed_query("my text")

    assert isinstance(res, list)
    assert res == [1.0, 2.0]
    getattr(mock_openai, async_client_name).assert_called_once_with(**client_kwargs)
    create.assert_awaited_once_with(input="my text", model="text-embedding-ada-002")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("embedder_cls", "async_client_name", "client_kwargs"),
    OPENAI_EMBEDDER_PARAMS,
)
@patch("builtins.__import__")
async def test_openai_embedder_async_rate_limit_error_eventual_success(
    mock_import: Mock,
    embedder_cls: type,
    async_client_name: str,
    client_kwargs: dict[str, Any],
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    create = AsyncMock(
        side_effect=[
            Exception("Error code: 429 - Too many requests"),
            Exception("Error code: 429 - Too many requests"),
            MagicMock(data=[MagicMock(embedding=[1.0, 2.0])]),
        ]
    )
    getattr(mock_openai, async_client_name).return_value.embeddings.create = create

    embedder = embedder_cls(**client_kwargs)
    result = await embedder.async_embed_query("my text")

    assert result == [1.0, 2.0]
    assert create.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("embedder_cls", "async_client_name", "client_kwargs"),
    OPENAI_EMBEDDER_PARAMS,
)
@patch("builtins.__import__")
async def test_openai_embedder_async_non_retryable_error_wraps_in_embeddings_generation_error(
    mock_import: Mock,
    embedder_cls: type,
    async_client_name: str,
    client_kwargs: dict[str, Any],
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    create = AsyncMock(side_effect=Exception("API Error"))
    getattr(mock_openai, async_client_name).return_value.embeddings.create = create

    embedder = embedder_cls(**client_kwargs)

    with pytest.raises(
        EmbeddingsGenerationError, match="Failed to generate embedding with OpenAI"
    ):
        await embedder.async_embed_query("my text")

    # Non-rate-limit errors fail immediately without retries
    assert create.await_count == 1


@patch("builtins.__import__")
def test_openai_embedder_max_concurrency_defaults_to_none(mock_import: Mock) -> None:
    mock_openai = get_mock_openai()
    mock_import.return_value = mock_openai

    embedder = OpenAIEmbeddings(api_key="my key")

    assert embedder.max_concurrency is None


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_max_concurrency_bounds_gathered_queries(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    in_flight = 0
    peak = 0

    async def fake_create(**kwargs: Any) -> MagicMock:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return MagicMock(data=[MagicMock(embedding=[1.0, 2.0])])

    create = AsyncMock(side_effect=fake_create)
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    results = await asyncio.gather(
        *(embedder.async_embed_query(f"text {i}") for i in range(6))
    )

    assert results == [[1.0, 2.0]] * 6
    assert create.await_count == 6
    assert peak <= 2


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_max_concurrency_bounds_batch_chunks(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    in_flight = 0
    peak = 0

    async def fake_create(input: list[str], model: str) -> MagicMock:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        values = [float(int(text)) for text in input]
        return MagicMock(
            data=[MagicMock(embedding=[v], index=j) for j, v in enumerate(values)]
        )

    create = AsyncMock(side_effect=fake_create)
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    result = await embedder.async_embed_documents(
        [str(i) for i in range(8)], batch_size=2, max_documents=8
    )

    assert result == [[float(i)] for i in range(8)]
    assert create.await_count == 4
    assert peak <= 2


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_batch_requires_max_concurrency(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)

    embedder = OpenAIEmbeddings(api_key="my key")

    with pytest.raises(ValueError, match="max_concurrency"):
        await embedder.async_embed_documents(["a", "b"], batch_size=1, max_documents=2)
    with pytest.raises(ValueError, match="max_concurrency"):
        async for _ in embedder.async_embed_document_chunks(["a", "b"], batch_size=1):
            pass

    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.parametrize("max_concurrency", [0, -1])
@patch("builtins.__import__")
def test_openai_embedder_non_positive_max_concurrency_fails_at_construction(
    mock_import: Mock,
    max_concurrency: int,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.return_value = mock_openai

    with pytest.raises(ValueError, match="max_concurrency"):
        OpenAIEmbeddings(api_key="my key", max_concurrency=max_concurrency)

    mock_openai.OpenAI.assert_not_called()
    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_zero_max_concurrency_cannot_hang(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)

    async def run() -> None:
        embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=0)
        await embedder.async_embed_query("my text")

    with pytest.raises(ValueError, match="max_concurrency"):
        await asyncio.wait_for(run(), timeout=1)

    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_client_failure_leaves_no_partial_state(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    with patch.object(
        embedder, "_initialize_async_client", side_effect=ValueError("boom")
    ):
        with pytest.raises(ValueError, match="boom"):
            await embedder._create_embeddings(input="my text")

    assert embedder._async_client is None
    assert embedder._semaphore is None


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_size", [0, -1])
@patch("builtins.__import__")
async def test_openai_embedder_non_positive_batch_size_fails_chunks_without_client(
    mock_import: Mock,
    batch_size: int,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    create = AsyncMock()
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)

    with pytest.raises(ValueError, match="batch_size"):
        async for _ in embedder.async_embed_document_chunks(
            ["a", "b", "c"], batch_size=batch_size
        ):
            pass

    create.assert_not_awaited()
    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_size", [0, -1])
@patch("builtins.__import__")
async def test_openai_embedder_non_positive_batch_size_fails_documents_without_client(
    mock_import: Mock,
    batch_size: int,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    create = AsyncMock()
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)

    with pytest.raises(ValueError, match="batch_size"):
        await embedder.async_embed_documents(
            ["a", "b", "c"], batch_size=batch_size, max_documents=3
        )

    create.assert_not_awaited()
    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_documents_max_documents_bound(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)

    with pytest.raises(ValueError, match="max_documents"):
        await embedder.async_embed_documents(["a", "b", "c"], max_documents=2)
    with pytest.raises(ValueError, match="max_documents"):
        await embedder.async_embed_documents(["a"], max_documents=0)

    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_document_chunks_ordered_and_bounded(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    in_flight = 0
    peak = 0

    async def fake_create(input: list[str], model: str) -> MagicMock:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return MagicMock(data=[MagicMock(embedding=[float(input[0])], index=0)])

    create = AsyncMock(side_effect=fake_create)
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    chunks = [
        (start, vectors)
        async for start, vectors in embedder.async_embed_document_chunks(
            [str(i) for i in range(8)], batch_size=1
        )
    ]

    assert chunks == [(i, [[float(i)]]) for i in range(8)]
    assert create.await_count == 8
    assert peak <= 2


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_document_chunks_slow_consumer_backpressure(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    started = 0
    consumed = 0
    peak_outstanding = 0

    async def fake_create(input: list[str], model: str) -> MagicMock:
        nonlocal started, peak_outstanding
        started += 1
        # Chunk results that are completed or in flight but not yet consumed
        peak_outstanding = max(peak_outstanding, started - consumed)
        await asyncio.sleep(0.01)
        return MagicMock(data=[MagicMock(embedding=[float(input[0])], index=0)])

    create = AsyncMock(side_effect=fake_create)
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    results = []
    async for start, vectors in embedder.async_embed_document_chunks(
        [str(i) for i in range(8)], batch_size=1
    ):
        results.append((start, vectors))
        consumed += 1
        # Slow consumer: completion must not outrun consumption
        await asyncio.sleep(0.05)

    assert results == [(i, [[float(i)]]) for i in range(8)]
    assert create.await_count == 8
    assert peak_outstanding <= 2


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_document_chunks_failure_cancels_pending_window(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    cancelled: list[str] = []

    async def fake_create(input: list[str], model: str) -> MagicMock:
        text = input[0]
        if text == "1":
            # Fail after a tick so the next window task is already in flight
            await asyncio.sleep(0.05)
            raise Exception("API Error")
        if int(text) >= 2:
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.append(text)
                raise
        return MagicMock(data=[MagicMock(embedding=[float(text)], index=0)])

    create = AsyncMock(side_effect=fake_create)
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)

    with pytest.raises(
        EmbeddingsGenerationError, match="Failed to generate embedding with OpenAI"
    ):
        async for _ in embedder.async_embed_document_chunks(
            ["0", "1", "2", "3"], batch_size=1
        ):
            pass

    # The in-flight window task was cancelled, not left running
    assert cancelled == ["2"]


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_documents_empty_list_without_async_client(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)

    embedder = OpenAIEmbeddings(api_key="my key")
    result = await embedder.async_embed_documents([], max_documents=10)

    assert result == []
    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_documents_preserves_input_order(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    # Response data arrives out of input order; the index field restores it
    create = AsyncMock(
        return_value=MagicMock(
            data=[
                MagicMock(embedding=[3.0], index=2),
                MagicMock(embedding=[1.0], index=0),
                MagicMock(embedding=[2.0], index=1),
            ]
        )
    )
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    result = await embedder.async_embed_documents(["a", "b", "c"], max_documents=3)

    assert result == [[1.0], [2.0], [3.0]]


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_documents_single_request_by_default(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    texts = ["a", "b", "c"]
    create = AsyncMock(
        return_value=MagicMock(
            data=[MagicMock(embedding=[1.0, 2.0], index=i) for i in range(3)]
        )
    )
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    result = await embedder.async_embed_documents(texts, max_documents=3)

    assert result == [[1.0, 2.0]] * 3
    create.assert_awaited_once_with(input=texts, model="text-embedding-ada-002")


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_documents_batch_size_splits_requests(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    side_effects = []
    for chunk_start in range(0, 8, 3):
        chunk = list(range(chunk_start, min(chunk_start + 3, 8)))
        side_effects.append(
            MagicMock(
                data=[
                    MagicMock(embedding=[float(i)], index=j)
                    for j, i in enumerate(chunk)
                ]
            )
        )
    create = AsyncMock(side_effect=side_effects)
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)
    result = await embedder.async_embed_documents(
        [f"text {i}" for i in range(8)], batch_size=3, max_documents=8
    )

    assert result == [[float(i)] for i in range(8)]
    assert create.await_count == 3


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_async_embed_documents_chunk_failure_raises_without_partial_result(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    create = AsyncMock(
        side_effect=[
            MagicMock(data=[MagicMock(embedding=[1.0], index=0)]),
            Exception("API Error"),
            MagicMock(data=[MagicMock(embedding=[3.0], index=0)]),
        ]
    )
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create

    embedder = OpenAIEmbeddings(api_key="my key", max_concurrency=2)

    with pytest.raises(
        EmbeddingsGenerationError, match="Failed to generate embedding with OpenAI"
    ):
        await embedder.async_embed_documents(
            ["a", "b", "c"], batch_size=1, max_documents=3
        )


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_sync_use_never_builds_async_client_and_aclose_is_noop(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    mock_openai.OpenAI.return_value.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[1.0, 2.0])],
    )

    embedder = OpenAIEmbeddings(api_key="my key")
    await embedder.aclose()  # no-op: async client was never created
    res = embedder.embed_query("my text")

    assert res == [1.0, 2.0]
    mock_openai.AsyncOpenAI.assert_not_called()


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_aclose_awaits_async_client_close(
    mock_import: Mock,
) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    mock_async_client = mock_openai.AsyncOpenAI.return_value
    mock_async_client.embeddings.create = AsyncMock(
        return_value=MagicMock(data=[MagicMock(embedding=[1.0, 2.0])])
    )
    mock_async_client.close = AsyncMock()

    embedder = OpenAIEmbeddings(api_key="my key")
    await embedder.async_embed_query("my text")
    await embedder.aclose()

    mock_async_client.close.assert_awaited_once()


@pytest.mark.asyncio
@patch("builtins.__import__")
async def test_openai_embedder_splits_http_client_kwargs(mock_import: Mock) -> None:
    mock_openai = get_mock_openai()
    mock_import.side_effect = create_selective_import_mock(mock_openai)
    http_client = httpx.AsyncClient()

    embedder = OpenAIEmbeddings(api_key="my key", http_client=http_client)

    # Sync construction routes the async http_client away from the sync client
    # and never builds the async SDK client
    mock_openai.OpenAI.assert_called_once_with(api_key="my key")
    mock_openai.AsyncOpenAI.assert_not_called()

    create = AsyncMock(return_value=MagicMock(data=[MagicMock(embedding=[1.0, 2.0])]))
    mock_openai.AsyncOpenAI.return_value.embeddings.create = create
    await embedder.async_embed_query("my text")

    mock_openai.AsyncOpenAI.assert_called_once_with(
        api_key="my key", http_client=http_client
    )
