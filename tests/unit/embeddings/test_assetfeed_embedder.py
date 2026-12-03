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
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from neo4j_graphrag.embeddings.assetfeed import AssetFeedEmbeddings
from neo4j_graphrag.exceptions import EmbeddingsGenerationError


def _response(embedding: list[float]) -> MagicMock:
    return MagicMock(data=[MagicMock(embedding=embedding)])


@patch("openai.AsyncOpenAI")
@patch("openai.OpenAI")
def test_assetfeed_embedder_happy_path(
    mock_client: MagicMock,
    mock_async_client: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ASSETFEED_API_KEY", "env-key")
    mock_client.return_value.embeddings.create.return_value = _response([1.0, 2.0])
    embedder = AssetFeedEmbeddings(dimensions=512)

    assert embedder.embed_query("my text") == [1.0, 2.0]
    assert embedder.embedding_model_name == "assetfeed/assetfeed-embed-v1"
    init = mock_client.call_args.kwargs
    assert init["api_key"] == "env-key"
    assert init["base_url"] == "https://api.assetfeed.com/api/v1/models"
    mock_client.return_value.embeddings.create.assert_called_once_with(
        input="my text",
        model="assetfeed/assetfeed-embed-v1",
        dimensions=512,
        encoding_format="float",
        extra_body={"input_type": "query"},
    )


@patch("openai.AsyncOpenAI")
@patch("openai.OpenAI")
@pytest.mark.asyncio
async def test_assetfeed_embedder_async(
    mock_client: MagicMock, mock_async_client: MagicMock
) -> None:
    mock_async_client.return_value.embeddings.create = AsyncMock(
        return_value=_response([3.0])
    )
    embedder = AssetFeedEmbeddings(api_key="k", base_url="https://example.test/v1")
    assert await embedder.async_embed_query("my text") == [3.0]
    assert mock_async_client.call_args.kwargs["base_url"] == "https://example.test/v1"


@patch("openai.AsyncOpenAI")
@patch("openai.OpenAI")
def test_assetfeed_embedder_wraps_errors(
    mock_client: MagicMock, mock_async_client: MagicMock
) -> None:
    mock_client.return_value.embeddings.create.side_effect = Exception("boom")
    embedder = AssetFeedEmbeddings(api_key="k")
    with pytest.raises(EmbeddingsGenerationError, match="boom"):
        embedder.embed_query("my text")


def test_assetfeed_embedder_rejects_unsupported_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        AssetFeedEmbeddings(dimensions=768, api_key="k")


@patch("builtins.__import__", side_effect=ImportError)
def test_assetfeed_embedder_missing_dependency(mock_import: MagicMock) -> None:
    with pytest.raises(ImportError):
        AssetFeedEmbeddings()
