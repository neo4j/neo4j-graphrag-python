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

from __future__ import annotations

import os
from typing import Any, Optional

from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.exceptions import EmbeddingsGenerationError
from neo4j_graphrag.utils.rate_limit import (
    RateLimitHandler,
    async_rate_limit_handler,
    rate_limit_handler,
)

ASSETFEED_BASE_URL = "https://api.assetfeed.com/api/v1/models"
ASSETFEED_DIMENSIONS = (1024, 512, 256)


class AssetFeedEmbeddings(Embedder):
    """
    AssetFeed embeddings class.
    The AssetFeed embeddings API uses the OpenAI request format, so this class
    uses the OpenAI Python client with the AssetFeed base URL. Text is sent as a
    query (``input_type="query"``), which is how retrievers use an embedder.

    Args:
        model (str): The name of the AssetFeed embedding model to use. Defaults to "assetfeed/assetfeed-embed-v1".
        dimensions (int): Size of the returned vectors: 1024, 512 or 256. Defaults to 1024.
        rate_limit_handler (Optional[RateLimitHandler]): Handler for rate limiting.
        kwargs: All other parameters are passed to the ``openai.OpenAI`` and ``openai.AsyncOpenAI`` init.
            ``api_key`` defaults to the ``ASSETFEED_API_KEY`` env var, ``base_url`` to the AssetFeed API.
    """

    def __init__(
        self,
        model: str = "assetfeed/assetfeed-embed-v1",
        dimensions: int = 1024,
        rate_limit_handler: Optional[RateLimitHandler] = None,
        **kwargs: Any,
    ) -> None:
        try:
            import openai
        except ImportError:
            raise ImportError(
                """Could not import openai python client.
                Please install it with `pip install "neo4j-graphrag[openai]"`."""
            )
        if dimensions not in ASSETFEED_DIMENSIONS:
            raise ValueError(
                f"dimensions must be one of {ASSETFEED_DIMENSIONS}, got {dimensions}."
            )
        super().__init__(rate_limit_handler)
        self.model = model
        self.dimensions = dimensions
        kwargs.setdefault("api_key", os.getenv("ASSETFEED_API_KEY"))
        kwargs.setdefault("base_url", ASSETFEED_BASE_URL)
        self.client = openai.OpenAI(**kwargs)
        self.async_client = openai.AsyncOpenAI(**kwargs)

    def _request(self, text: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs = dict(kwargs)
        extra_body = {"input_type": "query", **kwargs.pop("extra_body", {})}
        return {
            "input": text,
            "model": self.model,
            "dimensions": self.dimensions,
            "encoding_format": "float",
            "extra_body": extra_body,
            **kwargs,
        }

    @rate_limit_handler
    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """
        Generate embeddings for a given query using an AssetFeed text embedding model.

        Args:
            text (str): The text to generate an embedding for.
            **kwargs (Any): Additional arguments to pass to the OpenAI embeddings create call.
        """
        try:
            response = self.client.embeddings.create(**self._request(text, kwargs))
            embedding: list[float] = response.data[0].embedding
        except Exception as e:
            raise EmbeddingsGenerationError(
                f"Failed to generate embedding with AssetFeed: {e}"
            ) from e
        return embedding

    @async_rate_limit_handler
    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """
        Asynchronously generate embeddings for a given query using an AssetFeed text embedding model.

        Args:
            text (str): The text to generate an embedding for.
            **kwargs (Any): Additional arguments to pass to the OpenAI embeddings create call.
        """
        try:
            response = await self.async_client.embeddings.create(
                **self._request(text, kwargs)
            )
            embedding: list[float] = response.data[0].embedding
        except Exception as e:
            raise EmbeddingsGenerationError(
                f"Failed to generate embedding with AssetFeed: {e}"
            ) from e
        return embedding

    @property
    def embedding_model_name(self) -> str:
        return self.model
