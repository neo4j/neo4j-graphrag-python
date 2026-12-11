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

from __future__ import annotations

import abc
import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Optional

from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.exceptions import EmbeddingsGenerationError
from neo4j_graphrag.utils.http_client import split_http_client_kwargs
from neo4j_graphrag.utils.rate_limit import (
    RateLimitHandler,
    async_rate_limit_handler,
    rate_limit_handler,
)

if TYPE_CHECKING:
    import openai
    import openai.types


class BaseOpenAIEmbeddings(Embedder, abc.ABC):
    """
    Abstract base class for OpenAI embeddings.
    """

    client: openai.OpenAI

    def __init__(
        self,
        model: str = "text-embedding-ada-002",
        rate_limit_handler: Optional[RateLimitHandler] = None,
        max_concurrency: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            model (str): The name of the OpenAI text embedding model to use.
            rate_limit_handler (Optional[RateLimitHandler]): Handler for rate limiting.
                Defaults to retry with exponential backoff.
            max_concurrency (Optional[int]): Maximum number of in-flight async
                requests. Defaults to None (unbounded).
            kwargs (Any): All other parameters will be passed to the SDK client
                constructors. ``http_client`` is routed to the sync or async client
                depending on its type, so a single kwargs dict can safely configure
                both.
        """
        try:
            import openai
        except ImportError:
            raise ImportError(
                """Could not import openai python client.
                Please install it with `pip install "neo4j-graphrag[openai]"`."""
            )
        super().__init__(rate_limit_handler)
        self.openai = openai
        self.model = model
        self.max_concurrency = max_concurrency
        self._async_client: Optional[openai.AsyncOpenAI] = None
        self._semaphore: Optional[asyncio.Semaphore] = None
        sync_kwargs, async_kwargs = split_http_client_kwargs(kwargs)
        self._async_kwargs = async_kwargs
        self.client = self._initialize_client(**sync_kwargs)

    @abc.abstractmethod
    def _initialize_client(self, **kwargs: Any) -> Any:
        """
        Initialize the OpenAI client.
        Must be implemented by subclasses.
        """
        pass

    def _initialize_async_client(self, **kwargs: Any) -> openai.AsyncOpenAI:
        """
        Initialize the async OpenAI client.
        Optional hook: subclasses supporting native async implement it,
        sync-only subclasses keep this default.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support native async embeddings."
        )

    def _get_async_client(self) -> openai.AsyncOpenAI:
        """
        Lazily create the async client (and the concurrency semaphore) on first
        async use, so sync-only usage never constructs them. Both are built in
        local variables first, so a failure (for example a negative
        ``max_concurrency``) leaves the embedder untouched rather than half
        initialized.
        """
        if self._async_client is None:
            client = self._initialize_async_client(**self._async_kwargs)
            semaphore = (
                asyncio.Semaphore(self.max_concurrency)
                if self.max_concurrency is not None
                else None
            )
            self._async_client = client
            self._semaphore = semaphore
        return self._async_client

    async def _create_embeddings(
        self, input: str | list[str], **kwargs: Any
    ) -> openai.types.CreateEmbeddingResponse:
        """
        Call the embeddings endpoint, bounded by the concurrency semaphore
        when ``max_concurrency`` is set.
        """
        client = self._get_async_client()
        async with self._semaphore or contextlib.nullcontext():
            return await client.embeddings.create(
                input=input, model=self.model, **kwargs
            )

    @rate_limit_handler
    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """
        Generate embeddings for a given query using an OpenAI text embedding model.

        Args:
            text (str): The text to generate an embedding for.
            **kwargs (Any): Additional arguments to pass to the OpenAI embedding generation function.
        """
        try:
            response = self.client.embeddings.create(
                input=text, model=self.model, **kwargs
            )
            embedding: list[float] = response.data[0].embedding
            return embedding
        except Exception as e:
            raise EmbeddingsGenerationError(
                f"Failed to generate embedding with OpenAI: {e}"
            ) from e

    @async_rate_limit_handler
    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """
        Generate embeddings for a given query using an OpenAI text embedding model,
        via the native async client.

        Args:
            text (str): The text to generate an embedding for.
            **kwargs (Any): Additional arguments to pass to the OpenAI embedding generation function.
        """
        try:
            response = await self._create_embeddings(input=text, **kwargs)
            embedding: list[float] = response.data[0].embedding
            return embedding
        except Exception as e:
            raise EmbeddingsGenerationError(
                f"Failed to generate embedding with OpenAI: {e}"
            ) from e

    @async_rate_limit_handler
    async def _async_embed_chunk(
        self, texts: list[str], **kwargs: Any
    ) -> list[list[float]]:
        """
        Embed one chunk of texts in a single request, validating that the
        response carries exactly one embedding per input, in input order.
        """
        try:
            response = await self._create_embeddings(input=texts, **kwargs)
        except Exception as e:
            raise EmbeddingsGenerationError(
                f"Failed to generate embedding with OpenAI: {e}"
            ) from e
        if len(response.data) != len(texts):
            raise EmbeddingsGenerationError(
                f"Expected {len(texts)} embeddings, got {len(response.data)}"
            )
        data = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in data]

    async def async_embed_document_chunks(
        self, texts: list[str], *, batch_size: Optional[int] = None, **kwargs: Any
    ) -> AsyncIterator[tuple[int, list[list[float]]]]:
        """
        Stream embeddings for many texts, yielding ``(start_index, vectors)``
        for each ``batch_size``-sized chunk of the input, in input order, as
        chunks complete. Requests run in a fixed-size worker pool of at most
        ``max_concurrency`` workers.

        Batching and streaming require ``max_concurrency`` to be set on the
        embedder: a ``ValueError`` is raised before the async client is
        created otherwise.

        Args:
            texts (list[str]): The texts to embed.
            batch_size (Optional[int]): Number of texts per request. Defaults to
                None (a single request for the whole list).
            **kwargs (Any): Additional arguments to pass to the OpenAI embedding generation function.
        """
        if self.max_concurrency is None:
            raise ValueError(
                "Batching and streaming embeddings require max_concurrency to "
                "be set on the embedder."
            )
        if not texts:
            return
        starts: list[int] = []
        chunks: list[list[str]] = []
        step = batch_size if batch_size is not None else len(texts)
        for start in range(0, len(texts), step):
            chunks.append(texts[start : start + step])
            starts.append(start)
        queue: asyncio.Queue[Optional[int]] = asyncio.Queue()
        for i in range(len(chunks)):
            queue.put_nowait(i)
        done = [asyncio.Event() for _ in chunks]
        vectors: dict[int, list[list[float]]] = {}
        failure: list[Exception] = []

        async def worker() -> None:
            while True:
                i = await queue.get()
                if i is None:
                    return
                try:
                    vectors[i] = await self._async_embed_chunk(chunks[i], **kwargs)
                except Exception as e:
                    failure.append(e)
                    for event in done:
                        event.set()
                    raise
                done[i].set()

        num_workers = min(self.max_concurrency, len(chunks))
        workers = [asyncio.create_task(worker()) for _ in range(num_workers)]
        try:
            for i, chunk in enumerate(chunks):
                await done[i].wait()
                if failure:
                    raise failure[0]
                yield (starts[i], vectors[i])
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    async def async_embed_documents(
        self,
        texts: list[str],
        *,
        max_documents: int,
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """
        Embed many texts, collected in input order from the chunk stream of
        ``async_embed_document_chunks``. ``max_documents`` bounds the batch
        size of the call; all embeddings are returned, or the call raises
        without a partial result.

        Args:
            texts (list[str]): The texts to embed.
            max_documents (int): Upper bound on the number of texts; raises
                ``ValueError`` if ``len(texts)`` exceeds it or if it is not
                positive.
            batch_size (Optional[int]): Number of texts per request. Defaults to
                None (a single request for the whole list).
            **kwargs (Any): Additional arguments to pass to the OpenAI embedding generation function.
        """
        if max_documents <= 0:
            raise ValueError(f"max_documents must be positive, got {max_documents}")
        if len(texts) > max_documents:
            raise ValueError(
                f"len(texts) ({len(texts)}) exceeds max_documents ({max_documents})"
            )
        if not texts:
            return []
        embeddings: list[list[float]] = []
        async for _, vectors in self.async_embed_document_chunks(
            texts, batch_size=batch_size, **kwargs
        ):
            embeddings.extend(vectors)
        return embeddings

    async def aclose(self) -> None:
        """
        Close the async client if it was created; no-op otherwise.
        """
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None
            self._semaphore = None

    @property
    def embedding_model_name(self) -> str:
        return self.model


class OpenAIEmbeddings(BaseOpenAIEmbeddings):
    """
    OpenAI embeddings class.
    This class uses the OpenAI python client to generate embeddings for text data.

    Args:
        model (str): The name of the OpenAI embedding model to use. Defaults to "text-embedding-ada-002".
        kwargs: All other parameters will be passed to the openai.OpenAI init.
    """

    def _initialize_client(self, **kwargs: Any) -> Any:
        return self.openai.OpenAI(**kwargs)

    def _initialize_async_client(self, **kwargs: Any) -> openai.AsyncOpenAI:
        client: openai.AsyncOpenAI = self.openai.AsyncOpenAI(**kwargs)
        return client


class AzureOpenAIEmbeddings(BaseOpenAIEmbeddings):
    """
    Azure OpenAI embeddings class.
    This class uses the Azure OpenAI python client to generate embeddings for text data.

    Args:
        model (str): The name of the Azure OpenAI embedding model to use. Defaults to "text-embedding-ada-002".
        kwargs: All other parameters will be passed to the openai.AzureOpenAI init.
    """

    def _initialize_client(self, **kwargs: Any) -> Any:
        return self.openai.AzureOpenAI(**kwargs)

    def _initialize_async_client(self, **kwargs: Any) -> openai.AsyncOpenAI:
        client: openai.AsyncOpenAI = self.openai.AsyncAzureOpenAI(**kwargs)
        return client
