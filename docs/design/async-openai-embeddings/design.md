# Design: Native async OpenAI embeddings

Feature slug: `async-openai-embeddings`
Source: [neo4j/neo4j-graphrag-python#785](https://github.com/neo4j/neo4j-graphrag-python/issues/785)
Status: designed, not charted (`/gbuild-plan async-openai-embeddings` decomposes this)

## Destination

OpenAI and Azure OpenAI embedders natively serve concurrent async ingestion via
`async_embed_query` on `AsyncOpenAI`/`AsyncAzureOpenAI` — plus an opt-in
`async_embed_documents` batch API — with no `asyncio.to_thread` fallback, while
the sync API is unchanged.

## Scope

In scope:

- Native `async_embed_query` on `BaseOpenAIEmbeddings`, served by a lazy
  `AsyncOpenAI` (in `OpenAIEmbeddings`) or `AsyncAzureOpenAI` (in
  `AzureOpenAIEmbeddings`) client.
- Optional `max_concurrency` constructor kwarg bounding in-flight async
  requests with a shared semaphore; default unbounded.
- `async_embed_documents(texts: list[str], **kwargs) -> list[list[float]]` on
  `BaseOpenAIEmbeddings` only, sending multiple inputs per request, with an
  optional `batch_size` kwarg (default `None` = one request) that splits the
  input into chunks run concurrently under the same semaphore.
- Lazy async-client creation and an `aclose()` cleanup method.
- `http_client`/kwargs handling via the existing `split_http_client_kwargs`
  helper, so one constructor kwargs dict safely configures both clients.
- Unit tests for both OpenAI and Azure paths; CHANGELOG entry under `Next`.

Out of scope:

- A new standalone `AsyncOpenAIEmbeddings` public class.
- Batch or native-async changes to any other provider embedder, or a generic
  batch method on the `Embedder` base class.
- `TextChunkEmbedder` / pipeline internals switching to batch automatically —
  batch is opt-in for callers.
- A batching interface for the sync `embed_query` path.
- Any behavior change to the existing sync API, defaults or error types.

## What the analysis found

- `BaseOpenAIEmbeddings` (`src/neo4j_graphrag/embeddings/openai.py`) implements
  only sync `embed_query` with `openai.OpenAI`. The `Embedder` base's
  `async_embed_query` default wraps that sync call in `asyncio.to_thread`,
  which is the bottleneck #785 measures: ~8.9× slower than a native
  `AsyncOpenAI` implementation on a 24-text ingestion benchmark.
- The rate-limit machinery already supports async:
  `async_rate_limit_handler` (`src/neo4j_graphrag/utils/rate_limit.py`)
  converts provider 429 patterns to `RateLimitError` and retries via tenacity.
- `OpenAILLM`/`AzureOpenAILLM` (`src/neo4j_graphrag/llm/openai_llm.py`) are the
  in-repo pattern for building both sync and async SDK clients from one kwargs
  dict (`split_http_client_kwargs`) and exposing `aclose()`.
- `OllamaEmbeddings` is the in-repo pattern for a native async embedder: one
  class, `async_embed_query` decorated with `async_rate_limit_handler`.
- `docs/source/api.rst` autoclasses the embedders, so new methods need no new
  docs page; a CHANGELOG entry (and optionally a short user-guide snippet) is
  enough.

## Interface sketch

```python
class BaseOpenAIEmbeddings(Embedder, abc.ABC):
    def __init__(
        self,
        model: str = "text-embedding-ada-002",
        rate_limit_handler: Optional[RateLimitHandler] = None,
        max_concurrency: Optional[int] = None,
        **kwargs: Any,
    ) -> None: ...

    # existing sync method: unchanged
    @rate_limit_handler
    def embed_query(self, text: str, **kwargs: Any) -> list[float]: ...

    @async_rate_limit_handler
    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """Native async single-text embedding (overrides the to_thread default)."""

    async def async_embed_documents(
        self, texts: list[str], *, batch_size: Optional[int] = None, **kwargs: Any
    ) -> list[list[float]]:
        """Embed many texts, optionally split into `batch_size`-sized
        requests run concurrently under the same semaphore."""

    async def aclose(self) -> None:
        """Close the async client if it was created; no-op otherwise."""

    # existing sync hook stays abstract; async hook is optional so existing
    # sync-only subclasses keep working:
    def _initialize_async_client(self, **kwargs: Any) -> Any:
        raise NotImplementedError(...)
```

- `OpenAIEmbeddings._initialize_async_client` → `openai.AsyncOpenAI(**async_kwargs)`.
- `AzureOpenAIEmbeddings._initialize_async_client` → `openai.AsyncAzureOpenAI(**async_kwargs)`.
- The async client and the semaphore are created lazily on first async use;
  sync-only users never construct them.
- `max_concurrency` bounds both single calls (useful for `asyncio.gather`
  fans) and the concurrent chunk requests issued by `async_embed_documents`.
- The empty input list is a fast path: `async_embed_documents([])` returns
  `[]` without creating a client or issuing a request.
- Responses are validated for order/length (one embedding per input, in input
  order); any failure raises `EmbeddingsGenerationError` after the usual
  rate-limit conversion/retry — no partial result list is returned.

## Decisions

1. **Override `async_embed_query` on the existing classes, not a new
   `AsyncOpenAIEmbeddings` class.** Downstream consumers keep the embedder
   instance they already have, `AzureOpenAIEmbeddings` gets the same fix, and
   this matches the `OllamaEmbeddings` shape. The issue's separate-class sketch
   was ruled out because it forces every async consumer to change construction
   code and leaves the old class a to_thread trap.

2. **Optional `max_concurrency`, default unbounded.** Today's behavior has no
   cap, so a default cap would silently throttle existing callers; the SDK's
   connection pool and the rate-limit handler already govern load. The issue's
   hardcoded `64` remains trivially available as
   `OpenAIEmbeddings(..., max_concurrency=64)`. Ruled out: a built-in default
   of 64, and shipping no knob at all (bulk-ingestion callers need a way to
   bound in-flight requests).

3. **Lazy async client + `aclose()`.** Lazy keeps the constructor cheap and
   sync-only flows untouched (and keeps `test_openai_embedder_missing_dependency`-style
   behavior predictable); `aclose()` gives long-running ingestion jobs an
   explicit way to release the `httpx.AsyncClient`, mirroring the LLM classes.
   Ruled out: eager construction (wastes resources for sync-only users) and no
   cleanup (leaks under repeated embedder construction).

4. **Reuse `split_http_client_kwargs` for constructor kwargs.** One kwargs dict
   configures both clients, and an `httpx.Client` vs `AsyncClient` mismatch is
   routed correctly — the exact contract `OpenAILLM` already ships. Ruled out:
   passing kwargs as-is (breaks on `http_client`) and a new `async_` kwargs
   namespace (more API surface for no current need).

5. **Batch method named `async_embed_documents`, on the OpenAI classes only.**
   It matches the LangChain naming async consumers already know, and only the
   OpenAI embeddings API benefits from multi-input requests in this feature —
   a generic `Embedder`-level default loop would advertise batching where it
   wouldn't actually batch API calls. Ruled out: `async_embed_query_batch`
   naming, overloading `async_embed_query`'s input type, and a base-class
   sequential default.

6. **`batch_size` optional, default one request; chunks run concurrently.**
   Callers who know their token budget can split; the default stays the
   simplest possible shape (one API call for the whole list). Chunks share the
   `max_concurrency` semaphore rather than a separate mechanism. Ruled out:
   always-one-request (forces callers to pre-chunk) and a fixed default chunk
   size (opinionated without knowledge of token limits).

7. **All-or-nothing batch failures.** A failed chunk raises after rate-limit
   retry handling; no partial list is returned. This matches the sync method's
   fail-fast behavior and keeps the return type honest
   (`list[list[float]]`). Ruled out: partial-result exceptions and `None`
   placeholders, which push ordering/recovery complexity onto every caller.

8. **Pipelines keep per-chunk `async_embed_query`.** `TextChunkEmbedder` and
   friends don't silently switch request shape; batch is an explicit,
   opt-in API for ingestion authors.

## Testing shape

Unit tests live in `tests/unit/embeddings/test_openai_embedder.py` (mocking
the openai module as the existing sync tests do):

1. `async_embed_query` returns the same vector as `embed_query` for a mocked
   response, for both `OpenAIEmbeddings` and `AzureOpenAIEmbeddings`.
2. The async path uses `AsyncOpenAI`/`AsyncAzureOpenAI` (asserted on the mock),
   not a thread-pool fallback.
3. `max_concurrency` bounds in-flight requests (e.g. a deferred-response mock
   with a counter and `asyncio.gather`).
4. Rate-limit errors (429 patterns) are retried via the async handler and
   non-retryable errors raise `EmbeddingsGenerationError` without retries.
5. Lazy construction: sync-only use never constructs the async client;
   `aclose()` is a no-op when it was never created and closes it when it was.
6. `async_embed_documents` preserves input order, returns `[]` for `[]`,
   issues one request by default, `batch_size=3` over 8 texts issues
   ceil(8/3) requests, and a failing chunk raises with no partial result.

## Open questions

None. Everything that needed deciding is decided above; unknowns that would
only surface in code (exact SDK mock shapes, tenacity timing) are normal
implementation concerns for `/gbuild-plan` to chart, not design holes.
