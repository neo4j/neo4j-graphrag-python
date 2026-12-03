"""This example demonstrate how to embed a text into a vector
using the AssetFeed embeddings API (https://assetfeed.com/models/embeddings).
"""

from neo4j_graphrag.embeddings import AssetFeedEmbeddings

# set api key here or in the ASSETFEED_API_KEY env var
api_key = None

embedder = AssetFeedEmbeddings(
    model="assetfeed/assetfeed-embed-v1",
    dimensions=512,  # 1024, 512 or 256
    api_key=api_key,
)
res = embedder.embed_query("my question")
print(res[:10])
