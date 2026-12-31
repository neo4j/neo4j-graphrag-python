"""Search a code vector index and return covering tests without a hosted embedding API.

Use an existing test database with (:Function {path, embedding})<-[:COVERS]-(:Test {name}).
Create the cosine vector index `function_embeddings` on :Function(embedding) with 1024
components. Embed source text without the query instruction using the same model below.
Install neo4j-graphrag, fastembed>=0.10.0 and onnxruntime>=1.23. First model download
is about 1.1 GB. Only the query vector goes to Neo4j. This example does not write data.
"""

import os

import neo4j
from fastembed import TextEmbedding
from neo4j_graphrag.retrievers import VectorCypherRetriever

RETRIEVAL_QUERY = """
OPTIONAL MATCH (t:Test)-[:COVERS]->(node)
RETURN node.path AS path, collect(DISTINCT t.name) AS tests, score
ORDER BY score DESC
"""


def search(driver: neo4j.Driver, model: TextEmbedding, question: str):
    instruction = (
        "Instruct: Given a code search query about a repository, "
        "retrieve the source code file that must be read or edited\nQuery:"
    )
    vector = next(iter(model.query_embed([instruction + question])))
    retriever = VectorCypherRetriever(
        driver=driver,
        index_name="function_embeddings",
        retrieval_query=RETRIEVAL_QUERY,
    )
    return retriever.search(query_vector=vector.tolist(), top_k=3)


if __name__ == "__main__":
    with neo4j.GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    ) as driver:
        embedder = TextEmbedding("papr-ai/papr-embed-code-1-0.6b-Q")
        print(search(driver, embedder, "Where are invoice totals calculated?"))
