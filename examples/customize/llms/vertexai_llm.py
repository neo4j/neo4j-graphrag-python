from neo4j_graphrag.llm import LLMResponse, VertexAILLM

llm = VertexAILLM(
    model_name="gemini-3.8-flash",
    # add here any argument that will be passed to the
    # vertexai.generative_models.GenerativeModel client
)
res: LLMResponse = llm.invoke(
    "say something",
    system_instruction="You are living in 3000 where AI rules the world",
)
print(res.content)
