from langchain_huggingface import HuggingFaceEmbeddings
import asyncio

print("Generating Vectors....")

async def Embedding(text):
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vector = embedding.embed_query(text=text)
    print(vector)

asyncio.run(Embedding("hey wassup"))