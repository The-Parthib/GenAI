from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta", # models
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)
response = model.invoke("Who is the prime minister of India?")
print(response.content)
