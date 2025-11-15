from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

documents=[
    "Virat Kohli Known for his aggressive style and leadership.",
    "Rohit Sharma Known for his elegant strokeplay and calm captaincy.",
    "Jasprit Bumrah Known for his deadly yorkers and unique bowling action.",
    "Ravindra Jadeja Known for his sharp fielding and all-round abilities.",
    "MS Dhoni Known for his cool temperament and brilliant finishing skills."
]

qs = "tell me about virat kohli"

doc_embedding = embeddings.embed_documents(documents)
qs_embedding = embeddings.embed_query(qs)

score = cosine_similarity([qs_embedding],doc_embedding)

index, score = sorted(list(enumerate(score)),key=lambda x:x[1])[-1]

print(qs)
print(documents[index])
print("score:",score)
