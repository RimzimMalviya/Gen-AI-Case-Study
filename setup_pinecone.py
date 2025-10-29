import os, json, pinecone-client
from dotenv import load_dotenv
from langchain.embeddings.openai import OpenAIEmbeddings

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")

pinecone.init(api_key=PINECONE_API_KEY, environment="gcp-starter")
index_name = "careerbuilder-ai"

# Create index if not exists
if index_name not in pinecone.list_indexes():
    pinecone.create_index(index_name, dimension=1536)

index = pinecone.Index(index_name)
embedder = OpenAIEmbeddings(openai_api_key=AZURE_OPENAI_API_KEY)

# Load job role data
with open("roles_data.json", "r") as f:
    roles = json.load(f)

vectors = []
for role in roles:
    text = f"{role['role']} - {role['skills']}"
    embedding = embedder.embed_query(text)
    vectors.append((role["role"], embedding, {"skills": role["skills"]}))

index.upsert(vectors)
print("✅ Job roles uploaded successfully to Pinecone!")

