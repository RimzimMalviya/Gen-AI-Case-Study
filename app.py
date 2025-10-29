import os
import streamlit as st
import requests
import logging
from dotenv import load_dotenv

# LangChain imports
from langchain_openai import AzureChatOpenAI, OpenAIEmbeddings
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.memory import ConversationBufferMemory

from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, AIMessage
import pinecone

# -------------------------------------------------------------------
# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Load .env variables
load_dotenv()

# -------------------------------------------------------------------
# Environment Variables
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
AZURE_OPENAI_TEMPERATURE = float(os.getenv("AZURE_OPENAI_TEMPERATURE", 0.7))
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")

# -------------------------------------------------------------------
# Initialize Pinecone
logging.info("Initializing Pinecone...")
try:
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key="YOUR_API_KEY")

    # Example: create an index
    pc.create_index(
        name="example-index",
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

    # Example: connect to existing index
    index = pc.Index("example-index")

    # Example: upsert data
    index.upsert(vectors=[
        ("id1", [0.1, 0.2, 0.3])
    ])


    index = pc.Index('career-guidance-index')

    embeddings = OpenAIEmbeddings(
        model=AZURE_OPENAI_DEPLOYMENT,
        api_key=AZURE_OPENAI_API_KEY
    )

    logging.info("Pinecone connected successfully.")
except Exception as e:
    logging.error(f"Error initializing Pinecone: {e}")

# -------------------------------------------------------------------
# Streamlit UI setup
st.set_page_config(page_title="CareerBuilder AI", layout="centered")
st.title("🎓 CareerBuilder AI Assistant")
st.write("Your personalized AI career mentor powered by Azure OpenAI, Pinecone & LangChain.")

# -------------------------------------------------------------------
# Initialize LLM and memory
try:
    llm = AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
        temperature=AZURE_OPENAI_TEMPERATURE,
    )

    history = ChatMessageHistory()
    memory = ConversationBufferMemory(chat_memory=history, return_messages=False)
    logging.info("LLM and memory initialized successfully.")
except Exception as e:
    logging.error(f"Error setting up LLM: {e}")

# -------------------------------------------------------------------
# Prompt Template
career_prompt = ChatPromptTemplate.from_template("""
You are an AI Career Advisor. Understand the user's background, interests, and goals.
Then recommend suitable career paths and a step-by-step learning roadmap.

User input: {user_input}
""")

# -------------------------------------------------------------------
# Helper functions
def fetch_latest_news(query="technology OR jobs OR AI", num_articles=5):
    """Fetch latest news from NewsAPI."""
    url = f"https://newsapi.org/v2/everything?q={query}&sortBy=publishedAt&apiKey={NEWS_API_KEY}"
    response = requests.get(url)
    articles = response.json().get("articles", [])[:num_articles]
    if not articles:
        return "No recent articles found."
    summaries = [f"- {a['title']} ({a['source']['name']})" for a in articles]
    return "\n".join(summaries)

def get_career_response(user_input: str) -> str:
    """Generate AI-based career guidance using AzureChatOpenAI."""
    memory.chat_memory.add_message(HumanMessage(content=user_input))
    prompt = career_prompt.format(user_input=user_input)
    response = llm.invoke(prompt)
    reply = getattr(response, "content", str(response))
    memory.chat_memory.add_message(AIMessage(content=reply))
    return reply

def match_job_listings(skills: str) -> str:
    """Search Pinecone for job matches."""
    try:
        query_vector = embeddings.embed_query(skills)
        results = index.query(vector=query_vector, top_k=5, include_metadata=True)
        listings = []
        for match in results["matches"]:
            meta = match["metadata"]
            listings.append(f"- {meta.get('title')} at {meta.get('company')} ({meta.get('location')})\n  Apply: {meta.get('url')}")
        return "\n".join(listings) if listings else "No job listings found."
    except Exception as e:
        logging.error(f"Error fetching job listings: {e}")
        return "Error fetching job listings."

# -------------------------------------------------------------------
# Streamlit UI Sections

# 💬 Chat Assistant
st.subheader("💬 Career Chat Assistant")
user_input = st.text_input("Ask your career question:")

if "messages" not in st.session_state:
    st.session_state.messages = []

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    response = get_career_response(user_input)
    st.session_state.messages.append({"role": "assistant", "content": response})

for msg in st.session_state.messages:
    st.markdown(f"**{'🧑 You' if msg['role']=='user' else '🤖 AI'}:** {msg['content']}")

# 🎯 Role Matcher
st.subheader("🎯 Find Matching Roles")
skills_input = st.text_area("Enter your skills/interests (e.g., Python, AI, Cloud):")
if st.button("Find Roles"):
    if skills_input:
        st.write(match_job_listings(skills_input))
    else:
        st.warning("Please enter your skills first!")

# 🛤️ Career Path Generator
st.subheader("🛤️ Career Path Generator")
role_input = st.text_input("Enter the role you want to explore:")
if st.button("Generate Path"):
    if role_input:
        roadmap = get_career_response(role_input)
        st.success("Your Personalized Career Roadmap:")
        st.write(roadmap)
    else:
        st.warning("Please enter a role first!")

# 📰 Industry News
st.subheader("📰 Latest Industry News")
if st.button("Fetch News"):
    st.success("Here are the latest articles:")
    st.write(fetch_latest_news())
