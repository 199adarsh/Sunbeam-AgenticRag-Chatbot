import os
import streamlit as st
import chromadb

from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from langchain_docling.loader import DoclingLoader, ExportType
from langchain_ollama import OllamaEmbeddings
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
# ==========================================
# CONFIGURATION
# ==========================================
load_dotenv()
st.set_page_config(
    page_title="Sunbeam AI Chatbot",
    page_icon="🎓",
    layout="centered"
)
BASE_DIR = Path(__file__).parent

COURSE_FOLDER = str(BASE_DIR / "sunbeam_courses")
VECTDB_PATH = str(BASE_DIR / "sunbeam_courses" / "chromadb")
VECT_COLLECTION = "courses"
# ==========================================
# DATETIME TOOL
# ==========================================
@tool
def get_datetime() -> str:
    """Returns the current system date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# ==========================================
# INITIALIZE MODELS AND DATABASE
# ==========================================
@st.cache_resource
def initialize_chatbot():
    # Check API key
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise ValueError("GROQ_API_KEY is missing in .env file.")
    # Initialize ChromaDB
    db = chromadb.PersistentClient(path=VECTDB_PATH)
    course_db = db.get_or_create_collection(
        name=VECT_COLLECTION
    )
    # Initialize embedding model
    embedding_model = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )
    # Initialize Groq LLM
    chat_model = init_chat_model(
        model="groq:qwen/qwen3.8-27b",
        api_key=groq_key,
        temperature=0
    )
    # Load and store course documents if collection is empty
    if course_db.count() == 0:
        folder = Path(COURSE_FOLDER)
        files = [
            str(file)
            for file in folder.glob("*.txt")
        ]
        if not files:
            raise FileNotFoundError(
                f"No TXT course files found in {COURSE_FOLDER}"
            )

        loader = DoclingLoader(
            file_path=files,
            export_type=ExportType.MARKDOWN
        )

        docs = loader.load()

        courses_text = [
            doc.page_content
            for doc in docs
        ]
        courses_metadata = [
            {
                str(key): value
                for key, value in doc.metadata.items()
                if isinstance(value, (str, int, float, bool))
            }
            for doc in docs
        ]
        courses_id = [
            f"C{i}"
            for i in range(1, len(docs) + 1)
        ]
        document_vectors = embedding_model.embed_documents(
            courses_text
        )
        course_db.add(
            ids=courses_id,
            metadatas=courses_metadata,
            embeddings=document_vectors,
            documents=courses_text
        )
    # Create LangChain Agent
    ai_agent = create_agent(
        model=chat_model,
        tools=[get_datetime],
        system_prompt="""
        You are Sunbeam, a helpful course assistant.
        Rules:
        - Answer course questions using only the provided context.
        - Never guess course details, fees or dates.
        - For time-sensitive questions, call get_datetime.
        - Never guess the current date or time.
        - Never expose internal tool operations.
        - If information is missing, say:
          Requested information is not available.
        - Keep answers short and clear.
        """
    )
    return embedding_model, course_db, ai_agent
# ==========================================
# RETRIEVE COURSE INFORMATION
# ==========================================
def retrieve_courses(question, embedding_model, course_db):
    embedded_question = embedding_model.embed_query(
        question
    )
    retrieved_results = course_db.query(
        query_embeddings=[embedded_question],
        n_results=3
    )
    documents = retrieved_results.get("documents", [[]])[0]
    if not documents:
        return "No relevant course information found."
    context = "\n\n".join(documents)
    return context
# ==========================================
# STREAM AGENT RESPONSE
# ==========================================
def generate_response(question, context, ai_agent):
    prompt = f"""
    Answer the question using only the course context below.

    Rules:
    - Return only the requested information.
    - Ignore unrelated courses.
    - Never mix details from different courses.
    - Never assume admissions are open without evidence.
    - Use get_datetime for time-sensitive questions.
    - If information is missing, say:
      "Requested information is not available."
    - Use plain text and short bullet points.
    - Do not show reasoning or internal tool calls.
    - Keep the answer concise.

    Course Context:
    {context}

    Question:
    {question}
    """

    for chunk, metadata in ai_agent.stream(
        {"messages": [("user", prompt)]},
        stream_mode="messages"
    ):
        if metadata.get("langgraph_node") == "model":
            if chunk.content and not chunk.tool_call_chunks:
                if isinstance(chunk.content, str):
                    yield chunk.content
# ==========================================
# STREAMLIT USER INTERFACE
# ==========================================
st.title("🎓 Sunbeam AI Chatbot")
st.caption(
    "Your AI assistant for Sunbeam courses, "
    "syllabus, duration and course information."
)
st.divider()
# Initialize chatbot
try:
    with st.spinner("Initializing Sunbeam AI Assistant..."):
        embedding_model, course_db, ai_agent = initialize_chatbot()
    st.success("Sunbeam AI Assistant is ready!")

except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
# Sidebar
with st.sidebar:
    st.header("Sunbeam AI")
    st.write("Ask me anything about Sunbeam courses.")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("Powered by LangChain, Groq, Ollama and ChromaDB.")
# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
# User input
question = st.chat_input(
    "Ask something about Sunbeam courses..."
)
if question:
    # Display user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )
    with st.chat_message("user"):
        st.markdown(question)
    # Generate assistant response
    with st.chat_message("assistant"):
        try:
            context = retrieve_courses(
                question,
                embedding_model,
                course_db
            )
            answer = st.write_stream(
                generate_response(
                    question,
                    context,
                    ai_agent
                )
            )
            if not answer:
                answer = "Requested information is not available."
                st.markdown(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )
        except Exception as e:
            st.error(f"Chatbot Error: {e}")