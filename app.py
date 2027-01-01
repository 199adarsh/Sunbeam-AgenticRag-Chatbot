import os
from pathlib import Path
from datetime import datetime

import streamlit as st
import chromadb

from dotenv import load_dotenv
from langchain_docling.loader import DoclingLoader, ExportType
from langchain_ollama import OllamaEmbeddings
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent

load_dotenv()

# Configuration
BASE_DIR = Path(__file__).parent
COURSE_FOLDER = BASE_DIR / "sunbeam_courses"
VECTDB_PATH = COURSE_FOLDER / "chromadb"

st.set_page_config(
    page_title="Sunbeam AI Chatbot",
    page_icon="🎓",
    layout="centered"
)


# Date and time tool
@tool
def get_datetime() -> str:
    """Returns the current system date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


tools = [get_datetime]


# Initialize chatbot
@st.cache_resource
def initialize_chatbot():

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY not found in .env file.")

    files = [str(file) for file in COURSE_FOLDER.glob("*.txt")]

    if not files:
        raise FileNotFoundError("No TXT course files found.")

    db = chromadb.PersistentClient(path=str(VECTDB_PATH))
    course_db = db.get_or_create_collection("courses")

    embedding_model = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    chat_model = init_chat_model(
        model="groq:qwen/qwen3.8-27b",
        api_key=os.getenv("GROQ_API_KEY")
    )

    if course_db.count() == 0:

        loader = DoclingLoader(
            file_path=files,
            export_type=ExportType.MARKDOWN
        )

        docs = loader.load()

        courses_text = [doc.page_content for doc in docs]
        courses_metadata = [doc.metadata for doc in docs]
        courses_id = [f"C{i}" for i in range(1, len(docs) + 1)]

        document_vectors = embedding_model.embed_documents(
            courses_text
        )

        course_db.add(
            ids=courses_id,
            metadatas=courses_metadata,
            embeddings=document_vectors,
            documents=courses_text
        )

    ai_agent = create_agent(
        model=chat_model,
        tools=tools,
        system_prompt="""
        You are Sunbeam, a course assistant.

        For questions about today, current time, or whether a course
        is running, call get_datetime before answering.

        Rules:
        - Call get_datetime for time-sensitive questions.
        - Never guess the current date or time.
        - Never expose raw tool outputs.
        - Never mention tool names or internal operations.
        - Use only retrieved context for course details.
        - Return only the final answer.
        - Keep answers short.
        """
    )

    return course_db, embedding_model, ai_agent


# Retrieve course context
def retrieve_courses(question, course_db, embedding_model):

    embedded_question = embedding_model.embed_query(question)

    results = course_db.query(
        query_embeddings=[embedded_question],
        n_results=3
    )

    documents = results.get("documents", [[]])[0]

    if not documents:
        return ""

    return "\n\n".join(documents)


# Generate response
def generate_response(question, course_db, embedding_model, ai_agent):

    retrieved_results = retrieve_courses(
        question,
        course_db,
        embedding_model
    )

    if not retrieved_results:
        return "Requested information is not available."

    prompt = f"""
    Answer the question using only the context below.

    Rules:
    - Return only the requested information.
    - Ignore unrelated courses.
    - Never mix details from different courses.
    - Never assume admissions are open without evidence.
    - Use get_datetime for time-sensitive questions.
    - If information is missing, say:
      "Requested information is not available."
    - Use plain text and short bullet points.
    - No introductions or conclusions.
    - Use DD-MMM-YYYY for dates.
    - Do not repeat the question.
    - Do not show reasoning or tool calls.
    - Return only the final answer.

    Context:
    {retrieved_results}

    Question:
    {question}

    Answer:
    """

    response = ""

    for chunk, metadata in ai_agent.stream(
        {"messages": [("user", prompt)]},
        stream_mode="messages"
    ):

        if (
            metadata.get("langgraph_node") == "model"
            and chunk.content
            and not chunk.tool_call_chunks
        ):
            response += chunk.content

    return response


# Streamlit interface
st.title("🎓 Sunbeam AI Chatbot")

st.caption(
    "Ask questions about Sunbeam courses, internships, "
    "syllabus, fees and eligibility."
)

try:
    with st.spinner("Initializing Sunbeam AI Assistant..."):

        course_db, embedding_model, ai_agent = initialize_chatbot()

    st.success("AI Assistant is ready!")

except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.header("Sunbeam AI")
    st.write("Course Information Assistant")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
question = st.chat_input("Ask about Sunbeam courses...")


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching course information..."):

            try:
                answer = generate_response(
                    question,
                    course_db,
                    embedding_model,
                    ai_agent
                )

                st.markdown(answer)

            except Exception as e:
                answer = f"Error generating response: {e}"
                st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
