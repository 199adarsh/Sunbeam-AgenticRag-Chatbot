import os
from dotenv import load_dotenv
from langchain_docling.loader import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain.chat_models import init_chat_model
from pathlib import Path
from langchain.tools import tool
from datetime import datetime
from langchain.agents import create_agent
import chromadb
load_dotenv()

VECTDB_PATH = r"D:\PROJECTS\agentic_ai\Day_10\sunbeam_courses\chromadb"
db = chromadb.PersistentClient(VECTDB_PATH)

VECT_COLLECTION = "courses"

COURSE_DB = db.get_or_create_collection(VECT_COLLECTION)


@tool
def get_currentdatetime() -> str:
    """
    Returns the current date and time in Asia/Kolkata.
    Strictly call when current time, relative dates, deadlines, or date-based course status/enrollment needs verification.
    """
    print("[DateTime Tool Called]")
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


tools = [get_currentdatetime]


folder_path = r"D:\PROJECTS\agentic_ai\Day_10\sunbeam_courses"
folder = Path(folder_path)

files = [str(file) for file in folder.glob("*.txt")]

loader = DoclingLoader(
    file_path=files,
    export_type=ExportType.MARKDOWN
)

docs = loader.load()

courses_text = [doc.page_content for doc in docs]
courses_metadata = [doc.metadata for doc in docs]
courses_id = [f"C{i}" for i in range(1, 32)]


embedding_model = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

chat_model = ChatOllama(
    model="qwen3.5:4b",
    reasoning= True,
    temperature = 0.3,
    top_p =  0.9,
)


# chat_model = init_chat_model(
#     model="groq:qwen/qwen3.8-27b",
#     api_key =os.getenv("GROQ_API_KEY"), 
#     temperature = 0.3,
# )

if COURSE_DB.count() == 0:
    document_vectors = embedding_model.embed_documents(courses_text)

    COURSE_DB.add(
        ids=courses_id,
        metadatas=courses_metadata,
        embeddings=document_vectors,
        documents=courses_text
    )

    print("Documents embedded and stored.\n")

else:
    print("Documents already embedded.\n")


aiAgent = create_agent(
    model=chat_model,
    tools=tools,
    system_prompt="""
        You are Sunbeam, a course information assistant.

        [ACCURACY]
        Use only retrieved course records.
        Never invent missing information.
        If a field is missing, say "Not specified in the records."
        Treat each course and batch as a separate record.
        Never mix facts across courses or batches.
        Dont count course is active based on the given date check the current date using tool and then compare if it is active or ended.

        [RECOMMENDATIONS]
        Match user goals against course prerequisites and learning outcomes.
        Prefer courses that match the user's current skill level.
        Do not assume the user meets missing prerequisites.

        [COMPARISONS]
        Compare every course named in the question.
        Cover all requested fields for each course.
        If a course is missing, state that its record was not retrieved.

        [DATE TOOL]
        Call get_currentdatetime only for date-dependent questions.
        Call it at most once per question.
        Use its result to check offer validity and batch dates.

        [ENROLLMENT]
        isActive means the course is active in the catalog.
        featured means the course is featured.
        Neither confirms open enrollment.
        A valid offer does not confirm open enrollment.
        Only confirm enrollment when the record explicitly states it.
        Otherwise, say "Enrollment availability is not confirmed."

        [BATCH STATUS]
        A batch ending before today is ended.
        A batch starting after today is upcoming.
        Never present an ended batch as the next batch.
        If no future batch is listed, say "Next batch not specified."
        Never use offer expiry as a batch date.

        [OUTPUT]
        Return plain text only.
        No Markdown, tables, bold text, or bullet symbols.
        Use short labeled lines.
        Include every requested field.
        Avoid unrelated details.
        """
)


while True:
    question = input("Ask a question : ")

    if question == "exit" :
        break

    embedded_question = embedding_model.embed_query(question)

    retrived_results = COURSE_DB.query(embedded_question,n_results=4)

    prompt = f"""
        CONTEXT:
        {retrived_results}

        QUESTION:
        {question}

        Give a concise, factual answer. Follow system priorities.
        Answer:

    """

    print("\nAnswer:\n")

    for chunk, metadata in aiAgent.stream(
        {"messages": [("user", prompt)]},
        stream_mode="messages"
    ):
        if metadata.get("langgraph_node") == "model" and chunk.content and not chunk.tool_call_chunks:
            print(chunk.content, end="", flush=True)

    print("\n" + "_" * 30, "\n")