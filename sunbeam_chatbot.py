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
def get_datetime() -> str:
    """Returns the current system date and time."""
    print("[DateTime Tool Called]")
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

tools = [get_datetime]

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
