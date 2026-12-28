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
