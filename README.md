# 🤖 Sunbeam AI Course Assistant

An AI-powered chatbot built using **Streamlit and Retrieval-Augmented Generation (RAG)** that helps users explore and understand courses offered by Sunbeam Institute.

Users can ask questions in natural language about courses, syllabus, duration, prerequisites, technologies, fees, and other course-related information. The chatbot retrieves relevant information from Sunbeam's official website and generates accurate, context-based responses using an LLM.

## 🚀 Project Overview

The **Sunbeam AI Course Assistant** is designed to make course discovery easier through an interactive conversational interface.

Instead of manually searching through multiple course pages, users can simply ask questions and get relevant answers from the chatbot.

### ✨ Key Features

- 💬 Interactive chatbot built with Streamlit.
- 🧠 Retrieval-Augmented Generation (RAG).
- 🌐 Course information fetched from the official Sunbeam website.
- 📚 Course details and descriptions stored in a searchable knowledge base.
- 🔍 Semantic search to retrieve relevant course information.
- 🤖 LLM-powered natural language responses.
- 🎯 Context-aware answers based on retrieved course data.
- ⚡ Real-time question-answering experience.

## 🏗️ How It Works

The application follows a Retrieval-Augmented Generation (RAG) pipeline.

1. **Data Collection:** Fetch course information from the official Sunbeam website.
2. **Data Processing:** Clean and prepare the extracted course information.
3. **Text Chunking:** Divide course content into smaller chunks.
4. **Embedding Generation:** Convert text chunks into vector embeddings.
5. **Vector Storage:** Store embeddings in a vector database.
6. **Retrieval:** Search for relevant course information based on the user's question.
7. **Answer Generation:** Provide the retrieved context to the LLM to generate a relevant answer.
8. **Display Response:** Show the generated answer through the Streamlit interface.

## 🔄 RAG Architecture

```text
       Sunbeam Official Website
          https://sunbeaminfo.in
                  |
                  v
          Data Extraction
                  |
                  v
          Text Processing
                  |
                  v
            Text Chunking
                  |
                  v
          Embedding Model
                  |
                  v
           Vector Database
                  |
                  |
             USER QUERY
                  |
                  v
          Streamlit Chat UI
                  |
                  v
          Query Embeddings
                  |
                  v
          Similarity Search
                  |
                  v
        Retrieve Relevant Chunks
                  |
                  v
           LLM + Context
                  |
                  v
          Generated Answer
                  |
                  v
          Display to User
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Chatbot user interface |
| LangChain | LLM and RAG integration |
| BeautifulSoup | Website data extraction |
| Requests | Fetch website content |
| Embedding Model | Convert text into vectors |
| Vector Database | Store and retrieve embeddings |
| LLM | Generate natural language answers |
| Git & GitHub | Version control |

## 🌐 Data Source

Course-related information is collected from the official Sunbeam Institute website.

- Official Website: https://sunbeaminfo.in/
- Courses: https://sunbeaminfo.in/courses

The knowledge base is intended to contain information such as:

- Course names and descriptions
- Course syllabus
- Course duration
- Prerequisites
- Technologies covered
- Course categories
- Available course information

## 📂 Project Structure

```text
SUNBEAM_AI_CHATBOT/
│
├── app.py                  # Streamlit chatbot application
├── fetch_courses.py        # Fetch course data from website
├── process_data.py         # Clean and process course data
├── vector_store.py         # Create and manage vector database
├── rag_pipeline.py         # RAG retrieval and generation
│
├── data/
│   └── courses.json        # Extracted course information
│
├── vector_db/              # Vector database storage
│
├── .env                    # API keys and environment variables
├── .gitignore
├── requirements.txt        # Project dependencies
└── README.md
```

*Note: The structure may change as the project develops.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shahidbagwan085-ui/SUNBEAM_AI_CHATBOT.git
```

### 2. Navigate to the Project Directory

```bash
cd SUNBEAM_AI_CHATBOT
```

### 3. Create a Virtual Environment

```bash
python -m venv sunbeam-venv
```

### 4. Activate Virtual Environment

Windows PowerShell:

```powershell
.\sunbeam-venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the root directory.

```env
GROQ_API_KEY=your_groq_api_key
```

Add any other API keys required by your implementation.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💬 Example Questions

Users can ask questions such as:

- What courses are available at Sunbeam?
- Explain the AI Engineering Program.
- What is the duration of the Python Development course?
- What are the prerequisites for the Data Science course?
- Which courses cover Generative AI?
- What technologies are taught in the course?
- Which course is suitable for beginners?
- Tell me about the available internship programs.
- Compare the Python and Java courses.

## 🎯 Project Objective

The main objective of this project is to build an intelligent course information assistant that uses RAG to provide relevant and context-based answers.

It demonstrates the practical implementation of:

- Web scraping and data extraction
- Large Language Models (LLMs)
- Text embeddings
- Vector databases
- Semantic search
- Retrieval-Augmented Generation
- Conversational AI
- Streamlit application development

## 🔮 Future Enhancements

- [ ] Add support for more Sunbeam course categories.
- [ ] Display course links with chatbot responses.
- [ ] Add course comparison functionality.
- [ ] Implement conversation history.
- [ ] Improve retrieval accuracy.
- [ ] Add source references to generated answers.
- [ ] Deploy the application online.
- [ ] Add voice-based interaction.

## ⚠️ Disclaimer

This is an educational project developed for learning and demonstrating AI, LLM, and RAG technologies.

Course information is sourced from the publicly available official Sunbeam Institute website. Users should verify the latest fees, batches, schedules, and admission details directly with Sunbeam.

## 👨‍💻 Developer

**Shahid Bagwan**

AI & Data Science Student | Developer

- GitHub: [@shahidbagwan085-ui](https://github.com/shahidbagwan085-ui)

---

⭐ If you find this project interesting, consider giving the repository a star!
