import os
import sys
import warnings
from typing import Optional, Dict

# Suppress deprecation notices for clean terminal and API logs
warnings.filterwarnings("ignore")
try:
    from langchain_core._api import LangChainDeprecationWarning
    warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)
except ImportError:
    pass

from dotenv import load_dotenv

# Resolve script directory and candidate paths for .env and Chroma vector store
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load environment variables
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key:
    print("❌ Error: GOOGLE_API_KEY or GEMINI_API_KEY is not set.")
    print("Please check your .env file or set the environment variable.")

# Locate Chroma vector database folder
CANDIDATE_DB_DIRS = [
    os.path.join(SCRIPT_DIR, "db"),
    os.path.join(os.getcwd(), "db"),
    os.path.join(os.getcwd(), "002-15OCT2026", "db"),
]
DB_DIR = next((d for d in CANDIDATE_DB_DIRS if os.path.exists(d)), CANDIDATE_DB_DIRS[0])

# 2. LangChain Components
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# FastAPI & Pydantic imports
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn


def format_docs(docs):
    """Formats retrieved Document chunks into a readable string for context."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        page_num = doc.metadata.get("page", "Unknown")
        formatted.append(f"--- Chunk {i} (Page {page_num}) ---\n{doc.page_content.strip()}")
    return "\n\n".join(formatted)


def build_rag_chain():
    """Initializes the vector store, retriever, LLM, and conversational RAG chain."""
    if not os.path.exists(DB_DIR):
        print(f"⚠️ Warning: Vector database directory not found at '{DB_DIR}'.")
        print("Run `python3 ingest.py` to create the Chroma database.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=api_key,
        temperature=0.2
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful and knowledgeable tutor assisting a student with their Binary Trees course.\n"
            "Use the following pieces of retrieved context to answer the student's question accurately.\n"
            "If the answer cannot be found in the context, truthfully say that the document does not contain that information.\n\n"
            "Context:\n{context}"
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ])

    rag_chain = (
        RunnablePassthrough.assign(
            context=(lambda x: format_docs(retriever.invoke(x["question"])))
        )
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    # In-memory store for session chat histories
    history_store: Dict[str, InMemoryChatMessageHistory] = {}

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in history_store:
            history_store[session_id] = InMemoryChatMessageHistory()
        return history_store[session_id]

    conversational_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history"
    )

    return conversational_chain, history_store


# Initialize chain and in-memory history store
conversational_rag_chain, session_histories = build_rag_chain()

# 3. Create FastAPI Application
app = FastAPI(
    title="Binary Trees RAG Tutor API",
    description="FastAPI service exposing RAG Q&A with conversational memory and ChromaDB.",
    version="1.0.0"
)

# 4. Enable Cross-Origin Resource Sharing (CORS)
# Allows browser web pages from any origin (e.g., http://localhost:3000, 127.0.0.1, or static HTML)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request and Response Schemas
class AskRequest(BaseModel):
    question: Optional[str] = Field(None, description="The student's question")
    query: Optional[str] = Field(None, description="Alternative alias for question")
    session_id: Optional[str] = Field("default", description="Identifier to maintain conversational memory")


class AskResponse(BaseModel):
    answer: str = Field(..., description="The generated answer from the RAG chain")
    session_id: Optional[str] = Field(None, description="Session ID used for this conversation")


class ResetRequest(BaseModel):
    session_id: Optional[str] = Field("default", description="Session ID to clear history for")


@app.get("/")
def health_check():
    """Health check endpoint confirming API status and CORS configuration."""
    return {
        "status": "online",
        "service": "Binary Trees RAG Tutor API",
        "endpoint": "POST /ask",
        "cors_enabled": True
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    """
    Exposes /ask endpoint to process questions through the RAG + conversation memory chain.
    Returns the answer as JSON.
    """
    # Extract query text from question or query alias
    q = (payload.question or payload.query or "").strip()
    if not q:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A non-empty 'question' string must be provided in the request body."
        )

    session_id = payload.session_id or "default"

    try:
        # Invoke the LCEL chain with conversational memory
        answer = conversational_rag_chain.invoke(
            {"question": q},
            config={"configurable": {"session_id": session_id}}
        )
        return AskResponse(answer=answer, session_id=session_id)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error executing RAG chain: {str(e)}"
        )


@app.get("/ask", response_model=AskResponse)
def ask_question_get(question: str, session_id: Optional[str] = "default"):
    """
    GET /ask endpoint allowing quick browser testing via query params (e.g. /ask?question=What+is+a+root+node).
    """
    if not question or not question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query parameter 'question' cannot be empty."
        )

    try:
        answer = conversational_rag_chain.invoke(
            {"question": question.strip()},
            config={"configurable": {"session_id": session_id or "default"}}
        )
        return AskResponse(answer=answer, session_id=session_id)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error executing RAG chain: {str(e)}"
        )


@app.post("/reset")
def reset_conversation(payload: Optional[ResetRequest] = None):
    """Resets conversational memory for a given session."""
    session_id = payload.session_id if payload else "default"
    if session_id in session_histories:
        session_histories[session_id].clear()
        return {"status": "success", "message": f"Memory cleared for session: {session_id}"}
    return {"status": "success", "message": f"No active history for session: {session_id}"}


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting FastAPI RAG Server on http://0.0.0.0:8000")
    print("📡 Endpoint: POST /ask")
    print("🌐 CORS: Enabled for all origins (*)")
    print("📚 Interactive Docs: http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)
