import os
import sys
import warnings

# Suppress deprecation and library notices for clean terminal UI
warnings.filterwarnings("ignore")

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI


def format_docs(docs):
    """Formats retrieved Document chunks into a readable string for context."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        page_num = doc.metadata.get("page", "Unknown")
        formatted.append(f"--- Chunk {i} (Page {page_num}) ---\n{doc.page_content.strip()}")
    return "\n\n".join(formatted)


def main():
    # 1. Resolve paths & verify environment
    script_dir = os.path.dirname(os.path.abspath(__file__))
    db_dir = os.path.join(script_dir, "db")

    if not os.path.exists(db_dir):
        print(f"❌ Error: Vector database directory not found at '{db_dir}'.")
        print("Please run `python3 ingest.py` first to generate the Chroma database.")
        sys.exit(1)

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ Error: GOOGLE_API_KEY or GEMINI_API_KEY is not set.")
        print("Please check your .env file or export GOOGLE_API_KEY in your shell.")
        sys.exit(1)

    # 2. Load the Chroma database from the db folder
    print(f"Loading Chroma vector database from '{db_dir}'...")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    vectorstore = Chroma(
        persist_directory=db_dir,
        embedding_function=embeddings
    )

    # 3. Create a retriever that fetches the top 3 most relevant chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 4. Set up Chat Model and Prompt Template
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=api_key,
        temperature=0.2
    )

    template = """You are a helpful and knowledgeable tutor assisting a student with their Binary Trees course.
Use the following pieces of retrieved context to answer the student's question accurately.
If the answer cannot be found in the context, truthfully say that the document does not contain that information.

Context:
{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    # 5. Build LangChain LCEL chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("=" * 60)
    print("🌲 Binary Trees Course Q&A (RAG System Ready)")
    print("Type your question below, or type 'exit' or 'quit' to close.")
    print("=" * 60)

    # Support optional direct argument if passed (e.g. python3 ask.py "What is a root node?")
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"\n❓ Question: {question}")
        print("⏳ Generating answer...")
        answer = rag_chain.invoke(question)
        print(f"\n💡 Answer:\n{answer}\n")
        return

    # Interactive input loop in terminal
    while True:
        try:
            question = input("\n👉 Enter your question: ").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break

            print("\n⏳ Searching top 3 chunks & generating answer...")
            answer = rag_chain.invoke(question)
            print(f"\n💡 Answer:\n{answer}\n")
            print("-" * 60)

        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break


if __name__ == "__main__":
    main()
