import os
import sys
import time
import re
import warnings

# Suppress deprecation and library notices for clean terminal output
warnings.filterwarnings("ignore")

from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma


def main():
    # 1. Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(script_dir, "Binary-Trees-Complete-Course.pdf")
    db_dir = os.path.join(script_dir, "db")

    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        sys.exit(1)

    # 2. Check for API key
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("=" * 60)
        print("❌ Error: GOOGLE_API_KEY or GEMINI_API_KEY is not set.")
        print("Please add your key to a .env file:")
        print("  GOOGLE_API_KEY=\"your_gemini_api_key_here\"")
        print("Or export it in your terminal:")
        print("  export GOOGLE_API_KEY=\"your_gemini_api_key_here\"")
        print("=" * 60)
        sys.exit(1)

    # 3. Load PDF
    print(f"Loading PDF from: {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from the PDF.")

    # 4. Split text into chunks
    print("Splitting document into chunks (chunk_size=500, chunk_overlap=50)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        is_separator_regex=False
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    # 5. Initialize embeddings
    print("Initializing Google Generative AI Embeddings (models/gemini-embedding-001)...")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    # 6. Initialize local Chroma vector database
    print(f"Connecting to Chroma vector store at '{db_dir}'...")
    vectorstore = Chroma(
        persist_directory=db_dir,
        embedding_function=embeddings
    )

    # 7. Ingest chunks in rate-limited batches to respect Gemini Free Tier limits
    BATCH_SIZE = 40
    total_chunks = len(chunks)
    total_batches = (total_chunks + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"Indexing {total_chunks} chunks in {total_batches} batches...")

    for idx, start_i in enumerate(range(0, total_chunks, BATCH_SIZE), start=1):
        end_i = min(start_i + BATCH_SIZE, total_chunks)
        batch = chunks[start_i:end_i]

        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                print(f"  [Batch {idx}/{total_batches}] Ingesting chunks {start_i + 1} to {end_i}...")
                vectorstore.add_documents(batch)
                # Small pause to avoid exceeding Gemini free-tier requests per minute (RPM)
                time.sleep(3)
                break
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                    match = re.search(r"retry in ([\d\.]+)s", err_msg)
                    wait_seconds = float(match.group(1)) + 2.0 if match else 8.0
                    print(f"    ⏳ Rate limit hit (attempt {attempt}/{max_retries}). Waiting {wait_seconds:.1f}s before retry...")
                    time.sleep(wait_seconds)
                else:
                    raise e
        else:
            print(f"❌ Failed to ingest batch {idx} after {max_retries} attempts.")
            sys.exit(1)

    print("=" * 60)
    print("🎉 Ingestion complete!")
    print(f"Total chunks indexed: {total_chunks}")
    print(f"Vector database stored at: {db_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
