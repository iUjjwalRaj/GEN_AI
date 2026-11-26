
"""
LOAD.py
-------
PDF Loading and Text Chunking Pipeline

Purpose:
1. Load a PDF document using PyPDFLoader.
2. Extract text from every page.
3. Inspect page metadata.
4. Split extracted text into smaller chunks.
5. Preserve page metadata in every chunk.
6. Display chunk statistics for debugging.

Libraries:
- langchain-community
- langchain-text-splitters
"""

from pathlib import Path

# ---------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ---------------------------------------------------------

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------

# Name of the PDF file to process.
# This file should be in the same directory as LOAD.py.

PDF_PATH = Path(__file__).parent / "PNR.pdf"

# Text splitting configuration.

CHUNK_SIZE = 500
CHUNK_OVERLAP = 75

# Separators determine where the splitter attempts to
# divide the text, in order of priority.
#
# \n\n : Paragraph boundaries
# \n   : Line boundaries
# " "  : Word boundaries
# ""   : Individual characters (last resort)

SEPARATORS = [
    "\n\n",
    "\n",
    " ",
    ""
]


# ---------------------------------------------------------
# 3. LOAD PDF DOCUMENT
# ---------------------------------------------------------

def load_pdf(pdf_path):
    """
    Load a PDF and extract its text page by page.

    PyPDFLoader returns a list of Document objects.
    Each Document represents one PDF page and contains:
        - page_content: Extracted text
        - metadata: Information about the source PDF
    """

    # Check whether the PDF exists.
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    print("\n[1] Loading PDF...")

    # Initialize the PDF loader.
    loader = PyPDFLoader(str(pdf_path))

    # Extract text from all pages.
    pages = loader.load()

    # Check whether the PDF contains any pages.
    if not pages:
        raise ValueError("The PDF contains no readable pages.")

    print(f"PDF loaded successfully!")
    print(f"Total pages: {len(pages)}")

    return pages


# ---------------------------------------------------------
# 4. INSPECT EXTRACTED DOCUMENTS
# ---------------------------------------------------------

def inspect_pages(pages):
    """
    Display basic information about extracted PDF pages.

    This helps verify that the PDF loader is working
    correctly before splitting the text.
    """

    print("\n[2] Inspecting extracted pages...")

    for index, page in enumerate(pages):

        # Extract page text.
        content = page.page_content

        # Extract metadata.
        metadata = page.metadata

        print(f"\nPage {index + 1}")
        print("-" * 40)

        print(f"Characters extracted: {len(content)}")

        # Display metadata without printing document contents.
        print(f"Metadata: {metadata}")

        # Detect pages from which no text was extracted.
        if not content.strip():
            print("WARNING: No readable text found on this page.")


# ---------------------------------------------------------
# 5. INITIALIZE TEXT SPLITTER
# ---------------------------------------------------------

def create_splitter():
    """
    Configure RecursiveCharacterTextSplitter.

    The splitter attempts to preserve meaningful text
    boundaries while keeping chunks within the configured
    character limit.
    """

    splitter = RecursiveCharacterTextSplitter(

        # Maximum target size of each text chunk.
        chunk_size=CHUNK_SIZE,

        # Number of overlapping characters between chunks.
        chunk_overlap=CHUNK_OVERLAP,

        # Order in which text separators are attempted.
        separators=SEPARATORS,

        # Measure chunk size using character count.
        length_function=len,

        # Preserve separators when splitting.
        keep_separator=True
    )

    return splitter


# ---------------------------------------------------------
# 6. SPLIT DOCUMENTS INTO CHUNKS
# ---------------------------------------------------------

def split_documents(pages, splitter):
    """
    Split the extracted PDF pages into smaller documents.

    split_documents() preserves the original metadata,
    including the source PDF and page number.
    """

    print("\n[3] Splitting documents...")

    # Generate text chunks from the loaded pages.
    chunks = splitter.split_documents(pages)

    print("Text splitting completed!")
    print(f"Total chunks generated: {len(chunks)}")

    return chunks


# ---------------------------------------------------------
# 7. DISPLAY CHUNK STATISTICS
# ---------------------------------------------------------

def inspect_chunks(chunks):
    """
    Display information about each generated chunk.

    We display character counts and metadata rather than
    printing the actual ticket contents.
    """

    print("\n[4] Chunk Statistics")
    print("=" * 50)

    if not chunks:
        print("No chunks were generated.")
        return

    total_characters = 0

    for index, chunk in enumerate(chunks):

        # Extract chunk content and metadata.
        content = chunk.page_content
        metadata = chunk.metadata

        # Calculate the chunk length.
        chunk_length = len(content)

        total_characters += chunk_length

        print(f"\nChunk {index + 1}")
        print("-" * 40)

        print(f"Characters: {chunk_length}")
        print(f"Metadata: {metadata}")

    # Calculate average chunk length.
    average_length = total_characters / len(chunks)

    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print("=" * 50)

    print(f"Total chunks: {len(chunks)}")
    print(f"Total characters: {total_characters}")
    print(f"Average chunk length: {average_length:.2f}")
    print(f"Configured chunk size: {CHUNK_SIZE}")
    print(f"Configured overlap: {CHUNK_OVERLAP}")


# ---------------------------------------------------------
# 8. MAIN EXECUTION PIPELINE
# ---------------------------------------------------------

def main():

    print("=" * 55)
    print("       GEN_AI - PDF LOADING PIPELINE")
    print("=" * 55)

    # Step 1: Load PDF.
    pages = load_pdf(PDF_PATH)

    # Step 2: Inspect extracted pages.
    inspect_pages(pages)

    # Step 3: Create text splitter.
    splitter = create_splitter()

    # Step 4: Split extracted documents.
    chunks = split_documents(pages, splitter)

    # Step 5: Inspect generated chunks.
    inspect_chunks(chunks)

    print("\nPipeline executed successfully!")
    print("=" * 55)


# ---------------------------------------------------------
# 9. ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
