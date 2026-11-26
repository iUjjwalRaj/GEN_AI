"""
CHUNK_EXPLORER.py
-----------------
Lab 9: PDF Chunking Comparison Experiment

Loads PNR.pdf, preserves page metadata, and compares Small, Medium, and Large
RecursiveCharacterTextSplitter configurations by inspecting chunk length
statistics and random chunk samples.
"""

from pathlib import Path
import random
from statistics import mean

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_PATH = Path(__file__).resolve().parent / "PNR.pdf"

CHUNK_CONFIGS = [
    {"name": "Small", "size": 300, "overlap": 45},
    {"name": "Medium", "size": 800, "overlap": 120},
    {"name": "Large", "size": 1500, "overlap": 225},
]


def load_pdf(pdf_path=PDF_PATH):
    """Load the PDF and preserve page metadata."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    if not documents:
        raise ValueError(f"No readable pages found in PDF: {pdf_path.name}")

    print(f"\nPDF: {pdf_path.name}")
    print(f"Total pages: {len(documents)}")
    print(f"First page metadata: {documents[0].metadata}")

    return documents


def create_chunks(documents, chunk_size, chunk_overlap):
    """Split documents using the specified configuration."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    return splitter.split_documents(documents)


def inspect_chunks(chunks, config_name, chunk_size=None, chunk_overlap=None):
    """Display chunk statistics and up to five random chunks."""
    print("\n" + "=" * 72)
    if chunk_size is not None and chunk_overlap is not None:
        print(
            f"CONFIGURATION: {config_name} "
            f"(size={chunk_size}, overlap={chunk_overlap})"
        )
    else:
        print(f"CONFIGURATION: {config_name}")
    print("=" * 72)

    if not chunks:
        print("No chunks were generated.")
        return

    lengths = [len(chunk.page_content) for chunk in chunks]

    print(f"Total chunks        : {len(chunks)}")
    print(f"Total characters    : {sum(lengths)}")
    print(f"Average chunk length: {mean(lengths):.2f} characters")
    print(f"Minimum chunk length: {min(lengths)} characters")
    print(f"Maximum chunk length: {max(lengths)} characters")

    sample_size = min(5, len(chunks))
    print(f"\n--- {sample_size} RANDOM CHUNKS ---")

    for sample_num, index in enumerate(
        random.sample(range(len(chunks)), sample_size), start=1
    ):
        chunk = chunks[index]
        page_label = chunk.metadata.get("page_label", "Unknown")

        print(f"\n[Sample {sample_num}/{sample_size}] Chunk ID: {index} | Page: {page_label}")
        print(f"Page metadata: {chunk.metadata}")
        print(f"Length: {len(chunk.page_content)} characters")
        print("-" * 60)
        print(chunk.page_content)
        print("-" * 60)


def print_comparison_summary(results):
    """Print a side-by-side comparison table across all chunk configurations."""
    print("\n" + "=" * 72)
    print("CHUNK COMPARISON SUMMARY")
    print("=" * 72)
    header = (
        f"{'Config':<10} | {'Size':>5} | {'Overlap':>7} | "
        f"{'Chunks':>6} | {'Avg Len':>8} | {'Min':>5} | {'Max':>5} | {'Total Chars':>11}"
    )
    print(header)
    print("-" * len(header))

    for config in CHUNK_CONFIGS:
        name = config["name"]
        chunks = results[name]
        lengths = [len(c.page_content) for c in chunks]
        avg_len = mean(lengths) if lengths else 0.0
        min_len = min(lengths) if lengths else 0
        max_len = max(lengths) if lengths else 0
        total_chars = sum(lengths)

        print(
            f"{name:<10} | {config['size']:>5} | {config['overlap']:>7} | "
            f"{len(chunks):>6} | {avg_len:>8.2f} | {min_len:>5} | {max_len:>5} | {total_chars:>11}"
        )


def main():
    print("=" * 72)
    print("       LAB 9 - PDF CHUNK EXPLORER")
    print("=" * 72)

    documents = load_pdf()
    results = {}

    for config in CHUNK_CONFIGS:
        chunks = create_chunks(
            documents,
            config["size"],
            config["overlap"],
        )
        results[config["name"]] = chunks

        inspect_chunks(
            chunks,
            config["name"],
            chunk_size=config["size"],
            chunk_overlap=config["overlap"],
        )

    print_comparison_summary(results)
    print("\nChunk exploration completed.")


if __name__ == "__main__":
    main()
