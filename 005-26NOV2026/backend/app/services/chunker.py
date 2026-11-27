"""Configurable recursive text chunker with overlap."""

from app.models.schemas import DocumentPage, TextChunk


DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class RecursiveTextChunker:
    """Splits text recursively along semantic boundaries with character overlap."""

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 120,
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or DEFAULT_SEPARATORS

    def split_text(self, text: str) -> list[str]:
        """Split raw text into overlapping chunks <= chunk_size (where possible)."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]
        return self._recursive_split(cleaned, self.separators)

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        # Find first separator that exists in text
        sep = ""
        remaining_seps: list[str] = []
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                sep = candidate
                remaining_seps = separators[idx + 1 :]
                break

        if sep == "":
            # Hard character-level split with overlap
            chunks: list[str] = []
            step = self.chunk_size - self.chunk_overlap
            for start in range(0, len(text), step):
                piece = text[start : start + self.chunk_size].strip()
                if piece:
                    chunks.append(piece)
                if start + self.chunk_size >= len(text):
                    break
            return chunks

        splits = text.split(sep)
        # Re-attach separator to preserve punctuation/structure except for whitespace
        pieces: list[str] = []
        for i, s in enumerate(splits):
            if not s:
                continue
            pieces.append(s + sep if (sep == ". " and i < len(splits) - 1) else s)

        merged: list[str] = []
        current = ""
        joiner = "" if sep == ". " else sep

        for piece in pieces:
            candidate = (current + joiner + piece).strip() if current else piece.strip()
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                    # Carry overlap tail into next chunk
                    overlap_tail = current[-self.chunk_overlap :].strip() if self.chunk_overlap > 0 else ""
                else:
                    overlap_tail = ""

                if len(piece) > self.chunk_size:
                    sub_chunks = self._recursive_split(piece.strip(), remaining_seps)
                    merged.extend(sub_chunks[:-1])
                    current = sub_chunks[-1] if sub_chunks else ""
                else:
                    if overlap_tail and len(overlap_tail) + len(joiner) + len(piece.strip()) <= self.chunk_size:
                        current = (overlap_tail + joiner + piece.strip()).strip()
                    else:
                        current = piece.strip()

        if current:
            merged.append(current)

        return [c for c in merged if c]

    def chunk_pages(self, pages: list[DocumentPage]) -> list[TextChunk]:
        """Chunk a list of DocumentPage objects into TextChunk objects with deterministic IDs."""
        all_chunks: list[TextChunk] = []
        for page in pages:
            text_pieces = self.split_text(page.text)
            for idx, piece in enumerate(text_pieces):
                chunk_id = f"{page.doc_id}_p{page.page_number}_c{idx}"
                all_chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=page.doc_id,
                        source_file=page.source_file,
                        title=page.title,
                        page_number=page.page_number,
                        chunk_index=idx,
                        text=piece,
                        metadata=page.metadata,
                    )
                )
        return all_chunks
