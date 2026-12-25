
"""
text_splitter.py
----------------
Recursive text splitter for NexaRAG.

Features:
- Paragraph, line, sentence, and word-aware splitting
- Configurable chunk size and overlap
- Preserves document metadata
- Keeps PDF visual summaries together
- Prevents invalid chunk configurations
"""

from typing import List, Dict


class TextSplitter:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _recursive_split(
        self,
        text: str,
        separators: List[str]
    ) -> List[str]:

        text = text.strip()

        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return self._hard_split(text)

        separator = separators[0]
        remaining = separators[1:]

        if separator == "":
            return self._hard_split(text)

        parts = text.split(separator)
        chunks = []
        current = ""

        for part in parts:
            part = part.strip()

            if not part:
                continue

            candidate = (
                current + separator + part
                if current else part
            )

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                if len(part) > self.chunk_size:
                    chunks.extend(
                        self._recursive_split(part, remaining)
                    )
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        return chunks

    def _hard_split(self, text: str) -> List[str]:
        chunks = []
        step = self.chunk_size - self.chunk_overlap

        for start in range(0, len(text), step):
            chunk = text[start:start + self.chunk_size]

            if chunk.strip():
                chunks.append(chunk.strip())

        return chunks

    def _split_text(self, text: str) -> List[str]:
        base_chunks = self._recursive_split(
            text,
            self.separators
        )

        if self.chunk_overlap == 0 or len(base_chunks) <= 1:
            return base_chunks

        overlapped_chunks = [base_chunks[0]]

        for i in range(1, len(base_chunks)):
            previous_chunk = base_chunks[i - 1]
            current_chunk = base_chunks[i]

            overlap = previous_chunk[-self.chunk_overlap:]
            available_space = self.chunk_size - len(overlap)

            combined = overlap + current_chunk[:available_space]

            if combined.strip():
                overlapped_chunks.append(combined.strip())

        return overlapped_chunks

    def split_documents(self, documents: List[Dict]) -> List[Dict]:
        chunked_documents = []

        for doc in documents:
            text = doc.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            metadata = doc.get("metadata", {})

            # Keep the complete PDF visual summary in one chunk.
            if metadata.get("file_type") == "pdf_visual_summary":
                chunks = [text.strip()]
            else:
                chunks = self._split_text(text)

            for chunk_id, chunk in enumerate(chunks):
                chunked_documents.append({
                    "text": chunk,
                    "metadata": {
                        **metadata,
                        "chunk_id": chunk_id
                    }
                })

        return chunked_documents
