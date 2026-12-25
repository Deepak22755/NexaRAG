
"""
pinecone_store.py
-----------------
Pinecone vector database integration for NexaRAG.

Features:
- Serverless index creation and connection
- Deterministic vector IDs
- Separate IDs for PDF visual summaries
- Separate IDs for PDF figure descriptions
- Batch upsert
- Document-specific vector deletion
- Similarity search
- Duplicate removal
- Metadata and relevance score preservation

Compatible with the existing pipeline.py interface.
"""

import hashlib
from typing import List, Dict

from pinecone import Pinecone, ServerlessSpec


class PineconeStore:

    def __init__(
        self,
        api_key: str,
        index_name: str,
        dimension: int,
        cloud: str = "aws",
        region: str = "us-east-1",
        metric: str = "cosine",
    ):

        if not api_key:
            raise ValueError("PINECONE_API_KEY is missing.")

        if not index_name:
            raise ValueError("PINECONE_INDEX_NAME is missing.")

        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.index_name = index_name
        self.dimension = dimension

        self.pc = Pinecone(api_key=api_key)

        index_list = self.pc.list_indexes()

        if hasattr(index_list, "names"):
            existing_indexes = index_list.names()
        else:
            existing_indexes = [
                item["name"] for item in index_list
            ]

        if index_name not in existing_indexes:

            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(
                    cloud=cloud,
                    region=region
                ),
            )

        self.index = self.pc.Index(index_name)

    # ---------------------------------------------------------
    # VECTOR ID GENERATION
    # ---------------------------------------------------------

    def _generate_vector_id(self, metadata: Dict, user_id: str) -> str:
        """
        Generate deterministic vector IDs.

        Ordinary document chunks preserve their original IDs.

        PDF visual summaries and PDF figure descriptions
        use separate namespaces to prevent ID collisions.
        """

        source = metadata.get("source", "unknown")
        page = metadata.get("page", 1)
        chunk_id = metadata.get("chunk_id", 0)
        file_type = metadata.get("file_type", "unknown")

        if file_type == "pdf_visual_summary":

            unique_key = (
                f"{user_id}:{source}:pdf_visual_summary:{page}:{chunk_id}"
            )

        elif file_type == "pdf_figure_description":

            figure_number = metadata.get(
                "figure_number",
                "unknown"
            )

            unique_key = (
                f"{user_id}:{source}:pdf_figure_description:"
                f"{page}:{figure_number}:{chunk_id}"
            )

        else:

            # Preserve the original ordinary chunk ID format.
            unique_key = (
                f"{user_id}:{source}:{page}:{chunk_id}"
            )

        return hashlib.sha256(
            unique_key.encode("utf-8")
        ).hexdigest()

    # ---------------------------------------------------------
    # DELETE DOCUMENT VECTORS
    # ---------------------------------------------------------

    def delete_by_source(self, source: str, user_id: str):
        """
        Delete all vectors belonging to one document.

        This method is intentionally separate from upsert().
        Do not call it when adding figure descriptions.
        """

        if not source or not source.strip():
            raise ValueError("A document source is required.")

        self.index.delete(
            namespace=f"user-{user_id}",
            filter={
                "source": {"$eq": source}
            }
        )

    # ---------------------------------------------------------
    # UPSERT VECTORS
    # ---------------------------------------------------------

    def upsert(
        self,
        chunks: List[Dict],
        embeddings: List[List[float]],
        batch_size: int = 100,
        user_id: str = None,
    ):
        """
        Store document chunks and their embeddings.

        Upsert does not delete existing document vectors.
        Matching deterministic IDs are updated; new IDs
        are inserted.
        """

        if not user_id:
            raise ValueError("user_id is required for isolated vector storage.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero."
            )

        if not chunks:
            return 0

        vectors = []

        for chunk, embedding in zip(chunks, embeddings):

            if len(embedding) != self.dimension:
                raise ValueError(
                    f"Embedding dimension mismatch. "
                    f"Expected {self.dimension}, "
                    f"received {len(embedding)}."
                )

            metadata = dict(chunk.get("metadata", {}))
            text = chunk.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            metadata.setdefault("source", "unknown")
            metadata.setdefault("page", 1)
            metadata.setdefault("chunk_id", 0)
            metadata.setdefault("file_type", "unknown")

            vector_id = self._generate_vector_id(metadata, user_id)

            vector_metadata = {
                key: value
                for key, value in metadata.items()
                if isinstance(value, (str, int, float, bool))
            }

            vector_metadata["text"] = text.strip()
            vector_metadata["user_id"] = user_id

            vectors.append({
                "id": vector_id,
                "values": embedding,
                "metadata": vector_metadata,
            })

        for start in range(0, len(vectors), batch_size):

            batch = vectors[start:start + batch_size]

            self.index.upsert(
                vectors=batch,
                namespace=f"user-{user_id}"
            )

        return len(vectors)

    # ---------------------------------------------------------
    # SIMILARITY SEARCH
    # ---------------------------------------------------------

    
    def query(
        self,
        query_embedding: List[float],
        top_k: int = 4,
        score_threshold: float = 0.0,
        source: str = None,
        user_id: str = None,
    ) -> List[Dict]:
        """
        Retrieve relevant chunks.

        When source is provided, search only that document.
        """

        if not user_id:
            raise ValueError("user_id is required for isolated vector search.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if len(query_embedding) != self.dimension:
            raise ValueError(
                f"Query embedding dimension mismatch. "
                f"Expected {self.dimension}, "
                f"received {len(query_embedding)}."
            )

        if not -1.0 <= score_threshold <= 1.0:
            raise ValueError(
                "score_threshold must be between -1 and 1."
            )

        query_args = {
            "vector": query_embedding,
            "top_k": min(top_k * 5, 100),
            "include_metadata": True
        }

        query_filter = {"user_id": {"$eq": user_id}}
        if source is not None:
            if not source.strip():
                raise ValueError("Source cannot be empty.")
            query_filter["source"] = {"$eq": source}
        query_args["filter"] = query_filter

        results = self.index.query(
            namespace=f"user-{user_id}",
            **query_args
        )

        matches = []
        seen = set()

        for match in results.get("matches", []):

            metadata = match.get("metadata") or {}

            text = metadata.get("text", "").strip()

            if not text:
                continue

            score = match.get("score", 0.0)

            if score < score_threshold:
                continue

            current_source = metadata.get("source", "unknown")

            # Extra safeguard against unrelated documents.
            if source is not None and current_source != source:
                continue

            page = metadata.get("page", "?")
            file_type = metadata.get("file_type", "unknown")
            chunk_id = metadata.get("chunk_id", 0)

            unique_key = (
                current_source,
                page,
                file_type,
                metadata.get("figure_number"),
                text
            )

            if unique_key in seen:
                continue

            seen.add(unique_key)

            result = {
                "text": text,
                "source": current_source,
                "page": page,
                "file_type": file_type,
                "chunk_id": chunk_id,
                "score": score,
            }

            for field in (
                "figure_number",
                "caption",
                "vision_model",
            ):
                if field in metadata:
                    result[field] = metadata[field]

            matches.append(result)

            if len(matches) >= top_k:
                break

        return matches


    # ---------------------------------------------------------
    # INDEX STATISTICS
    # ---------------------------------------------------------

    def describe_index(self):
        """
        Return Pinecone index statistics.
        """

        return self.index.describe_index_stats()
