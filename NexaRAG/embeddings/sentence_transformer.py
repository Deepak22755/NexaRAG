"""
Wraps a sentence-transformers model to generate dense embeddings.

The heavy sentence-transformers/PyTorch dependency and model are loaded
only when an embedding operation is first requested.
"""

from typing import List, Optional


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: Optional[object] = None

    def _load_model(self):
        """Load and cache the model on first use."""
        if self.model is None:
            # Keep this import inside the method so importing pipeline.py
            # does not import PyTorch during web-server startup.
            from sentence_transformers import SentenceTransformer

            print(f"[Embeddings] Loading model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("[Embeddings] Model loaded successfully.")

        return self.model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of document chunks."""
        if not texts:
            return []

        model = self._load_model()
        embeddings = model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed one query string."""
        model = self._load_model()
        embedding = model.encode(
            [text],
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embedding[0].tolist()

    @property
    def dimension(self) -> int:
        """Return the model's output dimension (loads model if needed)."""
        model = self._load_model()
        return int(model.get_sentence_embedding_dimension())
