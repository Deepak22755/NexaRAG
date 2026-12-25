
"""
index_visual_summary.py
-----------------------
Safely indexes only the PDF visual summary into Pinecone.

Does not delete or rebuild existing document vectors.
"""

from pathlib import Path

from config import config
from loaders.multi_format_loader import MultiFormatLoader
from embeddings.sentence_transformer import SentenceTransformerEmbedder
from vectorstores.pinecone_store import PineconeStore


PDF_PATH = Path("data/Attention_all_you_need.pdf")


def main():

    print("\n[NexaRAG] Visual summary indexing started.")

    # 1. Verify the PDF exists.
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH.resolve()}"
        )

    # 2. Load the PDF.
    print("\n[1/5] Loading PDF...")

    documents = MultiFormatLoader(str(PDF_PATH)).load()

    # 3. Extract only the visual summary.
    print("\n[2/5] Finding visual summary...")

    summaries = [
        document
        for document in documents
        if document.get("metadata", {}).get("file_type")
        == "pdf_visual_summary"
    ]

    if len(summaries) != 1:
        raise RuntimeError(
            f"Expected exactly one visual summary, "
            f"but found {len(summaries)}."
        )

    summary = summaries[0]
    summary_text = summary.get("text", "").strip()

    if not summary_text:
        raise RuntimeError("The visual summary is empty.")

    print("Visual summary found.")
    print(f"Source: {summary['metadata'].get('source')}")
    print(f"Characters: {len(summary_text)}")
    print("\nSummary preview:")
    print(summary_text[:1200])

    # 4. Initialize embedding model.
    print("\n[3/5] Loading embedding model...")

    embedder = SentenceTransformerEmbedder(
        config.EMBEDDING_MODEL_NAME
    )

    if embedder.dimension != config.EMBEDDING_DIMENSION:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"model={embedder.dimension}, "
            f"config={config.EMBEDDING_DIMENSION}"
        )

    # Generate exactly one embedding.
    embeddings = embedder.embed_documents([summary_text])

    if len(embeddings) != 1:
        raise RuntimeError("Expected exactly one embedding.")

    # 5. Connect and upsert only the summary.
    print("\n[4/5] Connecting to Pinecone...")

    store = PineconeStore(
        api_key=config.PINECONE_API_KEY,
        index_name=config.PINECONE_INDEX_NAME,
        dimension=config.EMBEDDING_DIMENSION,
        cloud=config.PINECONE_CLOUD,
        region=config.PINECONE_REGION,
    )

    print("\n[5/5] Uploading visual summary only...")

    uploaded = store.upsert(
        chunks=[summary],
        embeddings=embeddings,
        batch_size=1,
    )

    if uploaded != 1:
        raise RuntimeError(
            f"Expected to upload one summary, uploaded {uploaded}."
        )

    print("\nVerifying Pinecone index statistics...")

    stats = store.describe_index()

    print("\n===================================")
    print("VISUAL SUMMARY INDEXING COMPLETED")
    print("===================================")
    print(f"Uploaded summary vectors: {uploaded}")
    print(f"Pinecone index: {config.PINECONE_INDEX_NAME}")
    print(f"Index statistics: {stats}")
    print("\nExisting document vectors were not deleted.")


if __name__ == "__main__":
    main()
