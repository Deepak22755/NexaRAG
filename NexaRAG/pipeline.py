
"""
pipeline.py
------------
NexaRAG hybrid RAG pipeline.

Features:
- Document ingestion into Pinecone and SQLite
- Semantic and keyword retrieval
- Visual-summary-aware retrieval
- PDF figure analysis using Groq Vision
- Additive PDF figure indexing
- Weighted Reciprocal Rank Fusion
- Grounded answer generation
- Individual document deletion
- Source-filtered document retrieval
- Document-to-video comparison
- Image OCR using the existing MultiFormatLoader
- Image understanding using Groq Vision
"""

import os
import re
from typing import Dict, List, Optional

from vision.groq_vision_analyzer import GroqVisionAnalyzer

from config import config
from loaders.multi_format_loader import (
    MultiFormatLoader,
    SUPPORTED_DOCUMENTS,
    SUPPORTED_IMAGES
)
from splitters.text_splitter import TextSplitter
from embeddings.sentence_transformer import SentenceTransformerEmbedder
from vectorstores.pinecone_store import PineconeStore
from vectorstores.sqlite_keyword_store import SQLiteKeywordStore
from generators.groq_generator import GroqGenerator


class RAGPipeline:

    VISUAL_KEYWORDS = {
        "figure", "figures", "image", "images",
        "diagram", "diagrams", "chart", "charts",
        "caption", "captions", "illustration",
        "illustrations", "visual", "visuals",
        "embedded", "page", "pages"
    }

    VISUAL_EXPANSIONS = {
        "figures": "figure",
        "images": "image",
        "diagrams": "diagram",
        "charts": "chart",
        "captions": "caption",
        "illustrations": "illustration",
        "visuals": "visual",
        "pages": "page"
    }

    def __init__(self):

        config.validate()

        self.embedder = SentenceTransformerEmbedder(
            model_name=config.EMBEDDING_MODEL_NAME
        )

        self.splitter = TextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )

        self.store = PineconeStore(
            api_key=config.PINECONE_API_KEY,
            index_name=config.PINECONE_INDEX_NAME,
            # all-MiniLM-L6-v2 produces 384-dimensional vectors.
            # Use the configured index dimension without loading PyTorch
            # or the embedding model during application startup.
            dimension=384,
            cloud=config.PINECONE_CLOUD,
            region=config.PINECONE_REGION,
        )

        # Keyword records are stored in a separate SQLite database for
        # each authenticated account. Legacy shared records are not loaded
        # into any new account's workspace.
        self._keyword_stores = {}

        self.vision_analyzer = GroqVisionAnalyzer(
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_VISION_MODEL,
            temperature=0.2,
            max_tokens=1200,
        )

        self.generator = GroqGenerator(
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_MODEL
        )

    def _keyword_store_for(self, user_id: str) -> SQLiteKeywordStore:
        if not user_id:
            raise ValueError("user_id is required for private workspace access.")
        if user_id not in self._keyword_stores:
            workspace = os.path.join(config.DATA_DIR, "workspaces", user_id)
            os.makedirs(workspace, exist_ok=True)
            db_path = os.path.join(workspace, "keyword_search.db")
            self._keyword_stores[user_id] = SQLiteKeywordStore(db_path)
        return self._keyword_stores[user_id]


    # ---------------------------------------------------------
    # SQLITE INDEXING
    # ---------------------------------------------------------

    def _index_existing_pdfs(self):
        """Legacy shared-file indexing is intentionally disabled."""
        return 0

    # ---------------------------------------------------------
    # DOCUMENT INGESTION
    # ---------------------------------------------------------

    def ingest(self, source: str, user_id: str) -> int:
        """
        Load, split, embed and store a document in Pinecone
        and SQLite.
        """

        if not user_id:
            raise ValueError("user_id is required for document ingestion.")
        keyword_store = self._keyword_store_for(user_id)
        print(f"[1/5] Loading file: {source}")

        loader = MultiFormatLoader(source)
        documents = loader.load()

        print(
            f"      -> loaded {len(documents)} document records"
        )

        print("[2/5] Splitting into chunks...")

        chunks = self.splitter.split_documents(documents)

        visual_count = sum(
            1 for chunk in chunks
            if chunk.get("metadata", {}).get("file_type")
            == "pdf_visual_summary"
        )

        print(
            f"      -> created {len(chunks)} chunks "
            f"({visual_count} visual summaries)"
        )

        if not chunks:
            print("[Ingestion] No chunks to index.")
            return 0

        print("[3/5] Generating embeddings...")

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.embedder.embed_documents(texts)

        print("[4/5] Upserting into Pinecone...")

        count = self.store.upsert(chunks, embeddings, user_id=user_id)

        print(
            f"      -> upserted {count} vectors "
            f"into '{config.PINECONE_INDEX_NAME}'"
        )

        print("[5/5] Updating SQLite keyword index...")

        keyword_count = keyword_store.upsert(chunks)

        print(
            f"      -> indexed {keyword_count} keyword chunks"
        )

        return count

    # ---------------------------------------------------------
    # DELETE ONE DOCUMENT
    # ---------------------------------------------------------

    def delete_document(self, source: str, user_id: str) -> dict:
        """
        Delete only the selected document's Pinecone vectors
        and SQLite keyword/figure records.

        The caller should remove the physical file only after
        this method completes successfully.
        """

        if not user_id:
            raise ValueError("user_id is required for document deletion.")
        keyword_store = self._keyword_store_for(user_id)
        source = os.path.basename(source)

        if not source or source.strip() != source:
            raise ValueError("Invalid document source.")

        print(f"[Delete] Removing document: {source}")

        # Delete only vectors whose metadata source matches.
        self.store.delete_by_source(source, user_id=user_id)

        print("[Delete] Pinecone vectors deleted.")

        # Delete only matching SQLite records.
        sqlite_result = keyword_store.delete_by_source(source)

        print("[Delete] SQLite records deleted.")

        return {
            "source": source,
            "sqlite": sqlite_result,
            "status": "success"
        }

    # ---------------------------------------------------------
    # ADDITIVE PDF FIGURE INDEXING
    # ---------------------------------------------------------

    def index_pdf_figures(
        self,
        pdf_path: str,
        figure_numbers: List[int],
        user_id: str,
    ) -> int:
        """
        Analyze selected PDF figures and add their descriptions
        to Pinecone and SQLite without replacing existing records.
        """

        if not user_id:
            raise ValueError("user_id is required for figure indexing.")
        keyword_store = self._keyword_store_for(user_id)
        from pathlib import Path
        from vision.pdf_figure_processor import PDFFigureProcessor

        path = Path(pdf_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"PDF file not found: {path}"
            )

        if path.suffix.lower() != ".pdf":
            raise ValueError(
                "Figure indexing requires a PDF file."
            )

        if not figure_numbers:
            raise ValueError(
                "Specify at least one figure number."
            )

        if any(
            not isinstance(number, int) or number < 1
            for number in figure_numbers
        ):
            raise ValueError(
                "Figure numbers must be positive integers."
            )

        if len(set(figure_numbers)) != len(figure_numbers):
            raise ValueError(
                "Duplicate figure numbers were supplied."
            )

        print("[Figure Indexing] Starting PDF visual analysis...")

        processor = PDFFigureProcessor()

        records = processor.analyze(
            pdf_path=str(path),
            figure_numbers=figure_numbers
        )

        if not records:
            print(
                "[Figure Indexing] No figure descriptions generated."
            )
            return 0

        print(
            f"[Figure Indexing] Generated "
            f"{len(records)} visual description(s)."
        )

        texts = [
            record["text"]
            for record in records
        ]

        print("[Figure Indexing] Generating embeddings...")

        embeddings = self.embedder.embed_documents(texts)

        if len(embeddings) != len(records):
            raise RuntimeError(
                "Embedding count does not match figure record count."
            )

        print("[Figure Indexing] Adding records to Pinecone...")

        pinecone_count = self.store.upsert(
            records,
            embeddings,
            user_id=user_id,
        )

        print(
            f"[Figure Indexing] Pinecone accepted "
            f"{pinecone_count} figure vector(s)."
        )

        print("[Figure Indexing] Adding records to SQLite...")

        sqlite_count = keyword_store.upsert_additive(
            records
        )

        print(
            f"[Figure Indexing] SQLite stored "
            f"{sqlite_count} figure record(s)."
        )

        if pinecone_count != len(records):
            raise RuntimeError(
                "Pinecone figure insertion count mismatch."
            )

        if sqlite_count != len(records):
            raise RuntimeError(
                "SQLite figure insertion count mismatch."
            )

        print(
            "[Figure Indexing] Completed successfully. "
            "Existing document records were not deleted."
        )

        return pinecone_count

    # ---------------------------------------------------------
    # VISUAL QUESTION DETECTION
    # ---------------------------------------------------------

    def _is_visual_question(self, question: str) -> bool:
        """
        Determine whether a question is related to visual content.
        """

        words = set(
            re.findall(r"[a-z0-9]+", question.lower())
        )

        return bool(words & self.VISUAL_KEYWORDS)

    def _expand_visual_question(self, question: str) -> str:
        """
        Add useful singular terms for visual keyword retrieval.
        """

        words = re.findall(
            r"[A-Za-z0-9]+",
            question.lower()
        )

        expanded = list(words)

        for word in words:

            normalized = self.VISUAL_EXPANSIONS.get(word)

            if normalized and normalized not in expanded:
                expanded.append(normalized)

        if self._is_visual_question(question):
            expanded.extend([
                "figure",
                "image",
                "diagram",
                "caption"
            ])

        return " ".join(dict.fromkeys(expanded))

    # ---------------------------------------------------------
    # HYBRID RETRIEVAL
    # ---------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: int = None,
        source: Optional[str] = None,
        user_id: str = None,
    ) -> List[Dict]:
        """
        Retrieve chunks using semantic and keyword search.

        Args:
            question:
                User's question.

            top_k:
                Number of final results to return.

            source:
                Optional exact stored document filename.
                When supplied, retrieval is restricted to that
                document in Pinecone and SQLite.

        Returns:
            Ranked hybrid retrieval results.
        """

        if not question or not question.strip():
            return []
        if not user_id:
            raise ValueError("user_id is required for private retrieval.")
        keyword_store = self._keyword_store_for(user_id)

        top_k = top_k or config.TOP_K

        candidate_k = min(
            max(top_k * 5, 20),
            100
        )

        # Normalize source to the stored filename.
        if source:
            source = os.path.basename(source)

        visual_question = self._is_visual_question(question)

        # -----------------------------------------------------
        # 1. SEMANTIC SEARCH
        # -----------------------------------------------------

        query_embedding = self.embedder.embed_query(question)

        semantic_matches = self.store.query(
            query_embedding,
            top_k=candidate_k,
            source=source,
            user_id=user_id,
        )

        # -----------------------------------------------------
        # 2. KEYWORD SEARCH
        # -----------------------------------------------------

        keyword_question = (
            self._expand_visual_question(question)
            if visual_question
            else question
        )

        keyword_matches = keyword_store.query(
            keyword_question,
            top_k=candidate_k,
            source=source,
        )

        # -----------------------------------------------------
        # 3. WEIGHTED RECIPROCAL RANK FUSION
        # -----------------------------------------------------

        combined = {}

        rrf_constant = 60

        semantic_weight = 1.0
        keyword_weight = 10.0

        def add_results(matches, method, weight):

            for rank, match in enumerate(matches, start=1):

                # Extra safety: do not mix other documents into
                # a source-restricted retrieval.
                if source and os.path.basename(
                    str(match.get("source", ""))
                ) != source:
                    continue

                key = (
                    match.get("source", ""),
                    match.get("page", ""),
                    match.get("file_type", "unknown"),
                    match.get("figure_number"),
                    match.get("chunk_id", 0),
                    match.get("text", "")
                )

                if key not in combined:

                    item = {
                        "text": match["text"],
                        "source": match.get("source", "unknown"),
                        "page": match.get("page", "?"),
                        "file_type": match.get(
                            "file_type", "unknown"
                        ),
                        "chunk_id": match.get("chunk_id", 0),
                        "hybrid_score": 0.0,
                        "retrieval_method": method
                    }

                    # Preserve figure-specific metadata.
                    for field in (
                        "figure_number",
                        "caption",
                        "vision_model"
                    ):
                        if field in match:
                            item[field] = match[field]

                    combined[key] = item

                else:
                    combined[key]["retrieval_method"] = "hybrid"

                    # Fill missing figure metadata.
                    for field in (
                        "figure_number",
                        "caption",
                        "vision_model"
                    ):
                        if (
                            field in match
                            and field not in combined[key]
                        ):
                            combined[key][field] = match[field]

                if "score" in match:
                    combined[key]["score"] = match["score"]

                combined[key]["hybrid_score"] += (
                    weight / (rrf_constant + rank)
                )

        add_results(
            semantic_matches,
            "semantic",
            semantic_weight
        )

        add_results(
            keyword_matches,
            "keyword",
            keyword_weight
        )

        # -----------------------------------------------------
        # 4. VISUAL CONTENT PRIORITY
        # -----------------------------------------------------

        if visual_question:

            for item in combined.values():

                if item["file_type"] in (
                    "pdf_visual_summary",
                    "pdf_figure_description"
                ):

                    item["hybrid_score"] += 1.0

                    item["retrieval_method"] += (
                        "+visual_priority"
                    )

        # -----------------------------------------------------
        # 5. FINAL RANKING
        # -----------------------------------------------------

        ranked_matches = sorted(
            combined.values(),
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        return ranked_matches[:top_k]

    # ---------------------------------------------------------
    # GROUNDED ANSWER GENERATION
    # ---------------------------------------------------------

    
    def ask(
        self,
        question: str,
        top_k: int = None,
        conversation_history: List[Dict] = None,
        user_id: str = None,
    ) -> Dict:
        """
        Retrieve relevant document context and generate
        an answer using previous conversation messages
        when available.
        """

        matches = self.query(
            question,
            top_k=top_k,
            user_id=user_id,
        )

        answer = self.generator.generate(
            question,
            matches,
            conversation_history=conversation_history
        )

        return {
            "answer": answer,
            "sources": matches
        }


    # ---------------------------------------------------------
    # DOCUMENT-TO-VIDEO COMPARISON
    # ---------------------------------------------------------

    def compare_document_and_video(
        self,
        document_filename: str,
        video_data: Dict,
        user_id: str = None,
        question: str = (
            "Compare the concepts explained in the document "
            "and video. Identify similarities, differences, "
            "and missing concepts."
        )
    ) -> Dict:
        """
        Compare one selected document against one processed video.

        Document evidence is retrieved only from the selected
        document. Video evidence comes from its transcript and
        timestamped frame descriptions.

        Requires GroqGenerator.generate_comparison().
        """

        if not document_filename:
            raise ValueError(
                "A document filename is required."
            )

        if not isinstance(video_data, dict):
            raise ValueError(
                "Invalid video analysis data."
            )

        if not question or not question.strip():
            raise ValueError(
                "Comparison question cannot be empty."
            )

        document_filename = os.path.basename(
            document_filename
        )

        print(
            f"[Comparison] Retrieving document evidence: "
            f"{document_filename}"
        )

        # Retrieve only chunks belonging to the selected document.
        document_matches = self.query(
            question,
            top_k=8,
            source=document_filename,
            user_id=user_id,
        )

        if not document_matches:
            print(
                "[Comparison] No matching document chunks found."
            )

        transcript = str(
            video_data.get("transcript", "") or ""
        )

        frames = video_data.get("frames", [])

        if not isinstance(frames, list):
            frames = []

        # -----------------------------------------------------
        # GENERATE COMPARISON
        # -----------------------------------------------------

        print("[Comparison] Generating document-video comparison...")

        answer = self.generator.generate_comparison(
            question=question.strip(),
            document_matches=document_matches,
            video_data=video_data
        )

        # -----------------------------------------------------
        # RETURN STRUCTURED RESULT
        # -----------------------------------------------------

        video_evidence = {
            "transcript_available": bool(transcript.strip()),
            "transcript_characters": len(transcript),
            "frame_count": len(frames),
            "frames": [
                {
                    "frame": frame.get("frame"),
                    "timestamp": frame.get("timestamp"),
                    "description": frame.get("description", "")
                }
                for frame in frames
                if isinstance(frame, dict)
            ]
        }

        return {
            "answer": answer,
            "document": {
                "filename": document_filename,
                "source_count": len(document_matches),
                "sources": document_matches
            },
            "video": video_evidence
        }

    # ---------------------------------------------------------
    # DIRECT IMAGE ANALYSIS
    # ---------------------------------------------------------

    def analyze_image(
        self,
        image_path: str,
        question: str
    ) -> str:
        """
        Analyze an image using OCR and Groq Vision.

        OCR is performed by the existing MultiFormatLoader.
        Tesseract is not required.
        """

        image_path = os.path.abspath(image_path)

        if not os.path.isfile(image_path):
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        extension = os.path.splitext(image_path)[1].lower()

        if extension not in SUPPORTED_IMAGES:
            raise ValueError(
                f"Unsupported image extension: {extension}"
            )

        if not question or not question.strip():
            raise ValueError(
                "Image question cannot be empty."
            )

        # -----------------------------------------------------
        # EXTRACT TEXT USING EXISTING OCR LOADER
        # -----------------------------------------------------

        ocr_text = ""

        try:
            loader = MultiFormatLoader(image_path)

            ocr_text = loader._extract_image_text(
                image_path
            )

            if ocr_text:
                ocr_text = ocr_text[:1200]

        except Exception as exc:
            print(
                f"[Image OCR] Could not extract text: {exc}"
            )

        # -----------------------------------------------------
        # COMBINE OCR EVIDENCE WITH VISUAL UNDERSTANDING
        # -----------------------------------------------------

        return self.vision_analyzer.analyze_image(
            image_path=image_path,
            question=question.strip(),
            ocr_text=ocr_text or None
        )
