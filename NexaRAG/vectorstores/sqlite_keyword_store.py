
"""
sqlite_keyword_store.py
-----------------------
NexaRAG SQLite keyword retrieval store.

Features:
- SQLite FTS5 full-text search
- Document chunk indexing
- Additive PDF figure indexing
- Combined document and figure retrieval
- Reciprocal Rank Fusion (RRF)
- Optional source filtering for individual-document retrieval
- Duplicate removal
- Backward-compatible document metadata
"""

import os
import re
import sqlite3
from typing import Dict, List, Optional


class SQLiteKeywordStore:
    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were",
        "be", "been", "being", "am",
        "and", "or", "but", "if", "then", "else",
        "of", "at", "by", "for", "with", "about",
        "against", "between", "into", "through",
        "during", "before", "after", "above", "below",
        "to", "from", "up", "down", "in", "out",
        "on", "off", "over", "under",
        "again", "further", "once",
        "here", "there", "when", "where", "why", "how",
        "all", "any", "both", "each", "few", "more",
        "most", "other", "some", "such",
        "no", "nor", "not", "only", "own", "same",
        "so", "than", "too", "very",
        "can", "will", "just", "should", "now",
        "this", "that", "these", "those",
        "what", "which", "who", "whom",
        "i", "me", "my", "we", "our", "you", "your",
        "he", "she", "it", "they", "them",
        "do", "does", "did", "doing",
        "have", "has", "had",
        "as", "because", "while",
    }

    def __init__(self, db_path: str = "data/nexarag.db"):
        self.db_path = db_path

        # Create the parent directory when a directory is included.
        parent = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(parent, exist_ok=True)

        self._initialize_database()

    # ---------------------------------------------------------
    # DATABASE CONNECTION
    # ---------------------------------------------------------

    def _connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    # ---------------------------------------------------------
    # DATABASE INITIALIZATION
    # ---------------------------------------------------------

    def _initialize_database(self):
        with self._connect() as connection:
            self._create_table(connection)
            self._create_figure_table(connection)

    def _create_table(self, connection):
        """
        Stores ordinary document chunks.

        FTS5 columns:
        source, page, chunk_id, file_type, text
        """

        connection.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
            USING fts5(
                source,
                page,
                chunk_id,
                file_type,
                text
            )
            """
        )

        connection.commit()

    def _create_figure_table(self, connection):
        """
        Stores PDF figure descriptions and visual metadata.
        """

        connection.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS figure_chunks_fts
            USING fts5(
                figure_id,
                source,
                page,
                chunk_id,
                file_type,
                figure_number,
                caption,
                vision_model,
                text
            )
            """
        )

        connection.commit()

    # ---------------------------------------------------------
    # DOCUMENT UPSERT
    # ---------------------------------------------------------

    def upsert(self, chunks: List[Dict]):
        """
        Insert or replace document chunks.

        Existing records for the supplied source filenames
        are removed before inserting the new chunks.
        """

        if not chunks:
            return

        with self._connect() as connection:
            sources = {
                str(chunk.get("source", ""))
                for chunk in chunks
                if chunk.get("source")
            }

            # Remove old records belonging to these sources.
            for source in sources:
                connection.execute(
                    "DELETE FROM chunks_fts WHERE source = ?",
                    (source,),
                )

            for chunk in chunks:
                text = str(chunk.get("text", "")).strip()
                source = str(chunk.get("source", "")).strip()

                if not text or not source:
                    continue

                connection.execute(
                    """
                    INSERT INTO chunks_fts (
                        source,
                        page,
                        chunk_id,
                        file_type,
                        text
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        source,
                        str(chunk.get("page", "")),
                        str(chunk.get("chunk_id", "")),
                        str(chunk.get("file_type", "")),
                        text,
                    ),
                )

            connection.commit()

    # ---------------------------------------------------------
    # ADDITIVE FIGURE UPSERT
    # ---------------------------------------------------------

    def upsert_additive(self, chunks: List[Dict]):
        """
        Add PDF figure descriptions without deleting
        the document's existing text chunks.

        A matching figure_id is replaced individually.

        Returns:
            Number of figure records successfully inserted.
        """

        if not chunks:
            return 0

        inserted_count = 0

        with self._connect() as connection:
            for chunk in chunks:
                text = str(chunk.get("text", "")).strip()
                source = str(chunk.get("source", "")).strip()

                figure_id = str(
                    chunk.get("figure_id")
                    or chunk.get("chunk_id")
                    or ""
                ).strip()

                # Do not silently skip records. The caller expects
                # one SQLite insertion for every generated figure.
                if not text or not source or not figure_id:
                    raise ValueError(
                        "Invalid PDF figure record: "
                        "figure_id, source, and text are required."
                    )

                # Replace only this figure record.
                connection.execute(
                    """
                    DELETE FROM figure_chunks_fts
                    WHERE figure_id = ?
                    """,
                    (figure_id,),
                )

                connection.execute(
                    """
                    INSERT INTO figure_chunks_fts (
                        figure_id,
                        source,
                        page,
                        chunk_id,
                        file_type,
                        figure_number,
                        caption,
                        vision_model,
                        text
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        figure_id,
                        source,
                        str(chunk.get("page", "")),
                        str(chunk.get("chunk_id", figure_id)),
                        str(chunk.get("file_type", "pdf")),
                        str(chunk.get("figure_number", "")),
                        str(chunk.get("caption", "")),
                        str(chunk.get("vision_model", "")),
                        text,
                    ),
                )

                inserted_count += 1

            connection.commit()

        return inserted_count

    # ---------------------------------------------------------
    # QUERY PREPARATION
    # ---------------------------------------------------------

    def _prepare_query(self, question: str) -> str:
        """
        Convert a natural-language question into an FTS5
        OR query while removing common stop words.
        """

        words = re.findall(r"[a-zA-Z0-9_]+", question.lower())

        words = [
            word
            for word in words
            if word not in self.STOP_WORDS and len(word) > 1
        ]

        # Remove duplicate terms while preserving order.
        words = list(dict.fromkeys(words))

        if not words:
            return ""

        # FTS5 OR search.
        return " OR ".join(
            '"' + word.replace('"', '""') + '"'
            for word in words
        )

    # ---------------------------------------------------------
    # RESULT MERGING
    # ---------------------------------------------------------

    @staticmethod
    def _add_record(results, seen, row, rank, is_figure=False):
        """
        Add a search result using Reciprocal Rank Fusion.

        Results with the same source and chunk_id are merged.
        """

        source = row["source"]
        chunk_id = row["chunk_id"]

        key = (source, chunk_id)

        rrf_score = 1.0 / (60 + rank)

        if key not in seen:
            result = {
                "source": source,
                "page": row["page"],
                "chunk_id": chunk_id,
                "file_type": row["file_type"],
                "text": row["text"],
                "keyword_score": rrf_score,
                "score": rrf_score,
            }

            if is_figure:
                result.update(
                    {
                        "figure_id": row["figure_id"],
                        "figure_number": row["figure_number"],
                        "caption": row["caption"],
                        "vision_model": row["vision_model"],
                        "is_figure": True,
                    }
                )
            else:
                result["is_figure"] = False

            seen[key] = result
            results.append(result)

        else:
            seen[key]["keyword_score"] += rrf_score
            seen[key]["score"] = seen[key]["keyword_score"]

            # Preserve figure metadata if the same chunk
            # was also found in the figure index.
            if is_figure:
                seen[key].update(
                    {
                        "figure_id": row["figure_id"],
                        "figure_number": row["figure_number"],
                        "caption": row["caption"],
                        "vision_model": row["vision_model"],
                        "is_figure": True,
                    }
                )

    # ---------------------------------------------------------
    # HYBRID KEYWORD QUERY
    # ---------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: int = 10,
        source: Optional[str] = None,
    ) -> List[Dict]:
        """
        Search ordinary document chunks and PDF figure chunks.

        Args:
            question:
                User's search question.

            top_k:
                Maximum number of results to return.

            source:
                Optional exact stored document filename.
                When supplied, only chunks belonging to
                that document are returned.

        Returns:
            A list of ranked matching chunks.
        """

        if not question or not question.strip():
            return []

        top_k = max(1, int(top_k))

        match_query = self._prepare_query(question)

        if not match_query:
            return []

        candidate_k = max(top_k * 3, 20)

        results = []
        seen = {}

        # Build source conditions using bound parameters.
        document_source_condition = ""
        figure_source_condition = ""

        document_params = [match_query, candidate_k]
        figure_params = [match_query, candidate_k]

        if source:
            document_source_condition = "AND source = ?"
            figure_source_condition = "AND source = ?"

            document_params.append(source)
            figure_params.append(source)

        with self._connect() as connection:

            # -------------------------------------------------
            # SEARCH ORDINARY DOCUMENT CHUNKS
            # -------------------------------------------------

            document_sql = f"""
                SELECT
                    source,
                    page,
                    chunk_id,
                    file_type,
                    text,
                    bm25(chunks_fts) AS rank_score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                {document_source_condition}
                ORDER BY rank_score
                LIMIT ?
            """

            # LIMIT is supplied as the second parameter.
            document_params = [match_query]

            if source:
                document_params.append(source)

            document_params.append(candidate_k)

            document_rows = connection.execute(
                document_sql,
                document_params,
            ).fetchall()

            for rank, row in enumerate(document_rows, start=1):
                self._add_record(
                    results,
                    seen,
                    row,
                    rank,
                    is_figure=False,
                )

            # -------------------------------------------------
            # SEARCH PDF FIGURE CHUNKS
            # -------------------------------------------------

            figure_sql = f"""
                SELECT
                    figure_id,
                    source,
                    page,
                    chunk_id,
                    file_type,
                    figure_number,
                    caption,
                    vision_model,
                    text,
                    bm25(figure_chunks_fts) AS rank_score
                FROM figure_chunks_fts
                WHERE figure_chunks_fts MATCH ?
                {figure_source_condition}
                ORDER BY rank_score
                LIMIT ?
            """

            figure_params = [match_query]

            if source:
                figure_params.append(source)

            figure_params.append(candidate_k)

            figure_rows = connection.execute(
                figure_sql,
                figure_params,
            ).fetchall()

            for rank, row in enumerate(figure_rows, start=1):
                self._add_record(
                    results,
                    seen,
                    row,
                    rank,
                    is_figure=True,
                )

        # -----------------------------------------------------
        # FINAL RANKING
        # -----------------------------------------------------

        results.sort(
            key=lambda item: item["keyword_score"],
            reverse=True,
        )

        return results[:top_k]

    # ---------------------------------------------------------
    # DELETE DOCUMENT
    # ---------------------------------------------------------

    def delete_by_source(self, source: str):
        """
        Delete ordinary chunks and figure chunks
        belonging to one exact stored source filename.
        """

        if not source:
            return

        with self._connect() as connection:
            connection.execute(
                "DELETE FROM chunks_fts WHERE source = ?",
                (source,),
            )

            connection.execute(
                "DELETE FROM figure_chunks_fts WHERE source = ?",
                (source,),
            )

            connection.commit()
