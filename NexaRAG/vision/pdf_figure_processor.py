"""
pdf_figure_processor.py
-----------------------
Renders selected PDF pages and analyzes numbered figures
using the separate Groq Vision model.

This module does not automatically run during application startup.
It does not modify Pinecone or SQLite.
"""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List

import pymupdf
from pypdf import PdfReader

from config import config
from loaders.multi_format_loader import MultiFormatLoader
from vision.groq_vision_analyzer import GroqVisionAnalyzer


class PDFFigureProcessor:

    def __init__(self, dpi: int = 160):
        if dpi < 72:
            raise ValueError("DPI must be at least 72.")

        self.dpi = dpi

        self.analyzer = GroqVisionAnalyzer(
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_VISION_MODEL,
            temperature=0.2,
            max_tokens=800,
        )

    @staticmethod
    def _make_figure_id(source: str, figure_number: int) -> str:
        """
        Create a stable ID for a figure from its source filename
        and figure number. Re-indexing the same figure replaces
        that figure instead of creating a duplicate.
        """
        identity = f"{source}:{figure_number}".encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()[:24]
        return f"pdf-figure-{digest}"

    def analyze(
        self,
        pdf_path: str,
        figure_numbers: List[int],
    ) -> List[Dict]:
        """
        Analyze only the explicitly requested figure numbers.

        Each returned record exposes source, page, file_type,
        figure_number, caption, vision_model, figure_id,
        chunk_id, and text at the top level. The same metadata
        is also retained in a nested metadata dictionary for
        compatibility with components that consume that format.
        """

        path = Path(pdf_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"PDF file not found: {path}"
            )

        if path.suffix.lower() != ".pdf":
            raise ValueError("The supplied file must be a PDF.")

        if not figure_numbers:
            raise ValueError(
                "Specify at least one figure number."
            )

        if any(
            not isinstance(number, int) or isinstance(number, bool)
            or number < 1
            for number in figure_numbers
        ):
            raise ValueError(
                "Figure numbers must be positive integers."
            )

        if len(set(figure_numbers)) != len(figure_numbers):
            raise ValueError(
                "Duplicate figure numbers were supplied."
            )

        # Reuse the existing caption extraction logic.
        loader = MultiFormatLoader(str(path))
        reader = PdfReader(str(path))

        requested_figures = set(figure_numbers)
        records = []
        processed_figures = set()

        with pymupdf.open(str(path)) as pdf_document:

            with TemporaryDirectory(
                prefix="nexarag_vision_"
            ) as temp_directory:

                temp_directory = Path(temp_directory)

                for page_index, pdf_page in enumerate(
                    reader.pages
                ):

                    page_number = page_index + 1

                    page_text = (
                        pdf_page.extract_text() or ""
                    )

                    captions = loader._extract_figure_captions(
                        page_text
                    )

                    selected_captions = [
                        caption
                        for caption in captions
                        if caption["figure_number"]
                        in requested_figures
                        and caption["figure_number"]
                        not in processed_figures
                    ]

                    if not selected_captions:
                        continue

                    # Render the actual PDF page, including
                    # vector graphics and embedded images.
                    page = pdf_document.load_page(
                        page_index
                    )

                    scale = self.dpi / 72

                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(scale, scale),
                        colorspace=pymupdf.csRGB,
                        alpha=False,
                    )

                    image_path = (
                        temp_directory
                        / f"page_{page_number}.png"
                    )

                    pixmap.save(str(image_path))

                    for figure in selected_captions:

                        figure_number = figure[
                            "figure_number"
                        ]

                        caption = str(
                            figure.get("caption", "")
                        ).strip()

                        question = (
                            f"Analyze Figure {figure_number} "
                            "in this PDF page. Focus on the "
                            "actual diagram, its visible labels, "
                            "components, arrows, connections, "
                            "and data flow. Distinguish the "
                            "figure from surrounding page text. "
                            "Do not invent visual details."
                        )

                        description = (
                            self.analyzer.analyze_image(
                                image_path=str(image_path),
                                question=question,
                                figure_caption=caption,
                            )
                        )

                        description = str(
                            description or ""
                        ).strip()

                        if not description:
                            raise RuntimeError(
                                "Vision analysis returned an empty "
                                f"description for Figure {figure_number}."
                            )

                        record_text = (
                            f"PDF FIGURE {figure_number}\n"
                            f"Caption: {caption}\n\n"
                            f"VISUAL ANALYSIS:\n"
                            f"{description}"
                        )

                        source = path.name
                        figure_id = self._make_figure_id(
                            source,
                            figure_number,
                        )

                        # Keep common fields at the top level.
                        # Both the embedding pipeline and SQLite
                        # additive figure index read these fields.
                        record = {
                            "figure_id": figure_id,
                            "chunk_id": figure_id,
                            "source": source,
                            "page": page_number,
                            "file_type": "pdf_figure_description",
                            "figure_number": figure_number,
                            "caption": caption,
                            "vision_model": config.GROQ_VISION_MODEL,
                            "text": record_text,
                        }

                        # Retain nested metadata for compatibility
                        # with vector-store code that reads metadata.
                        record["metadata"] = {
                            "figure_id": figure_id,
                            "chunk_id": figure_id,
                            "source": source,
                            "page": page_number,
                            "file_type": "pdf_figure_description",
                            "figure_number": figure_number,
                            "caption": caption,
                            "vision_model": config.GROQ_VISION_MODEL,
                        }

                        records.append(record)

                        processed_figures.add(
                            figure_number
                        )

        missing_figures = (
            requested_figures - processed_figures
        )

        if missing_figures:
            missing = sorted(missing_figures)

            raise ValueError(
                "Could not find the requested numbered "
                f"figure(s) in the PDF captions: {missing}"
            )

        return records
