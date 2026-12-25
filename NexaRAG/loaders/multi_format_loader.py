
"""
multi_format_loader.py
----------------------
Loads supported document and image formats into normalized text records.

Supported formats:
- PDF: Text extraction, embedded image detection, figure captions, OCR fallback
- DOCX: Paragraphs, tables, headers, and footers
- TXT: UTF-8 text files
- CSV: Structured row extraction
- Images: JPG, JPEG, PNG, WEBP using EasyOCR

PDF processing:
- PyMuPDF for PDF page rendering
- pypdf for PDF text extraction and image detection
- EasyOCR for scanned-page OCR
- Figure caption extraction
- PDF visual summary generation

Note:
Poppler and pdf2image are not required.
EasyOCR is still required for scanned PDF pages.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from docx import Document as DocxDocument
from pypdf import PdfReader


SUPPORTED_DOCUMENTS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv",
}

SUPPORTED_IMAGES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}

SUPPORTED_EXTENSIONS = SUPPORTED_DOCUMENTS | SUPPORTED_IMAGES


class MultiFormatLoader:

    def __init__(self, source: str):
        self.path = Path(source)
        self._ocr_reader = None

    # ---------------------------------------------------------
    # COMMON RECORD CREATION
    # ---------------------------------------------------------

    def _record(
        self,
        text: str,
        page: int,
        file_type: str,
        extra_metadata: Dict | None = None,
    ) -> Dict:

        cleaned_text = text.strip()

        metadata = {
            "source": self.path.name,
            "page": page,
            "file_type": file_type,
        }

        if extra_metadata:
            metadata.update(extra_metadata)

        return {
            "text": cleaned_text,
            "metadata": metadata,
        }

    # ---------------------------------------------------------
    # OCR INITIALIZATION
    # ---------------------------------------------------------

    def _get_ocr_reader(self):
        """Initialize EasyOCR only when OCR is required."""

        if self._ocr_reader is None:
            try:
                import easyocr

            except ImportError as exc:
                raise RuntimeError(
                    "OCR requires EasyOCR. Install it using:\n"
                    "pip install easyocr"
                ) from exc

            self._ocr_reader = easyocr.Reader(
                ["en"],
                gpu=False,
            )

        return self._ocr_reader

    def _extract_image_text(self, image_source) -> str:
        """Extract visible text from an image path or image array."""

        reader = self._get_ocr_reader()

        results = reader.readtext(
            image_source,
            detail=0,
            paragraph=True,
        )

        return "\n".join(
            item.strip()
            for item in results
            if isinstance(item, str) and item.strip()
        )

    # ---------------------------------------------------------
    # PDF IMAGE DETECTION
    # ---------------------------------------------------------

    def _get_page_images(self, page) -> Tuple[int, List[str]]:
        """
        Count image objects exposed by pypdf on a PDF page.

        This counts embedded image objects, not necessarily
        visually distinct figures. Vector diagrams may not
        appear in this list.
        """

        try:
            images = page.images
            image_names = []

            for image in images:
                name = getattr(image, "name", None)

                if name:
                    image_names.append(str(name))
                else:
                    image_names.append(
                        f"image_{len(image_names) + 1}"
                    )

            return len(image_names), image_names

        except Exception:
            return 0, []

    # ---------------------------------------------------------
    # FIGURE CAPTION EXTRACTION
    # ---------------------------------------------------------

    def _extract_figure_captions(self, text: str) -> List[Dict]:
        """
        Extract numbered figure captions, including wrapped lines.

        Captions continue until:
        - A blank line
        - Another figure caption
        - A page-number-only line
        - A line ending with sentence-ending punctuation
        """

        lines = text.splitlines()
        captions = []

        figure_pattern = re.compile(
            r"^\s*(?:Figure|Fig\.?)\s+(\d+)\s*[:.]\s*(.*)$",
            re.IGNORECASE,
        )

        sentence_end_pattern = re.compile(
            r"""[.!?]["')\]]?\s*$"""
        )

        i = 0

        while i < len(lines):

            match = figure_pattern.match(lines[i])

            if not match:
                i += 1
                continue

            figure_number = int(match.group(1))
            caption_parts = []

            first_part = match.group(2).strip()

            if first_part:
                caption_parts.append(first_part)

            caption_complete = bool(
                sentence_end_pattern.search(first_part)
            )

            i += 1

            while i < len(lines) and not caption_complete:

                cleaned = lines[i].strip()

                if not cleaned:
                    break

                if figure_pattern.match(cleaned):
                    break

                if re.fullmatch(r"\d+", cleaned):
                    break

                caption_parts.append(cleaned)

                if sentence_end_pattern.search(cleaned):
                    caption_complete = True

                i += 1

            caption = " ".join(caption_parts)
            caption = re.sub(r"\s+", " ", caption).strip()

            if caption:
                captions.append({
                    "figure_number": figure_number,
                    "caption": caption,
                })

            if i < len(lines) and not lines[i].strip():
                i += 1

        return captions

    # ---------------------------------------------------------
    # PDF LOADER - PYMuPDF + EASYOCR
    # ---------------------------------------------------------

    def _load_pdf(self) -> List[Dict]:
        """
        Extract PDF text and visual metadata page by page.

        pypdf:
            Extracts text and embedded image metadata.

        PyMuPDF:
            Renders scanned PDF pages into images.

        EasyOCR:
            Extracts text from rendered scanned pages.

        Does not require Poppler or pdf2image.
        """

        import fitz

        reader = PdfReader(str(self.path))

        render_doc = fitz.open(str(self.path))

        records = []
        page_visual_details = []

        total_embedded_images = 0
        total_numbered_figures = 0

        pdf_page_count = len(reader.pages)

        try:

            if render_doc.page_count != pdf_page_count:
                raise RuntimeError(
                    "PDF page count mismatch between pypdf "
                    "and PyMuPDF."
                )

            for page_number, page in enumerate(
                reader.pages,
                start=1,
            ):

                text = (page.extract_text() or "").strip()

                image_count, image_names = self._get_page_images(
                    page
                )

                total_embedded_images += image_count

                figure_captions = self._extract_figure_captions(
                    text
                )

                total_numbered_figures += len(figure_captions)

                page_visual_details.append({
                    "page": page_number,
                    "embedded_image_count": image_count,
                    "figure_captions": figure_captions,
                })

                # -------------------------------------------------
                # OCR FALLBACK FOR SCANNED PAGES
                # -------------------------------------------------

                if not text:

                    try:

                        render_page = render_doc.load_page(
                            page_number - 1
                        )

                        pix = render_page.get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            alpha=False,
                        )

                        image_array = np.frombuffer(
                            pix.samples,
                            dtype=np.uint8,
                        ).reshape(
                            pix.height,
                            pix.width,
                            pix.n,
                        )

                        text = self._extract_image_text(
                            image_array
                        )

                    except Exception as exc:

                        raise RuntimeError(
                            f"Could not process PDF page "
                            f"{page_number} with PyMuPDF OCR: {exc}"
                        ) from exc

                # -------------------------------------------------
                # PAGE VISUAL INFORMATION
                # -------------------------------------------------

                visual_text_parts = []

                if image_count:

                    visual_text_parts.append(
                        f"This PDF page contains {image_count} "
                        f"embedded image object(s)."
                    )

                for figure in figure_captions:

                    visual_text_parts.append(
                        f"Figure {figure['figure_number']}: "
                        f"{figure['caption']}"
                    )

                combined_text = text

                if visual_text_parts:

                    combined_text = (
                        combined_text
                        + "\n\nPDF VISUAL INFORMATION:\n"
                        + "\n".join(visual_text_parts)
                    ).strip()

                # -------------------------------------------------
                # CREATE PAGE RECORD
                # -------------------------------------------------

                if combined_text.strip() or image_count:

                    records.append(
                        self._record(
                            combined_text
                            or (
                                f"Page {page_number} contains "
                                f"{image_count} embedded image object(s)."
                            ),
                            page_number,
                            "pdf",
                            {
                                "embedded_image_count": image_count,
                                "embedded_image_names": image_names,
                                "figure_captions": figure_captions,
                                "pdf_page_count": pdf_page_count,
                                "document_total_embedded_images": 0,
                                "document_total_numbered_figures": 0,
                            },
                        )
                    )

        finally:
            render_doc.close()

        # -----------------------------------------------------
        # ADD DOCUMENT-WIDE TOTALS
        # -----------------------------------------------------

        for record in records:

            metadata = record["metadata"]

            metadata["document_total_embedded_images"] = (
                total_embedded_images
            )

            metadata["document_total_numbered_figures"] = (
                total_numbered_figures
            )

        # -----------------------------------------------------
        # BUILD SEARCHABLE PDF VISUAL SUMMARY
        # -----------------------------------------------------

        summary_lines = [
            f"PDF visual summary for {self.path.name}.",
            f"Total PDF pages: {pdf_page_count}.",
            (
                "Total embedded image objects: "
                f"{total_embedded_images}."
            ),
            (
                "Total numbered figure captions detected: "
                f"{total_numbered_figures}."
            ),
            "",
            "Page-wise image and figure information:",
        ]

        for detail in page_visual_details:

            page_number = detail["page"]
            image_count = detail["embedded_image_count"]
            captions = detail["figure_captions"]

            summary_lines.append(
                f"Page {page_number}: "
                f"{image_count} embedded image object(s)."
            )

            for figure in captions:

                summary_lines.append(
                    f"Page {page_number}, "
                    f"Figure {figure['figure_number']}: "
                    f"{figure['caption']}"
                )

        summary_text = "\n".join(summary_lines)

        records.append(
            self._record(
                summary_text,
                0,
                "pdf_visual_summary",
                {
                    "pdf_page_count": pdf_page_count,
                    "document_total_embedded_images": (
                        total_embedded_images
                    ),
                    "document_total_numbered_figures": (
                        total_numbered_figures
                    ),
                    "page_visual_details": page_visual_details,
                },
            )
        )

        return records

    # ---------------------------------------------------------
    # DOCX LOADER
    # ---------------------------------------------------------

    def _load_docx(self) -> List[Dict]:
        """Extract paragraphs, tables, headers, and footers."""

        doc = DocxDocument(str(self.path))

        parts = []

        for paragraph in doc.paragraphs:

            text = paragraph.text.strip()

            if text:
                parts.append(text)

        for table in doc.tables:

            for row in table.rows:

                cells = [
                    cell.text.strip().replace("\n", " ")
                    for cell in row.cells
                ]

                if any(cells):
                    parts.append(" | ".join(cells))

        for section in doc.sections:

            for paragraph in section.header.paragraphs:

                text = paragraph.text.strip()

                if text:
                    parts.append(text)

            for paragraph in section.footer.paragraphs:

                text = paragraph.text.strip()

                if text:
                    parts.append(text)

        text = "\n".join(parts)

        if not text.strip():
            return []

        return [
            self._record(
                text,
                1,
                "docx",
            )
        ]

    # ---------------------------------------------------------
    # TXT LOADER
    # ---------------------------------------------------------

    def _load_txt(self) -> List[Dict]:
        """Load UTF-8 text with BOM support."""

        text = self.path.read_text(
            encoding="utf-8-sig",
            errors="replace",
        ).strip()

        if not text:
            return []

        return [
            self._record(
                text,
                1,
                "txt",
            )
        ]

    # ---------------------------------------------------------
    # CSV LOADER
    # ---------------------------------------------------------

    def _load_csv(self) -> List[Dict]:
        """Extract CSV rows while preserving column names."""

        rows = []

        with self.path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
            errors="replace",
        ) as stream:

            reader = csv.reader(stream)

            headers = next(reader, None)

            if headers:
                headers = [
                    value.strip()
                    for value in headers
                ]

            for row_number, row in enumerate(
                reader,
                start=2,
            ):

                values = [
                    value.strip()
                    for value in row
                ]

                if not any(values):
                    continue

                if headers:

                    formatted = []

                    for index, value in enumerate(values):

                        column = (
                            headers[index]
                            if index < len(headers)
                            and headers[index]
                            else f"Column {index + 1}"
                        )

                        formatted.append(
                            f"{column}: {value}"
                        )

                    rows.append(" | ".join(formatted))

                else:
                    rows.append(" | ".join(values))

        text = "\n".join(rows)

        if not text.strip():
            return []

        return [
            self._record(
                text,
                1,
                "csv",
            )
        ]

    # ---------------------------------------------------------
    # IMAGE LOADER
    # ---------------------------------------------------------

    def _load_image(self) -> List[Dict]:
        """Extract visible text from supported image formats."""

        text = self._extract_image_text(str(self.path))

        if not text.strip():
            return []

        return [
            self._record(
                text,
                1,
                "image_ocr",
            )
        ]

    # ---------------------------------------------------------
    # MAIN LOADER
    # ---------------------------------------------------------

    def load(self) -> List[Dict]:
        """Detect the file extension and call the appropriate loader."""

        if not self.path.is_file():

            raise FileNotFoundError(
                f"File not found: {self.path}"
            )

        suffix = self.path.suffix.lower()

        if suffix not in SUPPORTED_EXTENSIONS:

            raise ValueError(
                f"Unsupported file format: {suffix}"
            )

        if suffix == ".pdf":

            records = self._load_pdf()

        elif suffix == ".docx":

            records = self._load_docx()

        elif suffix == ".txt":

            records = self._load_txt()

        elif suffix == ".csv":

            records = self._load_csv()

        elif suffix in SUPPORTED_IMAGES:

            records = self._load_image()

        else:

            records = []

        if not records:

            if suffix in SUPPORTED_IMAGES:

                raise ValueError(
                    "No readable text was detected in this image."
                )

            raise ValueError(
                "No extractable text was found in this file."
            )

        return records
