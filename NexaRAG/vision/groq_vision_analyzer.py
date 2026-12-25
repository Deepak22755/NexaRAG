
"""
groq_vision_analyzer.py
-----------------------
NexaRAG Groq Vision Analyzer.

Features:
- Actual image-based understanding.
- EasyOCR extracted text support.
- Source-grounded image answers.
- Diagram and infographic understanding.
- PDF figure caption support.
- Video frame analysis.
- Confirmed and uncertain visual observations.
- Image validation and error handling.
- Automatic retries for temporary Groq API errors.
- Retry-After header support.
- Fast failure for hard quota and billing limits.
"""

import base64
import random
import time

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Optional

from groq import Groq


class GroqVisionAnalyzer:
    """Analyzes images using a Groq vision-capable model."""

    SUPPORTED_FORMATS = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }

    MAX_IMAGE_SIZE_MB = 20

    # Retry configuration.
    DEFAULT_MAX_RETRIES = 3
    DEFAULT_RETRY_DELAY = 2
    MAX_RETRY_DELAY = 60

    RETRYABLE_STATUS_CODES = {
        408,
        409,
        429,
        500,
        502,
        503,
        504,
    }

    QUOTA_ERROR_TERMS = (
        "insufficient_quota",
        "quota exceeded",
        "daily limit",
        "per day",
        "monthly limit",
        "billing",
        "billing hard limit",
        "insufficient balance",
        "payment required",
        "credits exhausted",
        "credit balance",
    )

    def __init__(
        self,
        api_key: str,
        model: str = "qwen/qwen3.8-27b",
        temperature: float = 0.2,
        max_tokens: int = 450,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: int = DEFAULT_RETRY_DELAY,
    ):
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing."
            )

        if not model:
            raise ValueError(
                "A Groq vision model is required."
            )

        if not 0 <= temperature <= 2:
            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        if max_tokens <= 0:
            raise ValueError(
                "max_tokens must be greater than zero."
            )

        if max_retries < 0:
            raise ValueError(
                "max_retries cannot be negative."
            )

        if retry_delay <= 0:
            raise ValueError(
                "retry_delay must be greater than zero."
            )

        self.client = Groq(
            api_key=api_key
        )

        self.model = model
        self.temperature = temperature

        # Keep output token usage controlled.
        self.max_tokens = min(max_tokens, 500)

        self.max_retries = max_retries
        self.retry_delay = retry_delay

    # ---------------------------------------------------------
    # RETRY HELPERS
    # ---------------------------------------------------------

    @staticmethod
    def _get_status_code(exc: Exception) -> Optional[int]:
        """Extract HTTP status code from a Groq/API exception."""

        status_code = getattr(
            exc,
            "status_code",
            None
        )

        if status_code is None:
            response = getattr(
                exc,
                "response",
                None
            )

            status_code = getattr(
                response,
                "status_code",
                None
            )

        try:
            return int(status_code) if status_code is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _get_error_text(exc: Exception) -> str:
        """Return normalized error text for classification."""

        parts = [
            str(exc),
            repr(exc),
        ]

        body = getattr(
            exc,
            "body",
            None
        )

        if body is not None:
            parts.append(str(body))

        response = getattr(
            exc,
            "response",
            None
        )

        if response is not None:
            try:
                parts.append(response.text)
            except Exception:
                pass

        return " ".join(parts).lower()

    @classmethod
    def _is_hard_quota_error(cls, exc: Exception) -> bool:
        """
        Detect errors that waiting and retrying cannot normally fix.

        Examples:
        - Daily token limit exhausted.
        - Monthly quota exhausted.
        - Billing or credit limit reached.
        """

        error_text = cls._get_error_text(exc)

        return any(
            term in error_text
            for term in cls.QUOTA_ERROR_TERMS
        )

    @staticmethod
    def _get_retry_after(exc: Exception) -> Optional[float]:
        """
        Read Retry-After from the API response.

        Supports:
        - Numeric seconds.
        - HTTP-date format.
        """

        response = getattr(
            exc,
            "response",
            None
        )

        headers = getattr(
            response,
            "headers",
            None
        )

        if not headers:
            return None

        retry_after = (
            headers.get("retry-after")
            or headers.get("Retry-After")
        )

        if not retry_after:
            return None

        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            pass

        try:
            retry_date = parsedate_to_datetime(
                retry_after
            )

            if retry_date.tzinfo is None:
                retry_date = retry_date.replace(
                    tzinfo=timezone.utc
                )

            current_time = datetime.now(
                timezone.utc
            )

            return max(
                0.0,
                (retry_date - current_time).total_seconds()
            )

        except (TypeError, ValueError, OverflowError):
            return None

    def _should_retry(self, exc: Exception) -> bool:
        """Determine whether an API error is temporary."""

        if self._is_hard_quota_error(exc):
            return False

        status_code = self._get_status_code(exc)

        return status_code in self.RETRYABLE_STATUS_CODES

    def _call_with_retries(self, api_call):
        """
        Execute a Groq API call with bounded retries.

        The first request is followed by at most max_retries
        additional attempts.

        Uses Retry-After when supplied by Groq. Otherwise,
        uses exponential backoff with a small random delay.
        """

        for attempt in range(self.max_retries + 1):

            try:
                return api_call()

            except Exception as exc:

                # No more retries available.
                if attempt >= self.max_retries:
                    raise

                # Hard quota or billing errors should fail fast.
                if self._is_hard_quota_error(exc):
                    raise

                # Retry only recognized temporary HTTP errors.
                if not self._should_retry(exc):
                    raise

                retry_after = self._get_retry_after(
                    exc
                )

                if retry_after is not None:
                    wait_seconds = min(
                        retry_after,
                        self.MAX_RETRY_DELAY
                    )
                else:
                    exponential_delay = (
                        self.retry_delay * (2 ** attempt)
                    )

                    jitter = random.uniform(
                        0,
                        0.5
                    )

                    wait_seconds = min(
                        exponential_delay + jitter,
                        self.MAX_RETRY_DELAY
                    )

                print(
                    f"[Groq Vision] Temporary API error "
                    f"(HTTP {self._get_status_code(exc)}). "
                    f"Retrying in {wait_seconds:.1f} seconds "
                    f"({attempt + 1}/{self.max_retries})."
                )

                time.sleep(wait_seconds)

    # ---------------------------------------------------------
    # IMAGE VALIDATION
    # ---------------------------------------------------------

    def _validate_image(self, image_path: str) -> Path:
        """Validate image existence, format and size."""

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Invalid image path: {path}"
            )

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(
                "Unsupported image format. "
                "Supported formats: JPG, JPEG, PNG, WEBP and GIF."
            )

        size_mb = path.stat().st_size / (1024 * 1024)

        if size_mb <= 0:
            raise ValueError(
                "Image file is empty."
            )

        if size_mb > self.MAX_IMAGE_SIZE_MB:
            raise ValueError(
                f"Image size is {size_mb:.2f} MB. "
                f"Maximum allowed size is "
                f"{self.MAX_IMAGE_SIZE_MB} MB."
            )

        return path

    # ---------------------------------------------------------
    # IMAGE ENCODING
    # ---------------------------------------------------------

    def _encode_image(self, image_path: Path) -> str:
        """Convert image to Base64 data URL."""

        mime_type = self.SUPPORTED_FORMATS[
            image_path.suffix.lower()
        ]

        with image_path.open("rb") as image_file:
            image_bytes = image_file.read()

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        return (
            f"data:{mime_type};base64,{encoded_image}"
        )

    # ---------------------------------------------------------
    # PROMPT GENERATION
    # ---------------------------------------------------------

    def _build_prompt(
        self,
        question: Optional[str] = None,
        figure_caption: Optional[str] = None,
        ocr_text: Optional[str] = None,
    ) -> str:
        """Build a source-grounded visual analysis prompt."""

        question = (
            question.strip()
            if isinstance(question, str)
            else ""
        )

        figure_caption = (
            figure_caption.strip()
            if isinstance(figure_caption, str)
            else ""
        )

        ocr_text = (
            ocr_text.strip()
            if isinstance(ocr_text, str)
            else ""
        )

        prompt = """
You are NexaRAG, an accurate visual question-answering assistant.

Answer the user's question using the supplied image as
the primary source of visual evidence.

STRICT EVIDENCE RULES:

1. Describe only objects and details supported by the image.
2. Do not invent objects, labels, numbers or text.
3. Do not guess exact object counts.
4. Do not invent information hidden by poor image quality.
5. Distinguish confirmed observations from uncertain details.
6. Do not automatically treat OCR text as correct.
7. If OCR and visible text disagree, acknowledge uncertainty.
8. Do not invent diagram components, arrows or relationships.
9. Use figure captions only as supporting context.
10. If information is unreadable, say so.
11. Do not introduce unrelated textbook information.
12. Answer the user's specific question directly.

VISUAL ANALYSIS:

- Identify the main subject.
- Describe important visible objects.
- Describe the background and layout.
- Read text only when it is legible.
- For charts, describe visible titles, axes and values.
- For diagrams, explain visible components and connections.
- For screenshots, describe visible interface elements.
- For tables, report only readable values.

RESPONSE:

Provide a clear and concise answer.

For detailed visual analysis, use these sections when relevant:

### Confirmed observations
Details directly supported by the image.

### Uncertain details
Details that cannot be identified confidently.

### Unavailable information
Relevant information that cannot be determined.
"""

        if question:
            prompt += f"""

USER QUESTION:
{question}
"""

        if figure_caption:
            prompt += f"""

DOCUMENT FIGURE CAPTION:
{figure_caption}

Use this caption as supporting context.
Do not assume every caption statement is visible.
"""

        if ocr_text:
            prompt += f"""

TEXT EXTRACTED USING OCR:
{ocr_text[:12000]}

Use OCR as additional evidence.
Verify it against the image wherever possible.
Do not invent unreadable text.
"""

        return prompt.strip()

    # ---------------------------------------------------------
    # IMAGE ANALYSIS
    # ---------------------------------------------------------

    def analyze_image(
        self,
        image_path: str,
        question: Optional[str] = None,
        figure_caption: Optional[str] = None,
        ocr_text: Optional[str] = None,
    ) -> str:
        """
        Analyze an image using Groq Vision.

        Args:
            image_path: Image file path.
            question: Question about the image.
            figure_caption: Optional PDF figure caption.
            ocr_text: Optional EasyOCR extracted text.

        Returns:
            Grounded image analysis as a string.
        """

        try:
            # 1. Validate image.
            image_file = self._validate_image(
                image_path
            )

            # 2. Encode image.
            image_data_url = self._encode_image(
                image_file
            )

            # 3. Build prompt.
            prompt = self._build_prompt(
                question=question,
                figure_caption=figure_caption,
                ocr_text=ocr_text,
            )

            # 4. Prepare Groq API request.
            def make_api_request():
                return self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are NexaRAG, a precise "
                                "visual analysis assistant. "
                                "Never invent visual details."
                            ),
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": prompt,
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": image_data_url
                                    },
                                },
                            ],
                        },
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )

            # 5. Send request with automatic retry.
            response = self._call_with_retries(
                make_api_request
            )

            # 6. Extract response.
            if not response.choices:
                raise RuntimeError(
                    "Groq returned no completion choices."
                )

            result = (
                response.choices[0].message.content
            )

            if not result or not result.strip():
                raise RuntimeError(
                    "Groq Vision returned an empty response."
                )

            return result.strip()

        except (FileNotFoundError, ValueError):
            raise

        except Exception as exc:
            raise RuntimeError(
                f"Groq Vision image analysis failed: {exc}"
            ) from exc

    # ---------------------------------------------------------
    # VIDEO FRAME ANALYSIS
    # ---------------------------------------------------------

    def analyze_video_frame(
        self,
        image_path: str,
        timestamp: Optional[float] = None,
        question: Optional[str] = None,
    ) -> str:
        """Analyze one extracted video frame."""

        frame_question = (
            question.strip()
            if isinstance(question, str) and question.strip()
            else "Describe the visible content of this video frame."
        )

        if timestamp is not None:
            frame_question += (
                f"\nFrame timestamp: {timestamp:.2f} seconds."
            )

        return self.analyze_image(
            image_path=image_path,
            question=frame_question,
        )

    # ---------------------------------------------------------
    # PDF FIGURE ANALYSIS
    # ---------------------------------------------------------

    def analyze_figure(
        self,
        image_path: str,
        figure_caption: Optional[str] = None,
        ocr_text: Optional[str] = None,
        question: Optional[str] = None,
    ) -> str:
        """Analyze a PDF figure, chart, diagram or screenshot."""

        return self.analyze_image(
            image_path=image_path,
            question=question,
            figure_caption=figure_caption,
            ocr_text=ocr_text,
        )
