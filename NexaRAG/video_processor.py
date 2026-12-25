
"""
video_processor.py
------------------
NexaRAG Video Processing Module.

Uses the FFmpeg executable bundled with imageio-ffmpeg.
No separate FFmpeg installation or Windows PATH configuration required.
"""

import json
import re
import subprocess
import tempfile

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg

from groq import Groq

import config

from vision.groq_vision_analyzer import GroqVisionAnalyzer


class VideoProcessor:
    """Processes uploaded and imported videos."""

    MAX_FRAMES = 5
    MAX_FRAME_DIMENSION = 960
    JPEG_QUALITY = 82
    VISION_WORKERS = 1

    MAX_TRANSCRIPT_CHARS = 20000
    MAX_VISUAL_CONTEXT_CHARS = 12000

    MAX_AUDIO_SIZE_MB = 24
    AUDIO_SEGMENT_SECONDS = 600

    TRANSCRIPT_CHUNK_SIZE = 1800
    TRANSCRIPT_CHUNK_OVERLAP = 400
    TRANSCRIPT_TOP_K = 6

    WHISPER_MODEL = "whisper-large-v3-turbo"

    def __init__(self):
        """Initialize Groq clients and the vision analyzer."""

        self.api_key = getattr(
            config.config,
            "GROQ_API_KEY",
            None,
        )

        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing from the configuration."
            )

        self.chat_model = getattr(
            config.config,
            "GROQ_MODEL",
            "openai/gpt-oss-120b",
        )

        self.vision_model = getattr(
            config.config,
            "GROQ_VISION_MODEL",
            "qwen/qwen3.8-27b",
        )

        # Use the FFmpeg executable bundled with imageio-ffmpeg.
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        if not Path(self.ffmpeg_exe).is_file():
            raise RuntimeError(
                f"Bundled FFmpeg executable not found: {self.ffmpeg_exe}"
            )

        self.client = Groq(
            api_key=self.api_key,
        )

        self.vision_analyzer = GroqVisionAnalyzer(
            api_key=self.api_key,
            model=self.vision_model,
        )

        print("NexaRAG VideoProcessor initialized.")
        print(f"FFmpeg: {self.ffmpeg_exe}")
        print(f"Chat model: {self.chat_model}")
        print(f"Vision model: {self.vision_model}")
        print(f"Whisper model: {self.WHISPER_MODEL}")

    # ========================================================
    # GENERAL HELPERS
    # ========================================================

    def _run_ffmpeg(self, command, timeout=600):
        """Execute FFmpeg using the bundled executable."""

        command = list(command)

        if command and str(command[0]).lower() in (
            "ffmpeg",
            "ffmpeg.exe",
        ):
            command = command[1:]

        command.insert(0, self.ffmpeg_exe)

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr.strip()[-3000:]
                or "FFmpeg operation failed."
            )

        return result

    @staticmethod
    def _safe_filename(filename):
        """Return a safe filename without directory components."""

        filename = Path(str(filename)).name

        filename = re.sub(
            r'[<>:"/\\|?*\x00-\x1f]',
            "_",
            filename,
        )

        return filename.strip(" .") or "video"

    @staticmethod
    def _format_seconds(seconds):
        """Format seconds as HH:MM:SS."""

        seconds = max(0, int(seconds or 0))

        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        remaining = seconds % 60

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{remaining:02d}"
        )

    # ========================================================
    # VIDEO INFORMATION - NO FFPROBE
    # ========================================================

    def _get_video_duration(self, video_path):
        """Get video duration using OpenCV."""

        capture = cv2.VideoCapture(str(video_path))

        try:
            if not capture.isOpened():
                raise RuntimeError(
                    "Could not open video to determine duration."
                )

            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

            if fps <= 0 or frame_count <= 0:
                raise RuntimeError(
                    "Could not determine video duration."
                )

            return float(frame_count / fps)

        finally:
            capture.release()

    def _get_video_fps(self, video_path):
        """Get video FPS using OpenCV."""

        capture = cv2.VideoCapture(str(video_path))

        try:
            if not capture.isOpened():
                raise RuntimeError(
                    "Could not open video file."
                )

            fps = capture.get(cv2.CAP_PROP_FPS)

            return float(fps) if fps > 0 else 0.0

        finally:
            capture.release()

    # ========================================================
    # AUDIO STREAM DETECTION
    # ========================================================

    def _has_audio_stream(self, video_path):
        """Detect audio by attempting a short FFmpeg extraction."""

        with tempfile.TemporaryDirectory() as temp_dir:

            test_audio = Path(temp_dir) / "audio_test.wav"

            command = [
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-t",
                "1",
                "-ac",
                "1",
                "-ar",
                "8000",
                str(test_audio),
            ]

            try:
                self._run_ffmpeg(
                    command,
                    timeout=60,
                )

                return (
                    test_audio.exists()
                    and test_audio.stat().st_size > 44
                )

            except Exception as exc:
                print(
                    f"No usable audio stream detected: {exc}"
                )
                return False

    # ========================================================
    # FRAME EXTRACTION
    # ========================================================

    def extract_frames(self, video_path):
        """Extract representative frames from a video."""

        video_path = Path(video_path)

        duration = self._get_video_duration(video_path)
        fps = self._get_video_fps(video_path)

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise RuntimeError(
                "Could not open video for frame extraction."
            )

        frames = []

        try:
            if self.MAX_FRAMES == 1:
                timestamps = [duration / 2]
            else:
                timestamps = [
                    duration * index / (self.MAX_FRAMES - 1)
                    for index in range(self.MAX_FRAMES)
                ]

            for index, timestamp in enumerate(timestamps):

                capture.set(
                    cv2.CAP_PROP_POS_MSEC,
                    timestamp * 1000,
                )

                success, frame = capture.read()

                if not success or frame is None:
                    frames.append({
                        "frame_number": index + 1,
                        "timestamp": round(timestamp, 2),
                        "timestamp_formatted": (
                            self._format_seconds(timestamp)
                        ),
                        "status": "unavailable",
                        "description": (
                            "Frame could not be extracted."
                        ),
                    })
                    continue

                height, width = frame.shape[:2]

                scale = min(
                    1.0,
                    self.MAX_FRAME_DIMENSION / max(width, height),
                )

                if scale < 1.0:
                    frame = cv2.resize(
                        frame,
                        (
                            max(1, int(width * scale)),
                            max(1, int(height * scale)),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )

                success, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        self.JPEG_QUALITY,
                    ],
                )

                if not success:
                    frames.append({
                        "frame_number": index + 1,
                        "timestamp": round(timestamp, 2),
                        "timestamp_formatted": (
                            self._format_seconds(timestamp)
                        ),
                        "status": "unavailable",
                        "description": (
                            "Frame JPEG encoding failed."
                        ),
                    })
                    continue

                frames.append({
                    "frame_number": index + 1,
                    "timestamp": round(timestamp, 2),
                    "timestamp_formatted": (
                        self._format_seconds(timestamp)
                    ),
                    "status": "extracted",
                    "image_bytes": encoded.tobytes(),
                })

        finally:
            capture.release()

        return {
            "duration": duration,
            "fps": fps,
            "frames": frames,
        }

    # ========================================================
    # AUDIO EXTRACTION
    # ========================================================

    def extract_audio(self, video_path, output_path):
        """Extract mono MP3 audio from a video."""

        video_path = Path(video_path)
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self._has_audio_stream(video_path):
            return {
                "audio_available": False,
                "audio_status": "no_audio_stream",
                "audio_error": None,
                "audio_path": None,
            }

        command = [
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            str(output_path),
        ]

        try:
            self._run_ffmpeg(command)

            if (
                not output_path.is_file()
                or output_path.stat().st_size == 0
            ):
                raise RuntimeError(
                    "FFmpeg did not create a valid audio file."
                )

            return {
                "audio_available": True,
                "audio_status": "extracted",
                "audio_error": None,
                "audio_path": str(output_path),
            }

        except Exception as exc:
            return {
                "audio_available": True,
                "audio_status": "extraction_failed",
                "audio_error": str(exc),
                "audio_path": None,
            }

    # ========================================================
    # AUDIO SEGMENTATION
    # ========================================================

    def _split_audio(self, audio_path, temporary_directory):
        """Split large audio files into smaller MP3 segments."""

        audio_path = Path(audio_path)

        output_pattern = (
            Path(temporary_directory)
            / "audio_segment_%03d.mp3"
        )

        command = [
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(audio_path),
            "-f",
            "segment",
            "-segment_time",
            str(self.AUDIO_SEGMENT_SECONDS),
            "-reset_timestamps",
            "1",
            "-c",
            "copy",
            str(output_pattern),
        ]

        self._run_ffmpeg(command)

        return sorted(
            Path(temporary_directory).glob(
                "audio_segment_*.mp3"
            )
        )

    # ========================================================
    # WHISPER TRANSCRIPTION
    # ========================================================

    def _transcribe_audio_segment(self, audio_path):
        """Transcribe one audio segment using Groq Whisper."""

        with open(audio_path, "rb") as audio_file:

            response = self.client.audio.transcriptions.create(
                file=(
                    Path(audio_path).name,
                    audio_file.read(),
                ),
                model=self.WHISPER_MODEL,
                response_format="verbose_json",
                temperature=0.0,
            )

        text = getattr(response, "text", "")

        return str(text or "").strip()

    def transcribe_audio(self, audio_path):
        """Transcribe extracted audio, splitting large files."""

        audio_path = Path(audio_path)

        if not audio_path.is_file():
            return {
                "transcript": "",
                "audio_status": "audio_file_missing",
                "audio_error": "Audio file does not exist.",
            }

        try:
            size_mb = (
                audio_path.stat().st_size / (1024 * 1024)
            )

            if size_mb <= self.MAX_AUDIO_SIZE_MB:

                transcript = self._transcribe_audio_segment(
                    audio_path
                )

            else:

                with tempfile.TemporaryDirectory() as temp_dir:

                    segments = self._split_audio(
                        audio_path,
                        temp_dir,
                    )

                    if not segments:
                        raise RuntimeError(
                            "Audio segmentation produced no segments."
                        )

                    transcript_parts = []

                    for index, segment in enumerate(
                        segments,
                        start=1,
                    ):

                        print(
                            f"Transcribing audio segment "
                            f"{index}/{len(segments)}"
                        )

                        segment_text = (
                            self._transcribe_audio_segment(
                                segment
                            )
                        )

                        if segment_text:
                            transcript_parts.append(segment_text)

                    transcript = "\n\n".join(
                        transcript_parts
                    )

            transcript = transcript.strip()

            transcript = transcript[
                :self.MAX_TRANSCRIPT_CHARS
            ]

            return {
                "transcript": transcript,
                "audio_status": "transcribed",
                "audio_error": None,
            }

        except Exception as exc:

            error = str(exc)

            print(
                f"Audio transcription failed: {error}"
            )

            return {
                "transcript": "",
                "audio_status": "transcription_failed",
                "audio_error": error,
            }

    # ========================================================
    # FRAME VISION ANALYSIS
    # ========================================================

    def _analyze_single_frame(self, frame):
        """Analyze one extracted frame using Groq Vision."""

        if frame.get("status") != "extracted":
            return {
                **frame,
                "status": "unavailable",
                "description": frame.get(
                    "description",
                    "Frame extraction failed.",
                ),
            }

        frame_path = None

        try:
            image_bytes = frame["image_bytes"]

            # GroqVisionAnalyzer expects a file path.
            with tempfile.NamedTemporaryFile(
                suffix=".jpg",
                delete=False,
            ) as temp_file:

                temp_file.write(image_bytes)
                frame_path = Path(temp_file.name)

            result = self.vision_analyzer.analyze_image(
                image_path=str(frame_path),
                question=(
                    "Describe the visible scene objectively. "
                    "Identify people, objects, activities, "
                    "environment, text, and important visual details. "
                    "Do not guess details that are not visible."
                ),
            )

            if isinstance(result, dict):
                result = (
                    result.get("description")
                    or result.get("analysis")
                    or result.get("answer")
                    or str(result)
                )

            return {
                "frame_number": frame["frame_number"],
                "timestamp": frame["timestamp"],
                "timestamp_formatted": (
                    frame["timestamp_formatted"]
                ),
                "status": "analyzed",
                "description": str(result or "").strip(),
            }

        except Exception as exc:

            error = str(exc)

            print(
                f"Frame {frame.get('frame_number')} analysis failed: "
                f"{error}"
            )

            return {
                "frame_number": frame.get("frame_number"),
                "timestamp": frame.get("timestamp", 0),
                "timestamp_formatted": (
                    frame.get("timestamp_formatted", "")
                ),
                "status": "unavailable",
                "description": "Visual analysis unavailable.",
                "error": error,
            }

        finally:
            if frame_path:
                frame_path.unlink(missing_ok=True)

    def analyze_frames(self, frames):
        """Analyze frames using a thread pool."""

        results = []

        with ThreadPoolExecutor(
            max_workers=self.VISION_WORKERS
        ) as executor:

            futures = [
                executor.submit(
                    self._analyze_single_frame,
                    frame,
                )
                for frame in frames
            ]

            for future in futures:

                try:
                    results.append(future.result())

                except Exception as exc:
                    results.append({
                        "status": "unavailable",
                        "description": (
                            "Visual analysis unavailable."
                        ),
                        "error": str(exc),
                    })

        results.sort(
            key=lambda item: item.get("frame_number", 0) or 0
        )

        return results

    # ========================================================
    # TRANSCRIPT RETRIEVAL
    # ========================================================

    def _split_transcript(self, transcript):
        """Split a transcript into overlapping chunks."""

        transcript = str(transcript or "").strip()

        if not transcript:
            return []

        chunks = []
        start = 0
        length = len(transcript)

        while start < length:

            end = min(
                start + self.TRANSCRIPT_CHUNK_SIZE,
                length,
            )

            chunk = transcript[start:end].strip()

            if chunk:
                chunks.append({
                    "chunk_number": len(chunks) + 1,
                    "start": start,
                    "end": end,
                    "text": chunk,
                })

            if end >= length:
                break

            start = max(
                end - self.TRANSCRIPT_CHUNK_OVERLAP,
                start + 1,
            )

        return chunks

    def _retrieve_transcript_context(
        self,
        transcript,
        question,
    ):
        """Retrieve relevant transcript chunks using lexical matching."""

        chunks = self._split_transcript(transcript)

        if not chunks:
            return ""

        stop_words = {
            "the", "and", "for", "are", "was", "were",
            "what", "when", "where", "which", "who",
            "why", "how", "does", "did", "this", "that",
            "with", "from", "about", "into", "have",
            "has", "had", "you", "your", "their",
            "they", "them", "his", "her", "its",
            "can", "could", "would", "should",
            "explain", "describe", "tell", "mention",
            "mentions",
        }

        question_terms = {
            term
            for term in re.findall(
                r"\b[a-zA-Z0-9]+\b",
                question.lower(),
            )
            if len(term) > 2 and term not in stop_words
        }

        if not question_terms:
            return "\n\n".join(
                chunk["text"]
                for chunk in chunks[:self.TRANSCRIPT_TOP_K]
            )

        scored_chunks = []

        for chunk in chunks:

            text = chunk["text"].lower()

            score = sum(
                len(
                    re.findall(
                        r"\b" + re.escape(term) + r"\b",
                        text,
                    )
                )
                for term in question_terms
            )

            scored_chunks.append((score, chunk))

        scored_chunks.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        selected = [
            chunk
            for score, chunk in scored_chunks[
                :self.TRANSCRIPT_TOP_K
            ]
            if score > 0
        ]

        if not selected:
            selected = chunks[:self.TRANSCRIPT_TOP_K]

        selected.sort(
            key=lambda item: item["start"]
        )

        return "\n\n".join(
            chunk["text"]
            for chunk in selected
        )

    # ========================================================
    # VIDEO PROCESSING
    # ========================================================

    def process_video(
        self,
        video_path,
        output_dir,
        original_filename=None,
    ):
        """Process a video and create its analysis metadata."""

        video_path = Path(video_path)
        output_dir = Path(output_dir)

        original_filename = (
            Path(str(original_filename)).name
            if original_filename
            else video_path.name
        )

        stored_filename = video_path.name

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video file not found: {video_path}"
            )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"Processing video: {original_filename}"
        )

        frame_data = self.extract_frames(video_path)

        extracted_frames = frame_data["frames"]

        def audio_processing_task():

            with tempfile.TemporaryDirectory() as temp_dir:

                audio_path = (
                    Path(temp_dir) / "extracted_audio.mp3"
                )

                extraction = self.extract_audio(
                    video_path,
                    audio_path,
                )

                if not extraction["audio_available"]:
                    return {
                        "audio_available": False,
                        "audio_status": "no_audio_stream",
                        "audio_error": None,
                        "transcript": "",
                    }

                if not extraction["audio_path"]:
                    return {
                        "audio_available": True,
                        "audio_status": extraction["audio_status"],
                        "audio_error": extraction["audio_error"],
                        "transcript": "",
                    }

                transcription = self.transcribe_audio(
                    extraction["audio_path"]
                )

                return {
                    "audio_available": True,
                    "audio_status": transcription["audio_status"],
                    "audio_error": transcription["audio_error"],
                    "transcript": transcription["transcript"],
                }

        with ThreadPoolExecutor(max_workers=2) as executor:

            audio_future = executor.submit(
                audio_processing_task
            )

            visual_future = executor.submit(
                self.analyze_frames,
                extracted_frames,
            )

            try:
                audio_result = audio_future.result()

            except Exception as exc:
                audio_result = {
                    "audio_available": False,
                    "audio_status": "processing_failed",
                    "audio_error": str(exc),
                    "transcript": "",
                }

            try:
                analyzed_frames = visual_future.result()

            except Exception as exc:
                print(
                    f"Visual processing failed: {exc}"
                )
                analyzed_frames = []

        frames_analyzed = sum(
            1
            for frame in analyzed_frames
            if frame.get("status") == "analyzed"
            and frame.get("description")
        )

        frames_unavailable = sum(
            1
            for frame in analyzed_frames
            if frame.get("status") != "analyzed"
        )

        metadata = {
            "filename": original_filename,
            "original_filename": original_filename,
            "stored_filename": stored_filename,

            "duration_seconds": frame_data["duration"],
            "fps": frame_data["fps"],

            "audio_available": audio_result["audio_available"],

            "transcript_available": bool(
                audio_result["transcript"]
            ),

            "audio_status": audio_result["audio_status"],
            "audio_error": audio_result["audio_error"],
            "transcript": audio_result["transcript"],

            "frames_analyzed": frames_analyzed,
            "frames_unavailable": frames_unavailable,

            "frames": analyzed_frames,
        }

        metadata_path = output_dir / "video_analysis.json"

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

        print("Video processing completed.")
        print(
            f"Original filename: {original_filename}"
        )
        print(
            f"Stored filename: {stored_filename}"
        )
        print(
            f"Frames analyzed: {frames_analyzed}"
        )
        print(
            f"Frames unavailable: {frames_unavailable}"
        )
        print(
            f"Audio available: {audio_result['audio_available']}"
        )
        print(
            f"Transcript available: "
            f"{bool(audio_result['transcript'])}"
        )

        return metadata

    # ========================================================
    # VIDEO QUESTION ANSWERING
    # ========================================================

    def answer_question(
        self,
        video_data,
        question,
        user_id=None,
    ):
        """Answer using video transcript and visual descriptions."""

        question = str(question or "").strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        if isinstance(video_data, (str, Path)):
            metadata_path = Path(video_data)

            if metadata_path.is_dir():
                metadata_path = (
                    metadata_path / "video_analysis.json"
                )

            with metadata_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                video_data = json.load(file)

        if not isinstance(video_data, dict):
            raise ValueError(
                "Invalid video analysis data."
            )

        transcript = str(
            video_data.get("transcript") or ""
        )

        transcript_context = (
            self._retrieve_transcript_context(
                transcript,
                question,
            )
        )

        frames = video_data.get("frames", [])

        visual_parts = []

        for frame in frames:

            if frame.get("status") != "analyzed":
                continue

            timestamp = frame.get(
                "timestamp_formatted",
                "Unknown time",
            )

            description = str(
                frame.get("description") or ""
            ).strip()

            if not description:
                continue

            visual_parts.append(
                f"[Timestamp: {timestamp}]\n"
                f"{description}"
            )

        visual_context = "\n\n".join(visual_parts)

        visual_context = visual_context[
            :self.MAX_VISUAL_CONTEXT_CHARS
        ]

        transcript_context = transcript_context[
            :self.MAX_TRANSCRIPT_CHARS
        ]

        audio_available = bool(
            video_data.get("audio_available")
        )

        transcript_available = bool(
            transcript.strip()
        )

        visual_available = bool(
            visual_context.strip()
        )

        evidence_status = []

        if transcript_available:
            evidence_status.append(
                "Audio transcript is available."
            )
        elif audio_available:
            evidence_status.append(
                "Audio exists, but transcription is unavailable."
            )
        else:
            evidence_status.append(
                "The video has no detected audio stream."
            )

        if visual_available:
            evidence_status.append(
                "Visual frame descriptions are available."
            )
        else:
            evidence_status.append(
                "Visual frame descriptions are unavailable."
            )

        evidence_summary = "\n".join(
            evidence_status
        )

        prompt = f"""
You are NexaRAG, an evidence-grounded video question-answering assistant.

Answer the user's question using only the supplied video evidence.

IMPORTANT RULES:

1. Use the transcript as evidence for spoken explanations,
   statements, names, and discussions.

2. Use visual frame descriptions as evidence for visible
   objects, people, activities, scenes, and actions.

3. Do not invent details that are not present in the evidence.

4. Do not claim that something was spoken if it only appears
   visually.

5. Do not claim that something was visually observed if it
   only appears in the transcript.

6. If the evidence does not establish an answer, clearly say
   that the information is unavailable or uncertain.

7. If audio or visual information is unavailable, do not
   pretend that it was analyzed.

8. When useful, organize the answer using headings and bullets.

VIDEO EVIDENCE STATUS:

{evidence_summary}

AUDIO TRANSCRIPT CONTEXT:

{transcript_context if transcript_context else "No relevant transcript context is available."}

VISUAL FRAME CONTEXT:

{visual_context if visual_context else "No analyzed visual frame descriptions are available."}

USER QUESTION:

{question}

Provide a clear, direct, evidence-based answer.
"""

        try:
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a careful multimodal video "
                            "question-answering assistant. "
                            "Never fabricate evidence."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.2,
                max_completion_tokens=1200,
            )

            answer = (
                response.choices[0].message.content or ""
            ).strip()

            return {
                "answer": answer,
                "analysis_type": "audio_and_visual",
                "evidence": {
                    "audio_available": audio_available,
                    "transcript_available": transcript_available,
                    "visual_available": visual_available,
                    "frames_analyzed": video_data.get(
                        "frames_analyzed",
                        0,
                    ),
                    "frames_unavailable": video_data.get(
                        "frames_unavailable",
                        0,
                    ),
                },
            }

        except Exception as exc:
            raise RuntimeError(
                f"Video question answering failed: {exc}"
            ) from exc
