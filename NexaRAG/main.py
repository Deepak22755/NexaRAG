"""
NexaRAG - AI Document Assistant

Version: 1.6.1

Features:
- Document upload, listing, deletion and question answering
- Image upload, listing, deletion and question answering
- PDF figure indexing
- Video upload and processing
- Video URL importing through yt-dlp
- Video frame extraction and analysis
- Audio transcription
- Video question answering
- Document-to-video comparison
- Video listing and deletion
- Original video filename preservation
- AI conversation management
- Conversation history
- New conversation creation
- Conversation renaming and deletion
- Contextual follow-up questions
- Full document summarization
- Optimized multi-document comparison
- Automatic question generation
"""

import ipaddress
import contextvars
import json
import re
import shutil
import secrets
import socket
import threading
import uuid
from io import BytesIO

from pathlib import Path
from urllib.parse import urlparse


from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel, Field

from xml.sax.saxutils import escape

from config import config

from auth import (
    RegisterRequest,
    LoginRequest,
    ResetPasswordRequest,
    register_user,
    authenticate_user,
    reset_user_password,
    get_current_user,
    init_auth_db,
)

init_auth_db()

from conversation_store import (
    init_conversation_db,
    create_conversation,
    list_conversations,
    get_conversation,
    rename_conversation,
    delete_conversation,
    add_message,
    get_recent_history,
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(config.DATA_DIR).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

STATIC_DIR = BASE_DIR / "static"
TEMPLATE_DIR = BASE_DIR / "templates"

VIDEO_DIR = DATA_DIR / "videos"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

# Authenticated user context is propagated into synchronous route handlers.
_CURRENT_USER_ID = contextvars.ContextVar("nexarag_current_user_id", default=None)


def current_user_id() -> str:
    user_id = _CURRENT_USER_ID.get()
    if not user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user_id


def user_workspace_dir(user_id: str | None = None) -> Path:
    user_id = user_id or current_user_id()
    if not re.fullmatch(r"[a-fA-F0-9]{32}", user_id):
        raise HTTPException(status_code=401, detail="Invalid user session.")
    path = (DATA_DIR / "workspaces" / user_id).resolve()
    root = (DATA_DIR / "workspaces").resolve()
    if path.parent != root:
        raise HTTPException(status_code=400, detail="Invalid workspace path.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_video_dir(user_id: str | None = None) -> Path:
    path = user_workspace_dir(user_id) / "videos"
    path.mkdir(parents=True, exist_ok=True)
    return path

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}

ALLOWED_DOCUMENTS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv",
}

ALLOWED_IMAGES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}

ALLOWED_VIDEOS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
}

MAX_UPLOAD_SIZE = 25 * 1024 * 1024
MAX_VIDEO_SIZE = 200 * 1024 * 1024

VIDEO_DOWNLOAD_TIMEOUT = 30

MAX_DOCUMENTS_TO_COMPARE = 5


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="NexaRAG - AI Document Assistant",
    description=(
        "AI assistant for documents, images and videos "
        "with RAG and multimodal question answering."
    ),
    version="1.6.1",
)

if STATIC_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static",
    )

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


# ============================================================
# AUTHENTICATION SESSION CONFIGURATION
# ============================================================

SESSION_SECRET_FILE = DATA_DIR / ".session_secret"

if SESSION_SECRET_FILE.exists():
    SESSION_SECRET = SESSION_SECRET_FILE.read_text(encoding="utf-8").strip()
    if not SESSION_SECRET:
        SESSION_SECRET = secrets.token_urlsafe(48)
        SESSION_SECRET_FILE.write_text(SESSION_SECRET, encoding="utf-8")
else:
    SESSION_SECRET = secrets.token_urlsafe(48)
    SESSION_SECRET_FILE.write_text(SESSION_SECRET, encoding="utf-8")



# ============================================================
# AUTHENTICATION ROUTES
# ============================================================

@app.post("/api/auth/register")
async def api_register(data: RegisterRequest, request: Request):
    user = register_user(data.email, data.password)
    request.session.clear()
    request.session["user_id"] = user["id"]
    return {
        "success": True,
        "message": "Registration successful.",
        "user": {"id": user["id"], "email": user["email"]},
    }


@app.post("/api/auth/login")
async def api_login(data: LoginRequest, request: Request):
    user = authenticate_user(data.email, data.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    request.session.clear()
    request.session["user_id"] = user["id"]
    return {
        "success": True,
        "message": "Login successful.",
        "user": {"id": user["id"], "email": user["email"]},
    }


@app.post("/api/auth/reset-password")
async def api_reset_password(data: ResetPasswordRequest):

    if data.new_password != data.confirm_password:
        raise HTTPException(
            status_code=400,
            detail="New password and confirm password do not match.",
        )

    result = reset_user_password(
        data.email,
        data.new_password,
    )

    return result

@app.post("/api/auth/logout")
async def api_logout(request: Request):
    request.session.clear()
    return {"success": True, "message": "Logged out successfully."}


@app.get("/api/auth/me")
async def api_current_user(request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Please log in.")
    return {
        "authenticated": True,
        "user": {"id": user["id"], "email": user["email"]},
    }


PUBLIC_AUTH_ENDPOINTS = {
    "/api/auth/register",
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/me",
    "/api/auth/reset-password",
}


@app.middleware("http")
async def require_api_login(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in PUBLIC_AUTH_ENDPOINTS:
        try:
            user = get_current_user(request)
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=exc.headers,
            )

        request.state.current_user = user
        token = _CURRENT_USER_ID.set(user["id"])
        try:
            return await call_next(request)
        finally:
            _CURRENT_USER_ID.reset(token)
    return await call_next(request)


# SessionMiddleware must wrap require_api_login because the auth middleware
# reads request.session for every protected API route.
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="nexarag_session",
    same_site="lax",
    https_only=False,  # Set True when deployed behind HTTPS.
    max_age=60 * 60 * 24 * 7,
)


# ============================================================
# GLOBAL OBJECTS
# ============================================================

rag_pipeline = None
video_processor = None


# ============================================================
# REQUEST MODELS
# ============================================================

class AskRequest(BaseModel):
    question: str
    top_k: int | None = None
    conversation_id: str | None = None


class ExportAnswerRequest(BaseModel):
    title: str = Field(default="NexaRAG AI Answer", max_length=150)
    answer: str = Field(min_length=1, max_length=100000)


class ConversationCreateRequest(BaseModel):
    title: str = Field(
        default="New conversation",
        max_length=100,
    )


class ConversationRenameRequest(BaseModel):
    title: str = Field(
        min_length=1,
        max_length=100,
    )


class FigureIndexRequest(BaseModel):
    filename: str
    figure_numbers: list[int] = Field(min_length=1)


class ImageAskRequest(BaseModel):
    filename: str
    question: str
    conversation_id: str | None = None


class VideoAskRequest(BaseModel):
    question: str
    conversation_id: str | None = None


class VideoURLImportRequest(BaseModel):
    url: str


class CompareRequest(BaseModel):
    filename: str
    video_id: str
    question: str = (
        "Compare the selected document with the video. "
        "Explain their similarities, differences, and important findings."
    )


# Advanced Document Intelligence request models.

class DocumentSummaryRequest(BaseModel):
    filename: str


class DocumentCompareRequest(BaseModel):
    filenames: list[str] = Field(
        min_length=2,
        max_length=MAX_DOCUMENTS_TO_COMPARE,
    )

    question: str = (
        "Compare these documents and explain their similarities, "
        "differences, important findings, and conclusions."
    )


class QuestionGenerationRequest(BaseModel):
    filename: str

    count: int = Field(
        default=5,
        ge=1,
        le=15,
    )


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def startup_event():
    """Initialize only lightweight services during web-server startup.

    The RAG pipeline and video processor are created on demand so the
    service can bind its HTTP port without loading ML/video dependencies.
    """
    try:
        init_conversation_db()
        print("Conversation database initialized successfully.")
    except Exception as exc:
        print(f"Conversation database initialization failed: {exc}")

    print("NexaRAG startup complete. Heavy services will load on first use.")


# ============================================================
# PIPELINE HELPERS
# ============================================================

_PIPELINE_INIT_LOCK = threading.Lock()
_VIDEO_INIT_LOCK = threading.Lock()


def get_pipeline():
    """Create the RAG pipeline only when a route first needs it."""
    global rag_pipeline

    if rag_pipeline is None:
        with _PIPELINE_INIT_LOCK:
            if rag_pipeline is None:
                try:
                    # Import the RAG stack only when a protected endpoint
                    # actually needs document retrieval or ingestion.
                    from pipeline import RAGPipeline
                    rag_pipeline = RAGPipeline()
                    print("NexaRAG RAG pipeline initialized on demand.")
                except Exception as exc:
                    print(f"RAG pipeline initialization failed: {exc}")
                    raise HTTPException(
                        status_code=503,
                        detail=f"RAG pipeline initialization failed: {exc}",
                    ) from exc

    return rag_pipeline


def get_video_processor():
    """Import and initialize video processing only for video operations."""
    global video_processor

    if video_processor is None:
        with _VIDEO_INIT_LOCK:
            if video_processor is None:
                try:
                    # OpenCV and other video dependencies are intentionally
                    # imported only when a video endpoint is first used.
                    from video_processor import VideoProcessor
                    video_processor = VideoProcessor()
                    print("Video processor initialized on demand.")
                except Exception as exc:
                    print(f"Video processor initialization failed: {exc}")
                    raise HTTPException(
                        status_code=503,
                        detail=f"Video processor initialization failed: {exc}",
                    ) from exc

    return video_processor


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_video_id(video_id: str):
    if not re.fullmatch(r"[a-fA-F0-9]{32}", video_id or ""):
        raise HTTPException(
            status_code=400,
            detail="Invalid video ID.",
        )


def get_video_metadata(video_id: str):
    validate_video_id(video_id)

    video_root = user_video_dir()
    video_folder = (video_root / video_id).resolve()

    if video_folder.parent != video_root.resolve():
        raise HTTPException(
            status_code=400,
            detail="Invalid video directory.",
        )

    metadata_path = video_folder / "video_analysis.json"

    if not metadata_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Video not found.",
        )

    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            video_data = json.load(file)

    except (json.JSONDecodeError, OSError):
        raise HTTPException(
            status_code=500,
            detail="Could not read video metadata.",
        )

    if not isinstance(video_data, dict):
        raise HTTPException(
            status_code=500,
            detail="Invalid video metadata.",
        )

    stored_id = video_data.get("video_id")

    if stored_id is None:
        video_data["video_id"] = video_id

    elif stored_id != video_id:
        raise HTTPException(
            status_code=400,
            detail="Video metadata ID does not match its directory.",
        )

    return video_folder, video_data


def validate_document_filename(filename: str):
    if not filename or Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_DOCUMENTS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported document format.",
        )
        
    workspace = user_workspace_dir()
    document_path = (workspace / filename).resolve()

    if document_path.parent != workspace.resolve():
        raise HTTPException(
            status_code=400,
            detail="Invalid document path.",
        )

    if not document_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return document_path


def validate_image_filename(filename: str):
    if not filename or Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid image filename.",
        )

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_IMAGES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format.",
        )

    workspace = user_workspace_dir()
    image_path = (workspace / filename).resolve()

    if image_path.parent != workspace.resolve():
        raise HTTPException(
            status_code=400,
            detail="Invalid image path.",
        )

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found.",
        )

    return image_path


# ============================================================
# ADVANCED DOCUMENT INTELLIGENCE HELPERS
# ============================================================

def extract_complete_document_chunks(
    document_path: Path,
    filename: str,
):
    """
    Load and split the complete document.

    This intentionally does not use rag.query(), because query()
    returns a limited number of search results rather than every
    chunk belonging to the document.
    """

    try:
        from loaders.multi_format_loader import MultiFormatLoader

        loader = MultiFormatLoader(str(document_path))
        documents = loader.load()

        if not documents:
            raise ValueError(
                "No readable content was extracted from this document."
            )

        rag = get_pipeline()

        chunks = rag.splitter.split_documents(documents)

        if not chunks:
            raise ValueError(
                "The document did not produce any text chunks."
            )

        normalized_chunks = []

        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue

            text = chunk.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            metadata = chunk.get("metadata", {})

            if not isinstance(metadata, dict):
                metadata = {}

            normalized_chunks.append({
                "text": text.strip(),
                "source": filename,
                "page": metadata.get("page"),
                "file_type": metadata.get("file_type"),
                "chunk_id": metadata.get("chunk_id"),
                "metadata": metadata,
            })

        if not normalized_chunks:
            raise ValueError(
                "No usable text chunks were extracted from the document."
            )

        return normalized_chunks

    except HTTPException:
        raise

    except Exception as exc:
        raise RuntimeError(
            f"Could not extract document content: {exc}"
        ) from exc


def generate_groq_response(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1800,
):
    """
    Use the existing Groq client and model configured
    inside the project's GroqGenerator.
    """

    rag = get_pipeline()

    generator = rag.generator

    if not hasattr(generator, "client"):
        raise RuntimeError(
            "Groq client is not available in the generator."
        )

    if not hasattr(generator, "model"):
        raise RuntimeError(
            "Groq model configuration is unavailable."
        )

    response = generator.client.chat.completions.create(
        model=generator.model,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=getattr(generator, "temperature", 0.2),
        max_completion_tokens=max_tokens,
    )

    if not response.choices:
        raise RuntimeError(
            "The AI model returned an empty response."
        )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError(
            "The AI model did not generate any content."
        )

    return answer.strip()


def create_document_summary(
    document_path: Path,
    filename: str,
):
    """
    Generate a complete document summary using the existing
    batch-based summary implementation in GroqGenerator.
    """

    rag = get_pipeline()

    chunks = extract_complete_document_chunks(
        document_path=document_path,
        filename=filename,
    )

    summary = rag.generator.generate_document_summary(
        document_chunks=chunks,
        filename=filename,
    )

    if not summary:
        raise RuntimeError(
            "The AI model could not generate a document summary."
        )

    return {
        "filename": filename,
        "summary": str(summary),
        "chunks_processed": len(chunks),
    }


# ============================================================
# VIDEO URL VALIDATION
# ============================================================

def validate_video_url(url: str):
    """
    Protect against importing URLs pointing to local
    or private network addresses.

    Only HTTP and HTTPS URLs are accepted.
    """

    if not url or len(url) > 4096:
        raise HTTPException(
            status_code=400,
            detail="Invalid or excessively long video URL.",
        )

    try:
        parsed = urlparse(url.strip())

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid video URL.",
        )

    if parsed.scheme.lower() not in {"http", "https"}:
        raise HTTPException(
            status_code=400,
            detail="Only HTTP and HTTPS video URLs are supported.",
        )

    if not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="The video URL must contain a hostname.",
        )

    if parsed.username or parsed.password:
        raise HTTPException(
            status_code=400,
            detail="URLs containing login credentials are not allowed.",
        )

    hostname = parsed.hostname.lower().rstrip(".")

    if hostname in {"localhost", "localhost.localdomain"}:
        raise HTTPException(
            status_code=400,
            detail="Localhost URLs are not allowed.",
        )

    try:
        addresses = socket.getaddrinfo(
            hostname,
            None,
            type=socket.SOCK_STREAM,
        )

    except socket.gaierror:
        raise HTTPException(
            status_code=400,
            detail="Could not resolve the video URL hostname.",
        )

    if not addresses:
        raise HTTPException(
            status_code=400,
            detail="The video URL hostname has no valid address.",
        )

    for address_info in addresses:
        ip_address = ipaddress.ip_address(address_info[4][0])

        if (
            ip_address.is_private
            or ip_address.is_loopback
            or ip_address.is_link_local
            or ip_address.is_multicast
            or ip_address.is_reserved
            or ip_address.is_unspecified
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "URLs pointing to private or local "
                    "network addresses are not allowed."
                ),
            )

    return parsed


# ============================================================
# VIDEO PROCESSING HELPER
# ============================================================

def process_and_save_video(
    video_path: Path,
    video_folder: Path,
    original_name: str,
    source_url: str | None = None,
):
    """
    Process a video and save its metadata.

    Preserve the original filename after processing.
    """

    processor = get_video_processor()

    result = processor.process_video(
        video_path=str(video_path),
        output_dir=str(video_folder),
        original_filename=original_name,
    )

    video_id = video_folder.name

    metadata = {
        **result,
        "video_id": video_id,
        "filename": original_name,
        "original_filename": original_name,
        "stored_filename": video_path.name,
    }

    if source_url:
        metadata["source_url"] = source_url
        metadata["source_domain"] = urlparse(source_url).hostname

    metadata_path = video_folder / "video_analysis.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    transcript = result.get("transcript")

    transcript_available = bool(
        transcript
        and not str(transcript).startswith(
            "Audio transcription unavailable:"
        )
    )

    return {
        "video_id": video_id,
        "filename": original_name,
        "original_filename": original_name,
        "duration_seconds": result.get("duration_seconds", 0),
        "frames_analyzed": len(result.get("frames", [])),
        "transcript_available": transcript_available,
    }


# ============================================================
# HOME PAGE
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "application": "NexaRAG",
        "version": "1.6.1",
        "rag_initialized": rag_pipeline is not None,
        "video_processor_initialized": video_processor is not None,
    }


# ============================================================
# DOCUMENT AND IMAGE LIST
# ============================================================

@app.get("/api/documents")
def list_documents():
    documents = []

    allowed_files = ALLOWED_DOCUMENTS | ALLOWED_IMAGES

    workspace = user_workspace_dir()
    for file_path in workspace.iterdir():
        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension not in allowed_files:
            continue

        try:
            stat = file_path.stat()

            file_type = (
                "image"
                if extension in ALLOWED_IMAGES
                else "document"
            )

            documents.append({
                "filename": file_path.name,
                "original_filename": file_path.name,
                "extension": extension,
                "size": stat.st_size,
                "file_type": file_type,
            })

        except OSError:
            continue

    documents.sort(
        key=lambda item: item["original_filename"].lower()
    )

    return {
        "documents": documents,
        "total": len(documents),
    }
    
    # ============================================================
# DELETE DOCUMENT OR IMAGE
# ============================================================

@app.delete("/api/documents/{filename}")
def delete_document(filename: str):
    if not filename or Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    extension = Path(filename).suffix.lower()

    if extension not in (ALLOWED_DOCUMENTS | ALLOWED_IMAGES):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format.",
        )

    workspace = user_workspace_dir()
    file_path = (workspace / filename).resolve()

    if file_path.parent != workspace.resolve():
        raise HTTPException(
            status_code=400,
            detail="Invalid file path.",
        )

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="File not found.",
        )

    try:
        if extension in ALLOWED_DOCUMENTS:
            rag = get_pipeline()
            rag.delete_document(filename, user_id=current_user_id())

        file_path.unlink(missing_ok=True)

        return {
            "message": "File deleted successfully.",
            "filename": filename,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"File deletion failed: {exc}",
        )


# ============================================================
# LIST PDF DOCUMENTS
# ============================================================

@app.get("/api/pdfs")
def list_pdfs():
    pdfs = [
        {
            "filename": file_path.name,
            "size": file_path.stat().st_size,
        }
        for file_path in user_workspace_dir().iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() == ".pdf"
    ]

    return {
        "pdfs": pdfs,
        "total": len(pdfs),
    }


# ============================================================
# DOCUMENT UPLOAD AND INGESTION
# ============================================================

@app.post("/api/ingest")
async def ingest_documents(
    files: list[UploadFile] = File(...),
):
    rag = get_pipeline()

    results = []
    errors = []

    for uploaded_file in files:
        original_name = Path(
            uploaded_file.filename or "document"
        ).name

        extension = Path(original_name).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            errors.append({
                "filename": original_name,
                "error": "Unsupported file format.",
            })
            continue

        if extension not in ALLOWED_DOCUMENTS:
            errors.append({
                "filename": original_name,
                "error": (
                    "Only PDF, DOCX, TXT and CSV files "
                    "can be ingested as documents."
                ),
            })
            continue

        contents = await uploaded_file.read()

        if not contents:
            errors.append({
                "filename": original_name,
                "error": "The uploaded file is empty.",
            })
            continue

        if len(contents) > MAX_UPLOAD_SIZE:
            errors.append({
                "filename": original_name,
                "error": "File exceeds the 25 MB upload limit.",
            })
            continue

        stored_filename = f"{uuid.uuid4().hex}_{original_name}"
        destination = user_workspace_dir() / stored_filename

        try:
            destination.write_bytes(contents)

            result = rag.ingest(
                str(destination), user_id=current_user_id()
            )

            results.append({
                "filename": original_name,
                "stored_filename": stored_filename,
                "result": result,
            })

        except Exception as exc:
            destination.unlink(missing_ok=True)

            errors.append({
                "filename": original_name,
                "error": str(exc),
            })

    return {
        "message": "Document ingestion completed.",
        "successful": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors,
    }


# ============================================================
# IMAGE UPLOAD
# ============================================================

@app.post("/api/images/upload")
async def upload_images(
    files: list[UploadFile] = File(...),
):
    successful = []
    errors = []

    for uploaded_file in files:
        original_name = Path(
            uploaded_file.filename or "image"
        ).name

        extension = Path(original_name).suffix.lower()

        if extension not in ALLOWED_IMAGES:
            errors.append({
                "filename": original_name,
                "error": (
                    "Only JPG, JPEG, PNG and WEBP images "
                    "are supported."
                ),
            })
            continue

        contents = await uploaded_file.read()

        if not contents:
            errors.append({
                "filename": original_name,
                "error": "The uploaded image is empty.",
            })
            continue

        if len(contents) > MAX_UPLOAD_SIZE:
            errors.append({
                "filename": original_name,
                "error": "Image exceeds the 25 MB upload limit.",
            })
            continue

        stored_filename = (
            f"{uuid.uuid4().hex}_{original_name}"
        )

        destination = user_workspace_dir() / stored_filename

        try:
            destination.write_bytes(contents)

            successful.append({
                "filename": original_name,
                "stored_filename": stored_filename,
                "extension": extension,
            })

        except Exception as exc:
            destination.unlink(missing_ok=True)

            errors.append({
                "filename": original_name,
                "error": str(exc),
            })

    return {
        "message": "Image upload completed.",
        "successful": len(successful),
        "failed": len(errors),
        "results": successful,
        "errors": errors,
    }


# ============================================================
# INDEX PDF FIGURES
# ============================================================

@app.post("/api/index-figures")
def index_pdf_figures(payload: FigureIndexRequest):
    filename = payload.filename

    document_path = validate_document_filename(filename)

    if document_path.suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Figure indexing is only supported for PDF files.",
        )

    if any(number < 1 for number in payload.figure_numbers):
        raise HTTPException(
            status_code=400,
            detail="Figure numbers must be positive integers.",
        )

    try:
        rag = get_pipeline()

        result = rag.index_pdf_figures(
            pdf_path=str(document_path),
            figure_numbers=payload.figure_numbers,
            user_id=current_user_id(),
        )

        return {
            "message": "PDF figure indexing completed.",
            "result": result,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"PDF figure indexing failed: {exc}",
        )
        
        # ============================================================
# ADVANCED DOCUMENT INTELLIGENCE
# ============================================================

# ------------------------------------------------------------
# 1. DOCUMENT SUMMARIZATION
# ------------------------------------------------------------

@app.post("/api/documents/summarize")
def summarize_document(payload: DocumentSummaryRequest):
    document_path = validate_document_filename(payload.filename)

    try:
        result = create_document_summary(
            document_path=document_path,
            filename=payload.filename,
        )

        return {
            "message": "Document summary generated successfully.",
            "filename": result["filename"],
            "chunks_processed": result["chunks_processed"],
            "summary": result["summary"],
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document summarization failed: {exc}",
        )


# ------------------------------------------------------------
# 2. MULTI-DOCUMENT COMPARISON
# ------------------------------------------------------------

@app.post("/api/documents/compare")
def compare_documents(payload: DocumentCompareRequest):
    rag = get_pipeline()

    document_data = []
    document_details = []

    try:
        for filename in payload.filenames:
            document_path = validate_document_filename(filename)

            chunks = extract_complete_document_chunks(
                document_path=document_path,
                filename=filename,
            )

            document_data.append({
                "filename": filename,
                "chunks": chunks,
            })

            document_details.append({
                "filename": filename,
                "chunks_extracted": len(chunks),
            })

        answer = rag.generator.generate_documents_comparison(
            documents=document_data,
            question=payload.question,
        )

        if not answer:
            raise RuntimeError(
                "The AI model returned an empty comparison."
            )

        return {
            "message": "Document comparison completed successfully.",
            "filenames": payload.filenames,
            "documents_compared": len(document_data),
            "answer": str(answer),
            "document_details": document_details,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document comparison failed: {exc}",
        )


# ------------------------------------------------------------
# 3. AUTOMATIC QUESTION GENERATION
# ------------------------------------------------------------

@app.post("/api/documents/generate-questions")
def generate_document_questions(
    payload: QuestionGenerationRequest,
):
    document_path = validate_document_filename(payload.filename)

    try:
        chunks = extract_complete_document_chunks(
            document_path=document_path,
            filename=payload.filename,
        )

        if not chunks:
            raise ValueError(
                "No document content is available."
            )

        # Select a maximum of 8 representative chunks.
        # This reduces token consumption.
        max_chunks = min(8, len(chunks))

        if len(chunks) <= max_chunks:
            selected_chunks = chunks
        else:
            indexes = [
                round(
                    i * (len(chunks) - 1) / (max_chunks - 1)
                )
                for i in range(max_chunks)
            ]

            selected_chunks = [
                chunks[index]
                for index in indexes
            ]

        document_context = "\n\n".join(
            chunk["text"][:1000]
            for chunk in selected_chunks
        )

        system_prompt = """
You are an expert educational question-generation assistant.

Generate useful questions based only on the supplied document content.

Requirements:
- Generate exactly the requested number of questions.
- Cover different important topics.
- Avoid duplicate questions.
- Use clear and understandable language.
- Do not invent information outside the document.
- Return a numbered list.
"""

        user_prompt = f"""
Generate exactly {payload.count} questions from this document.

DOCUMENT NAME:
{payload.filename}

DOCUMENT CONTENT:
{document_context}

Return only the numbered questions.
"""

        generated = generate_groq_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1200,
        )

        return {
            "message": "Questions generated successfully.",
            "filename": payload.filename,
            "requested_count": payload.count,
            "chunks_used": len(selected_chunks),
            "questions": generated,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Question generation failed: {exc}",
        )
        
        # ============================================================
# AI CONVERSATION MANAGEMENT
# ============================================================

# ------------------------------------------------------------
# 1. LIST CONVERSATIONS
# ------------------------------------------------------------

@app.get("/api/conversations")
def get_conversations():
    try:
        conversations = list_conversations(
            owner_id=current_user_id()
        )

        return {
            "conversations": conversations,
            "total": len(conversations),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve conversations: {exc}",
        )


# ------------------------------------------------------------
# 2. CREATE NEW CONVERSATION
# ------------------------------------------------------------

@app.post("/api/conversations")
def new_conversation(payload: ConversationCreateRequest):
    try:
        conversation = create_conversation(
            title=payload.title,
            owner_id=current_user_id(),
        )

        return {
            "message": "Conversation created successfully.",
            "conversation": conversation,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not create conversation: {exc}",
        )


# ------------------------------------------------------------
# 3. GET CONVERSATION DETAILS AND MESSAGES
# ------------------------------------------------------------

@app.get("/api/conversations/{conversation_id}")
def get_conversation_details(conversation_id: str):
    try:
        conversation = get_conversation(
            conversation_id=conversation_id,
            owner_id=current_user_id(),
        )

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return {
            "conversation": conversation,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve conversation: {exc}",
        )


# ------------------------------------------------------------
# 4. RENAME CONVERSATION
# ------------------------------------------------------------

@app.patch("/api/conversations/{conversation_id}")
def update_conversation(
    conversation_id: str,
    payload: ConversationRenameRequest,
):
    try:
        result = rename_conversation(
            conversation_id=conversation_id,
            title=payload.title,
            owner_id=current_user_id(),
        )

        if not result:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return {
            "message": "Conversation renamed successfully.",
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not rename conversation: {exc}",
        )


# ------------------------------------------------------------
# 5. DELETE CONVERSATION
# ------------------------------------------------------------

@app.delete("/api/conversations/{conversation_id}")
def remove_conversation(conversation_id: str):
    try:
        result = delete_conversation(
            conversation_id=conversation_id,
            owner_id=current_user_id(),
        )

        if not result:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return {
            "message": "Conversation deleted successfully.",
            "conversation_id": conversation_id,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not delete conversation: {exc}",
        )


# ============================================================
# AI QUESTION ANSWERING
# ============================================================

@app.post("/api/ask")
def ask_question(payload: AskRequest):
    rag = get_pipeline()

    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    conversation_id = payload.conversation_id

    # Create a conversation automatically when none is supplied.
    if not conversation_id:
        conversation = create_conversation(
            title=question[:60],
            owner_id=current_user_id(),
        )

        conversation_id = conversation["id"]

    # Verify that the conversation belongs to the current owner.
    conversation = get_conversation(
        conversation_id=conversation_id,
        owner_id=current_user_id(),
    )

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        # Retrieve recent messages for contextual follow-up questions.
        conversation_history = get_recent_history(
            conversation_id=conversation_id,
            limit=8,
            owner_id=current_user_id(),
        )

        # Save the user's message.
        add_message(
            conversation_id=conversation_id,
            role="user",
            content=question,
            owner_id=current_user_id(),
        )

        # Generate the answer using the RAG pipeline.
        result = rag.ask(
            question,
            top_k=payload.top_k,
            conversation_history=conversation_history,
            user_id=current_user_id(),
        )

        # Normalize the response.
        if isinstance(result, dict):
            answer = result.get("answer", "")
            sources = result.get("sources", [])
        else:
            answer = str(result)
            sources = []

        # Save the assistant's response.
        add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            owner_id=current_user_id(),
        )

        return {
            "answer": answer,
            "sources": sources,
            "conversation_id": conversation_id,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {exc}",
        )
        
        # ============================================================


# ============================================================
# EXPORT AI ANSWERS AS PDF OR DOCX
# ============================================================

def _safe_export_filename(title: str, extension: str) -> str:
    """Create a safe filename from the supplied export title."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title).strip(" .")
    cleaned = cleaned[:100] or "NexaRAG_AI_Answer"
    return f"{cleaned}.{extension}"


def _markdown_lines(answer: str):
    """Yield simple Markdown blocks used by both export formats."""
    for raw_line in answer.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            yield ("blank", "")
        elif line.startswith("### "):
            yield ("h3", line[4:])
        elif line.startswith("## "):
            yield ("h2", line[3:])
        elif line.startswith("# "):
            yield ("h1", line[2:])
        elif re.match(r"^[-*+]\s+", line):
            yield ("bullet", re.sub(r"^[-*+]\s+", "", line))
        elif re.match(r"^\d+[.)]\s+", line):
            yield ("number", re.sub(r"^\d+[.)]\s+", "", line))
        else:
            yield ("paragraph", line)


def _markdown_to_reportlab(text: str) -> str:
    """Escape text and support basic Markdown bold and italic."""
    value = escape(text)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", value)
    return value


@app.post("/api/export-answer/{file_format}")
def export_ai_answer(file_format: str, payload: ExportAnswerRequest):
    """Export a supplied AI answer as a PDF or DOCX download."""
    file_format = file_format.lower().strip()

    if file_format not in {"pdf", "docx"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported export format. Use 'pdf' or 'docx'.",
        )

    answer = payload.answer.strip()
    if not answer:
        raise HTTPException(status_code=400, detail="Answer cannot be empty.")

    filename = _safe_export_filename(payload.title, file_format)
    buffer = BytesIO()

    try:
        if file_format == "pdf":
            # Load export libraries only when a PDF export is requested.
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.enums import TA_LEFT
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
            )

            styles = getSampleStyleSheet()
            title_style = ParagraphStyle(
                "NexaTitle", parent=styles["Title"],
                fontName="Helvetica-Bold", fontSize=18,
                leading=23, spaceAfter=18, alignment=TA_LEFT,
            )
            body_style = ParagraphStyle(
                "NexaBody", parent=styles["BodyText"],
                fontName="Helvetica", fontSize=10,
                leading=15, spaceAfter=8,
            )
            heading_style = ParagraphStyle(
                "NexaHeading", parent=styles["Heading2"],
                fontName="Helvetica-Bold", fontSize=13,
                leading=17, spaceBefore=10, spaceAfter=6,
            )

            pdf = SimpleDocTemplate(
                buffer, pagesize=A4, rightMargin=48,
                leftMargin=48, topMargin=48, bottomMargin=48,
                title=payload.title, author="NexaRAG",
            )
            story = [Paragraph(_markdown_to_reportlab(payload.title), title_style)]

            for kind, text in _markdown_lines(answer):
                if kind == "blank":
                    story.append(Spacer(1, 5))
                elif kind in {"h1", "h2", "h3"}:
                    story.append(Paragraph(_markdown_to_reportlab(text), heading_style))
                elif kind in {"bullet", "number"}:
                    item = Paragraph(_markdown_to_reportlab(text), body_style)
                    story.append(ListFlowable(
                        [ListItem(item)],
                        bulletType="bullet" if kind == "bullet" else "1",
                        leftIndent=18,
                    ))
                else:
                    story.append(Paragraph(_markdown_to_reportlab(text), body_style))

            pdf.build(story)
            media_type = "application/pdf"

        else:
            # Load python-docx only when a DOCX export is requested.
            from docx import Document as WordDocument
            from docx.shared import Inches

            document = WordDocument()
            section = document.sections[0]
            section.top_margin = Inches(0.7)
            section.bottom_margin = Inches(0.7)
            document.add_heading(payload.title, level=0)

            for kind, text in _markdown_lines(answer):
                if kind == "blank":
                    continue
                elif kind == "h1":
                    document.add_heading(text, level=1)
                elif kind == "h2":
                    document.add_heading(text, level=2)
                elif kind == "h3":
                    document.add_heading(text, level=3)
                elif kind == "bullet":
                    document.add_paragraph(text, style="List Bullet")
                elif kind == "number":
                    document.add_paragraph(text, style="List Number")
                else:
                    document.add_paragraph(text)

            document.save(buffer)
            media_type = (
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            )

        buffer.seek(0)
        return StreamingResponse(
            buffer,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not export the AI answer: {exc}",
        ) from exc


# IMAGE QUESTION ANSWERING
# ============================================================

@app.post("/api/images/ask")
def ask_image_question(payload: ImageAskRequest):
    image_path = validate_image_filename(payload.filename)
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    # Reuse the active conversation or create one for this image question.
    conversation_id = payload.conversation_id

    if not conversation_id:
        conversation = create_conversation(
            title=question[:60],
            owner_id=current_user_id(),
        )
        conversation_id = conversation["id"]

    # Ensure the conversation belongs to the currently authenticated user.
    conversation = get_conversation(
        conversation_id=conversation_id,
        owner_id=current_user_id(),
    )

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        # Save the image question in conversation history.
        add_message(
            conversation_id=conversation_id,
            role="user",
            content=f"Image: {payload.filename}\n{question}",
            owner_id=current_user_id(),
        )

        rag = get_pipeline()
        result = rag.analyze_image(
            image_path=str(image_path),
            question=question,
        )

        if isinstance(result, dict):
            answer = result.get("answer", "")
            sources = result.get("sources", [])
        else:
            answer = str(result)
            sources = []

        # Save the image analysis answer in the same conversation.
        add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            owner_id=current_user_id(),
        )

        return {
            "filename": payload.filename,
            "question": question,
            "answer": answer,
            "sources": sources,
            "conversation_id": conversation_id,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Image question answering failed: {exc}",
        )


# ============================================================
# VIDEO MANAGEMENT
# ============================================================

# ------------------------------------------------------------
# 1. LIST VIDEOS
# ------------------------------------------------------------



# ------------------------------------------------------------
# 2. UPLOAD VIDEO
# ------------------------------------------------------------

@app.post("/api/videos/upload")
async def upload_video(
    file: UploadFile = File(...),
):
    original_name = Path(
        file.filename or "video.mp4"
    ).name

    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_VIDEOS:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported video format. "
                "Supported formats: MP4, MOV, AVI, MKV and WEBM."
            ),
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded video is empty.",
        )

    if len(contents) > MAX_VIDEO_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Video exceeds the 200 MB upload limit.",
        )

    video_id = uuid.uuid4().hex

    video_folder = user_video_dir() / video_id
    video_folder.mkdir(parents=True, exist_ok=True)

    video_path = video_folder / f"original{extension}"

    try:
        video_path.write_bytes(contents)

        result = process_and_save_video(
            video_path=video_path,
            video_folder=video_folder,
            original_name=original_name,
        )

        return {
            "message": "Video uploaded and processed successfully.",
            **result,
        }

    except HTTPException:
        shutil.rmtree(video_folder, ignore_errors=True)
        raise

    except Exception as exc:
        shutil.rmtree(video_folder, ignore_errors=True)

        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {exc}",
        )


# ------------------------------------------------------------
# 3. IMPORT VIDEO FROM URL
# ------------------------------------------------------------

        
        
# ============================================================
# IMAGE QUESTION ANSWERING
# ============================================================



# ============================================================
# UPLOAD AND PROCESS A LOCAL VIDEO
# ============================================================



# ============================================================
# IMPORT VIDEO FROM A URL
# ============================================================

@app.post("/api/videos/import-url")
def import_video_url(payload: VideoURLImportRequest):
    """
    Import a video from a compatible website URL.

    Uses yt-dlp with Deno JavaScript runtime support.
    """

    url = payload.url.strip()

    parsed_url = validate_video_url(url)

    video_id = uuid.uuid4().hex
    video_folder = user_video_dir() / video_id

    video_folder.mkdir(
        parents=True,
        exist_ok=False,
    )

    output_template = str(
        video_folder / "original.%(ext)s"
    )

    deno_path = (
        Path.home()
        / ".deno"
        / "bin"
        / "deno.exe"
    )

    download_options = {
        "format": (
            "best[height<=720][ext=mp4]"
            "/best[height<=720]"
            "/best"
        ),

        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,

        "socket_timeout": VIDEO_DOWNLOAD_TIMEOUT,
        "retries": 3,
        "fragment_retries": 3,

        "max_filesize": MAX_VIDEO_SIZE,
        "restrictfilenames": True,
        "merge_output_format": "mp4",
        "overwrites": True,
    }

    if deno_path.is_file():
        download_options["js_runtimes"] = {
            "deno": {
                "path": str(deno_path),
            }
        }

    try:
        # Keep yt-dlp out of the normal application startup path.
        import yt_dlp

        with yt_dlp.YoutubeDL(download_options) as downloader:
            info = downloader.extract_info(
                url,
                download=True,
            )

        if not info:
            raise RuntimeError(
                "The website did not provide downloadable video information."
            )

        downloaded_files = [
            path
            for path in video_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in ALLOWED_VIDEOS
            and path.name != "video_analysis.json"
        ]

        if not downloaded_files:
            raise RuntimeError(
                "No supported video file was downloaded from this URL."
            )

        video_path = downloaded_files[0]

        if video_path.stat().st_size > MAX_VIDEO_SIZE:
            raise RuntimeError(
                "Downloaded video exceeds the 200 MB limit."
            )

        if video_path.stat().st_size == 0:
            raise RuntimeError(
                "The downloaded video file is empty."
            )

        original_name = (
            info.get("title")
            or video_path.stem
            or "imported_video"
        )

        original_name = Path(
            str(original_name)
        ).name

        original_name = re.sub(
            r'[<>:"/\\|?*\x00-\x1f]',
            "_",
            original_name,
        ).strip(" .")

        if not original_name:
            original_name = "imported_video"

        original_name += video_path.suffix.lower()

        video_result = process_and_save_video(
            video_path=video_path,
            video_folder=video_folder,
            original_name=original_name,
            source_url=url,
        )

        return {
            "message": "Video imported and processed successfully.",
            "title": info.get("title"),
            "source_url": url,
            **video_result,
        }

    except HTTPException:
        shutil.rmtree(
            video_folder,
            ignore_errors=True,
        )
        raise

    except Exception as exc:
        shutil.rmtree(
            video_folder,
            ignore_errors=True,
        )

        raise HTTPException(
            status_code=422,
            detail=(
                "Could not import or process this video URL. "
                "The website may be unsupported, the video may be "
                "restricted, or the URL may not provide a downloadable "
                f"video. Details: {exc}"
            ),
        )


# ============================================================
# LIST PROCESSED VIDEOS
# ============================================================

@app.get("/api/videos")
def list_videos():
    videos = []

    for video_folder in user_video_dir().iterdir():
        if not video_folder.is_dir():
            continue

        metadata_path = video_folder / "video_analysis.json"

        if not metadata_path.is_file():
            continue

        try:
            with metadata_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

            if not isinstance(metadata, dict):
                continue

            transcript = metadata.get("transcript")

            transcript_available = bool(
                transcript
                and not str(transcript).startswith(
                    "Audio transcription unavailable:"
                )
            )

            display_filename = (
                metadata.get("original_filename")
                or metadata.get("filename")
                or metadata.get("stored_filename")
                or "Unknown video"
            )

            videos.append({
                "video_id": metadata.get(
                    "video_id",
                    video_folder.name,
                ),

                "filename": display_filename,

                "original_filename": display_filename,

                "stored_filename": metadata.get(
                    "stored_filename",
                    "original.mp4",
                ),

                "duration_seconds": metadata.get(
                    "duration_seconds",
                    0,
                ),

                "frames_analyzed": len(
                    metadata.get("frames", [])
                ),

                "transcript_available": transcript_available,

                "source_url": metadata.get("source_url"),
            })

        except (json.JSONDecodeError, OSError):
            continue

    return {
        "videos": videos,
        "total": len(videos),
    }


# ============================================================
# VIDEO QUESTION ANSWERING
# ============================================================

@app.post("/api/videos/{video_id}/ask")
def ask_video_question(
    video_id: str,
    payload: VideoAskRequest,
):
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    _, video_data = get_video_metadata(video_id)
    owner_id = current_user_id()

    # Reuse the active conversation, or create one for a new video question.
    conversation_id = payload.conversation_id
    if not conversation_id:
        conversation = create_conversation(
            title=question[:60],
            owner_id=owner_id,
        )
        conversation_id = conversation["id"]

    # Do not allow a user to add messages to another user's conversation.
    conversation = get_conversation(
        conversation_id=conversation_id,
        owner_id=owner_id,
    )
    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        # Save the video question before generating the answer.
        add_message(
            conversation_id=conversation_id,
            role="user",
            content=f"Video: {video_data.get('filename', video_id)}\n{question}",
            owner_id=owner_id,
        )

        processor = get_video_processor()
        result = processor.answer_question(
            video_data=video_data,
            question=question,
            user_id=owner_id,
        )

        # Preserve any additional fields returned by the video processor.
        if isinstance(result, dict):
            response = dict(result)
            answer = str(response.get("answer", ""))
        else:
            answer = str(result)
            response = {
                "video_id": video_id,
                "answer": answer,
                "analysis_type": "video",
            }

        # Save the generated answer in the same conversation.
        add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            owner_id=owner_id,
        )

        response["video_id"] = response.get("video_id", video_id)
        response["answer"] = answer
        response["conversation_id"] = conversation_id
        response.setdefault("analysis_type", "video")
        return response

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Video question answering failed: {exc}",
        ) from exc


# ============================================================
# DOCUMENT-TO-VIDEO COMPARISON
# ============================================================

@app.post("/api/compare")
def compare_document_and_video(payload: CompareRequest):
    filename = payload.filename
    video_id = payload.video_id
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Comparison question cannot be empty.",
        )

    validate_document_filename(filename)

    _, video_data = get_video_metadata(video_id)

    try:
        rag = get_pipeline()

        result = rag.compare_document_and_video(
            document_filename=filename,
            video_data=video_data,
            question=question,
            user_id=current_user_id(),
        )

        if isinstance(result, dict):
            return result

        return {
            "answer": str(result),
            "filename": filename,
            "video_id": video_id,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document and video comparison failed: {exc}",
        )


# ============================================================
# DELETE VIDEO
# ============================================================

@app.delete("/api/videos/{video_id}")
def delete_video(video_id: str):
    validate_video_id(video_id)

    video_root = user_video_dir()
    video_folder = (video_root / video_id).resolve()

    if video_folder.parent != video_root.resolve():
        raise HTTPException(
            status_code=400,
            detail="Invalid video directory.",
        )

    if not video_folder.is_dir():
        raise HTTPException(
            status_code=404,
            detail="Video not found.",
        )

    try:
        shutil.rmtree(video_folder)

        return {
            "message": "Video deleted successfully.",
            "video_id": video_id,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Video deletion failed: {exc}",
        )

  
