# NexaRAG – AI Document Assistant

NexaRAG is a web-based AI assistant for working with documents, images, and videos. It combines Retrieval-Augmented Generation (RAG), semantic search, keyword search, OCR, vision-language analysis, and speech transcription in a FastAPI application with a browser-based interface.

The application supports user registration and login, private workspaces, document and media management, AI conversations, document intelligence tools, and downloadable answers.

---

## Table of Contents

1. [Features](#features)
2. [Technology Stack](#technology-stack)
3. [Project Structure](#project-structure)
4. [Requirements](#requirements)
5. [Configuration](#configuration)
6. [Run Locally on Windows](#run-locally-on-windows)
7. [Run with Docker](#run-with-docker)
8. [Deploy Online](#deploy-online)
9. [How the RAG Workflow Works](#how-the-rag-workflow-works)
10. [Supported File Types and Limits](#supported-file-types-and-limits)
11. [API Endpoints](#api-endpoints)
12. [Data Storage and Persistence](#data-storage-and-persistence)
13. [Security Notes](#security-notes)
14. [Troubleshooting](#troubleshooting)

---

## Features

### 1. User Authentication and Workspaces
- User registration and login.
- Session-based authentication.
- Password reset using the registered email address and a new password.
- User-specific workspace data.

### 2. Document Intelligence
- Upload and index PDF, DOCX, TXT, and CSV files.
- Ask questions about indexed documents.
- Retrieve relevant content using semantic and keyword search.
- Generate document summaries.
- Compare multiple documents (up to five at a time).
- Generate questions from documents.
- Export AI answers as PDF or DOCX files.
- View and delete uploaded documents.

### 3. Image Understanding
- Upload JPG, JPEG, PNG, and WEBP images.
- Extract readable text with EasyOCR.
- Ask questions about image content.
- Use a Groq vision-language model to interpret visual information.
- Index and analyze figures in PDF documents using captions and vision analysis.

### 4. Video Understanding
- Upload supported video files.
- Import videos using a URL supported by `yt-dlp`.
- Extract representative video frames and analyze them with a vision-language model.
- Extract audio and transcribe speech using Groq Whisper.
- Ask questions about a video using available transcript and visual context.
- View and delete videos in the workspace.

### 5. AI Conversation Management
- Create new conversations.
- View conversation history.
- Reopen conversations and continue asking contextual follow-up questions.
- Rename and delete conversations.

### 6. Retrieval and Generation
- Generate text embeddings using Sentence Transformers.
- Store and search vector embeddings in Pinecone.
- Use SQLite FTS5 for keyword retrieval.
- Combine retrieval results for document-grounded answers.
- Generate responses with Groq-hosted language models.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| RAG | Retrieval-Augmented Generation |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | Pinecone |
| Keyword search | SQLite FTS5 |
| LLM inference | Groq API |
| Image and figure analysis | Groq vision model |
| OCR | EasyOCR |
| Audio transcription | Groq Whisper (`whisper-large-v3-turbo`) |
| Video processing | OpenCV, FFmpeg via `imageio-ffmpeg`, `yt-dlp` |
| Database | SQLite |
| Containerization | Docker |

---

## Project Structure

```text
NexaRAG/
├── main.py                         # FastAPI application and API routes
├── config.py                       # Environment-based configuration
├── auth.py                         # Registration, login, password handling
├── conversation_store.py           # Conversation and message storage
├── pipeline.py                     # RAG orchestration and retrieval
├── video_processor.py              # Video frames, audio and transcription
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Docker image configuration
├── .dockerignore                   # Files excluded from Docker builds
├── .gitignore                      # Files excluded from Git
├── templates/
│   └── index.html                  # Browser application interface
├── static/                          # Static frontend assets
├── embeddings/
│   └── sentence_transformer.py     # Text embedding generation
├── generators/
│   └── groq_generator.py            # Groq answer generation
├── loaders/
│   ├── multi_format_loader.py      # Document and image loading
│   └── pdf_loader.py               # PDF loading
├── splitters/
│   └── text_splitter.py             # Text chunking
├── vectorstores/
│   ├── pinecone_store.py            # Pinecone vector operations
│   └── sqlite_keyword_store.py     # SQLite FTS5 keyword search
├── vision/
│   ├── groq_vision_analyzer.py     # Image and frame analysis
│   └── pdf_figure_processor.py     # PDF figure extraction and analysis
└── data/                            # Runtime data; keep persistent and private
```

The `data/` directory is created/used by the application for databases, uploaded files, video analysis data, and session-related data. It should not be committed to a public source repository.

---

## Requirements

- Python 3.12 recommended (the included Dockerfile uses Python 3.12).
- A Pinecone account and API key.
- A Groq account and API key.
- Internet access for API calls and model downloads.
- Docker Desktop, if using Docker.

The Sentence Transformers model is downloaded when it is first initialized. EasyOCR may also download its model weights on first use.

---

## Configuration

The application reads configuration from environment variables. For local development, create a file named `.env` in the project root.

Example `.env` file:

```env
# Required API keys
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key

# Pinecone
PINECONE_INDEX_NAME=rag-pipeline-index
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# Embeddings
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# Text processing and retrieval
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=10

# Groq models
GROQ_MODEL=openai/gpt-oss-120b
GROQ_VISION_MODEL=qwen/qwen3.8-27b

# Runtime data directory
DATA_DIR=./data
```

Replace the placeholder API keys with your own credentials. Do not add real API keys to GitHub, screenshots, public ZIP files, or source code.

`PINECONE_API_KEY` and `GROQ_API_KEY` are required. The remaining values have defaults in `config.py` and can be changed as needed.

The Pinecone index must be configured for the embedding dimension used by the application. The default embedding dimension is **384**.

---

## Run Locally on Windows

Open Command Prompt or PowerShell in the project directory.

### 1. Create and activate a virtual environment

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```

If the Python 3.12 launcher is not available, use an installed compatible Python version supported by the dependencies.

### 2. Upgrade pip and install dependencies

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables

Create the `.env` file in the project root using the example in the [Configuration](#configuration) section. Add your Pinecone and Groq API keys.

### 4. Start the application

```bat
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### 5. Open NexaRAG

Open this address in your browser:

```text
http://127.0.0.1:8000
```

The interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

To stop the local server, press `Ctrl+C` in the terminal.

---

## Run with Docker

Run these commands from the directory containing the `Dockerfile`.

### 1. Build the image

```bash
docker build -t nexarag .
```

### 2. Run the container

For local testing with a `.env` file and persistent application data:

```bash
docker run --name nexarag \
  -p 8000:8000 \
  --env-file .env \
  -v nexarag-data:/app/data \
  nexarag
```

Open:

```text
http://localhost:8000
```

The named Docker volume `nexarag-data` keeps the application's `/app/data` directory outside the disposable container layer.

To stop the container:

```bash
docker stop nexarag
```

To start it again:

```bash
docker start nexarag
```

To view logs:

```bash
docker logs -f nexarag
```

---

## Deploy Online

NexaRAG can be containerized for a cloud hosting provider that supports Docker, such as Azure Container Apps, Azure App Service for Containers, or another Docker-compatible platform.

General deployment process:

1. Prepare a deployment copy of the project.
2. Exclude `.env`, `.git`, `.venv`, `__pycache__`, local databases, uploaded user files, test media, and backup files.
3. Push the source code to a private Git repository.
4. Build the Docker image using the included `Dockerfile`.
5. Configure `PINECONE_API_KEY` and `GROQ_API_KEY` as hosting-platform secrets/environment variables.
6. Configure a persistent volume mounted at `/app/data`.
7. Set the hosting platform's port to `8000`, or allow the Dockerfile's `PORT` environment variable to select the port.
8. Deploy and test registration, login, uploads, document questions, image analysis, video analysis, and conversation history.

### Important deployment considerations

- The application stores SQLite databases and uploaded media under `DATA_DIR` (default `./data`). In the included Dockerfile, the working directory is `/app`, so the default data directory is `/app/data`.
- Attach persistent storage at `/app/data`. Without persistent storage, local SQLite databases and uploaded files may be lost when the container is replaced or its filesystem is reset.
- Pinecone stores vector records, but it does not replace the application's local SQLite databases or uploaded source files.
- Keep API keys in the hosting provider's secret manager, not in the Docker image or repository.
- The included Dockerfile uses Python 3.12 and starts Uvicorn on `0.0.0.0` using the `PORT` environment variable (default `8000`).
- Confirm that the host permits the memory, CPU, disk, request duration, and upload sizes needed for Sentence Transformers, EasyOCR, and video processing. Free hosting tiers may not be suitable for larger video workloads.

---

## How the RAG Workflow Works

1. **Upload:** A user uploads a supported document through the web interface.
2. **Load and extract:** NexaRAG extracts text from the document.
3. **Chunk:** The text splitter divides extracted text into smaller overlapping chunks.
4. **Embed:** Sentence Transformers converts the chunks into numerical vectors.
5. **Index:** Vectors are stored in Pinecone, while searchable text is stored in SQLite FTS5.
6. **Question:** The user asks a question in the chat interface.
7. **Retrieve:** NexaRAG searches the available indexes for relevant content.
8. **Generate:** Retrieved context is sent to the configured Groq language model.
9. **Respond:** The application returns an answer with supporting source information where available.

Image and video workflows add OCR, visual analysis, frame extraction, and audio transcription to this process.

---

## Supported File Types and Limits

| Content | Supported formats | Application limit |
|---|---|---:|
| Documents | PDF, DOCX, TXT, CSV | 25 MB per file |
| Images | JPG, JPEG, PNG, WEBP | 25 MB per file |
| Videos | MP4, MOV, AVI, MKV, WEBM | 200 MB per file |

Additional notes:

- The upload limits above are application-level limits. The hosting provider or reverse proxy may impose a lower limit.
- Video URL import depends on whether the source website and video are accessible to `yt-dlp`. Some websites may require authentication or may block automated downloads.
- Video analysis extracts a limited number of representative frames and processes available audio. Results depend on video quality, audio clarity, model availability, and API limits.
- PDF figure indexing analyzes figures selected through the application's figure-indexing workflow.
- Groq API rate limits and account quotas apply to text, vision, and transcription requests.

---

## API Endpoints

The following routes are defined by the FastAPI application. Request fields and response structures are validated by the application; use `/docs` to inspect the exact schemas for each endpoint.

### Authentication

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/auth/register` | Register a user |
| POST | `/api/auth/login` | Log in |
| POST | `/api/auth/reset-password` | Reset a password |
| POST | `/api/auth/logout` | Log out |
| GET | `/api/auth/me` | Get the current user's account information |

### Documents and PDF figures

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/documents` | List available documents and images |
| DELETE | `/api/documents/{filename}` | Delete a document or image |
| GET | `/api/pdfs` | List available PDFs |
| POST | `/api/ingest` | Upload and index documents |
| POST | `/api/index-figures` | Analyze and index selected PDF figures |
| POST | `/api/documents/summarize` | Summarize a document |
| POST | `/api/documents/compare` | Compare documents |
| POST | `/api/documents/generate-questions` | Generate questions from a document |

### Conversations and answers

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/conversations` | List conversations |
| POST | `/api/conversations` | Create a conversation |
| GET | `/api/conversations/{conversation_id}` | Retrieve a conversation |
| PATCH | `/api/conversations/{conversation_id}` | Update conversation details, such as its title |
| DELETE | `/api/conversations/{conversation_id}` | Delete a conversation |
| POST | `/api/ask` | Ask a question about indexed content |
| POST | `/api/export-answer/{file_format}` | Export an answer in a supported format |
| POST | `/api/compare` | Compare document and video content |

### Images and videos

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/images/upload` | Upload an image |
| POST | `/api/images/ask` | Ask a question about an image |
| POST | `/api/videos/upload` | Upload a video |
| POST | `/api/videos/import-url` | Import a video from a supported URL |
| GET | `/api/videos` | List videos |
| POST | `/api/videos/{video_id}/ask` | Ask a question about a video |
| DELETE | `/api/videos/{video_id}` | Delete a video |

### Health check and interface

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Serve the NexaRAG web interface |
| GET | `/api/health` | Check application health |

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Data Storage and Persistence

The application uses local SQLite databases and files under the configured `DATA_DIR`.

Depending on the enabled features, this directory can contain:

- User account database.
- Conversation and message database.
- SQLite keyword-search database.
- Uploaded documents and images.
- Uploaded or imported videos and video-analysis metadata.
- Session-related files.

For a live deployment, mount persistent storage to the configured data directory. Back up this directory regularly and protect it because it may contain private user content.

Pinecone is used for vector storage and search. Keep its API key private and ensure the configured index remains available.

---

## Security Notes

- Never commit `.env` or real API keys.
- Use HTTPS for public deployments.
- Store API keys as platform secrets.
- Keep the application's data directory private and persistent.
- Restrict access to backups and uploaded documents.
- The current password-reset endpoint uses the registered email address and new password without an email verification step. This is suitable only for a controlled demonstration; add a secure email verification or reset-token workflow before exposing password reset to the public.
- Use a production-grade session secret and secure cookie settings when deploying publicly.
- Review authentication, authorization, upload validation, and rate limiting before production use.

---

## Troubleshooting

### Missing API key

Check that `PINECONE_API_KEY` and `GROQ_API_KEY` are set correctly in `.env` for local use or in the hosting provider's environment settings.

### Pinecone connection or index errors

Verify the API key, index name, cloud, region, and embedding dimension. The configured Pinecone index must match the embedding dimension used by the application.

### Model download or memory errors

The Sentence Transformers and EasyOCR models may download weights on first use. Ensure the host has enough memory, disk space, and outbound network access.

### SQLite or uploaded files disappear after deployment

Check that persistent storage is mounted at the actual `DATA_DIR` location. With the default Docker configuration, this is `/app/data`.

### Video import or processing fails

Check that the URL is supported and accessible, the downloaded video is within the configured size limit, and the hosting environment has sufficient resources and outbound access. Review the application logs for FFmpeg, `yt-dlp`, or Groq API errors.

### Groq rate-limit or quota errors

Check your Groq account's rate limits, usage, and billing status. Waiting may help with temporary rate limits, but it will not resolve an exhausted account quota.

---

## License

Add the license and attribution terms applicable to your project and its dependencies before publishing the repository.
