# ---- RAG Pipeline (FastAPI) ----
FROM python:3.12-slim

# Prevent Python from writing .pyc files and buffer stdout (better logs on Azure)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Application configuration
ENV PORT=8000
ENV DATA_DIR=/app/data

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (better layer caching on rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Directory for uploaded PDFs (mount a volume here on Azure if you want persistence)
RUN mkdir -p /app/data

EXPOSE 8000

# Azure App Service / Container Apps sets $PORT; default to 8000 locally

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
