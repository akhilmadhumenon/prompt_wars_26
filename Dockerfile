# LexGuard - Cloud Run image
# Slim Python base + tesseract (local OCR) + poppler (PDF -> image rasterisation)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_ANALYTICS_ENABLED=false \
    PORT=8080

# System deps:
#   tesseract-ocr  -> pytesseract Tier-2 OCR fallback
#   poppler-utils  -> pdf2image (rasterises PDF pages for OCR / Cloud Vision)
#   libgl1, libglib2.0-0 -> opencv/PIL runtime deps that pdf2image pulls in
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        poppler-utils \
        libgl1 \
        libglib2.0-0 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

# Copy the rest. .dockerignore keeps the venv, .git, .env, samples bloat etc. out.
COPY . .

# Drop into a non-root user for defence-in-depth on Cloud Run
RUN useradd --create-home --shell /bin/bash lexguard \
    && chown -R lexguard:lexguard /app
USER lexguard

EXPOSE 8080

# Cloud Run sets $PORT; app.py honours it (defaults to 7860 locally)
CMD ["python", "app.py"]
