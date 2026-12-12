FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OCR_BACKEND=tesseract

WORKDIR /app

# System libs for OpenCV + ultra-low-RAM Tesseract OCR (keeps container <120MB RAM on Render Free 512MB)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY ["TÌM MÃ HÀNG THEO ẢNH.xlsx", "./"]

# Ensure writable data/ & tmp dirs for both Render and Hugging Face Spaces
RUN mkdir -p /app/data/catalog /app/data/uploads /app/data/overlays /app/data/models \
    && chmod -R 777 /app/data /tmp

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
