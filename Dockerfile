FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    ORT_DISABLE_ALL_LOGGING=1

WORKDIR /app

# System libs required by OpenCV & ONNX Runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY ["TÌM MÃ HÀNG THEO ẢNH.xlsx", "./"]

# Hugging Face Spaces runs as non-root user (uid 1000) -> ensure writable data/ & cache dirs
RUN mkdir -p /app/data/catalog /app/data/uploads /app/data/overlays /app/data/models \
    && chmod -R 777 /app/data /tmp

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
