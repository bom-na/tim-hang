from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CATALOG_DIR = DATA_DIR / "catalog"
UPLOAD_DIR = DATA_DIR / "uploads"
OVERLAY_DIR = DATA_DIR / "overlays"
MODELS_DIR = DATA_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"
DB_PATH = DATA_DIR / "catalog.db"

for d in (DATA_DIR, CATALOG_DIR, UPLOAD_DIR, OVERLAY_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Optional custom ONNX embedding model path (e.g., DINOv2 ViT-S/14 or ConvNeXt-Tiny exported to ONNX)
# Place a .onnx file here to automatically enable GPU/CPU deep embedding alongside geometric matching.
ONNX_EMBEDDING_MODEL = MODELS_DIR / "profile_embedder.onnx"

# Matching parameters
CANONICAL_SIZE = 256  # Aspect-preserving padded canvas size
TOP_K_RETRIEVAL = 25
TOP_K_RETURN = 5
AUTO_ACCEPT_THRESHOLD = 0.82
REVIEW_THRESHOLD = 0.60
