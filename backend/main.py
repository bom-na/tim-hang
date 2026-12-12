from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .config import BASE_DIR, CATALOG_DIR, FRONTEND_DIR, OVERLAY_DIR, UPLOAD_DIR
from .cv_pipeline import detect_profile_regions, get_runtime_info
from .database import delete_product, get_all_products, get_product, get_recent_scans, init_db, save_feedback
from .emf_parser import render_emf_bytes
from .excel_importer import import_excel_bytes
from .matcher import matcher

init_db()
matcher.reload_index()

# Auto-seed sample catalog on fresh deployment (e.g., Hugging Face Spaces)
if len(matcher.products) == 0:
    sample_xlsx = BASE_DIR / "TÌM MÃ HÀNG THEO ẢNH.xlsx"
    if sample_xlsx.exists():
        try:
            import_excel_bytes(sample_xlsx.read_bytes(), matcher, run_ocr=True)
        except Exception as e:
            print(f"[startup] Auto-seed skipped: {e}")

app = FastAPI(title="Tìm Mã Hàng Theo Ảnh Mặt Cắt", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files/catalog", StaticFiles(directory=str(CATALOG_DIR)), name="catalog_files")
app.mount("/files/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="upload_files")
app.mount("/files/overlays", StaticFiles(directory=str(OVERLAY_DIR)), name="overlay_files")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend_static")


def _decode_upload_image(raw: bytes, filename: str = "") -> tuple:
    if filename.lower().endswith(".emf"):
        return render_emf_bytes(raw)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Không đọc được file ảnh. Hãy chọn PNG, JPG hoặc EMF.")
    return img, None


def _parse_dims_str(dims_str: Optional[str]) -> List[float]:
    if not dims_str:
        return []
    out: List[float] = []
    for part in dims_str.replace(";", ",").replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            v = float(part)
            if 0.3 <= v <= 400.0:
                out.append(round(v, 2))
        except ValueError:
            continue
    return sorted(set(out))


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return {"status": "ok", "message": "Backend is running, frontend not built yet."}
    return FileResponse(str(index_file))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "indexed_products": len(matcher.products),
        "runtime": get_runtime_info(),
    }


@app.post("/api/detect-regions")
async def api_detect_regions(image: UploadFile = File(...)):
    raw = await image.read()
    bgr, _ = await run_in_threadpool(_decode_upload_image, raw, image.filename or "")
    h, w = bgr.shape[:2]
    regions = await run_in_threadpool(detect_profile_regions, bgr)
    return {"width": w, "height": h, "regions": regions}


@app.post("/api/scan")
async def api_scan(
    image: UploadFile = File(...),
    crop_x: Optional[int] = Form(None),
    crop_y: Optional[int] = Form(None),
    crop_w: Optional[int] = Form(None),
    crop_h: Optional[int] = Form(None),
    thickness_mm: Optional[float] = Form(None),
    manual_dims: Optional[str] = Form(None),
    use_ocr: bool = Form(True),
):
    raw = await image.read()
    bgr, _ = await run_in_threadpool(_decode_upload_image, raw, image.filename or "")
    h, w = bgr.shape[:2]

    if crop_x is not None and crop_y is not None and crop_w is not None and crop_h is not None:
        x1 = max(0, min(w - 1, crop_x))
        y1 = max(0, min(h - 1, crop_y))
        x2 = max(x1 + 10, min(w, x1 + crop_w))
        y2 = max(y1 + 10, min(h, y1 + crop_h))
        bgr = bgr[y1:y2, x1:x2]

    dims = _parse_dims_str(manual_dims)
    res = await run_in_threadpool(
        matcher.search_profile,
        bgr,
        thickness_mm,
        dims,
        use_ocr,
    )
    return res


class FeedbackPayload(BaseModel):
    chosen_code: str
    verdict: str  # "correct" | "wrong" | "unknown"


@app.post("/api/scans/{scan_id}/feedback")
def api_feedback(scan_id: int, payload: FeedbackPayload):
    ok = save_feedback(scan_id, payload.chosen_code, payload.verdict)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy lịch sử quét.")
    return {"status": "saved", "scan_id": scan_id}


@app.get("/api/scans")
def api_scans(limit: int = 30):
    return {"scans": get_recent_scans(limit=limit)}


@app.get("/api/products")
def api_list_products(q: Optional[str] = None):
    items = get_all_products(include_embeddings=False)
    if q:
        ql = q.strip().lower()
        items = [
            p
            for p in items
            if ql in p["code"].lower()
            or ql in (p.get("name") or "").lower()
            or ql in (p.get("category") or "").lower()
        ]
    return {"count": len(items), "products": items}


@app.get("/api/products/{code}")
def api_get_product(code: str):
    p = get_product(code)
    if not p:
        raise HTTPException(status_code=404, detail="Không tìm thấy mã hàng.")
    return p


@app.post("/api/products")
async def api_upsert_product(
    code: str = Form(...),
    image: UploadFile = File(...),
    name: str = Form(""),
    category: str = Form(""),
    thickness_mm: Optional[float] = Form(None),
    weight_kg_m: Optional[float] = Form(None),
    manual_dims: Optional[str] = Form(None),
    notes: str = Form(""),
    run_ocr: bool = Form(True),
):
    if not code.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập Mã hàng.")
    raw = await image.read()
    full_bgr, clean_bgr = await run_in_threadpool(_decode_upload_image, raw, image.filename or "")
    dims = _parse_dims_str(manual_dims)

    res = await run_in_threadpool(
        matcher.index_product_from_bgr,
        code.strip(),
        full_bgr,
        clean_bgr,
        name,
        category,
        thickness_mm,
        weight_kg_m,
        dims,
        notes,
        run_ocr,
    )
    return {"status": "saved", "product": res}


@app.delete("/api/products/{code}")
def api_delete_product(code: str):
    ok = delete_product(code)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy mã hàng.")
    matcher.reload_index()
    return {"status": "deleted", "code": code}


@app.post("/api/import-excel")
async def api_import_excel(file: UploadFile = File(...), run_ocr: bool = Form(True)):
    if not (file.filename or "").lower().endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file Excel .xlsx")
    raw = await file.read()
    report = await run_in_threadpool(import_excel_bytes, raw, matcher, run_ocr)
    return report
