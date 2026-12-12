import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    AUTO_ACCEPT_THRESHOLD,
    CATALOG_DIR,
    OVERLAY_DIR,
    REVIEW_THRESHOLD,
    TOP_K_RETRIEVAL,
    TOP_K_RETURN,
    UPLOAD_DIR,
)
from .cv_pipeline import (
    check_image_quality,
    compute_8_orientations_embeddings,
    compute_single_embedding,
    extract_clean_profile,
    geometric_verify_and_overlay,
)
from .database import get_all_products, init_db, log_scan, upsert_product
from .ocr_engine import compute_dimension_match_score, extract_dimensions


def _safe_filename(code: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in code.strip()) or "item"


class ProfileMatcher:
    def __init__(self) -> None:
        init_db()
        self.products: List[Dict[str, Any]] = []
        self.emb_matrix: Optional[np.ndarray] = None  # shape (N*8, D)
        self.row_to_prod: List[Tuple[int, int]] = []  # (product_idx, orient_idx)
        self.reload_index()

    def reload_index(self) -> int:
        prods = get_all_products(include_embeddings=True)
        self.products = []
        vectors = []
        mapping: List[Tuple[int, int]] = []

        for p in prods:
            embs = p.get("embeddings")
            if embs is None or embs.ndim != 2 or embs.shape[0] != 8:
                continue
            p_idx = len(self.products)
            self.products.append(p)
            for orient_idx in range(8):
                vectors.append(embs[orient_idx])
                mapping.append((p_idx, orient_idx))

        if vectors:
            self.emb_matrix = np.vstack(vectors).astype(np.float32)
        else:
            self.emb_matrix = None
        self.row_to_prod = mapping
        return len(self.products)

    def index_product_from_bgr(
        self,
        code: str,
        full_bgr: np.ndarray,
        clean_bgr: Optional[np.ndarray] = None,
        name: str = "",
        category: str = "",
        thickness_mm: Optional[float] = None,
        weight_kg_m: Optional[float] = None,
        manual_dimensions: Optional[List[float]] = None,
        notes: str = "",
        run_ocr: bool = True,
    ) -> Dict[str, Any]:
        safe = _safe_filename(code)
        ref_path = CATALOG_DIR / f"{safe}_ref.png"
        mask_path = CATALOG_DIR / f"{safe}_mask.png"

        cv2.imwrite(str(ref_path), full_bgr)

        if clean_bgr is not None:
            canonical_mask, aspect_ratio, _ = extract_clean_profile(clean_bgr, is_already_clean=True)
        else:
            canonical_mask, aspect_ratio, _ = extract_clean_profile(full_bgr, is_already_clean=False)

        cv2.imwrite(str(mask_path), canonical_mask)

        dims: List[float] = []
        if manual_dimensions:
            dims.extend(manual_dimensions)
        if run_ocr:
            dims.extend(extract_dimensions(full_bgr))
        dims = sorted(set(round(float(d), 2) for d in dims if 0.3 <= float(d) <= 400.0))

        embs = compute_8_orientations_embeddings(canonical_mask)

        # Check potential near-duplicate before saving
        similar_warning = None
        if self.emb_matrix is not None and len(self.products) > 0:
            q_vec = embs[0]
            sims = np.einsum("ij,j->i", self.emb_matrix, q_vec)
            best_i = int(np.argmax(sims))
            best_sim = float(sims[best_i])
            best_prod = self.products[self.row_to_prod[best_i][0]]
            if best_prod["code"] != code and best_sim > 0.92:
                similar_warning = {
                    "code": best_prod["code"],
                    "similarity": round(best_sim, 3),
                    "message": f"Cảnh báo: Hình dạng rất giống mã {best_prod['code']} ({round(best_sim * 100, 1)}%). Hãy kiểm tra lại kích thước/chiều dày.",
                }

        upsert_product(
            code=code,
            ref_image_path=f"/files/catalog/{ref_path.name}",
            clean_mask_path=f"/files/catalog/{mask_path.name}",
            embeddings=embs,
            aspect_ratio=aspect_ratio,
            dimensions=dims,
            name=name,
            category=category,
            thickness_mm=thickness_mm,
            weight_kg_m=weight_kg_m,
            notes=notes,
        )
        self.reload_index()

        return {
            "code": code,
            "aspect_ratio": round(aspect_ratio, 3),
            "dimensions": dims,
            "ref_image_path": f"/files/catalog/{ref_path.name}",
            "clean_mask_path": f"/files/catalog/{mask_path.name}",
            "similar_warning": similar_warning,
        }

    def search_profile(
        self,
        query_bgr: np.ndarray,
        thickness_input: Optional[float] = None,
        manual_dims: Optional[List[float]] = None,
        use_ocr: bool = True,
        top_k: int = TOP_K_RETURN,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        scan_uid = uuid.uuid4().hex[:10]

        quality = check_image_quality(query_bgr)
        query_path = UPLOAD_DIR / f"q_{scan_uid}.png"
        clean_path = UPLOAD_DIR / f"q_{scan_uid}_clean.png"
        cv2.imwrite(str(query_path), query_bgr)

        canonical_mask, q_aspect, bbox = extract_clean_profile(query_bgr, is_already_clean=False)
        cv2.imwrite(str(clean_path), canonical_mask)

        ocr_dims: List[float] = []
        if use_ocr:
            ocr_dims = extract_dimensions(query_bgr)
        if manual_dims:
            ocr_dims = sorted(set(ocr_dims + [round(float(d), 2) for d in manual_dims]))

        if self.emb_matrix is None or not self.products:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "scan_id": None,
                "quality": quality,
                "query_image_url": f"/files/uploads/{query_path.name}",
                "clean_mask_url": f"/files/uploads/{clean_path.name}",
                "aspect_ratio": round(q_aspect, 3),
                "ocr_numbers": ocr_dims,
                "latency_ms": round(latency_ms, 1),
                "confidence_level": "low",
                "candidates": [],
                "message": "Danh mục hiện chưa có mã hàng nào. Hãy nạp file Excel hoặc thêm mã mẫu trước.",
            }

        # Stage 1: Fast vectorized cosine retrieval over 8 orientations x N products
        q_emb = compute_single_embedding(canonical_mask)
        all_sims = np.einsum("ij,j->i", self.emb_matrix, q_emb)  # (8*N,)

        best_per_prod: Dict[int, Tuple[float, int]] = {}
        for row_idx, sim_val in enumerate(all_sims):
            p_idx, orient_idx = self.row_to_prod[row_idx]
            s = float(sim_val)
            prev = best_per_prod.get(p_idx)
            if prev is None or s > prev[0]:
                best_per_prod[p_idx] = (s, orient_idx)

        ranked_stage1 = sorted(best_per_prod.items(), key=lambda x: x[1][0], reverse=True)[:TOP_K_RETRIEVAL]

        # Stage 2: Pixel-exact Chamfer + Soft IoU + Aspect Ratio + Dimension OCR Fusion
        candidates: List[Dict[str, Any]] = []
        for p_idx, (emb_sim, orient_idx) in ranked_stage1:
            prod = self.products[p_idx]
            ref_mask_file = CATALOG_DIR / Path(prod["clean_mask_path"]).name
            ref_mask = cv2.imread(str(ref_mask_file), cv2.IMREAD_GRAYSCALE)
            if ref_mask is None:
                continue

            chamfer_score, soft_iou, overlay_bgr = geometric_verify_and_overlay(
                canonical_mask, ref_mask, orient_idx
            )

            # Aspect ratio consistency (swap if rotated 90 or 270 deg)
            ref_ar = float(prod.get("aspect_ratio") or 1.0)
            if orient_idx % 2 == 1:
                ref_ar = 1.0 / max(ref_ar, 1e-4)
            ar_ratio = min(q_aspect, ref_ar) / max(q_aspect, ref_ar, 1e-4)
            aspect_score = float(ar_ratio)

            # Dimension OCR score (if both query and catalog have dimensions)
            ref_dims = prod.get("dimensions") or []
            dim_score = compute_dimension_match_score(ocr_dims, ref_dims)

            # Thickness match bonus/penalty
            thickness_match = None
            prod_thick = prod.get("thickness_mm")
            if thickness_input is not None and prod_thick is not None:
                diff_t = abs(float(thickness_input) - float(prod_thick))
                thickness_match = max(0.0, 1.0 - diff_t / 0.5)

            # Combine scores carefully
            visual_score = 0.30 * max(0.0, emb_sim) + 0.42 * chamfer_score + 0.18 * soft_iou + 0.10 * aspect_score
            final_score = visual_score
            if dim_score is not None:
                final_score = 0.72 * visual_score + 0.28 * dim_score
            if thickness_match is not None:
                final_score = 0.85 * final_score + 0.15 * thickness_match

            candidates.append(
                {
                    "code": prod["code"],
                    "name": prod.get("name") or "",
                    "category": prod.get("category") or "",
                    "thickness_mm": prod_thick,
                    "weight_kg_m": prod.get("weight_kg_m"),
                    "dimensions": ref_dims,
                    "ref_image_url": prod["ref_image_path"],
                    "clean_mask_url": prod["clean_mask_path"],
                    "orient_idx": orient_idx,
                    "final_score": round(float(final_score), 4),
                    "breakdown": {
                        "embedding": round(float(emb_sim), 3),
                        "chamfer": round(float(chamfer_score), 3),
                        "soft_iou": round(float(soft_iou), 3),
                        "aspect_ratio": round(float(aspect_score), 3),
                        "dimensions_ocr": round(float(dim_score), 3) if dim_score is not None else None,
                        "thickness": round(float(thickness_match), 3) if thickness_match is not None else None,
                    },
                    "_overlay": overlay_bgr,
                }
            )

        candidates.sort(key=lambda c: c["final_score"], reverse=True)
        top_candidates = candidates[:top_k]

        # Save overlay images only for returned top-K
        for rank, c in enumerate(top_candidates, start=1):
            ov = c.pop("_overlay")
            ov_name = f"ov_{scan_uid}_{rank}_{_safe_filename(c['code'])}.png"
            cv2.imwrite(str(OVERLAY_DIR / ov_name), ov)
            c["overlay_url"] = f"/files/overlays/{ov_name}"
            c["rank"] = rank

        # Determine confidence badge
        if not top_candidates:
            conf_level = "low"
        else:
            top1 = top_candidates[0]["final_score"]
            margin = top1 - (top_candidates[1]["final_score"] if len(top_candidates) > 1 else 0.0)
            if top1 >= AUTO_ACCEPT_THRESHOLD and (margin >= 0.05 or len(top_candidates) == 1):
                conf_level = "high"
            elif top1 >= REVIEW_THRESHOLD:
                conf_level = "medium"
            else:
                conf_level = "low"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        scan_id = log_scan(
            query_image_path=f"/files/uploads/{query_path.name}",
            clean_query_path=f"/files/uploads/{clean_path.name}",
            ocr_numbers=ocr_dims,
            thickness_input=thickness_input,
            top_results=top_candidates,
            latency_ms=latency_ms,
        )

        return {
            "scan_id": scan_id,
            "quality": quality,
            "query_image_url": f"/files/uploads/{query_path.name}",
            "clean_mask_url": f"/files/uploads/{clean_path.name}",
            "aspect_ratio": round(q_aspect, 3),
            "ocr_numbers": ocr_dims,
            "latency_ms": round(latency_ms, 1),
            "confidence_level": conf_level,
            "candidates": top_candidates,
        }


matcher = ProfileMatcher()
