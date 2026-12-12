from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import CANONICAL_SIZE, ONNX_EMBEDDING_MODEL

_ONNX_SESSION = None
_ONNX_CHECKED = False


def _get_onnx_embedder():
    """Optionally load a local ONNX vision embedder (DINOv2 / ConvNeXt / MobileNetV3) if present."""
    global _ONNX_SESSION, _ONNX_CHECKED
    if _ONNX_CHECKED:
        return _ONNX_SESSION
    _ONNX_CHECKED = True
    if not ONNX_EMBEDDING_MODEL.exists():
        return None
    try:
        import onnxruntime as ort

        providers = []
        avail = ort.get_available_providers()
        for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"):
            if p in avail:
                providers.append(p)
        _ONNX_SESSION = ort.InferenceSession(str(ONNX_EMBEDDING_MODEL), providers=providers)
    except Exception:
        _ONNX_SESSION = None
    return _ONNX_SESSION


def get_runtime_info() -> Dict[str, Any]:
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
    except Exception:
        providers = []
    sess = _get_onnx_embedder()
    return {
        "onnx_providers": providers,
        "custom_onnx_model_loaded": sess is not None,
        "custom_onnx_model_path": str(ONNX_EMBEDDING_MODEL),
        "mode": "Hybrid (ONNX Deep + Geometric CAD)" if sess is not None else "Geometric CAD + Multi-Scale HOG + Chamfer + OCR",
    }


def check_image_quality(bgr: np.ndarray) -> Dict[str, Any]:
    """Assess image sharpness and lighting; return actionable Vietnamese warnings."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    contrast = float(gray.std())

    warnings: List[str] = []
    if blur_score < 35.0:
        warnings.append("Ảnh hơi mờ — hãy giữ chắc điện thoại và lấy nét lại vào bản vẽ.")
    if mean_brightness < 55.0:
        warnings.append("Ảnh quá tối — hãy tăng sáng hoặc tránh bóng che lên bản vẽ.")
    if contrast < 18.0:
        warnings.append("Độ tương phản thấp — nét vẽ khó tách khỏi nền.")

    return {
        "blur_score": round(blur_score, 1),
        "brightness": round(mean_brightness, 1),
        "contrast": round(contrast, 1),
        "warnings": warnings,
        "ok": len(warnings) == 0,
    }


def detect_profile_regions(bgr: np.ndarray) -> List[Dict[str, int]]:
    """
    Detect if an image contains multiple profiles (e.g. stacked catalog page separated by horizontal lines).
    Returns a list of normalized bounding boxes {x, y, w, h} in pixel coordinates.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Check for full-width horizontal separator lines (like catalog tables / stacked drawings)
    inv = (gray < 210).astype(np.uint8)
    row_density = inv.mean(axis=1)
    sep_rows = np.where(row_density > 0.65)[0]

    # Group adjacent separator rows
    splits = [0]
    if len(sep_rows) > 0:
        groups = np.split(sep_rows, np.where(np.diff(sep_rows) > 8)[0] + 1)
        for g in groups:
            mid = int(np.mean(g))
            if 40 < mid < h - 40:
                splits.append(mid)
    splits.append(h)

    regions: List[Dict[str, int]] = []
    for i in range(len(splits) - 1):
        y1, y2 = splits[i], splits[i + 1]
        if y2 - y1 < max(40, int(h * 0.12)):
            continue
        sub = bgr[y1:y2, :]
        # Verify region actually has dark ink
        sub_gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        dark_ratio = float((sub_gray < 180).mean())
        if dark_ratio < 0.005:
            continue
        regions.append({"x": 0, "y": int(y1), "w": int(w), "h": int(y2 - y1)})

    if not regions:
        return [{"x": 0, "y": 0, "w": int(w), "h": int(h)}]
    return regions


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove uneven shadows/glare from phone photos of paper or screens."""
    bg = cv2.medianBlur(gray, 31)
    bg = np.maximum(bg, 1)
    norm = np.clip((gray.astype(np.float32) / bg.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)
    return norm


def extract_clean_profile(
    bgr: np.ndarray,
    is_already_clean: bool = False,
    canvas_size: int = CANONICAL_SIZE,
) -> Tuple[np.ndarray, float, Tuple[int, int, int, int]]:
    """
    Extract a clean white-on-black binary mask of ONLY the CAD cross-section profile,
    stripping colored dimension lines (cyan/green/red/blue), text digits, shadows, and borders.
    Preserves aspect ratio using square letterbox padding!

    Returns:
      - canonical_mask: uint8 (canvas_size, canvas_size), 255 = profile strokes, 0 = background
      - aspect_ratio: float (profile_width / profile_height)
      - bbox: (x, y, w, h) in original image
    """
    h, w = bgr.shape[:2]

    if is_already_clean:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        ink = (gray < 200).astype(np.uint8) * 255
    else:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        norm_gray = _normalize_illumination(gray)

        # 1. Adaptive threshold to capture all dark ink even under uneven phone lighting
        block = max(15, (min(h, w) // 16) | 1)
        ink = cv2.adaptiveThreshold(
            norm_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            14,
        )

        # 2. Remove strongly colored dimension lines & numbers (cyan, green, red, blue)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        colored_mask = ((sat > 55) & (val > 55)).astype(np.uint8) * 255
        colored_dil = cv2.dilate(colored_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        ink = cv2.bitwise_and(ink, cv2.bitwise_not(colored_dil))

    # 3. Always run connected-component filtering to remove floating text boxes, arrows & table borders
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cleaned = np.zeros_like(ink)

    valid_components = []
    for lbl in range(1, num_labels):
        cx, cy, cw, ch, area = stats[lbl]
        if area < 12:
            continue
        if cw > 0.88 * w and ch < 12:
            continue
        if ch > 0.88 * h and cw < 12:
            continue
        bbox_area = max(1, cw * ch)
        fill_ratio = area / float(bbox_area)
        if fill_ratio > 0.72 and max(cw, ch) < 0.22 * max(w, h):
            continue
        valid_components.append((lbl, cx, cy, cw, ch, area))

    if valid_components:
        valid_components.sort(key=lambda x: x[5], reverse=True)
        main = valid_components[0]
        mx1, my1, mw, mh, m_area = main[1], main[2], main[3], main[4], main[5]
        mx2, my2 = mx1 + mw, my1 + mh
        pad_x = max(10, int(mw * 0.08))
        pad_y = max(10, int(mh * 0.08))

        for lbl, cx, cy, cw, ch, area in valid_components:
            cx2, cy2 = cx + cw, cy + ch
            inside_main = (
                cx >= mx1 - pad_x
                and cy >= my1 - pad_y
                and cx2 <= mx2 + pad_x
                and cy2 <= my2 + pad_y
            )
            if lbl == main[0] or area >= m_area * 0.18 or (inside_main and area >= 25):
                cleaned[labels == lbl] = 255
        mask = cleaned
    else:
        mask = ink

    # 4. Crop tightly to profile bounding box
    ys, xs = np.where(mask > 0)
    if len(xs) < 10:
        # Fallback: simple Otsu threshold
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ys, xs = np.where(mask > 0)
        if len(xs) < 5:
            return np.zeros((canvas_size, canvas_size), dtype=np.uint8), 1.0, (0, 0, w, h)

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw = max(1, x2 - x1 + 1)
    bh = max(1, y2 - y1 + 1)
    aspect_ratio = float(bw) / float(bh)

    crop = mask[y1 : y2 + 1, x1 : x2 + 1]

    # 5. Aspect-preserving letterbox resize into canvas_size x canvas_size with margin
    margin = int(round(canvas_size * 0.08))
    usable = canvas_size - 2 * margin
    scale = usable / float(max(bw, bh))
    nw = max(1, int(round(bw * scale)))
    nh = max(1, int(round(bh * scale)))

    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    # Re-binarize & normalize stroke thickness slightly so thin/thick photos match CAD cleanly
    _, resized = cv2.threshold(resized, 60, 255, cv2.THRESH_BINARY)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    ox = (canvas_size - nw) // 2
    oy = (canvas_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    # Slight morphological closing to heal 1px breaks from low-res phone photos
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kernel)
    return canvas, aspect_ratio, (x1, y1, bw, bh)


def apply_dihedral(img: np.ndarray, orient_idx: int) -> np.ndarray:
    """Apply one of 8 dihedral symmetries (0..3: rotations, 4..7: horizontal flip + rotations)."""
    out = img
    if orient_idx >= 4:
        out = cv2.flip(out, 1)
    rot = orient_idx % 4
    if rot == 1:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 2:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot == 3:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return out


def _compute_handcrafted_descriptor(canonical_mask: np.ndarray) -> np.ndarray:
    """
    Fast, deterministic, high-resolution geometric descriptor for 2D CAD cross-sections:
    - Multi-scale HOG on blurred silhouette (captures exact edge orientations & rib geometry)
    - Spatial occupancy grid (16x16 = 256 dims)
    - Horizontal & Vertical projection profiles (32 + 32 = 64 dims)
    - Distance transform spatial summary (12x12 = 144 dims)
    Total ~752 dims, L2-normalized.
    """
    # Slightly dilate & smooth so 1-2px stroke shifts don't break gradients
    smooth = cv2.GaussianBlur(canonical_mask.astype(np.float32) / 255.0, (5, 5), 1.2)
    smooth_u8 = np.clip(smooth * 255.0, 0, 255).astype(np.uint8)

    # 1. Spatial Gradient Orientation Histogram (8x8 cells x 8 angle bins = 512 dims, OpenCV 4 & 5 safe)
    s64 = cv2.resize(smooth, (64, 64), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(s64, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s64, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8.0  # 0..8 unsigned orientation bins
    bin_idx = np.clip(ang.astype(np.int32), 0, 7)
    hog_cells = np.zeros((8, 8, 8), dtype=np.float32)
    for cy in range(8):
        for cx in range(8):
            m_cell = mag[cy * 8 : (cy + 1) * 8, cx * 8 : (cx + 1) * 8]
            b_cell = bin_idx[cy * 8 : (cy + 1) * 8, cx * 8 : (cx + 1) * 8]
            for b in range(8):
                hog_cells[cy, cx, b] = float(m_cell[b_cell == b].sum())
    hog_feat = hog_cells.flatten()
    hog_feat = hog_feat / (np.linalg.norm(hog_feat) + 1e-6)

    # 2. Spatial occupancy grid 16x16 (256 dims)
    grid16 = cv2.resize(smooth, (16, 16), interpolation=cv2.INTER_AREA).flatten().astype(np.float32)
    grid16 = grid16 / (np.linalg.norm(grid16) + 1e-6)

    # 3. Projection profiles (32 + 32 = 64 dims)
    s32 = cv2.resize(smooth, (32, 32), interpolation=cv2.INTER_AREA)
    proj_x = s32.mean(axis=0).astype(np.float32)
    proj_y = s32.mean(axis=1).astype(np.float32)
    proj = np.concatenate([proj_x, proj_y])
    proj = proj / (np.linalg.norm(proj) + 1e-6)

    # 4. Distance transform field (12x12 = 144 dims) — captures internal chambers & global silhouette
    inv_bin = (canonical_mask == 0).astype(np.uint8)
    dt = cv2.distanceTransform(inv_bin, cv2.DIST_L2, 3)
    dt = np.exp(-dt / 18.0)  # Smooth decay field around every stroke
    dt12 = cv2.resize(dt, (12, 12), interpolation=cv2.INTER_AREA).flatten().astype(np.float32)
    dt12 = dt12 / (np.linalg.norm(dt12) + 1e-6)

    feat = np.concatenate([hog_feat * 1.4, grid16 * 1.1, proj * 0.8, dt12 * 1.0]).astype(np.float32)
    feat /= np.linalg.norm(feat) + 1e-6
    return feat


def _compute_onnx_descriptor(canonical_mask: np.ndarray) -> Optional[np.ndarray]:
    """Run optional ONNX vision backbone (e.g., DINOv2 / ConvNeXt) on the clean mask."""
    sess = _get_onnx_embedder()
    if sess is None:
        return None
    try:
        inp = sess.get_inputs()[0]
        shape = inp.shape
        h = shape[2] if isinstance(shape[2], int) else 224
        w = shape[3] if isinstance(shape[3], int) else 224
        img = cv2.resize(canonical_mask, (w, h), interpolation=cv2.INTER_AREA)
        rgb = np.stack([img, img, img], axis=0).astype(np.float32) / 255.0
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        tensor = ((rgb - mean) / std)[None, ...]
        out = sess.run(None, {inp.name: tensor})[0].flatten().astype(np.float32)
        out /= np.linalg.norm(out) + 1e-6
        return out
    except Exception:
        return None


def compute_single_embedding(canonical_mask: np.ndarray) -> np.ndarray:
    geo = _compute_handcrafted_descriptor(canonical_mask)
    deep = _compute_onnx_descriptor(canonical_mask)
    if deep is not None:
        combined = np.concatenate([deep * 1.2, geo * 1.0]).astype(np.float32)
        combined /= np.linalg.norm(combined) + 1e-6
        return combined
    return geo


def compute_8_orientations_embeddings(canonical_mask: np.ndarray) -> np.ndarray:
    """Compute embeddings for all 8 dihedral symmetries -> shape (8, D)."""
    vecs = [compute_single_embedding(apply_dihedral(canonical_mask, i)) for i in range(8)]
    return np.stack(vecs, axis=0).astype(np.float32)


def geometric_verify_and_overlay(
    query_mask: np.ndarray,
    ref_mask: np.ndarray,
    orient_idx: int,
) -> Tuple[float, float, np.ndarray]:
    """
    Stage-2 Pixel-Exact Geometric Verification on Top-K candidates:
    1. Rotate/flip ref_mask into orient_idx to align with query_mask.
    2. Fine-align translation using phase correlation on blurred silhouettes.
    3. Compute Bidirectional Chamfer Similarity + Soft IoU.
    4. Render a high-contrast visual Diff Overlay (BGR):
       - Green: exact overlap
       - Red:   only in query photo
       - Blue:  only in catalog reference
    Returns: (chamfer_score [0..1], soft_iou [0..1], overlay_bgr)
    """
    ref_aligned = apply_dihedral(ref_mask, orient_idx)

    # Fine translation alignment via phase correlation
    q_blur = cv2.GaussianBlur(query_mask.astype(np.float32), (9, 9), 2.0)
    r_blur = cv2.GaussianBlur(ref_aligned.astype(np.float32), (9, 9), 2.0)
    try:
        (dx, dy), _ = cv2.phaseCorrelate(r_blur, q_blur)
        # Clamp shift to reasonable range (avoid wild jumps)
        if abs(dx) < 30 and abs(dy) < 30:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            ref_aligned = cv2.warpAffine(
                ref_aligned,
                M,
                (ref_aligned.shape[1], ref_aligned.shape[0]),
                flags=cv2.INTER_NEAREST,
                borderValue=0,
            )
    except Exception:
        pass

    q_bin = query_mask > 127
    r_bin = ref_aligned > 127

    if not q_bin.any() or not r_bin.any():
        blank = np.full((query_mask.shape[0], query_mask.shape[1], 3), 255, dtype=np.uint8)
        return 0.0, 0.0, blank

    # Distance transforms for bidirectional Chamfer distance
    dt_q = cv2.distanceTransform((~q_bin).astype(np.uint8), cv2.DIST_L2, 3)
    dt_r = cv2.distanceTransform((~r_bin).astype(np.uint8), cv2.DIST_L2, 3)

    d_q_to_r = float(dt_r[q_bin].mean())
    d_r_to_q = float(dt_q[r_bin].mean())
    chamfer_dist = 0.5 * (d_q_to_r + d_r_to_q)
    # Convert pixel distance (on 256px canvas) to [0..1] similarity
    # 0 px -> 1.0, 3 px -> ~0.78, 8 px -> ~0.51, 20 px -> ~0.19
    chamfer_score = float(np.exp(-chamfer_dist / 12.0))

    # Soft IoU (dilate by 3px so small stroke-width differences don't penalize unfairly)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    q_dil = cv2.dilate(query_mask, k) > 127
    r_dil = cv2.dilate(ref_aligned, k) > 127
    inter = float(np.logical_and(q_bin, r_dil).sum() + np.logical_and(r_bin, q_dil).sum())
    union = float(q_bin.sum() + r_bin.sum()) + 1e-6
    soft_iou = inter / union

    # Render crisp Diff Overlay on clean white background
    h, w = query_mask.shape
    overlay = np.full((h, w, 3), 248, dtype=np.uint8)
    both = np.logical_and(q_bin, r_dil) | np.logical_and(r_bin, q_dil)
    only_q = np.logical_and(q_bin, ~r_dil)
    only_r = np.logical_and(r_bin, ~q_dil)

    # BGR colors
    overlay[only_r] = (230, 130, 40)   # Blue-ish: catalog reference only
    overlay[only_q] = (60, 60, 235)    # Red: query photo only
    overlay[both] = (45, 175, 65)      # Green: exact match!

    return chamfer_score, soft_iou, overlay
