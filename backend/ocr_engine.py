import re
from typing import List, Optional

import cv2
import numpy as np

_OCR_ENGINE = None
_OCR_INIT_FAILED = False


def _get_ocr():
    global _OCR_ENGINE, _OCR_INIT_FAILED
    if _OCR_ENGINE is not None or _OCR_INIT_FAILED:
        return _OCR_ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR

        # Single-thread ONNX Runtime prevents 64-core host memory spikes inside 512MB containers
        _OCR_ENGINE = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, use_cls=False)
    except Exception:
        _OCR_INIT_FAILED = True
        _OCR_ENGINE = None
    return _OCR_ENGINE


_NUM_PATTERN = re.compile(r"(?<![A-Za-z0-9])(\d{1,3}(?:[.,]\d{1,2})?)(?![A-Za-z0-9])")


def _parse_numbers_from_result(result) -> List[float]:
    nums: List[float] = []
    if not result:
        return nums
    for item in result:
        # item = [box, text, score]
        if len(item) < 3:
            continue
        text, score = str(item[1]).strip(), float(item[2])
        if score < 0.45:
            continue
        for m in _NUM_PATTERN.findall(text):
            val_str = m.replace(",", ".")
            try:
                v = float(val_str)
            except ValueError:
                continue
            # Typical aluminum/steel profile dimensions in mm: 0.3mm to 400mm
            if 0.3 <= v <= 400.0:
                nums.append(round(v, 2))
    return nums


def extract_dimensions(bgr_img: np.ndarray) -> List[float]:
    """
    Extract numeric dimension labels from a CAD drawing or phone photo of a drawing.
    Runs on both 0 deg and 90 deg CCW rotated image to capture vertical dimension numbers (like '37', '43', '56').
    """
    ocr = _get_ocr()
    if ocr is None or bgr_img is None or bgr_img.size == 0:
        return []

    # Keep OCR input compact (max 640px) for fast & low-RAM inference on cloud free tiers
    h, w = bgr_img.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif max(h, w) < 360:
        scale = 360.0 / max(h, w)
        img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        img = bgr_img

    found: List[float] = []
    try:
        res0, _ = ocr(img)
        found.extend(_parse_numbers_from_result(res0))
    except Exception:
        pass

    # Rotate 90 deg clockwise to read vertical text (bottom-to-top)
    try:
        rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        res90, _ = ocr(rot90)
        found.extend(_parse_numbers_from_result(res90))
    except Exception:
        pass

    return sorted(set(found))


def compute_dimension_match_score(
    query_dims: List[float],
    ref_dims: List[float],
    tolerance_rel: float = 0.03,
) -> Optional[float]:
    """
    Compare two sets of extracted dimension numbers.
    Returns None if either side has no dimensions; otherwise a score in [0, 1].
    """
    if not query_dims or not ref_dims:
        return None

    matched = 0
    for q in query_dims:
        for r in ref_dims:
            tol = max(0.25, r * tolerance_rel)
            if abs(q - r) <= tol:
                matched += 1
                break

    # Asymmetric recall/F1 favoring query matches against catalog dims
    recall_q = matched / float(len(query_dims))
    recall_r = matched / float(len(ref_dims))
    return float(0.65 * recall_q + 0.35 * recall_r)
