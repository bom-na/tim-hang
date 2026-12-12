import os
import re
import shutil
import subprocess
import tempfile
from typing import List, Optional

import cv2
import numpy as np

_OCR_ENGINE = None
_OCR_INIT_FAILED = False
_USE_TESSERACT = os.getenv("OCR_BACKEND", "auto").lower()
_NUM_PATTERN = re.compile(r"(?<![A-Za-z0-9])(\d{1,3}(?:[.,]\d{1,2})?)(?![A-Za-z0-9])")


def _get_rapidocr():
    global _OCR_ENGINE, _OCR_INIT_FAILED
    if _USE_TESSERACT == "tesseract":
        return None
    if _OCR_ENGINE is not None or _OCR_INIT_FAILED:
        return _OCR_ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, use_cls=False)
    except Exception:
        _OCR_INIT_FAILED = True
        _OCR_ENGINE = None
    return _OCR_ENGINE


def _extract_valid_numbers(text: str) -> List[float]:
    nums: List[float] = []
    for m in _NUM_PATTERN.findall(text):
        try:
            v = float(m.replace(",", "."))
        except ValueError:
            continue
        if 0.3 <= v <= 400.0:
            nums.append(round(v, 2))
    return nums


def _parse_numbers_from_rapidocr(result) -> List[float]:
    nums: List[float] = []
    if not result:
        return nums
    for item in result:
        if len(item) < 3:
            continue
        text, score = str(item[1]).strip(), float(item[2])
        if score < 0.45:
            continue
        nums.extend(_extract_valid_numbers(text))
    return nums


def _run_tesseract_numbers(bgr_img: np.ndarray) -> List[float]:
    """Ultra-low-RAM OCR via tesseract CLI subprocess (0MB persistent RAM)."""
    if not shutil.which("tesseract"):
        return []
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    # Increase contrast for crisp digits
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        cv2.imwrite(tmp.name, bw)
        try:
            out = subprocess.check_output(
                [
                    "tesseract",
                    tmp.name,
                    "stdout",
                    "--psm",
                    "11",
                    "-c",
                    "tessedit_char_whitelist=0123456789.",
                ],
                stderr=subprocess.DEVNULL,
                timeout=4,
            ).decode("utf-8", errors="ignore")
            return _extract_valid_numbers(out)
        except Exception:
            return []


def extract_dimensions(bgr_img: np.ndarray) -> List[float]:
    """
    Extract numeric dimension labels from a CAD drawing or phone photo of a drawing.
    Uses RapidOCR when available on GPU/high-RAM servers, or zero-idle-RAM Tesseract CLI on 512MB cloud tiers.
    """
    if bgr_img is None or bgr_img.size == 0:
        return []

    h, w = bgr_img.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif max(h, w) < 360:
        scale = 360.0 / max(h, w)
        img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        img = bgr_img

    rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    found: List[float] = []

    rapid = _get_rapidocr()
    if rapid is not None:
        try:
            res0, _ = rapid(img)
            found.extend(_parse_numbers_from_rapidocr(res0))
        except Exception:
            pass
        try:
            res90, _ = rapid(rot90)
            found.extend(_parse_numbers_from_rapidocr(res90))
        except Exception:
            pass
    else:
        found.extend(_run_tesseract_numbers(img))
        found.extend(_run_tesseract_numbers(rot90))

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

    recall_q = matched / float(len(query_dims))
    recall_r = matched / float(len(ref_dims))
    return float(0.65 * recall_q + 0.35 * recall_r)
