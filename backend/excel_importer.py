import io
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import openpyxl

from .emf_parser import render_emf_bytes
from .matcher import ProfileMatcher


def _extract_row_images_from_xlsx(xlsx_bytes: bytes) -> Dict[int, Tuple[str, bytes]]:
    """
    Map 1-based Excel row number -> (filename, raw_image_bytes) by parsing xl/drawings/*.xml.
    Works for EMF, PNG, JPEG images anchored in Excel cells.
    """
    row_to_img: Dict[int, Tuple[str, bytes]] = {}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as z:
        names = set(z.namelist())
        drawing_files = [n for n in names if n.startswith("xl/drawings/drawing") and n.endswith(".xml")]
        for dr_path in drawing_files:
            rels_path = dr_path.replace("xl/drawings/", "xl/drawings/_rels/") + ".rels"
            if rels_path not in names:
                continue
            rels: Dict[str, str] = {}
            for rel in ET.fromstring(z.read(rels_path)):
                rels[rel.attrib.get("Id", "")] = rel.attrib.get("Target", "")

            root = ET.fromstring(z.read(dr_path))
            for anchor in root:
                fr = anchor.find(".//{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}from")
                blip = anchor.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
                if fr is None or blip is None:
                    continue
                row_el = fr.find("{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}row")
                if row_el is None or row_el.text is None:
                    continue
                excel_row = int(row_el.text) + 1  # 1-based row index
                rid = blip.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
                target = rels.get(rid or "", "")
                if not target:
                    continue
                media_path = "xl/" + target.lstrip("../")
                if media_path in names:
                    row_to_img[excel_row] = (Path(media_path).name, z.read(media_path))
    return row_to_img


def _parse_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return round(float(str(val).replace(",", ".").strip()), 4)
    except Exception:
        return None


def import_excel_bytes(
    xlsx_bytes: bytes,
    matcher_instance: ProfileMatcher,
    run_ocr: bool = True,
) -> Dict[str, Any]:
    """
    Import products and their embedded cross-section drawings (EMF/PNG/JPG) from an Excel workbook.
    Automatically detects header row containing 'Mã hàng' / 'Code'.
    """
    row_to_img = _extract_row_images_from_xlsx(xlsx_bytes)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=True)

    imported: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for ws in wb.worksheets:
        # Find header row
        header_row = None
        col_map: Dict[str, int] = {}
        for r_idx in range(1, min(15, ws.max_row + 1)):
            row_vals = [str(ws.cell(r_idx, c).value or "").strip().lower() for c in range(1, ws.max_column + 1)]
            for c_idx, txt in enumerate(row_vals, start=1):
                if "mã hàng" in txt or txt == "code" or "mã sp" in txt:
                    col_map["code"] = c_idx
                elif "chiều" in txt and ("dầy" in txt or "dày" in txt):
                    col_map["thickness"] = c_idx
                elif "trọng" in txt or "kg/m" in txt:
                    col_map["weight"] = c_idx
                elif "tên" in txt or "danh mục" in txt:
                    col_map["name"] = c_idx
            if "code" in col_map:
                header_row = r_idx
                break

        if header_row is None:
            continue

        for r_idx in range(header_row + 1, ws.max_row + 1):
            raw_code = ws.cell(r_idx, col_map["code"]).value
            if raw_code is None:
                continue
            code = str(raw_code).strip()
            if not code or len(code) > 40 or "nhu cầu" in code.lower() or "dữ liệu" in code.lower():
                continue

            img_entry = row_to_img.get(r_idx)
            if img_entry is None:
                skipped.append({"row": r_idx, "code": code, "reason": "Không tìm thấy ảnh mặt cắt ở dòng này"})
                continue

            img_name, img_bytes = img_entry
            if img_name.lower().endswith(".emf"):
                full_bgr, clean_bgr = render_emf_bytes(img_bytes)
            else:
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                full_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                clean_bgr = None

            if full_bgr is None or full_bgr.size == 0:
                skipped.append({"row": r_idx, "code": code, "reason": f"Không đọc được ảnh {img_name}"})
                continue

            thickness = _parse_float(ws.cell(r_idx, col_map["thickness"]).value) if "thickness" in col_map else None
            weight = _parse_float(ws.cell(r_idx, col_map["weight"]).value) if "weight" in col_map else None
            name = str(ws.cell(r_idx, col_map["name"]).value or "").strip() if "name" in col_map else ""

            res = matcher_instance.index_product_from_bgr(
                code=code,
                full_bgr=full_bgr,
                clean_bgr=clean_bgr,
                name=name,
                thickness_mm=thickness,
                weight_kg_m=weight,
                run_ocr=run_ocr,
            )
            imported.append(res)

    return {
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "imported": imported,
        "skipped": skipped,
    }
