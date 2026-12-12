import struct
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _is_dark_neutral_bgr(bgr: Tuple[int, int, int]) -> bool:
    """Return True if color is dark/neutral (typical CAD profile line), False for bright cyan/green/red dimensions."""
    b, g, r = bgr
    mx = max(r, g, b)
    mn = min(r, g, b)
    sat = (mx - mn) / float(mx) if mx > 0 else 0.0
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    return brightness < 140 and sat < 0.45


def render_emf_bytes(
    data: bytes,
    max_dim: int = 900,
    padding: int = 36,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Pure-Python EMF vector renderer.
    Returns:
      - full_bgr: Full rendered CAD image (BGR, white background)
      - clean_profile_bgr: Rendered dark-neutral profile strokes only (or None if not color-separated)
    """
    objects: Dict[int, Tuple[str, Tuple[int, int, int], int]] = {}
    cur_pen_bgr = (30, 30, 30)
    cur_pen_style = 0  # 5 = PS_NULL
    cur_brush_bgr = (255, 255, 255)
    cur_brush_style = 1  # 1 = BS_NULL
    cur_pt = (0, 0)

    # List of primitives: (kind, points_array, bgr, is_dark_neutral)
    primitives: List[Tuple[str, np.ndarray, Tuple[int, int, int], bool]] = []

    pos = 0
    n = len(data)
    while pos + 8 <= n:
        rtype, rsize = struct.unpack_from("<II", data, pos)
        if rsize < 8 or pos + rsize > n:
            break

        if rtype == 38 and rsize >= 28:  # EMR_CREATEPEN
            ih = struct.unpack_from("<I", data, pos + 8)[0]
            style = struct.unpack_from("<I", data, pos + 12)[0]
            color = struct.unpack_from("<I", data, pos + 24)[0]
            r, g, b = color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF
            objects[ih] = ("pen", (b, g, r), style)

        elif rtype == 95 and rsize >= 40:  # EMR_EXTCREATEPEN
            ih = struct.unpack_from("<I", data, pos + 8)[0]
            style = struct.unpack_from("<I", data, pos + 24)[0] & 0xF
            color = struct.unpack_from("<I", data, pos + 36)[0]
            r, g, b = color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF
            objects[ih] = ("pen", (b, g, r), style)

        elif rtype == 39 and rsize >= 20:  # EMR_CREATEBRUSHINDIRECT
            ih = struct.unpack_from("<I", data, pos + 8)[0]
            style = struct.unpack_from("<I", data, pos + 12)[0]
            color = struct.unpack_from("<I", data, pos + 16)[0]
            r, g, b = color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF
            objects[ih] = ("brush", (b, g, r), style)

        elif rtype == 37 and rsize >= 12:  # EMR_SELECTOBJECT
            ih = struct.unpack_from("<I", data, pos + 8)[0]
            if ih >= 0x80000000:  # Stock object
                stock = ih & 0xFF
                if stock == 5:  # NULL_BRUSH
                    cur_brush_style = 1
                elif stock == 0:  # WHITE_BRUSH
                    cur_brush_bgr, cur_brush_style = (255, 255, 255), 0
                elif stock == 4:  # BLACK_BRUSH
                    cur_brush_bgr, cur_brush_style = (0, 0, 0), 0
                elif stock == 7:  # BLACK_PEN
                    cur_pen_bgr, cur_pen_style = (0, 0, 0), 0
                elif stock == 8:  # NULL_PEN
                    cur_pen_style = 5
            elif ih in objects:
                kind, bgr, style = objects[ih]
                if kind == "pen":
                    cur_pen_bgr, cur_pen_style = bgr, style
                elif kind == "brush":
                    cur_brush_bgr, cur_brush_style = bgr, style

        elif rtype == 40 and rsize >= 12:  # EMR_DELETEOBJECT
            ih = struct.unpack_from("<I", data, pos + 8)[0]
            objects.pop(ih, None)

        elif rtype == 27 and rsize >= 16:  # EMR_MOVETOEX
            x, y = struct.unpack_from("<ii", data, pos + 8)
            cur_pt = (x, y)

        elif rtype == 54 and rsize >= 16:  # EMR_LINETO
            x, y = struct.unpack_from("<ii", data, pos + 8)
            if cur_pen_style != 5:
                pts = np.array([cur_pt, (x, y)], dtype=np.float32)
                primitives.append(("line", pts, cur_pen_bgr, _is_dark_neutral_bgr(cur_pen_bgr)))
            cur_pt = (x, y)

        elif rtype in (86, 87) and rsize >= 28:  # EMR_POLYGON16 / EMR_POLYLINE16
            cpts = struct.unpack_from("<I", data, pos + 24)[0]
            if cpts > 0 and pos + 28 + cpts * 4 <= pos + rsize:
                pts = np.frombuffer(data, dtype="<i2", count=cpts * 2, offset=pos + 28).reshape(-1, 2).astype(np.float32)
                if rtype == 86:
                    if cur_brush_style != 1:
                        primitives.append(("poly_fill", pts, cur_brush_bgr, False))
                    if cur_pen_style != 5:
                        primitives.append(("poly_stroke", pts, cur_pen_bgr, _is_dark_neutral_bgr(cur_pen_bgr)))
                else:
                    if cur_pen_style != 5:
                        primitives.append(("line", pts, cur_pen_bgr, _is_dark_neutral_bgr(cur_pen_bgr)))

        elif rtype in (3, 4) and rsize >= 28:  # EMR_POLYGON / EMR_POLYLINE
            cpts = struct.unpack_from("<I", data, pos + 24)[0]
            if cpts > 0 and pos + 28 + cpts * 8 <= pos + rsize:
                pts = np.frombuffer(data, dtype="<i4", count=cpts * 2, offset=pos + 28).reshape(-1, 2).astype(np.float32)
                if rtype == 3:
                    if cur_brush_style != 1:
                        primitives.append(("poly_fill", pts, cur_brush_bgr, False))
                    if cur_pen_style != 5:
                        primitives.append(("poly_stroke", pts, cur_pen_bgr, _is_dark_neutral_bgr(cur_pen_bgr)))
                else:
                    if cur_pen_style != 5:
                        primitives.append(("line", pts, cur_pen_bgr, _is_dark_neutral_bgr(cur_pen_bgr)))

        elif rtype in (90, 91) and rsize >= 32:  # EMR_POLYPOLYLINE16 / EMR_POLYPOLYGON16
            n_polys, cpts = struct.unpack_from("<II", data, pos + 24)
            counts_end = pos + 32 + n_polys * 4
            if counts_end + cpts * 4 <= pos + rsize:
                counts = struct.unpack_from(f"<{n_polys}I", data, pos + 32)
                all_pts = np.frombuffer(data, dtype="<i2", count=cpts * 2, offset=counts_end).reshape(-1, 2).astype(np.float32)
                idx = 0
                for cnt in counts:
                    sub = all_pts[idx : idx + cnt]
                    idx += cnt
                    if len(sub) < 2:
                        continue
                    if rtype == 91:
                        if cur_brush_style != 1:
                            primitives.append(("poly_fill", sub, cur_brush_bgr, False))
                        if cur_pen_style != 5:
                            primitives.append(("poly_stroke", sub, cur_pen_bgr, _is_dark_neutral_bgr(cur_pen_bgr)))
                    else:
                        if cur_pen_style != 5:
                            primitives.append(("line", sub, cur_pen_bgr, _is_dark_neutral_bgr(cur_pen_bgr)))

        pos += rsize
        if rtype == 14:  # EMR_EOF
            break

    if not primitives:
        blank = np.full((400, 400, 3), 255, dtype=np.uint8)
        return blank, None

    all_coords = np.vstack([p[1] for p in primitives])
    min_x, min_y = float(all_coords[:, 0].min()), float(all_coords[:, 1].min())
    max_x, max_y = float(all_coords[:, 0].max()), float(all_coords[:, 1].max())
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)

    usable = max_dim - 2 * padding
    scale = usable / max(span_x, span_y)
    w = int(round(span_x * scale)) + 2 * padding
    h = int(round(span_y * scale)) + 2 * padding

    full_img = np.full((h, w, 3), 255, dtype=np.uint8)
    dark_primitives = [p for p in primitives if p[3]]
    colored_primitives = [p for p in primitives if not p[3]]
    has_color_layers = len(dark_primitives) > 10 and len(colored_primitives) > 5
    clean_img = np.full((h, w, 3), 255, dtype=np.uint8) if has_color_layers else None

    def to_canvas(pts: np.ndarray) -> np.ndarray:
        mapped = np.empty_like(pts, dtype=np.int32)
        mapped[:, 0] = np.round((pts[:, 0] - min_x) * scale + padding).astype(np.int32)
        mapped[:, 1] = np.round((pts[:, 1] - min_y) * scale + padding).astype(np.int32)
        return mapped

    stroke_w = max(2, int(round(max_dim / 360.0)))

    for kind, pts, bgr, is_dark in primitives:
        cpts = to_canvas(pts)
        if kind == "poly_fill":
            cv2.fillPoly(full_img, [cpts], color=bgr, lineType=cv2.LINE_AA)
        elif kind == "poly_stroke":
            cv2.polylines(full_img, [cpts], isClosed=True, color=bgr, thickness=stroke_w, lineType=cv2.LINE_AA)
            if clean_img is not None and is_dark:
                cv2.polylines(clean_img, [cpts], isClosed=True, color=(0, 0, 0), thickness=stroke_w + 1, lineType=cv2.LINE_AA)
        elif kind == "line":
            cv2.polylines(full_img, [cpts], isClosed=False, color=bgr, thickness=stroke_w, lineType=cv2.LINE_AA)
            if clean_img is not None and is_dark:
                cv2.polylines(clean_img, [cpts], isClosed=False, color=(0, 0, 0), thickness=stroke_w + 1, lineType=cv2.LINE_AA)

    return full_img, clean_img
