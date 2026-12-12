import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .config import DB_PATH


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS products (
            code TEXT PRIMARY KEY,
            name TEXT DEFAULT '',
            category TEXT DEFAULT '',
            thickness_mm REAL,
            weight_kg_m REAL,
            dimensions_json TEXT DEFAULT '[]',
            aspect_ratio REAL DEFAULT 1.0,
            ref_image_path TEXT NOT NULL,
            clean_mask_path TEXT NOT NULL,
            embeddings_blob BLOB,
            embedding_dim INTEGER DEFAULT 0,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query_image_path TEXT NOT NULL,
            clean_query_path TEXT,
            ocr_numbers_json TEXT DEFAULT '[]',
            thickness_input REAL,
            top_results_json TEXT DEFAULT '[]',
            chosen_code TEXT,
            verdict TEXT,
            latency_ms REAL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def upsert_product(
    code: str,
    ref_image_path: str,
    clean_mask_path: str,
    embeddings: np.ndarray,
    aspect_ratio: float,
    dimensions: List[float],
    name: str = "",
    category: str = "",
    thickness_mm: Optional[float] = None,
    weight_kg_m: Optional[float] = None,
    notes: str = "",
) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    emb_f32 = np.asarray(embeddings, dtype=np.float32)
    emb_dim = int(emb_f32.shape[-1]) if emb_f32.ndim >= 1 else 0
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO products (
            code, name, category, thickness_mm, weight_kg_m,
            dimensions_json, aspect_ratio, ref_image_path, clean_mask_path,
            embeddings_blob, embedding_dim, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(code) DO UPDATE SET
            name=excluded.name,
            category=excluded.category,
            thickness_mm=excluded.thickness_mm,
            weight_kg_m=excluded.weight_kg_m,
            dimensions_json=excluded.dimensions_json,
            aspect_ratio=excluded.aspect_ratio,
            ref_image_path=excluded.ref_image_path,
            clean_mask_path=excluded.clean_mask_path,
            embeddings_blob=excluded.embeddings_blob,
            embedding_dim=excluded.embedding_dim,
            notes=excluded.notes,
            updated_at=excluded.updated_at
        """,
        (
            code.strip(),
            name.strip(),
            category.strip(),
            thickness_mm,
            weight_kg_m,
            json.dumps(sorted(set(round(float(d), 2) for d in dimensions))),
            float(aspect_ratio),
            ref_image_path,
            clean_mask_path,
            emb_f32.tobytes(),
            emb_dim,
            notes.strip(),
            now,
            now,
        ),
    )
    conn.commit()
    conn.close()


def get_all_products(include_embeddings: bool = False) -> List[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    if include_embeddings:
        rows = cur.execute("SELECT * FROM products ORDER BY code ASC").fetchall()
    else:
        rows = cur.execute(
            """
            SELECT code, name, category, thickness_mm, weight_kg_m,
                   dimensions_json, aspect_ratio, ref_image_path, clean_mask_path,
                   notes, created_at, updated_at
            FROM products ORDER BY code ASC
            """
        ).fetchall()
    conn.close()
    result = []
    for r in rows:
        item = dict(r)
        item["dimensions"] = json.loads(item.pop("dimensions_json", "[]") or "[]")
        if include_embeddings and item.get("embeddings_blob"):
            dim = item.get("embedding_dim") or 0
            arr = np.frombuffer(item["embeddings_blob"], dtype=np.float32)
            if dim > 0 and arr.size % dim == 0:
                item["embeddings"] = arr.reshape(-1, dim)
            else:
                item["embeddings"] = None
            item.pop("embeddings_blob", None)
        result.append(item)
    return result


def get_product(code: str) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    row = cur.execute(
        """
        SELECT code, name, category, thickness_mm, weight_kg_m,
               dimensions_json, aspect_ratio, ref_image_path, clean_mask_path,
               notes, created_at, updated_at
        FROM products WHERE code = ?
        """,
        (code,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    item = dict(row)
    item["dimensions"] = json.loads(item.pop("dimensions_json", "[]") or "[]")
    return item


def delete_product(code: str) -> bool:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM products WHERE code = ?", (code,))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def log_scan(
    query_image_path: str,
    clean_query_path: str,
    ocr_numbers: List[float],
    thickness_input: Optional[float],
    top_results: List[Dict[str, Any]],
    latency_ms: float,
) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO scans (
            query_image_path, clean_query_path, ocr_numbers_json,
            thickness_input, top_results_json, latency_ms, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            query_image_path,
            clean_query_path,
            json.dumps(ocr_numbers),
            thickness_input,
            json.dumps(top_results, ensure_ascii=False),
            float(latency_ms),
            now,
        ),
    )
    scan_id = cur.lastrowid
    conn.commit()
    conn.close()
    return int(scan_id)


def save_feedback(scan_id: int, chosen_code: str, verdict: str) -> bool:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "UPDATE scans SET chosen_code = ?, verdict = ? WHERE id = ?",
        (chosen_code, verdict, scan_id),
    )
    updated = cur.rowcount > 0
    conn.commit()
    conn.close()
    return updated


def get_recent_scans(limit: int = 30) -> List[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        item = dict(r)
        item["ocr_numbers"] = json.loads(item.pop("ocr_numbers_json", "[]") or "[]")
        item["top_results"] = json.loads(item.pop("top_results_json", "[]") or "[]")
        out.append(item)
    return out
