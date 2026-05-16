"""
Shared utilities for all microservices.
Normalized filename logic + SQLite metadata registry.
"""

import os
import re
import logging
import sqlite3
from pathlib import Path
from typing import Optional

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
}

DB_PATH = os.getenv("METADATA_DB", "/data/output/metadata_registry.sqlite")


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(name)s] %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logger("registry")


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    ensure_parent_dir(path)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")  # ms
    return conn


def init_registry(db_path: Optional[str] = None) -> None:
    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS file_registry (
                base_name TEXT PRIMARY KEY,
                apartment_code TEXT,
                view_no TEXT,
                room_name TEXT,
                original_filename TEXT,
                normalized_filename TEXT,

                original_path TEXT,
                canny_path TEXT,
                semantic_path TEXT,

                canny_inv_path TEXT,
                canny_bin_path TEXT,
                semantic_clean_path TEXT,

                base_render_path TEXT,
                final_render_path TEXT,
                backup_path TEXT,

                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def normalize_filename(filename: str) -> str:
    """Strip Revit export prefixes, e.g. 'data - 3D вид - KV393_01_Спальня.png' -> 'KV393_01_Спальня.png'."""
    filename = Path(filename).name
    parts = re.split(r"-\s*", filename)
    return parts[-1].strip() if parts else filename


# ordered longest-first so canny_inv matches before canny, etc.
KIND_SUFFIXES = [
    "canny_inv",
    "canny_bin",
    "canny",
    "semseg_clean",
    "semseg",
    "base",
    "final",
    "backup",
]

KIND_TO_MASK_TYPE = {
    "canny": "canny",
    "canny_inv": "canny",
    "canny_bin": "canny",
    "semseg": "semseg",
    "semseg_clean": "semseg",
    "base": "render",
    "final": "render",
    "backup": "render",
}


def split_kind_suffix(stem: str) -> tuple[str, Optional[str]]:
    """Split off known kind suffix from file stem, e.g. '393_01_Спальня_canny_inv' -> ('393_01_Спальня', 'canny_inv')."""
    for suffix in KIND_SUFFIXES:
        marker = "_" + suffix
        if stem.endswith(marker):
            return stem[: -len(marker)], suffix
    return stem, None


def parse_filename_metadata(filename: str) -> dict:
    """Parse apartment/view/room metadata from a file name."""
    stem = Path(filename).stem
    base_stem, file_kind = split_kind_suffix(stem)
    mask_type = KIND_TO_MASK_TYPE.get(file_kind) if file_kind else None

    m = re.match(r"^(?:KV)?(\d+)_([^_]+)_(.+)$", base_stem, flags=re.IGNORECASE)
    if m:
        apartment_code, view_no, room_name = m.groups()
        return {
            "base_name": base_stem,
            "apartment_code": apartment_code,
            "view_no": view_no,
            "room_name": room_name,
            "file_kind": file_kind,
            "mask_type": mask_type,
            "raw_stem": stem,
        }

    # fallback: split by "_"
    parts = base_stem.split("_")
    apartment_code = parts[0] if len(parts) > 0 else None
    view_no = parts[1] if len(parts) > 1 else None
    room_name = "_".join(parts[2:]) if len(parts) > 2 else None
    if apartment_code and apartment_code.upper().startswith("KV"):
        apartment_code = apartment_code[2:]

    return {
        "base_name": base_stem,
        "apartment_code": apartment_code,
        "view_no": view_no,
        "room_name": room_name,
        "file_kind": file_kind,
        "mask_type": mask_type,
        "raw_stem": stem,
    }


def base_name_from_path(path: str | Path) -> str:
    """Return base name stripped of kind suffix, e.g. 'KV393_01_Спальня_canny_inv.png' -> 'KV393_01_Спальня'."""
    stem = Path(path).stem
    base_stem, _ = split_kind_suffix(stem)
    return base_stem


def make_artifact_name(base_name: str, suffix: str, ext: str = ".png") -> str:
    """Build artifact filename, e.g. make_artifact_name('KV393_01_Спальня', '_base') -> 'KV393_01_Спальня_base.png'."""
    ext = ext if ext.startswith(".") else f".{ext}"
    return f"{base_name}{suffix}{ext}"


def register_file(
    base_name: str,
    kind: str,
    path: str,
    db_path: Optional[str] = None,
    **meta,
) -> None:
    """Upsert a file path into the SQLite registry."""
    init_registry(db_path)

    allowed = {
        "original": "original_path",
        "canny": "canny_path",
        "semantic": "semantic_path",
        "canny_inv": "canny_inv_path",
        "canny_bin": "canny_bin_path",
        "semantic_clean": "semantic_clean_path",
        "base_render": "base_render_path",
        "final_render": "final_render_path",
        "backup": "backup_path",
    }

    if kind not in allowed:
        raise ValueError(f"Unsupported registry kind: {kind}")

    column = allowed[kind]

    payload = {
        "base_name": base_name,
        "apartment_code": meta.get("apartment_code"),
        "view_no": meta.get("view_no"),
        "room_name": meta.get("room_name"),
        "original_filename": meta.get("original_filename"),
        "normalized_filename": meta.get("normalized_filename"),
        column: path,
    }

    columns = ", ".join(payload.keys())
    placeholders = ", ".join([f":{k}" for k in payload.keys()])
    updates = ", ".join(
        [f"{k}=excluded.{k}" for k in payload.keys() if k != "base_name"]
        + ["updated_at=CURRENT_TIMESTAMP"]
    )

    with get_db_connection(db_path) as conn:
        conn.execute(
            f"""
            INSERT INTO file_registry ({columns})
            VALUES ({placeholders})
            ON CONFLICT(base_name) DO UPDATE SET {updates}
            """,
            payload,
        )
        conn.commit()


def list_registry_entries(db_path: Optional[str] = None) -> list[dict]:
    init_registry(db_path)
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM file_registry ORDER BY apartment_code, view_no, room_name"
        ).fetchall()
    return [dict(r) for r in rows]


def index_directory(directory: str) -> dict[str, Path]:
    """Return {base_name: Path} for all images in directory."""
    result: dict[str, Path] = {}
    dir_path = Path(directory)

    if not dir_path.exists():
        return result

    for f in dir_path.iterdir():
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            result[base_name_from_path(f)] = f

    return result


def match_views(
    dir_a: str,
    dir_b: str,
    dir_c: Optional[str] = None,
) -> list[dict]:
    """Match files across 2-3 directories by base_name."""
    idx_a = index_directory(dir_a)
    idx_b = index_directory(dir_b)
    idx_c = index_directory(dir_c) if dir_c else {}

    common = set(idx_a) & set(idx_b)
    if dir_c:
        common &= set(idx_c)

    matches = []
    for key in sorted(common):
        entry = {
            "base_name": key,
            "a": str(idx_a[key]),
            "b": str(idx_b[key]),
        }
        if dir_c:
            entry["c"] = str(idx_c[key])
        matches.append(entry)

    return matches


def scan_and_rebuild_registry(
    original_dir: str = "/data/original",
    canny_dir: str = "/data/canny",
    semantic_dir: str = "/data/semantic",
    canny_inv_dir: str = "/data/output/processed_masks/canny_inv",
    canny_bin_dir: str = "/data/output/processed_masks/canny",
    semantic_clean_dir: str = "/data/output/processed_masks/semantic",
    base_render_dir: str = "/data/output/base_render",
    final_render_dir: str = "/data/output/final_render",
    backup_dir: str = "/data/output/backups",
    db_path: Optional[str] = None,
) -> dict:
    """Rebuild the registry from scratch by scanning all directories."""
    init_registry(db_path)

    with get_db_connection(db_path) as conn:
        conn.execute("DELETE FROM file_registry")
        conn.commit()

    scanned = 0

    directory_map = [
        ("original", original_dir, normalize_filename),
        ("canny", canny_dir, normalize_filename),
        ("semantic", semantic_dir, normalize_filename),
        ("canny_inv", canny_inv_dir, None),
        ("canny_bin", canny_bin_dir, None),
        ("semantic_clean", semantic_clean_dir, None),
        ("base_render", base_render_dir, None),
        ("final_render", final_render_dir, None),
        ("backup", backup_dir, None),
    ]

    for kind, directory, normalizer in directory_map:
        dir_path = Path(directory)
        if not dir_path.exists():
            continue

        for f in dir_path.iterdir():
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            original_filename = f.name
            normalized_filename = normalizer(f.name) if normalizer else f.name

            if kind in {"original", "canny", "semantic"}:
                meta = parse_filename_metadata(normalized_filename)
                base_name = meta["base_name"]
            else:
                base_name = base_name_from_path(f)
                meta = parse_filename_metadata(base_name)

            register_file(
                base_name=base_name,
                kind=kind,
                path=str(f),
                db_path=db_path,
                apartment_code=meta.get("apartment_code"),
                view_no=meta.get("view_no"),
                room_name=meta.get("room_name"),
                original_filename=original_filename,
                normalized_filename=normalized_filename,
            )
            scanned += 1

    logger.info("Registry rebuild complete. Scanned files: %s", scanned)
    return {
        "db_path": db_path or DB_PATH,
        "scanned_files": scanned,
        "entries": len(list_registry_entries(db_path)),
    }