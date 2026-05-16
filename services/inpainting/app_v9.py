# FastAPI service for SDXL inpainting v9

import os
import sys
import time
import csv
import re
import shutil
import random
from io import BytesIO
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import login
from pydantic import BaseModel
from PIL import Image
import numpy as np

sys.path.insert(0, "/app/shared")
from utils import (  # type: ignore
    setup_logger, index_directory, base_name_from_path, make_artifact_name,
    parse_filename_metadata, register_file, init_registry,
    scan_and_rebuild_registry, DB_PATH,
)
from quality import (  # type: ignore
    assess_render, assess_final, validate_ref_image,
    RefValidationError, REF_REQUIREMENTS,
)

from inpaint_core_v9 import (
    V9Config, load_pipeline, process_view, build_class_index_map,
)

logger = setup_logger("inpainting_v9")
app = FastAPI(title="SDXL Inpainting v9", version="9.0.0")

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
if HF_TOKEN:
    try:
        login(token=HF_TOKEN); logger.info("HF login OK")
    except Exception as e:
        logger.error(f"HF login failed: {e}")

OUTPUT_ROOT  = os.getenv("OUTPUT_ROOT",   "/data/output")
ORIGINAL_DIR = os.getenv("ORIGINAL_DIR",  "/data/original")
SEMANTIC_IN  = os.getenv("SEMANTIC_IN",   "/data/output/processed_masks/semantic")
BASE_RENDER  = os.getenv("BASE_RENDER",   "/data/output/base_render")
FINAL_OUT    = os.getenv("FINAL_OUT",     "/data/output/final_render")
BACKUP_DIR   = os.getenv("BACKUP_DIR",    "/data/output/backups")
CSV_PATH     = os.getenv("CSV_PATH",      "/data/color_coding_semantic_segmentation_classes.csv")
REFS_DIR     = os.getenv("REFS_DIR",      "/data/refs")
UI_DIR       = os.getenv("UI_DIR",        "/app/ui")
PROMPT_OVERRIDES_PATH = os.getenv("PROMPT_OVERRIDES_PATH", "/data/prompt_overrides.csv")

ALLOWED_REF_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
UI_CLASS_MIN_AREA = float(os.getenv("UI_CLASS_MIN_AREA", "0.005"))

for _p in [OUTPUT_ROOT, FINAL_OUT, BACKUP_DIR, BASE_RENDER, SEMANTIC_IN, REFS_DIR]:
    Path(_p).mkdir(parents=True, exist_ok=True)
init_registry(DB_PATH)

_cfg = V9Config(
    use_sequential_offload=os.getenv("USE_SEQUENTIAL_OFFLOAD", "false").lower() == "true",
    use_cpu_offload=os.getenv("USE_CPU_OFFLOAD", "true").lower() == "true",
    seed=int(os.getenv("SEED", "42")),
    inpaint_strength=float(os.getenv("INPAINT_STRENGTH", "0.99")),
    guidance_scale=float(os.getenv("GUIDANCE_SCALE", "7.5")),
    num_inference_steps=int(os.getenv("NUM_STEPS", "35")),
    ip_adapter_scale=float(os.getenv("IP_ADAPTER_SCALE", "0.85")),
    color_tolerance_l1=int(os.getenv("COLOR_TOLERANCE_L1", "30")),
    bbox_crop_padding=float(os.getenv("BBOX_CROP_PADDING", "0.25")),
    crop_target_size=int(os.getenv("CROP_TARGET_SIZE", "1024")),
    composite_feather_px=int(os.getenv("COMPOSITE_FEATHER_PX", "5")),
    mask_dilate_px=int(os.getenv("MASK_DILATE_PX", "3")),
)

_pipeline = None
def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = load_pipeline(_cfg, hf_token=HF_TOKEN)
    return _pipeline


def _load_prompt_overrides(path: str) -> dict:
    if not Path(path).exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cn = (row.get("class_name") or "").strip()
            pt = (row.get("prompt_tag") or "").strip()
            if cn:
                out[cn] = pt
    return out

def load_color_table(csv_path: str) -> list:
    overrides = _load_prompt_overrides(PROMPT_OVERRIDES_PATH)
    table = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        rgb_col = next(
            c for c in rd.fieldnames
            if "color_code" in c.lower().replace(" ", "") and "(r,g,b)" in c.lower().replace(" ", "")
        )
        for row in rd:
            try:
                idx = int(row["Idx"])
            except (KeyError, ValueError):
                continue
            m = re.search(r"\((\d+)\D+(\d+)\D+(\d+)\)", row[rgb_col])
            if not m:
                continue
            names = [s.strip() for s in row["Name"].split(";") if s.strip()]
            primary = names[0]
            table.append({
                "idx": idx,
                "class_name": primary,
                "aliases": names[1:],
                "color": (int(m.group(1)), int(m.group(2)), int(m.group(3))),
                "is_stuff": (row.get("Stuff", "0").strip() == "1"),
                "prompt_tag": overrides.get(primary) or f"photorealistic {primary}, realistic material, detailed texture, high quality",
                "ref_image": None,
            })
    logger.info(f"Loaded {len(table)} classes from CSV")
    return table


def apartment_ref_dir(apt: str) -> Path:
    p = Path(REFS_DIR) / apt; p.mkdir(parents=True, exist_ok=True); return p

def find_apartment_ref(apt: str, class_name: str) -> Optional[Path]:
    folder = apartment_ref_dir(apt)
    for ext in ALLOWED_REF_EXTS:
        cand = folder / f"{class_name}{ext}"
        if cand.exists():
            return cand
    return None


def list_all_views() -> list:
    """
    Возвращает все валидные view'хи (base_render + semantic_clean).
    Фильтрует служебные файлы вида KV432_ColSegm_*, у которых view_no
    не является числом — они попадают в base_render по ошибке.
    """
    base_idx = {base_name_from_path(p): p for p in index_directory(BASE_RENDER).values()}
    seg_idx  = {base_name_from_path(p): p for p in index_directory(SEMANTIC_IN).values()}
    out = []
    for bn in sorted(set(base_idx) & set(seg_idx)):
        meta = parse_filename_metadata(f"{bn}.png")
        apt = meta.get("apartment_code")
        view_no = meta.get("view_no")
        if not apt:
            continue
        if not (view_no and str(view_no).isdigit()):
            logger.debug(f"skip non-view file: {bn} (view_no={view_no!r})")
            continue
        fp = Path(FINAL_OUT) / make_artifact_name(bn, "_final")
        out.append({
            "base_name": bn, "apartment_code": apt,
            "view_no": view_no, "room_name": meta.get("room_name"),
            "base_render": str(base_idx[bn]), "semantic": str(seg_idx[bn]),
            "final_render": str(fp) if fp.exists() else None,
        })
    return out

def group_views_by_apartment(views: list) -> dict:
    grouped: dict = {}
    for v in views:
        grouped.setdefault(v["apartment_code"], []).append(v)
    return grouped

def backup_existing_final(base_name: str) -> Optional[str]:
    src = Path(FINAL_OUT) / make_artifact_name(base_name, "_final")
    if not src.exists():
        return None
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst = Path(BACKUP_DIR) / f"{base_name}_final_{ts}.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst)


def _detect_classes_in_apartment(apt_views, color_table, min_area=UI_CLASS_MIN_AREA):
    presence = {}
    palette_colors = np.array([e["color"] for e in color_table], dtype=np.int32)
    for v in apt_views:
        try:
            seg_arr = np.array(Image.open(v["semantic"]).convert("RGB"))
        except Exception as e:
            logger.warning(f"read fail {v['semantic']}: {e}")
            continue
        if seg_arr.ndim != 3 or seg_arr.shape[2] < 3:
            continue
        h, w, _ = seg_arr.shape
        idx_map = build_class_index_map(seg_arr, palette_colors, _cfg.color_tolerance_l1)
        valid = idx_map[idx_map >= 0]
        counts = np.bincount(valid, minlength=len(color_table))
        for i, entry in enumerate(color_table):
            area = float(counts[i]) / (h * w)
            if area < min_area:
                continue
            cn = entry["class_name"]
            slot = presence.setdefault(cn, {
                "class_name": cn, "aliases": entry.get("aliases", []),
                "idx": entry.get("idx"), "color": list(entry["color"]),
                "is_stuff": entry.get("is_stuff", False),
                "prompt_tag": entry["prompt_tag"],
                "area_max": 0.0, "present_in_views": [],
            })
            slot["area_max"] = max(slot["area_max"], area)
            slot["present_in_views"].append(v["base_name"])
    return sorted(presence.values(), key=lambda x: (not x["is_stuff"], -x["area_max"]))


class ApplyResult(BaseModel):
    apartment_code: str
    processed: int
    final_paths: list
    backups: list
    per_view_results: dict
    classes_used: list
    errors: list
    elapsed_sec: float

class ApartmentSummary(BaseModel):
    apartment_code: str
    view_count: int
    rooms: list
    base_names: list

class ClassInfo(BaseModel):
    class_name: str
    aliases: list = []
    idx: Optional[int] = None
    color: list
    is_stuff: bool = False
    prompt_tag: str
    area_max: float
    present_in_views: list
    has_ref: bool
    ref_url: Optional[str] = None
    ref_source: Optional[str] = None

class ExperimentRequest(BaseModel):
    base_name: str
    label: str = "exp"
    only_class: Optional[str] = None
    overrides: dict = {}


if Path(UI_DIR).exists():
    app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")


@app.get("/")
def root():
    return RedirectResponse(url="/ui/")


@app.get("/api/health")
@app.get("/health")
def health():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3 if device == "cuda" else 0
    return {
        "status": "ok", "service": "inpainting", "version": "9.0.0",
        "device": device, "vram_gb": round(vram, 1),
        "model": _cfg.model_id,
        "ip_adapter_scale": _cfg.ip_adapter_scale,
        "inpaint_strength": _cfg.inpaint_strength,
        "guidance_scale": _cfg.guidance_scale,
        "num_steps": _cfg.num_inference_steps,
        "color_tolerance_l1": _cfg.color_tolerance_l1,
        "bbox_crop_padding": _cfg.bbox_crop_padding,
        "crop_target_size": _cfg.crop_target_size,
    }


@app.get("/api/apartments")
def api_list_apartments():
    grouped = group_views_by_apartment(list_all_views())
    return [
        ApartmentSummary(
            apartment_code=apt, view_count=len(vs),
            rooms=sorted({v.get("room_name") or "" for v in vs}),
            base_names=sorted(v["base_name"] for v in vs),
        ).dict()
        for apt, vs in sorted(grouped.items(), key=lambda kv: -len(kv[1]))
    ]


@app.get("/api/apartments/featured")
def api_featured_apartment():
    grouped = group_views_by_apartment(list_all_views())
    if not grouped:
        raise HTTPException(404, "no apartments")
    max_count = max(len(v) for v in grouped.values())
    candidates = [a for a, v in grouped.items() if len(v) == max_count]
    return {"apartment_code": random.choice(candidates), "view_count": max_count}


@app.get("/api/apartments/{apt}/views")
def api_apartment_views(apt: str):
    grouped = group_views_by_apartment(list_all_views())
    if apt not in grouped:
        raise HTTPException(404, f"apartment '{apt}' not found")
    views = []
    for v in sorted(grouped[apt], key=lambda x: (x.get("view_no") or "", x["base_name"])):
        fp = Path(FINAL_OUT) / make_artifact_name(v["base_name"], "_final")
        views.append({
            "base_name": v["base_name"],
            "apartment_code": v["apartment_code"],
            "view_no": v.get("view_no"),
            "room_name": v.get("room_name"),
            "base_render_url":  f"/api/files/base_render/{v['base_name']}",
            "semantic_url":     f"/api/files/semantic/{v['base_name']}",
            "final_render_url": f"/api/files/final_render/{v['base_name']}" if fp.exists() else None,
        })
    return {"apartment_code": apt, "view_count": len(views), "views": views}


@app.get("/api/apartments/{apt}/classes")
def api_apartment_classes(apt: str):
    grouped = group_views_by_apartment(list_all_views())
    if apt not in grouped:
        raise HTTPException(404, f"apartment '{apt}' not found")
    if not Path(CSV_PATH).exists():
        raise HTTPException(404, f"CSV not found: {CSV_PATH}")
    color_table = load_color_table(CSV_PATH)
    detected = _detect_classes_in_apartment(grouped[apt], color_table)
    out = []
    for c in detected:
        apt_ref = find_apartment_ref(apt, c["class_name"])
        out.append(ClassInfo(
            class_name=c["class_name"], aliases=c.get("aliases", []),
            idx=c.get("idx"), color=c["color"],
            is_stuff=c.get("is_stuff", False), prompt_tag=c["prompt_tag"],
            area_max=c["area_max"],
            present_in_views=sorted(set(c["present_in_views"])),
            has_ref=apt_ref is not None,
            ref_url=f"/api/files/ref/{apt}/{c['class_name']}" if apt_ref else None,
            ref_source="apartment" if apt_ref else None,
        ).dict())
    return {"apartment_code": apt, "classes": out}


def _resolve_view_file(kind: str, base_name: str) -> Path:
    bn = base_name_from_path(base_name)
    mapping = {
        "base_render":  Path(BASE_RENDER) / make_artifact_name(bn, "_base"),
        "final_render": Path(FINAL_OUT)   / make_artifact_name(bn, "_final"),
        "semantic":     Path(SEMANTIC_IN) / make_artifact_name(bn, "_semseg_clean"),
    }
    if kind not in mapping:
        raise HTTPException(400, f"Unknown kind: {kind}")
    p = mapping[kind]
    if not p.exists():
        raise HTTPException(404, f"File not found: {p}")
    return p


@app.get("/api/files/{kind}/{base_name}")
def api_get_file(kind: str, base_name: str):
    if kind == "ref":
        raise HTTPException(400, "use /api/files/ref/{apt}/{class}")
    return FileResponse(str(_resolve_view_file(kind, base_name)))


@app.get("/api/files/ref/{apt}/{class_name}")
def api_get_ref_file(apt: str, class_name: str):
    apt_ref = find_apartment_ref(apt, class_name)
    if not apt_ref:
        raise HTTPException(404, f"ref {apt}/{class_name} not found")
    return FileResponse(str(apt_ref))


@app.get("/api/ref-requirements")
@app.get("/api/ref/requirements")
def api_ref_requirements():
    return REF_REQUIREMENTS


@app.get("/api/apartments/{apt}/metrics")
def api_apartment_metrics(apt: str):
    grouped = group_views_by_apartment(list_all_views())
    if apt not in grouped:
        raise HTTPException(404, f"apartment '{apt}' not found")
    rows = []
    for v in sorted(grouped[apt], key=lambda x: (x.get("view_no") or "", x["base_name"])):
        bm, fm = None, None
        try:
            bm = assess_render(v["base_render"], None)
        except Exception:
            pass
        if v.get("final_render"):
            try:
                fm = assess_final(v["final_render"], v["base_render"])
            except Exception:
                pass
        rows.append({
            "base_name": v["base_name"], "apartment_code": v["apartment_code"],
            "view_no": v.get("view_no"), "room_name": v.get("room_name"),
            "base_metrics": bm, "final_metrics": fm,
        })
    def avg(items, key):
        nums = [it[key] for it in items if it and it.get(key) is not None]
        return round(sum(nums) / len(nums), 2) if nums else None
    bv = [r["base_metrics"]  for r in rows if r["base_metrics"]]
    fv = [r["final_metrics"] for r in rows if r["final_metrics"]]
    return {
        "apartment_code": apt, "view_count": len(rows), "rows": rows,
        "summary": {
            "base":  {"count": len(bv), "sharpness_avg": avg(bv, "sharpness"),
                      "brightness_avg": avg(bv, "brightness")},
            "final": {"count": len(fv), "sharpness_avg": avg(fv, "sharpness"),
                      "ssim_vs_base_avg": avg(fv, "ssim_vs_base")},
        },
    }


@app.post("/api/apartments/{apt}/refs/{class_name}")
async def upload_ref(apt: str, class_name: str, file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_REF_EXTS:
        raise HTTPException(400, f"bad ext {ext}")
    content = await file.read()
    try:
        ref_meta = validate_ref_image(content)
    except RefValidationError as e:
        raise HTTPException(400, str(e))
    folder = apartment_ref_dir(apt)
    for e in ALLOWED_REF_EXTS:
        old = folder / f"{class_name}{e}"
        if old.exists():
            old.unlink()
    dst = folder / f"{class_name}.png"
    dst.write_bytes(content)
    if not isinstance(ref_meta, dict) or not ref_meta:
        try:
            with Image.open(BytesIO(content)) as _img:
                ref_meta = {
                    "width": _img.width, "height": _img.height,
                    "format": (_img.format or ext.lstrip(".")).upper(),
                    "size_kb": round(len(content) / 1024, 1),
                }
        except Exception:
            ref_meta = {"width": 0, "height": 0, "format": ext.lstrip("."),
                        "size_kb": round(len(content) / 1024, 1)}
    return {
        "apartment_code": apt, "class_name": class_name,
        "saved_to": str(dst),
        "ref_url": f"/api/files/ref/{apt}/{class_name}",
        "validation": ref_meta,
    }


@app.delete("/api/apartments/{apt}/refs/{class_name}")
def delete_ref(apt: str, class_name: str):
    folder = apartment_ref_dir(apt)
    deleted = []
    for e in ALLOWED_REF_EXTS:
        cand = folder / f"{class_name}{e}"
        if cand.exists():
            cand.unlink()
            deleted.append(str(cand))
    return {"apartment_code": apt, "class_name": class_name, "deleted": deleted}


@app.post("/api/experiment")
def experiment(req: ExperimentRequest):
    views = list_all_views()
    v = next((vw for vw in views if vw["base_name"] == req.base_name), None)
    if v is None:
        raise HTTPException(404, f"view '{req.base_name}' not found")
    if not Path(CSV_PATH).exists():
        raise HTTPException(404, "CSV not found")

    color_table = load_color_table(CSV_PATH)
    apt = v["apartment_code"]
    classes_used = []
    for entry in color_table:
        ref = find_apartment_ref(apt, entry["class_name"])
        if ref:
            entry["ref_image"] = str(ref)
            classes_used.append(entry["class_name"])
    if not classes_used:
        raise HTTPException(400, "No refs uploaded for this apartment")

    only_set = {req.only_class} if req.only_class else set(classes_used)

    valid_fields = {f for f in V9Config.__dataclass_fields__}
    bad_keys = [k for k in req.overrides if k not in valid_fields]
    if bad_keys:
        raise HTTPException(
            400,
            f"unknown override keys: {bad_keys}. valid: {sorted(valid_fields)}",
        )
    exp_cfg = _dc_replace(_cfg, **req.overrides)

    pipe = get_pipeline()
    safe_label = re.sub(r"[^A-Za-z0-9_\-]", "_", req.label)[:40] or "exp"
    out_path = Path(FINAL_OUT) / f"{req.base_name}_exp_{safe_label}.png"

    t0 = time.time()
    res = process_view(
        base_path=v["base_render"],
        seg_path=v["semantic"],
        color_table=color_table,
        out_path=out_path,
        cfg=exp_cfg,
        pipe=pipe,
        only_classes=only_set,
        skip_classes_without_ref=True,
    )
    return {
        "base_name": req.base_name,
        "label": safe_label,
        "applied_overrides": req.overrides,
        "only_class": req.only_class,
        "out_path": res["out_path"],
        "out_url": f"/api/files/exp/{req.base_name}/{safe_label}",
        "results": res["results"],
        "elapsed_sec": round(time.time() - t0, 1),
    }


@app.get("/api/files/exp/{base_name}/{label}")
def api_get_exp_file(base_name: str, label: str):
    p = Path(FINAL_OUT) / f"{base_name}_exp_{label}.png"
    if not p.exists():
        raise HTTPException(404, f"experiment {base_name}_exp_{label} not found")
    return FileResponse(str(p))


@app.get("/api/experiments/{base_name}")
def api_list_experiments(base_name: str):
    pattern = f"{base_name}_exp_*.png"
    exps = []
    for p in sorted(Path(FINAL_OUT).glob(pattern)):
        label = p.stem.replace(f"{base_name}_exp_", "")
        exps.append({"label": label, "url": f"/api/files/exp/{base_name}/{label}"})
    return {"base_name": base_name, "experiments": exps}


@app.post("/api/apartments/{apt}/apply")
def apply_apartment(apt: str):
    grouped = group_views_by_apartment(list_all_views())
    if apt not in grouped:
        raise HTTPException(404, f"apartment {apt} not found")
    if not Path(CSV_PATH).exists():
        raise HTTPException(404, f"CSV not found: {CSV_PATH}")

    color_table = load_color_table(CSV_PATH)

    classes_used = []
    for entry in color_table:
        ref = find_apartment_ref(apt, entry["class_name"])
        if ref:
            entry["ref_image"] = str(ref)
            classes_used.append(entry["class_name"])
    if not classes_used:
        raise HTTPException(400, "No refs uploaded for this apartment")

    pipe = get_pipeline()
    final_paths, backups, per_view_results, errors = [], [], {}, []
    t0 = time.time()
    for v in grouped[apt]:
        try:
            backup = backup_existing_final(v["base_name"])
            if backup:
                backups.append(backup)
            out_path = Path(FINAL_OUT) / make_artifact_name(v["base_name"], "_final")
            res = process_view(
                base_path=v["base_render"],
                seg_path=v["semantic"],
                color_table=color_table,
                out_path=out_path,
                cfg=_cfg,
                pipe=pipe,
                only_classes=set(classes_used),
                skip_classes_without_ref=True,
            )
            final_paths.append(res["out_path"])
            per_view_results[v["base_name"]] = res["results"]
            meta = {k: vv for k, vv in parse_filename_metadata(f"{v['base_name']}.png").items() if k != "base_name"}
            register_file(v["base_name"], "final_render", res["out_path"], **meta)
        except Exception as e:
            logger.exception(f"apply {v['base_name']}: {e}")
            errors.append(f"{v['base_name']}: {e}")

    try:
        scan_and_rebuild_registry(
            original_dir=ORIGINAL_DIR,
            canny_dir=os.getenv("CANNY_DIR", "/data/canny"),
            semantic_dir=os.getenv("SEMSEG_DIR", "/data/semantic"),
            canny_inv_dir=os.path.join(OUTPUT_ROOT, "processed_masks/canny_inv"),
            canny_bin_dir=os.path.join(OUTPUT_ROOT, "processed_masks/canny"),
            semantic_clean_dir=os.path.join(OUTPUT_ROOT, "processed_masks/semantic"),
            base_render_dir=BASE_RENDER, final_render_dir=FINAL_OUT,
            backup_dir=BACKUP_DIR, db_path=DB_PATH,
        )
    except Exception as e:
        logger.warning(f"registry rescan failed: {e}")

    return ApplyResult(
        apartment_code=apt, processed=len(final_paths),
        final_paths=final_paths, backups=backups,
        per_view_results=per_view_results,
        classes_used=classes_used, errors=errors,
        elapsed_sec=round(time.time() - t0, 1),
    ).dict()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8003")))
