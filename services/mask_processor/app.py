# Mask preprocessing service — Canny invert + semantic map cleaning

import os
import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from skimage.metrics import structural_similarity as ssim
from skimage import feature, filters

import sys

sys.path.insert(0, "/app/shared")
from utils import (  # type: ignore
    setup_logger,
    normalize_filename,
    parse_filename_metadata,
    base_name_from_path,
    make_artifact_name,
    register_file,
    init_registry,
    scan_and_rebuild_registry,
    DB_PATH,
)

logger = setup_logger("mask_processor")
app = FastAPI(title="Revit Mask Processor", version="4.0.0")

ORIGINAL_DIR = os.getenv("ORIGINAL_DIR", "/data/original")
CANNY_DIR = os.getenv("CANNY_DIR", "/data/canny")
SEMSEG_DIR = os.getenv("SEMSEG_DIR", "/data/semantic")

OUTPUT_ROOT = os.getenv("OUTPUT_ROOT", "/data/output")
INVERTED_DIR = os.getenv(
    "INVERTED_DIR",
    os.path.join(OUTPUT_ROOT, "processed_masks/canny_inv"),
)
BIN_DIR = os.getenv(
    "BIN_DIR",
    os.path.join(OUTPUT_ROOT, "processed_masks/canny"),
)
SEMSEG_CLEAN_DIR = os.getenv(
    "SEMSEG_CLEAN_DIR",
    os.path.join(OUTPUT_ROOT, "processed_masks/semantic"),
)
REPORTS_DIR = os.path.join(OUTPUT_ROOT, "reports")
BASE_RENDER_DIR = os.path.join(OUTPUT_ROOT, "base_render")
FINAL_RENDER_DIR = os.path.join(OUTPUT_ROOT, "final_render")
BACKUP_DIR = os.path.join(OUTPUT_ROOT, "backups")

RENAMED_ENABLED = os.getenv("RENAMED_ENABLED", "true").lower() == "true"
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))
CANNY_THRESHOLD = int(os.getenv("CANNY_THRESHOLD", "128"))
# expected floor color in Revit semantic maps (used for validation)
FLOOR_SEM_COLOR = tuple(
    map(int, os.getenv("FLOOR_SEM_COLOR", "80,50,50").split(","))
)
SEM_MORPH_RADIUS = int(os.getenv("SEM_MORPH_RADIUS", "2"))
SEM_COLOR_TOLERANCE = int(os.getenv("SEM_COLOR_TOLERANCE", "20"))

for p in [
    OUTPUT_ROOT,
    INVERTED_DIR,
    BIN_DIR,
    SEMSEG_CLEAN_DIR,
    REPORTS_DIR,
    BASE_RENDER_DIR,
    FINAL_RENDER_DIR,
    BACKUP_DIR,
]:
    Path(p).mkdir(parents=True, exist_ok=True)

init_registry(DB_PATH)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")

class RenameReport(BaseModel):
    folder: str
    renamed: int
    examples: List[str] = Field(default_factory=list)


class SimilarityPair(BaseModel):
    base_name: str
    img1: str
    img2: str
    similarity: float


class SimilarityReport(BaseModel):
    total_comparisons: int
    threshold: float
    good_matches: int
    bad_matches: int
    worst_matches: List[SimilarityPair] = Field(default_factory=list)


class ColorValidationReport(BaseModel):
    total_files: int
    errors: List[str] = Field(default_factory=list)


class CannyProcessReport(BaseModel):
    processed: int
    inverted_paths: List[str] = Field(default_factory=list)
    binary_paths: List[str] = Field(default_factory=list)


class SemanticCleanItem(BaseModel):
    source: str
    output: Optional[str] = None
    had_noise: bool
    noise_pixel_ratio: float = 0.0
    snapped_pixel_ratio: float = 0.0


class SemanticCleanReport(BaseModel):
    processed: int
    cleaned: int
    items: List[SemanticCleanItem] = Field(default_factory=list)


class PipelineResponse(BaseModel):
    renamed: List[RenameReport]
    similarity: SimilarityReport
    color_validation: ColorValidationReport
    canny_processing: CannyProcessReport
    semantic_cleaning: SemanticCleanReport
    output_dirs: Dict[str, str]
    registry_sync: Dict[str, Any]


def image_files(folder: str) -> List[str]:
    if not os.path.exists(folder):
        return []
    return sorted(
        [f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)]
    )


def rename_folder(folder: str, kind: str) -> RenameReport:
    """
    Нормализует имена файлов и регистрирует их в SQLite.
    """
    if not os.path.exists(folder):
        return RenameReport(folder=folder, renamed=0, examples=[])

    renamed = 0
    examples: List[str] = []

    for filename in os.listdir(folder):
        old_path = os.path.join(folder, filename)
        if not os.path.isfile(old_path):
            continue

        short_name = normalize_filename(filename)
        if not short_name:
            continue

        if filename != short_name:
            new_path = os.path.join(folder, short_name)
            if not os.path.exists(new_path):
                os.rename(old_path, new_path)
                renamed += 1
            file_path = new_path
            normalized_filename = short_name
        else:
            file_path = old_path
            normalized_filename = filename

        meta = parse_filename_metadata(normalized_filename)
        base = meta.get("base_name")
        meta = {k: v for k, v in meta.items() if k != "base_name"}

        register_file(
            base,
            kind,
            file_path,
            original_filename=filename,
            normalized_filename=normalized_filename,
            **meta,
        )

        if len(examples) < 3:
            examples.append(normalized_filename)

    return RenameReport(folder=folder, renamed=renamed, examples=examples)


def register_existing_files_in_folder(folder: str, kind: str) -> None:
    if not os.path.exists(folder):
        return
    for filename in image_files(folder):
        path = os.path.join(folder, filename)
        normalized_filename = normalize_filename(filename)
        meta = parse_filename_metadata(normalized_filename)
        base = meta.get("base_name")
        meta = {k: v for k, v in meta.items() if k != "base_name"}
        register_file(
            base,
            kind,
            path,
            original_filename=filename,
            normalized_filename=normalized_filename,
            **meta,
        )


def load_images_from_directories(directories: List[str]) -> Dict[str, List[str]]:
    images_by_name: Dict[str, List[str]] = {}
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"]
    for dir_path in directories:
        if not os.path.exists(dir_path):
            continue
        files: List[str] = []
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(dir_path, pattern)))
            files.extend(glob.glob(os.path.join(dir_path, pattern.upper())))
        for image_path in files:
            key = base_name_from_path(image_path)
            images_by_name.setdefault(key, []).append(image_path)
    return images_by_name


def compute_edges(image_array: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    if len(image_array.shape) == 3:
        gray = np.dot(image_array[..., :3], [0.299, 0.587, 0.114])
    else:
        gray = image_array
    blurred = filters.gaussian(gray, sigma=sigma)
    edges = feature.canny(
        blurred, sigma=sigma, low_threshold=0.1, high_threshold=0.2
    )
    return edges.astype(np.uint8) * 255


def compute_geometric_similarity(img1_path: str, img2_path: str) -> float:
    try:
        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")
        width = min(img1.size[0], img2.size[0])
        height = min(img1.size[1], img2.size[1])
        img1_array = np.array(img1.resize((width, height), Image.Resampling.LANCZOS))
        img2_array = np.array(img2.resize((width, height), Image.Resampling.LANCZOS))
        edges1 = compute_edges(img1_array)
        edges2 = compute_edges(img2_array)
        min_h = min(edges1.shape[0], edges2.shape[0])
        min_w = min(edges1.shape[1], edges2.shape[1])
        edges1 = edges1[:min_h, :min_w]
        edges2 = edges2[:min_h, :min_w]
        similarity_score = ssim(edges1, edges2)
        edges1_binary = edges1 > 127
        edges2_binary = edges2 > 127
        intersection = np.logical_and(edges1_binary, edges2_binary).sum()
        union = np.logical_or(edges1_binary, edges2_binary).sum()
        iou_score = (intersection / union) if union > 0 else 0.0
        return float(0.7 * similarity_score + 0.3 * iou_score)
    except Exception as e:
        logger.warning(f"Similarity compute failed: {e}")
        return 0.0


def analyze_geometric_similarity(
    directories: List[str], good_match_threshold: float = 0.85
) -> SimilarityReport:
    images_by_name = load_images_from_directories(directories)
    results: List[SimilarityPair] = []
    for base_name, image_paths in images_by_name.items():
        if len(image_paths) < 2:
            continue
        for i in range(len(image_paths)):
            for j in range(i + 1, len(image_paths)):
                sim = compute_geometric_similarity(image_paths[i], image_paths[j])
                results.append(
                    SimilarityPair(
                        base_name=base_name,
                        img1=image_paths[i],
                        img2=image_paths[j],
                        similarity=sim,
                    )
                )
    sorted_results = sorted(results, key=lambda x: x.similarity, reverse=True)
    good_matches = [r for r in sorted_results if r.similarity >= good_match_threshold]
    bad_matches = [r for r in sorted_results if r.similarity < good_match_threshold]
    worst_matches = list(reversed(sorted_results[-5:])) if sorted_results else []
    return SimilarityReport(
        total_comparisons=len(sorted_results),
        threshold=good_match_threshold,
        good_matches=len(good_matches),
        bad_matches=len(bad_matches),
        worst_matches=worst_matches,
    )


def check_color_in_image(
    image_path: str, target_color: Tuple[int, int, int], tolerance: int = 5
) -> bool:
    img = np.array(Image.open(image_path).convert("RGB"))
    target = np.array(target_color)
    diff = np.abs(img.astype(int) - target)
    return bool(np.any(np.all(diff <= tolerance, axis=2)))


def is_image_grayscale(image_path: str) -> bool:
    arr = np.array(Image.open(image_path))
    if arr.ndim == 2:
        return True
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return bool(
            np.allclose(arr[:, :, 0], arr[:, :, 1], atol=1)
            and np.allclose(arr[:, :, 1], arr[:, :, 2], atol=1)
        )
    return False


def check_folders(
    original_folder: str, canny_folder: str, segm_folder: str
) -> ColorValidationReport:
    """Check Canny is grayscale and semseg contains expected floor color."""
    errors: List[str] = []
    total_files = 0

    canny_files = image_files(canny_folder)
    total_files += len(canny_files)
    for filename in canny_files:
        filepath = os.path.join(canny_folder, filename)
        try:
            if not is_image_grayscale(filepath):
                errors.append(f"{canny_folder}/{filename}: Canny не в grayscale")
        except Exception as e:
            errors.append(f"{canny_folder}/{filename}: ошибка чтения - {e}")

    segm_files = image_files(segm_folder)
    total_files += len(segm_files)
    for filename in segm_files:
        filepath = os.path.join(segm_folder, filename)
        try:
            if not check_color_in_image(filepath, FLOOR_SEM_COLOR, tolerance=20):
                errors.append(
                    f"{segm_folder}/{filename}: не найден ожидаемый "
                    f"цвет пола {FLOOR_SEM_COLOR} (±20). "
                    f"Проверь палитру Revit."
                )
        except Exception as e:
            errors.append(f"{segm_folder}/{filename}: ошибка чтения - {e}")

    total_files += len(image_files(original_folder))
    return ColorValidationReport(total_files=total_files, errors=errors)


def invert_image(image_path: str, output_dir: str) -> str:
    """Invert Canny image (black-on-white → white-on-black for ControlNet)."""
    img = Image.open(image_path).convert("L")
    inverted = Image.eval(img, lambda x: 255 - x)
    base = base_name_from_path(image_path)
    output_path = os.path.join(output_dir, make_artifact_name(base, "_canny_inv"))
    inverted.save(output_path)
    meta = parse_filename_metadata(f"{base}.png")
    meta = {k: v for k, v in meta.items() if k != "base_name"}
    register_file(base, "canny_inv", output_path, **meta)
    return output_path


def binarize_image(image_path: str, output_dir: str, threshold: int = 128) -> str:
    """Hard threshold binarization."""
    img = Image.open(image_path).convert("L")
    binary = img.point(lambda p: 255 if p >= threshold else 0)
    base = base_name_from_path(image_path)
    output_path = os.path.join(output_dir, make_artifact_name(base, "_canny"))
    binary.save(output_path)
    meta = parse_filename_metadata(f"{base}.png")
    meta = {k: v for k, v in meta.items() if k != "base_name"}
    register_file(base, "canny_bin", output_path, **meta)
    return output_path


def process_canny_folder(
    input_dir: str,
    inverted_dir: str,
    binary_dir: str,
    base_name: Optional[str] = None,
) -> CannyProcessReport:
    os.makedirs(inverted_dir, exist_ok=True)
    os.makedirs(binary_dir, exist_ok=True)

    files = image_files(input_dir)
    if base_name is not None:
        files = [f for f in files if base_name_from_path(f) == base_name]

    inverted_paths: List[str] = []
    binary_paths: List[str] = []

    for filename in files:
        src = os.path.join(input_dir, filename)
        inverted_paths.append(invert_image(src, inverted_dir))

    for inverted_path in inverted_paths:
        binary_paths.append(
            binarize_image(inverted_path, binary_dir, threshold=CANNY_THRESHOLD)
        )

    return CannyProcessReport(
        processed=len(binary_paths),
        inverted_paths=inverted_paths,
        binary_paths=binary_paths,
    )


def detect_significant_colors(
    rgb: np.ndarray, min_area_ratio: float = 0.005
) -> np.ndarray:
    """Returns unique colors covering >= min_area_ratio of the image."""
    h, w, _ = rgb.shape
    total = h * w if h * w > 0 else 1
    flat = rgb.reshape(-1, 3)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    significant = colors[counts / total >= min_area_ratio]
    return significant.astype(np.uint8)


def smooth_seg_palette_agnostic(
    rgb: np.ndarray, radius: int = SEM_MORPH_RADIUS
) -> Tuple[np.ndarray, int]:
    """Palette-agnostic semantic map cleaning: medianBlur + morphological open/close per color."""
    if radius <= 0:
        return rgb, 0
    smoothed = cv2.medianBlur(rgb, 3)
    significant = detect_significant_colors(smoothed, min_area_ratio=0.005)
    if len(significant) == 0:
        return smoothed, 0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
    )
    out = smoothed.copy()
    for color in significant:
        cls_mask = np.all(smoothed == color, axis=2).astype(np.uint8) * 255
        if cls_mask.sum() == 0:
            continue
        cls_mask = cv2.morphologyEx(cls_mask, cv2.MORPH_OPEN, kernel)
        cls_mask = cv2.morphologyEx(cls_mask, cv2.MORPH_CLOSE, kernel)
        out[cls_mask > 0] = color
    return out, int(len(significant))


class MaskProcessor:

    def process_batch(
        self, masks_dir: str, output_dir: str, base_name: Optional[str] = None
    ) -> SemanticCleanReport:
        mask_files: List[str] = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            mask_files.extend(glob.glob(os.path.join(masks_dir, ext)))
        mask_files = sorted(mask_files)

        if base_name is not None:
            mask_files = [
                p
                for p in mask_files
                if base_name_from_path(os.path.basename(p)) == base_name
            ]

        items: List[SemanticCleanItem] = []
        cleaned = 0

        for mask_path in mask_files:
            try:
                mask_bgr = cv2.imread(mask_path)
                if mask_bgr is None:
                    items.append(SemanticCleanItem(source=mask_path, had_noise=False))
                    continue
                mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)

                cleaned_rgb, n_classes = smooth_seg_palette_agnostic(
                    mask_rgb, SEM_MORPH_RADIUS
                )

                changed_pixels = int(np.any(cleaned_rgb != mask_rgb, axis=2).sum())
                noise_ratio = float(changed_pixels) / max(
                    1, cleaned_rgb.shape[0] * cleaned_rgb.shape[1]
                )
                had_noise = noise_ratio > 0.001

                base = base_name_from_path(mask_path)
                output_path = os.path.join(
                    output_dir, make_artifact_name(base, "_semseg_clean")
                )
                cv2.imwrite(output_path, cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2BGR))

                meta = parse_filename_metadata(f"{base}.png")
                meta = {k: v for k, v in meta.items() if k != "base_name"}
                register_file(base, "semantic_clean", output_path, **meta)
                if had_noise:
                    cleaned += 1

                items.append(
                    SemanticCleanItem(
                        source=mask_path,
                        output=output_path,
                        had_noise=had_noise,
                        noise_pixel_ratio=noise_ratio,
                        snapped_pixel_ratio=float(n_classes),  # переиспользуем поле
                    )
                )
            except Exception as e:
                logger.exception(f"Semantic clean failed for {mask_path}: {e}")
                items.append(SemanticCleanItem(source=mask_path, had_noise=False))

        return SemanticCleanReport(
            processed=len(mask_files), cleaned=cleaned, items=items
        )


@app.get("/")
def root() -> Dict[str, str]:
    return {"message": "Revit Mask Processor"}


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse(
        content={
            "status": "healthy",
            "registry": DB_PATH,
            "mode": "palette-agnostic semantic cleaning",
            "morph_radius": SEM_MORPH_RADIUS,
        }
    )


class ProcessRequest(BaseModel):
    base_name: Optional[str] = None
    run_rename: bool = True
    run_similarity: bool = False  # disabled by default, slow on large N
    run_color_check: bool = True


@app.post("/process", response_model=PipelineResponse)
def process(req: ProcessRequest = ProcessRequest()) -> PipelineResponse:
    renamed_reports: List[RenameReport] = []
    if RENAMED_ENABLED and req.run_rename:
        renamed_reports = [
            rename_folder(ORIGINAL_DIR, "original"),
            rename_folder(CANNY_DIR, "canny"),
            rename_folder(SEMSEG_DIR, "semantic"),
        ]
    else:
        register_existing_files_in_folder(ORIGINAL_DIR, "original")
        register_existing_files_in_folder(CANNY_DIR, "canny")
        register_existing_files_in_folder(SEMSEG_DIR, "semantic")

    similarity_report = SimilarityReport(
        total_comparisons=0,
        threshold=SIMILARITY_THRESHOLD,
        good_matches=0,
        bad_matches=0,
        worst_matches=[],
    )
    if req.run_similarity:
        similarity_report = analyze_geometric_similarity(
            [CANNY_DIR, ORIGINAL_DIR, SEMSEG_DIR],
            good_match_threshold=SIMILARITY_THRESHOLD,
        )
        if req.base_name is not None:
            filtered = [
                w for w in similarity_report.worst_matches if w.base_name == req.base_name
            ]
            similarity_report = SimilarityReport(
                total_comparisons=similarity_report.total_comparisons,
                threshold=similarity_report.threshold,
                good_matches=similarity_report.good_matches,
                bad_matches=similarity_report.bad_matches,
                worst_matches=filtered,
            )

    color_report = ColorValidationReport(total_files=0, errors=[])
    if req.run_color_check:
        color_report = check_folders(ORIGINAL_DIR, CANNY_DIR, SEMSEG_DIR)

    canny_report = process_canny_folder(
        CANNY_DIR, INVERTED_DIR, BIN_DIR, base_name=req.base_name
    )

    mp = MaskProcessor()
    semantic_report = mp.process_batch(
        SEMSEG_DIR, SEMSEG_CLEAN_DIR, base_name=req.base_name
    )

    registry_sync = scan_and_rebuild_registry(
        original_dir=ORIGINAL_DIR,
        canny_dir=CANNY_DIR,
        semantic_dir=SEMSEG_DIR,
        canny_inv_dir=INVERTED_DIR,
        canny_bin_dir=BIN_DIR,
        semantic_clean_dir=SEMSEG_CLEAN_DIR,
        base_render_dir=BASE_RENDER_DIR,
        final_render_dir=FINAL_RENDER_DIR,
        backup_dir=BACKUP_DIR,
        db_path=DB_PATH,
    )

    return PipelineResponse(
        renamed=renamed_reports,
        similarity=similarity_report,
        color_validation=color_report,
        canny_processing=canny_report,
        semantic_cleaning=semantic_report,
        output_dirs={
            "output_root": OUTPUT_ROOT,
            "inverted_dir": INVERTED_DIR,
            "binary_dir": BIN_DIR,
            "semantic_clean_dir": SEMSEG_CLEAN_DIR,
            "reports_dir": REPORTS_DIR,
            "base_render_dir": BASE_RENDER_DIR,
            "final_render_dir": FINAL_RENDER_DIR,
            "backup_dir": BACKUP_DIR,
            "registry_db": DB_PATH,
        },
        registry_sync=registry_sync,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8001")))
