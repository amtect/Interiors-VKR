# Quality metrics for base and final renders

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
import cv2
from PIL import Image


def _to_rgb_array(path_or_bytes) -> np.ndarray:
    """Load image from path or bytes, return HxWx3 uint8."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = Image.open(BytesIO(path_or_bytes))
    else:
        img = Image.open(path_or_bytes)
    return np.array(img.convert("RGB"))


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def laplacian_sharpness(img: np.ndarray) -> float:
    """Variance of Laplacian sharpness metric."""
    gray = _to_gray(img)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_contrast(img: np.ndarray) -> tuple[float, float]:
    """Mean and std of luminance (0..255)."""
    gray = _to_gray(img)
    return float(gray.mean()), float(gray.std())


def colorfulness(img: np.ndarray) -> float:
    """Hasler & Suesstrunk colorfulness metric."""
    if img.ndim != 3:
        return 0.0
    rg = img[..., 0].astype(float) - img[..., 1].astype(float)
    yb = 0.5 * (img[..., 0].astype(float) + img[..., 1].astype(float)) - img[..., 2].astype(float)
    std_rgyb = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2))
    mean_rgyb = float(np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    return std_rgyb + 0.3 * mean_rgyb


def edge_iou_with_canny(
    rendered: np.ndarray,
    canny_mask: np.ndarray,
    low: int = 80,
    high: int = 160,
    dilate: int = 1,
) -> float:
    """IoU between edges extracted from render and the input Canny mask."""
    g_render = _to_gray(rendered)
    g_mask = _to_gray(canny_mask)

    rendered_edges = cv2.Canny(g_render, low, high)

    # auto-detect mask polarity
    if g_mask.mean() > 127:  # white background → black lines, invert
        g_mask = 255 - g_mask
    mask_edges = (g_mask > 64).astype(np.uint8) * 255

    h = min(rendered_edges.shape[0], mask_edges.shape[0])
    w = min(rendered_edges.shape[1], mask_edges.shape[1])
    re = cv2.resize(rendered_edges, (w, h), interpolation=cv2.INTER_NEAREST)
    me = cv2.resize(mask_edges, (w, h), interpolation=cv2.INTER_NEAREST)

    if dilate > 0:
        k = np.ones((dilate * 2 + 1, dilate * 2 + 1), np.uint8)
        re = cv2.dilate(re, k)
        me = cv2.dilate(me, k)

    inter = int(np.logical_and(re > 0, me > 0).sum())
    union = int(np.logical_or(re > 0, me > 0).sum())
    return float(inter / union) if union > 0 else 0.0


def ssim_safe(img1: np.ndarray, img2: np.ndarray) -> float:
    """Grayscale SSIM with auto-resize to common size."""
    from skimage.metrics import structural_similarity as ssim

    g1 = _to_gray(img1)
    g2 = _to_gray(img2)
    h = min(g1.shape[0], g2.shape[0])
    w = min(g1.shape[1], g2.shape[1])
    if (g1.shape[0], g1.shape[1]) != (h, w):
        g1 = cv2.resize(g1, (w, h))
    if (g2.shape[0], g2.shape[1]) != (h, w):
        g2 = cv2.resize(g2, (w, h))
    return float(ssim(g1, g2, data_range=255))


def assess_render(
    rendered_path: Path | str,
    canny_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Quality metrics for a base render."""
    img = _to_rgb_array(rendered_path)
    sharp = laplacian_sharpness(img)
    bright, contrast = brightness_contrast(img)
    color = colorfulness(img)
    edge_iou: Optional[float] = None
    if canny_path and Path(canny_path).exists():
        canny = _to_rgb_array(canny_path)
        edge_iou = edge_iou_with_canny(img, canny)
    issues = _verdict_render(sharp, bright, contrast, edge_iou)
    return {
        "sharpness": round(sharp, 1),
        "brightness": round(bright, 1),
        "contrast": round(contrast, 1),
        "colorfulness": round(color, 1),
        "edge_iou_canny": round(edge_iou, 4) if edge_iou is not None else None,
        "issues": issues,
        "verdict": "ok" if not issues else ",".join(issues),
    }


def assess_final(
    final_path: Path | str,
    base_path: Path | str,
) -> dict[str, Any]:
    """Quality metrics for final render, including SSIM vs base."""
    final_img = _to_rgb_array(final_path)
    base_img = _to_rgb_array(base_path)
    sharp = laplacian_sharpness(final_img)
    bright, contrast = brightness_contrast(final_img)
    color = colorfulness(final_img)
    sim = ssim_safe(base_img, final_img)
    issues = _verdict_final(sharp, bright, contrast, sim)
    return {
        "sharpness": round(sharp, 1),
        "brightness": round(bright, 1),
        "contrast": round(contrast, 1),
        "colorfulness": round(color, 1),
        "ssim_vs_base": round(sim, 4),
        "issues": issues,
        "verdict": "ok" if not issues else ",".join(issues),
    }


def _verdict_render(sharp, bright, contrast, edge_iou) -> list[str]:
    issues = []
    if sharp < 50:
        issues.append("blur")
    if bright < 30:
        issues.append("too_dark")
    if bright > 220:
        issues.append("too_bright")
    if contrast < 20:
        issues.append("low_contrast")
    if edge_iou is not None and edge_iou < 0.10:
        issues.append("controlnet_drift")
    return issues


def _verdict_final(sharp, bright, contrast, ssim_vs_base) -> list[str]:
    issues = []
    if sharp < 50:
        issues.append("blur")
    if bright < 30:
        issues.append("too_dark")
    if bright > 220:
        issues.append("too_bright")
    if ssim_vs_base < 0.30:
        issues.append("over_inpainted")
    if ssim_vs_base > 0.985:
        issues.append("no_change")
    return issues


REF_REQUIREMENTS = {
    "min_dimension": 256,
    "max_dimension": 4096,
    "max_size_mb": 10,
    "max_aspect_ratio": 4.0,
    "min_color_variance": 5.0,
    "allowed_formats": ["PNG", "JPEG", "WEBP", "BMP"],
}


class RefValidationError(ValueError):
    pass


def validate_ref_image(content: bytes) -> dict[str, Any]:
    """Validate uploaded reference image; raises RefValidationError on failure."""
    req = REF_REQUIREMENTS

    if len(content) > req["max_size_mb"] * 1024 * 1024:
        raise RefValidationError(
            f"Файл больше {req['max_size_mb']} МБ ({len(content)/1024/1024:.1f} МБ)"
        )

    try:
        img = Image.open(BytesIO(content))
        img.verify()
        img = Image.open(BytesIO(content))  # re-open после verify
    except Exception as e:
        raise RefValidationError(f"Не похоже на изображение: {e}") from e

    if img.format not in req["allowed_formats"]:
        raise RefValidationError(
            f"Формат {img.format} не поддерживается; разрешены {req['allowed_formats']}"
        )

    w, h = img.size
    if min(w, h) < req["min_dimension"]:
        raise RefValidationError(
            f"Слишком мелкое: {w}×{h}, минимум {req['min_dimension']} по короткой стороне"
        )
    if max(w, h) > req["max_dimension"]:
        raise RefValidationError(
            f"Слишком большое: {w}×{h}, максимум {req['max_dimension']} по длинной стороне"
        )

    aspect = max(w, h) / min(w, h)
    if aspect > req["max_aspect_ratio"]:
        raise RefValidationError(
            f"Слишком вытянутое (aspect {aspect:.2f}:1), максимум {req['max_aspect_ratio']}:1"
        )

    arr = np.array(img.convert("RGB"))
    if arr.std() < req["min_color_variance"]:
        raise RefValidationError(
            "Изображение почти однотонное — нет полезной текстуры/цвета"
        )

    return {
        "format": img.format,
        "width": w,
        "height": h,
        "aspect_ratio": round(aspect, 2),
        "size_kb": round(len(content) / 1024, 1),
        "color_std": round(float(arr.std()), 1),
    }
