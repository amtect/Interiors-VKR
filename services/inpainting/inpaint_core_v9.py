# Inpainting core v9 — SDXL Inpainting + IP-Adapter

from __future__ import annotations

import gc
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

# block flash-attn imports to avoid conflicts
for _fa_mod in (
    "flash_attn", "flash_attn_2_cuda", "flash_attn_interface",
    "flash_attn.flash_attn_interface",
    "flash_attn_3", "flash_attn_3_cuda", "flash_attn_3.flash_attn_interface",
    "hopper_flash_attn",
):
    sys.modules.setdefault(_fa_mod, None)

import cv2
import numpy as np
import torch
from PIL import Image


# workaround for torch.library.infer_schema bug in pytorch 2.4
def _install_torch_library_workaround():
    import typing as _typing

    candidate_module_names = [
        "torch.library",
        "torch._library",
        "torch._library.infer_schema",
        "torch._library.custom_ops",
        "torch._library.utils",
    ]
    modules = []
    for mn in candidate_module_names:
        try:
            __import__(mn)
            modules.append(sys.modules[mn])
        except Exception:
            pass
    if not modules:
        return

    orig_infer_schema = None
    for m in modules:
        f = getattr(m, "infer_schema", None)
        if callable(f):
            orig_infer_schema = f
            break
    if orig_infer_schema is None:
        return

    def _resolve_str_annotations(func):
        anns = getattr(func, "__annotations__", None)
        if not anns:
            return
        fglobals = getattr(func, "__globals__", {}) or {}
        eval_ns = {
            **fglobals,
            "torch": torch,
            "Tensor": torch.Tensor,
            "Optional": _typing.Optional,
            "List": _typing.List,
            "Tuple": _typing.Tuple,
            "Sequence": _typing.Sequence,
            "Union": _typing.Union,
            "typing": _typing,
        }
        for name, ann in list(anns.items()):
            if isinstance(ann, str):
                try:
                    anns[name] = eval(ann, eval_ns)
                except Exception:
                    pass

    def _patched_infer_schema(prototype_function, *args, **kwargs):
        try:
            _resolve_str_annotations(prototype_function)
        except Exception:
            pass
        return orig_infer_schema(prototype_function, *args, **kwargs)

    for m in modules:
        if hasattr(m, "infer_schema"):
            try:
                setattr(m, "infer_schema", _patched_infer_schema)
            except Exception:
                pass

    # replace already-captured references in loaded modules
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            mod_dict = getattr(mod, "__dict__", None)
            if not mod_dict:
                continue
            for k, v in list(mod_dict.items()):
                if v is orig_infer_schema:
                    try:
                        setattr(mod, k, _patched_infer_schema)
                    except Exception:
                        pass
        except Exception:
            continue

    try:
        import torch.library as _tlib
        orig_custom_op = getattr(_tlib, "custom_op", None)
        if orig_custom_op is not None:
            def _safe_custom_op(*c_args, **c_kwargs):
                decorator = orig_custom_op(*c_args, **c_kwargs)
                def _safe_decorator(func):
                    try:
                        return decorator(func)
                    except Exception as e:
                        name = getattr(func, "__name__", "?")
                        logging.getLogger("inpainting.v9").warning(
                            f"custom_op registration skipped for {name}: {e}"
                        )
                        return func
                return _safe_decorator
            _tlib.custom_op = _safe_custom_op
            for mod_name, mod in list(sys.modules.items()):
                if mod is None:
                    continue
                try:
                    mod_dict = getattr(mod, "__dict__", None)
                    if not mod_dict:
                        continue
                    for k, v in list(mod_dict.items()):
                        if v is orig_custom_op:
                            try:
                                setattr(mod, k, _safe_custom_op)
                            except Exception:
                                pass
                except Exception:
                    continue
    except Exception:
        pass


_install_torch_library_workaround()


logger = logging.getLogger("inpainting.v9")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(name)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


@dataclass
class V9Config:
    model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    vae_fp16_fix_repo: str = "madebyollin/sdxl-vae-fp16-fix"
    use_vae_fp16_fix: bool = True

    ip_adapter_repo: str = "h94/IP-Adapter"
    ip_adapter_subfolder: str = "sdxl_models"
    ip_adapter_weight_name: str = "ip-adapter-plus_sdxl_vit-h.bin"
    ip_adapter_image_encoder_folder: str = "models/image_encoder"
    ip_adapter_scale: float = 0.85

    inpaint_strength: float = 0.99
    guidance_scale: float = 7.5
    num_inference_steps: int = 35
    seed: int = 42

    bbox_crop_padding: float = 0.25
    bbox_crop_min_pad_px: int = 64
    crop_target_size: int = 1024

    color_tolerance_l1: int = 30
    min_class_pixel_ratio: float = 0.003

    mask_dilate_px: int = 3
    mask_erode_px: int = 0
    composite_feather_px: int = 5

    use_cpu_offload: bool = True
    use_sequential_offload: bool = False
    use_vae_slicing: bool = True
    use_vae_tiling: bool = True

    ref_neutral_bg_gray: int = 200
    ref_square_pad_ratio: float = 0.10

    object_classes: tuple = (
        "bed", "sofa", "couch", "lounge", "chair", "armchair", "swivel chair",
        "table", "desk", "coffee table", "dining table",
        "cabinet", "shelf", "wardrobe", "chest of drawers",
        "lamp", "chandelier",
        "refrigerator", "stove", "oven", "microwave", "dishwasher",
        "sink", "toilet", "bathtub",
        "mirror", "painting", "tv", "television",
        "rug", "carpet", "curtain", "drape",
        "plant", "vase", "flower",
    )
    texture_classes: tuple = (
        "wall", "floor", "ceiling", "windowpane", "window",
    )
    depth_order: tuple = (
        "ceiling", "wall", "floor", "windowpane", "window",
        "curtain", "door", "rug", "carpet",
        "wardrobe", "cabinet", "shelf",
        "bed", "sofa", "couch", "armchair", "chair",
        "table", "desk", "coffee table",
        "lamp", "chandelier",
        "mirror", "painting", "tv", "television",
        "plant", "vase",
    )


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_pipeline(cfg: V9Config, hf_token: Optional[str] = None):
    from diffusers import StableDiffusionXLInpaintPipeline, AutoencoderKL

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    vae = None
    if dtype == torch.float16 and cfg.use_vae_fp16_fix:
        try:
            vae = AutoencoderKL.from_pretrained(cfg.vae_fp16_fix_repo, torch_dtype=dtype)
            logger.info(f"VAE fp16-fix: {cfg.vae_fp16_fix_repo}")
        except Exception as e:
            logger.warning(f"VAE fp16-fix недоступен: {e}")

    logger.info(f"Loading SDXL Inpaint: {cfg.model_id}")
    kwargs = dict(
        torch_dtype=dtype,
        token=hf_token,
        use_safetensors=True,
        variant="fp16" if dtype == torch.float16 else None,
    )
    if vae is not None:
        kwargs["vae"] = vae

    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(cfg.model_id, **kwargs)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    ip_loaded = False
    try:
        pipe.load_ip_adapter(
            cfg.ip_adapter_repo,
            subfolder=cfg.ip_adapter_subfolder,
            weight_name=cfg.ip_adapter_weight_name,
            image_encoder_folder=cfg.ip_adapter_image_encoder_folder,
        )
        pipe.set_ip_adapter_scale(cfg.ip_adapter_scale)
        ip_loaded = True
        logger.info(f"IP-Adapter loaded: {cfg.ip_adapter_weight_name} scale={cfg.ip_adapter_scale}")
    except Exception as e:
        logger.error(f"IP-Adapter load failed: {e}")

    if device == "cuda":
        if cfg.use_sequential_offload:
            pipe.enable_sequential_cpu_offload()
        elif cfg.use_cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(device)
    else:
        pipe = pipe.to(device)

    if cfg.use_vae_slicing and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if cfg.use_vae_tiling and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    pipe._v9_ip_loaded = ip_loaded
    logger.info(f"Pipeline ready: device={device} dtype={dtype} ip_adapter={ip_loaded}")
    return pipe


def align_base_and_seg(base_img: Image.Image, seg_img: Image.Image):
    bw, bh = base_img.size
    sw, sh = seg_img.size
    if (bw, bh) == (sw, sh):
        return base_img, seg_img
    base_aspect = bw / bh
    seg_aspect = sw / sh
    if abs(base_aspect - seg_aspect) < 0.01:
        return base_img, seg_img.resize((bw, bh), Image.NEAREST)
    logger.warning(
        f"Aspect mismatch: base={bw}x{bh} ({base_aspect:.3f}) "
        f"vs seg={sw}x{sh} ({seg_aspect:.3f}). Ресайз base→seg."
    )
    return base_img.resize((sw, sh), Image.LANCZOS), seg_img


def build_class_index_map(seg_rgb: np.ndarray, palette_colors: np.ndarray, tolerance_l1: int) -> np.ndarray:
    if seg_rgb.ndim != 3 or seg_rgb.shape[2] < 3:
        raise TypeError(f"Expected HxWx3, got {seg_rgb.shape}")
    h, w, _ = seg_rgb.shape
    flat = seg_rgb[:, :, :3].reshape(-1, 3).astype(np.int32)
    nearest = np.full(flat.shape[0], -1, dtype=np.int32)
    chunk = 200_000
    for i in range(0, flat.shape[0], chunk):
        end = min(i + chunk, flat.shape[0])
        diffs = flat[i:end, None, :] - palette_colors[None, :, :]
        l1_dist = np.abs(diffs).sum(axis=2)
        idx_min = np.argmin(l1_dist, axis=1)
        min_dist = l1_dist[np.arange(end - i), idx_min]
        valid = min_dist <= tolerance_l1
        nearest[i:end] = np.where(valid, idx_min, -1)
    unknown_count = int((nearest == -1).sum())
    if unknown_count > 0:
        logger.info(
            f"Color matching: {unknown_count}/{flat.shape[0]} "
            f"({unknown_count/flat.shape[0]:.1%}) пикселей unknown (>{tolerance_l1} L1 от палитры)"
        )
    return nearest.reshape(h, w)


def build_binary_mask_for_class(class_idx_map, target_idx, erode_px=0, dilate_px=0):
    if class_idx_map.ndim != 2:
        raise TypeError("class_idx_map must be HxW")
    mask = (class_idx_map == int(target_idx)).astype(np.uint8) * 255
    h, w = mask.shape
    if mask.sum() == 0:
        return mask, 0.0, None
    if erode_px > 0:
        ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1,) * 2)
        mask = cv2.erode(mask, ke, iterations=1)
    if dilate_px > 0:
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1,) * 2)
        mask = cv2.dilate(mask, kd, iterations=1)
    area_ratio = float(mask.sum()) / (255 * h * w)
    if mask.sum() == 0:
        return mask, 0.0, None
    ys, xs = np.where(mask > 127)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return mask, area_ratio, bbox


def compute_square_crop(bbox, img_w, img_h, pad_ratio, min_pad_px):
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    side = max(bw, bh)
    pad = max(int(side * pad_ratio), min_pad_px)
    side_padded = side + 2 * pad
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = side_padded // 2
    cx0 = max(0, cx - half)
    cy0 = max(0, cy - half)
    cx1 = min(img_w, cx0 + side_padded)
    cy1 = min(img_h, cy0 + side_padded)
    cx0 = max(0, cx1 - side_padded)
    cy0 = max(0, cy1 - side_padded)
    return cx0, cy0, cx1, cy1


def prepare_reference_image(ref_path, target_size=512, bg_gray=200, pad_ratio=0.10):
    ref = Image.open(str(ref_path))
    if ref.mode == "RGBA":
        rgba = ref
    elif ref.mode == "LA":
        rgba = ref.convert("RGBA")
    else:
        rgb = ref.convert("RGB")
        return _square_letterbox(rgb, target_size, bg_gray)
    arr = np.array(rgba)
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > 16)
    if len(xs) == 0:
        return _square_letterbox(rgba.convert("RGB"), target_size, bg_gray)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    pad = int(max(bw, bh) * pad_ratio)
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(arr.shape[1], x1 + pad); y1 = min(arr.shape[0], y1 + pad)
    cropped = rgba.crop((x0, y0, x1, y1))
    bg = Image.new("RGB", cropped.size, (bg_gray, bg_gray, bg_gray))
    bg.paste(cropped, (0, 0), cropped.split()[-1])
    return _square_letterbox(bg, target_size, bg_gray)


def _square_letterbox(img, size, bg_gray):
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = int(w * scale), int(h * scale)
    resized = img.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGB", (size, size), (bg_gray, bg_gray, bg_gray))
    out.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return out


NEGATIVE_PROMPT = (
    "deformed, malformed, low quality, blurry, jpeg artifacts, "
    "watermark, signature, text, logo, "
    "duplicate object, multiple objects, extra furniture, "
    "warped geometry, broken perspective, distorted proportions, "
    "wrong color, color shift, oversaturated, "
    "seam, halo, glow, fringe, edge artifact, "
    "cartoon, illustration, painting, sketch, render, cgi look, "
    "human, person, face, hands"
)
SCENE_SUFFIX = (
    "photorealistic interior photograph, "
    "consistent lighting with the rest of the room, "
    "matching shadows and reflections, "
    "natural soft daylight, sharp focus, high detail, 8k quality"
)


def build_full_prompt(class_name: str, prompt_tag: str) -> str:
    return f"{prompt_tag}, in place of an existing {class_name}, {SCENE_SUFFIX}"


def inpaint_one_class(
    pipe, cfg, canvas_img, binary_mask, bbox,
    class_name, prompt_tag, ref_image_path, is_object,
):
    canvas_w, canvas_h = canvas_img.size
    full_prompt = build_full_prompt(class_name, prompt_tag)

    ip_img = None
    if ref_image_path and Path(ref_image_path).exists():
        try:
            ip_img = prepare_reference_image(
                ref_image_path, target_size=512,
                bg_gray=cfg.ref_neutral_bg_gray, pad_ratio=cfg.ref_square_pad_ratio,
            )
            logger.info(f"[{class_name}] ref prepared: {ref_image_path}")
        except Exception as e:
            logger.warning(f"[{class_name}] ref load failed ({e})")
            ip_img = None

    if getattr(pipe, "_v9_ip_loaded", False):
        if ip_img is not None:
            pipe.set_ip_adapter_scale(cfg.ip_adapter_scale)
        else:
            pipe.set_ip_adapter_scale(0.0)
            ip_img = Image.new("RGB", (224, 224), (cfg.ref_neutral_bg_gray,) * 3)

    if is_object:
        cx0, cy0, cx1, cy1 = compute_square_crop(
            bbox, canvas_w, canvas_h,
            cfg.bbox_crop_padding, cfg.bbox_crop_min_pad_px,
        )
    else:
        cx0, cy0, cx1, cy1 = 0, 0, canvas_w, canvas_h

    crop_img = canvas_img.crop((cx0, cy0, cx1, cy1))
    crop_mask_np = binary_mask[cy0:cy1, cx0:cx1]
    crop_w, crop_h = crop_img.size
    if crop_mask_np.sum() == 0:
        logger.warning(f"[{class_name}] mask empty after crop")
        return None

    target = cfg.crop_target_size
    crop_resized = crop_img.resize((target, target), Image.LANCZOS)
    mask_pil = Image.fromarray(crop_mask_np, mode="L")
    mask_resized = mask_pil.resize((target, target), Image.NEAREST)

    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
    extra_kwargs = {}
    if getattr(pipe, "_v9_ip_loaded", False):
        extra_kwargs["ip_adapter_image"] = ip_img

    try:
        with torch.inference_mode():
            result = pipe(
                prompt=full_prompt,
                negative_prompt=NEGATIVE_PROMPT,
                image=crop_resized,
                mask_image=mask_resized,
                strength=cfg.inpaint_strength,
                guidance_scale=cfg.guidance_scale,
                num_inference_steps=cfg.num_inference_steps,
                width=target, height=target,
                generator=generator,
                **extra_kwargs,
            )
        out = result.images[0] if hasattr(result, "images") else result[0]
    except torch.cuda.OutOfMemoryError as e:
        cleanup_memory()
        logger.error(f"[{class_name}] OOM: {e}")
        return None
    except Exception as e:
        cleanup_memory()
        logger.exception(f"[{class_name}] inpaint failed: {e}")
        return None

    out_back = out.resize((crop_w, crop_h), Image.LANCZOS)
    out_arr = np.array(out_back, dtype=np.uint8)
    crop_arr = np.array(crop_img, dtype=np.uint8)

    if cfg.composite_feather_px > 0:
        ksz = cfg.composite_feather_px * 2 + 1
        soft = cv2.GaussianBlur(crop_mask_np, (ksz, ksz), 0)
    else:
        soft = crop_mask_np
    soft_f = (soft.astype(np.float32) / 255.0)[..., None]
    blended = crop_arr.astype(np.float32) * (1.0 - soft_f) + out_arr.astype(np.float32) * soft_f
    blended_arr = np.clip(blended, 0, 255).astype(np.uint8)

    canvas_arr = np.array(canvas_img, dtype=np.uint8).copy()
    canvas_arr[cy0:cy1, cx0:cx1] = blended_arr
    new_canvas = Image.fromarray(canvas_arr)

    cleanup_memory()
    logger.info(
        f"[{class_name}] inpainted crop=({cx0},{cy0},{cx1},{cy1}) "
        f"area_ratio={crop_mask_np.sum() / (255 * crop_w * crop_h):.1%}"
    )
    return new_canvas


def order_classes_for_compositing(color_table, depth_order):
    name_to_pos = {n: i for i, n in enumerate(depth_order)}
    ordered = []
    rest = []
    for ti, e in enumerate(color_table):
        cn = e["class_name"]
        if cn in name_to_pos:
            ordered.append((name_to_pos[cn], ti, e))
        else:
            rest.append((ti, e))
    ordered.sort(key=lambda x: x[0])
    return [(ti, e) for _, ti, e in ordered] + rest


def process_view(
    base_path, seg_path, color_table, out_path, cfg, pipe,
    only_classes=None, skip_classes_without_ref=True,
):
    base_img = Image.open(str(base_path)).convert("RGB")
    seg_img = Image.open(str(seg_path)).convert("RGB")

    base_aligned, seg_aligned = align_base_and_seg(base_img, seg_img)
    seg_arr = np.array(seg_aligned)

    palette = np.array([e["color"] for e in color_table], dtype=np.int32)
    class_idx_map = build_class_index_map(seg_arr, palette, cfg.color_tolerance_l1)

    only_set = set(only_classes) if only_classes else None
    work_list = []
    for ti, entry in order_classes_for_compositing(color_table, cfg.depth_order):
        cn = entry["class_name"]
        if only_set is not None and cn not in only_set:
            continue
        if skip_classes_without_ref and not entry.get("ref_image"):
            continue
        work_list.append((ti, entry))

    if not work_list:
        logger.warning("Нет классов для инпейнта (нет ref'ов или only_classes пуст)")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        base_aligned.save(str(out_path))
        return {"processed": 0, "results": {}, "out_path": str(out_path)}

    canvas = base_aligned.copy()
    results = {}
    for ti, entry in work_list:
        cn = entry["class_name"]
        bin_mask, area_ratio, bbox = build_binary_mask_for_class(
            class_idx_map, ti,
            erode_px=cfg.mask_erode_px, dilate_px=cfg.mask_dilate_px,
        )
        if bbox is None or area_ratio < cfg.min_class_pixel_ratio:
            results[cn] = f"skipped_small (area={area_ratio:.1%})"
            continue
        is_object = cn in cfg.object_classes
        new_canvas = inpaint_one_class(
            pipe=pipe, cfg=cfg, canvas_img=canvas,
            binary_mask=bin_mask, bbox=bbox,
            class_name=cn,
            prompt_tag=entry.get("prompt_tag", f"photorealistic {cn}"),
            ref_image_path=entry.get("ref_image"),
            is_object=is_object,
        )
        if new_canvas is None:
            results[cn] = "failed"
            continue
        canvas = new_canvas
        results[cn] = "inpainted"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    logger.info(f"Final saved: {out_path} | {results}")
    return {
        "processed": sum(1 for v in results.values() if v == "inpainted"),
        "results": results,
        "out_path": str(out_path),
    }


if __name__ == "__main__":
    import argparse, csv, re
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-class", default="sofa")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    table = []
    with open(args.csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        rgb_col = next(c for c in rd.fieldnames if "color_code" in c.lower().replace(" ", "") and "(r,g,b)" in c.lower().replace(" ", ""))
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
            entry = {
                "idx": idx, "class_name": primary,
                "color": (int(m.group(1)), int(m.group(2)), int(m.group(3))),
                "prompt_tag": f"photorealistic {primary}",
                "ref_image": args.ref if (primary == args.ref_class or args.ref_class in names) else None,
            }
            table.append(entry)

    cfg = V9Config()
    pipe = load_pipeline(cfg, hf_token=os.getenv("HF_TOKEN"))
    out = process_view(args.base, args.seg, table, args.out, cfg, pipe,
                       only_classes={args.ref_class}, skip_classes_without_ref=True)
    print(out)
