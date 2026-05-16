# Base render generation service — SDXL + ControlNet Canny (optionally + Seg)

import gc
import os
import sys
from pathlib import Path
from typing import Any, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from huggingface_hub import login
from pydantic import BaseModel
from PIL import Image

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")

sys.path.insert(0, "/app/shared")
from utils import (  # noqa: E402
    setup_logger,
    index_directory,
    base_name_from_path,
    make_artifact_name,
    parse_filename_metadata,
    register_file,
    scan_and_rebuild_registry,
    DB_PATH,
    init_registry,
)

logger = setup_logger("render_generator")
app = FastAPI(title="Render Generator (SDXL + ControlNet)", version="4.0.0")

OUTPUT_ROOT = os.getenv("OUTPUT_ROOT", "/data/output")
ORIGINAL_DIR = os.getenv("ORIGINAL_DIR", "/data/original")
CANNY_DIR = os.getenv("CANNY_DIR", "/data/canny")
SEMANTIC_RAW_DIR = os.getenv("SEMSEG_DIR", "/data/semantic")
CANNY_IN = os.getenv("CANNY_IN", "/data/output/processed_masks/canny_inv")
SEMANTIC_IN = os.getenv("SEMANTIC_IN", "/data/output/processed_masks/semantic")
RENDER_OUT = os.getenv("RENDER_OUT", "/data/output/base_render")
CANNY_INV_DIR = os.getenv("INVERTED_DIR", os.path.join(OUTPUT_ROOT, "processed_masks/canny_inv"))
CANNY_BIN_DIR = os.getenv("BIN_DIR", os.path.join(OUTPUT_ROOT, "processed_masks/canny"))
SEMANTIC_CLEAN_DIR = os.getenv("SEMSEG_CLEAN_DIR", os.path.join(OUTPUT_ROOT, "processed_masks/semantic"))
FINAL_OUT = os.getenv("FINAL_OUT", "/data/output/final_render")
BACKUP_DIR = os.getenv("BACKUP_DIR", "/data/output/backups")

SDXL_MODEL = os.getenv("SDXL_MODEL", "SG161222/RealVisXL_V4.0")
CONTROLNET_CANNY_ID = os.getenv("CONTROLNET_CANNY_ID", "diffusers/controlnet-canny-sdxl-1.0")
CONTROLNET_SEG_ID = os.getenv(
    "CONTROLNET_SEG_ID", "SargeZT/sdxl-controlnet-seg"
)
ENABLE_SEG_CONTROLNET = os.getenv("ENABLE_SEG_CONTROLNET", "false").lower() == "true"

# multiple LoRAs can be passed separated by ";"
LORA_PATH = os.getenv("LORA_PATH", "").strip()
LORA_SCALE = float(os.getenv("LORA_SCALE", "0.7"))

DEFAULT_PROMPT = os.getenv(
    "DEFAULT_PROMPT",
    "photorealistic empty interior photograph, "
    "modern apartment, bare walls, clean composition, "
    "natural daylight from window, soft shadows, "
    "detailed building materials, architectural photography, "
    "minimalist staging, no decoration, no furniture beyond floor plan, "
    "8k, sharp focus, professional interior design",
)
NEGATIVE_PROMPT = os.getenv(
    "NEGATIVE_PROMPT",
    "vase, decorative vase, flowerpot, potted plant, hanging plant, "
    "indoor plant, flowers, bouquet, "
    "balcony, terrace, additional balcony, balcony railing, "
    "books, decorative items, ornaments, knick-knacks, "
    "paintings, framed picture, wall art, "
    "lamp on table, candles, decor objects, clutter, "
    "extra furniture, additional sofa, additional chair, "
    "blurry, low quality, distorted, cartoon, painting style, illustration, "
    "warped geometry, bad perspective, deformed walls, crooked lines, "
    "text, watermark, oversaturated, overexposed, "
    "people, person, animal, pet, "
    "messy, cluttered room",
)

GUIDANCE_SCALE = float(os.getenv("GUIDANCE_SCALE", "6.5"))
CONTROLNET_CANNY_SCALE = float(os.getenv("CONTROLNET_CANNY_SCALE", "0.85"))
CONTROLNET_SEG_SCALE = float(os.getenv("CONTROLNET_SEG_SCALE", "0.45"))
NUM_STEPS = int(os.getenv("NUM_STEPS", "22"))
SEED = int(os.getenv("SEED", "42"))
OUTPUT_SIZE = int(os.getenv("OUTPUT_SIZE", "768"))
USE_CPU_OFFLOAD = os.getenv("USE_CPU_OFFLOAD", "true").lower() == "true"
USE_SEQUENTIAL_OFFLOAD = os.getenv("USE_SEQUENTIAL_OFFLOAD", "true").lower() == "true"
USE_VAE_SLICING = os.getenv("USE_VAE_SLICING", "true").lower() == "true"
USE_KARRAS_SIGMAS = os.getenv("USE_KARRAS_SIGMAS", "true").lower() == "true"

MIN_OUTPUT_SIZE = 640
MAX_OUTPUT_SIZE = 1280
SAFE_DEFAULT_SIZE = 768

for p in [
    OUTPUT_ROOT, RENDER_OUT, CANNY_IN, SEMANTIC_IN,
    CANNY_INV_DIR, CANNY_BIN_DIR, SEMANTIC_CLEAN_DIR,
    FINAL_OUT, BACKUP_DIR,
]:
    Path(p).mkdir(parents=True, exist_ok=True)

init_registry(DB_PATH)

if HF_TOKEN:
    try:
        login(token=HF_TOKEN)
        logger.info("Logged in to Hugging Face Hub")
    except Exception as e:
        logger.error(f"HF login failed: {e}")

_pipeline = None


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def round_to_64(value: int) -> int:
    return int(round(value / 64.0)) * 64


def compute_target_size(src_w: int, src_h: int, max_side: int) -> tuple[int, int]:
    """
    Сохраняет аспект исходника, упирается в max_side по большей стороне,
    округляет обе стороны до кратных 64. Не выходит за MIN/MAX_OUTPUT_SIZE.
    """
    max_side = max(MIN_OUTPUT_SIZE, min(MAX_OUTPUT_SIZE, max_side))
    if src_w >= src_h:
        new_w = max_side
        new_h = round_to_64(int(src_h * (max_side / src_w)))
    else:
        new_h = max_side
        new_w = round_to_64(int(src_w * (max_side / src_h)))
    new_w = max(MIN_OUTPUT_SIZE, min(MAX_OUTPUT_SIZE, round_to_64(new_w)))
    new_h = max(MIN_OUTPUT_SIZE, min(MAX_OUTPUT_SIZE, round_to_64(new_h)))
    return new_w, new_h


def get_pipeline():
    """Lazy-load SDXL + ControlNet pipeline."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    from diffusers import (
        StableDiffusionXLControlNetPipeline,
        ControlNetModel,
        DPMSolverMultistepScheduler,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    logger.info(f"Loading SDXL base: {SDXL_MODEL}")
    logger.info(f"Loading Canny ControlNet: {CONTROLNET_CANNY_ID}")

    canny_cn = ControlNetModel.from_pretrained(
        CONTROLNET_CANNY_ID, torch_dtype=dtype, token=HF_TOKEN, use_safetensors=True
    )

    controlnets: Any = canny_cn
    if ENABLE_SEG_CONTROLNET and CONTROLNET_SEG_ID:
        logger.info(f"Loading Seg ControlNet (Multi-CN mode): {CONTROLNET_SEG_ID}")
        seg_cn = ControlNetModel.from_pretrained(
            CONTROLNET_SEG_ID, torch_dtype=dtype, token=HF_TOKEN, use_safetensors=True
        )
        controlnets = [canny_cn, seg_cn]

    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        SDXL_MODEL,
        controlnet=controlnets,
        torch_dtype=dtype,
        token=HF_TOKEN,
        use_safetensors=True,
        variant="fp16" if dtype == torch.float16 else None,
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="dpmsolver++",
        use_karras_sigmas=USE_KARRAS_SIGMAS,
    )

    if LORA_PATH:
        paths = [p.strip() for p in LORA_PATH.split(";") if p.strip()]
        for i, p in enumerate(paths):
            adapter_name = f"style_{i}"
            try:
                logger.info(f"Loading LoRA #{i}: {p} (scale={LORA_SCALE})")
                pipe.load_lora_weights(p, adapter_name=adapter_name)
            except Exception as e:
                logger.error(f"LoRA load failed for {p}: {e}")
        try:
            adapters = [f"style_{i}" for i in range(len(paths))]
            pipe.set_adapters(adapters, adapter_weights=[LORA_SCALE] * len(paths))
            logger.info(f"Active LoRA adapters: {adapters} @ scale={LORA_SCALE}")
        except Exception as e:
            logger.warning(f"set_adapters failed: {e}")

    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    if device == "cuda":
        if USE_SEQUENTIAL_OFFLOAD:
            pipe.enable_sequential_cpu_offload()
            logger.info("Sequential CPU offload enabled (slowest, smallest VRAM)")
        elif USE_CPU_OFFLOAD:
            pipe.enable_model_cpu_offload()
            logger.info("Model CPU offload enabled")
        else:
            pipe = pipe.to(device)

        if USE_VAE_SLICING and hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
    else:
        pipe = pipe.to(device)

    _pipeline = pipe
    multi = "MULTI (Canny+Seg)" if ENABLE_SEG_CONTROLNET else "SINGLE (Canny)"
    logger.info(
        f"SDXL pipeline loaded: device={device} dtype={dtype} "
        f"controlnet={multi} model_offload={USE_CPU_OFFLOAD} "
        f"seq_offload={USE_SEQUENTIAL_OFFLOAD}"
    )
    return _pipeline


def load_canny(canny_path: Path, target_size: tuple[int, int]) -> Image.Image:
    """Load Canny image, resize with NEAREST, return RGB."""
    img = Image.open(canny_path).convert("L").resize(target_size, Image.NEAREST)
    return img.convert("RGB")


def load_semantic(seg_path: Path, target_size: tuple[int, int]) -> Image.Image:
    """Load semantic map, resize with NEAREST."""
    return Image.open(seg_path).convert("RGB").resize(target_size, Image.NEAREST)


def _render_at_size(
    canny_path: Path,
    seg_path: Optional[Path],
    prompt: str,
    used_seed: int,
    max_side: int,
    logical_name: str,
) -> str:
    """Один проход рендера на заданном максимальном размере по большей стороне."""
    pipe = get_pipeline()

    with Image.open(canny_path) as src:
        src_w, src_h = src.size
    target_w, target_h = compute_target_size(src_w, src_h, max_side)

    canny_img = load_canny(canny_path, (target_w, target_h))
    generator = torch.Generator(device="cpu").manual_seed(used_seed)

    if ENABLE_SEG_CONTROLNET and seg_path and seg_path.exists():
        seg_img = load_semantic(seg_path, (target_w, target_h))
        control_image: Any = [canny_img, seg_img]
        control_scale: Any = [CONTROLNET_CANNY_SCALE, CONTROLNET_SEG_SCALE]
        cn_mode = "Canny+Seg"
    else:
        control_image = canny_img
        control_scale = CONTROLNET_CANNY_SCALE
        cn_mode = "Canny"

    logger.info(
        f"Generate {logical_name} | size={target_w}x{target_h} | "
        f"steps={NUM_STEPS} | guidance={GUIDANCE_SCALE} | "
        f"controlnet={cn_mode} | seed={used_seed}"
    )

    cleanup_memory()
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=control_image,
            controlnet_conditioning_scale=control_scale,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=NUM_STEPS,
            width=target_w,
            height=target_h,
            generator=generator,
        )
    out_image = result.images[0].copy()
    del result, control_image, canny_img
    cleanup_memory()
    out_path = Path(RENDER_OUT) / make_artifact_name(logical_name, "_base")
    out_image.save(str(out_path), optimize=True)

    meta = parse_filename_metadata(f"{logical_name}.png")
    meta = {k: v for k, v in meta.items() if k != "base_name"}
    register_file(logical_name, "base_render", str(out_path), **meta)

    logger.info(f"Saved base render: {out_path}")
    return str(out_path)


def generate_one(
    canny_path: Path,
    base_name: str,
    prompt: str,
    seg_path: Optional[Path] = None,
    seed: Optional[int] = None,
) -> str:
    """Generate with automatic OOM fallback to smaller size."""
    cleanup_memory()
    used_seed = seed if seed is not None else SEED
    logical_name = base_name_from_path(canny_path)

    current_size = OUTPUT_SIZE
    while True:
        try:
            return _render_at_size(
                canny_path, seg_path, prompt, used_seed, current_size, logical_name
            )
        except torch.cuda.OutOfMemoryError as e:
            cleanup_memory()
            if current_size > MIN_OUTPUT_SIZE:
                fallback = max(MIN_OUTPUT_SIZE, int(current_size * 0.75))
                fallback = (fallback // 64) * 64
                logger.warning(
                    f"OOM at max_side={current_size}, retrying at {fallback}"
                )
                current_size = fallback
                continue
            raise RuntimeError(
                f"CUDA OOM on {logical_name} even at max_side={MIN_OUTPUT_SIZE}: {e}"
            ) from e
        finally:
            cleanup_memory()


def sync_registry() -> dict[str, Any]:
    return scan_and_rebuild_registry(
        original_dir=ORIGINAL_DIR,
        canny_dir=CANNY_DIR,
        semantic_dir=SEMANTIC_RAW_DIR,
        canny_inv_dir=CANNY_INV_DIR,
        canny_bin_dir=CANNY_BIN_DIR,
        semantic_clean_dir=SEMANTIC_CLEAN_DIR,
        base_render_dir=RENDER_OUT,
        final_render_dir=FINAL_OUT,
        backup_dir=BACKUP_DIR,
        db_path=DB_PATH,
    )


class GenerateRequest(BaseModel):
    base_name: Optional[str] = None
    prompt: Optional[str] = None
    seed: Optional[int] = None
    sync_registry: bool = False


class GenerateResult(BaseModel):
    generated: int
    render_paths: list[str]
    errors: list[str]
    registry_sync: Optional[dict[str, Any]] = None


@app.get("/")
async def root():
    return {"message": "Render Generator (SDXL + ControlNet)"}


@app.get("/health")
async def health():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_total = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
        if device == "cuda"
        else 0
    )
    return JSONResponse(
        content={
            "status": "healthy",
            "device": device,
            "vram_gb": round(vram_total, 1),
            "sdxl_model": SDXL_MODEL,
            "controlnet_canny": CONTROLNET_CANNY_ID,
            "multi_controlnet": ENABLE_SEG_CONTROLNET,
            "controlnet_seg": CONTROLNET_SEG_ID if ENABLE_SEG_CONTROLNET else None,
            "output_size_max": OUTPUT_SIZE,
            "steps": NUM_STEPS,
            "model_offload": USE_CPU_OFFLOAD,
            "sequential_offload": USE_SEQUENTIAL_OFFLOAD,
            "registry": DB_PATH,
            "canny_in": CANNY_IN,
            "render_out": RENDER_OUT,
        }
    )


@app.post("/generate", response_model=GenerateResult)
def generate(req: GenerateRequest = GenerateRequest()):
    canny_idx = index_directory(CANNY_IN)
    if not canny_idx:
        raise HTTPException(
            404, f"No processed canny masks in {CANNY_IN}. Run mask_processor first."
        )

    seg_idx = index_directory(SEMANTIC_IN) if ENABLE_SEG_CONTROLNET else {}

    if req.base_name:
        if req.base_name not in canny_idx:
            raise HTTPException(
                404, f"Canny for base_name '{req.base_name}' not found in {CANNY_IN}"
            )
        names_to_process = [req.base_name]
    else:
        names_to_process = sorted(canny_idx.keys())

    prompt = req.prompt or DEFAULT_PROMPT
    render_paths: list[str] = []
    errors: list[str] = []

    for base_name in names_to_process:
        try:
            seg_path = seg_idx.get(base_name)
            render_path = generate_one(
                canny_idx[base_name], base_name, prompt, seg_path, req.seed
            )
            render_paths.append(render_path)
        except Exception as e:
            msg = f"{base_name}: {e}"
            errors.append(msg)
            logger.exception(f"Generation error for {base_name}: {e}")

    registry_sync: Optional[dict[str, Any]] = None
    if req.sync_registry:
        registry_sync = sync_registry()

    return GenerateResult(
        generated=len(render_paths),
        render_paths=render_paths,
        errors=errors,
        registry_sync=registry_sync,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8002")))
