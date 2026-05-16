# render_pipeline

Pipeline for generating photorealistic interior renders from Revit BIM exports. Input: Canny edge maps + semantic segmentation masks. Output: finished renders via SDXL + ControlNet + inpainting.

Three microservices run in sequence:

1. **mask_processor** — inverts Canny maps for ControlNet, cleans semantic masks with morphological ops
2. **render_generator** — generates base render using SDXL + ControlNet Canny
3. **inpainting** — refines materials per semantic class using SDXL Inpainting + IP-Adapter

An orchestrator ties all three together.

## Requirements

- Docker + Docker Compose
- NVIDIA GPU with 8+ GB VRAM (tested on RTX 3070 8 GB)
- HuggingFace account (free, needed for model downloads)

## Setup

```bash
cp .env.example .env
# fill in HF_TOKEN — get it at https://huggingface.co/settings/tokens
```

Put Revit exports in `data/`:

```
data/
├── canny/        # Canny edge maps (*_canny.png)
├── semantic/     # semantic segmentation maps (*_semseg.png)
├── original/     # optional: low-poly renders for smoke-test
└── color_coding_semantic_segmentation_classes.csv
```

File naming convention: `<apartment>_<view>_<room>.png`, e.g. `393_01_Bedroom_canny.png`. Files are matched by base name across folders.

## Run

```bash
docker compose up --build
```

First run downloads ~12 GB of model weights. After all services are healthy:

```bash
# run full pipeline on all views
curl -X POST http://localhost:8000/run -H "Content-Type: application/json" -d '{}'

# single view
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"base_name": "393_01_Bedroom"}'

# with custom prompt and seed
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"base_name": "393_01_Bedroom", "prompt": "scandinavian bedroom, oak floor", "seed": 42}'

# check service status
curl http://localhost:8000/status
```

## Web UI

After mask_processor and render_generator finish, open **http://localhost:8003/**. From there you can upload reference images per material class and run inpainting on all views of an apartment at once.

## Key environment variables

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | — | HuggingFace token (required) |
| `HF_CACHE_DIR` | `./hf_cache` | Where to cache model weights |
| `SDXL_MODEL` | `SG161222/RealVisXL_V4.0` | Base SDXL model |
| `ENABLE_SEG_CONTROLNET` | `false` | Second ControlNet for segmentation (needs 12+ GB VRAM) |
| `OUTPUT_SIZE` | `768` | Max render side in pixels |
| `USE_SEQUENTIAL_OFFLOAD` | `true` | Sequential CPU offload for 8 GB VRAM |
| `LORA_PATH` | — | Path to LoRA weights, optional |
| `ENABLE_IP_ADAPTER` | `true` | IP-Adapter for material reference images |

All parameters can be overridden in `.env` — see `.env.example` for the full list.

## Calling services individually

```bash
curl -X POST http://localhost:8001/process -H "Content-Type: application/json" -d '{}'
curl -X POST http://localhost:8002/generate -H "Content-Type: application/json" -d '{}'
curl -X POST http://localhost:8003/inpaint -H "Content-Type: application/json" -d '{}'
```

## LoRA training

Fine-tune SDXL on your own interiors to match a specific style:

```bash
docker compose --profile training run --rm lora_trainer \
    --instance_data_dir /data/lora_training/my_style \
    --output_dir /data/lora_training/output/my_lora \
    --instance_prompt "interior photograph in <s0> style" \
    --rank 16 --max_train_steps 2000 --resolution 1024
```

Then set `LORA_PATH` in `.env` and restart render_generator. Multiple LoRAs can be separated by `;`.

## Tests

```bash
pytest tests/ -v
```

## Notes

- `.env` is in `.gitignore` — don't commit tokens
- On 8 GB VRAM `ENABLE_SEG_CONTROLNET=true` will OOM — needs 12+ GB
- IP-Adapter needs `ENABLE_IP_ADAPTER=true` in `.env` to use reference images from the UI
- All generated artifacts are tracked in `data/output/metadata_registry.sqlite`
