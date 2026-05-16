# SDXL Style LoRA trainer (UNet-only, DreamBooth-LoRA scheme)

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT / "shared", HERE):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dataset import StyleLoRADataset, collate_fn  # noqa: E402

logger = logging.getLogger("lora_trainer")
logging.basicConfig(
    format="[%(asctime)s] [%(name)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SDXL Style LoRA trainer")
    p.add_argument("--pretrained_model_name_or_path", type=str,
                   default=os.getenv("SDXL_MODEL", "SG161222/RealVisXL_V4.0"))
    p.add_argument("--instance_data_dir", type=str, required=True,
                   help="Папка с тренировочными изображениями")
    p.add_argument("--output_dir", type=str, required=True,
                   help="Куда сохранить LoRA-чекпойнт")
    p.add_argument("--instance_prompt", type=str,
                   default="interior photograph in <s0> style",
                   help="Caption по умолчанию (для изображений без .txt)")

    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--center_crop", action="store_true")
    p.add_argument("--flip_prob", type=float, default=0.0,
                   help="Horizontal flip probability (keep 0.0 for interiors)")

    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--max_train_steps", type=int, default=2000)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="cosine",
                   choices=["constant", "linear", "cosine", "cosine_with_restarts"])
    p.add_argument("--lr_warmup_steps", type=int, default=100)

    p.add_argument("--rank", type=int, default=16,
                   help="LoRA rank. 8-16 for style, 32-64 for subject")
    p.add_argument("--network_alpha", type=int, default=None,
                   help="Defaults to rank if not set")
    p.add_argument("--mixed_precision", type=str, default="bf16",
                   choices=["no", "fp16", "bf16"])
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--use_8bit_adam", action="store_true",
                   help="Use bitsandbytes AdamW8bit")
    p.add_argument("--snr_gamma", type=float, default=5.0,
                   help="Min-SNR-gamma loss reweighting. 0 = disabled.")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--report_to", type=str, default="tensorboard",
                   choices=["none", "tensorboard", "wandb"])

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.network_alpha is None:
        args.network_alpha = args.rank

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output dir: {output_dir}")

    # heavy imports inside function so parse_args() works without torch/diffusers
    import torch
    import torch.nn.functional as F
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        UNet2DConditionModel,
    )
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model_state_dict
    from peft.utils import get_peft_model_state_dict as _gpsd  # type: ignore  # noqa: F401
    from transformers import AutoTokenizer, PretrainedConfig
    from torch.utils.data import DataLoader

    # --- 1. Accelerator ------------------------------------------------------
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=None if args.report_to == "none" else args.report_to,
        project_dir=str(output_dir / "logs"),
    )
    set_seed(args.seed)
    weight_dtype = (
        torch.float16 if args.mixed_precision == "fp16"
        else torch.bfloat16 if args.mixed_precision == "bf16"
        else torch.float32
    )

    logger.info(f"Loading SDXL: {args.pretrained_model_name_or_path}")

    # --- 2. Models -----------------------------------------------------------
    # keep VAE in fp32, bf16/fp16 SDXL-VAE produces NaN on dark regions
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        torch_dtype=torch.float32,
    )
    vae.requires_grad_(False)

    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="unet",
        torch_dtype=weight_dtype,
    )
    unet.requires_grad_(False)

    # Text encoders frozen (UNet-only LoRA); load directly to avoid pipeline vae=None error
    text_encoder_1 = _load_text_encoder(
        args.pretrained_model_name_or_path, "text_encoder", weight_dtype
    )
    text_encoder_2 = _load_text_encoder(
        args.pretrained_model_name_or_path, "text_encoder_2", weight_dtype
    )
    text_encoder_1.requires_grad_(False)
    text_encoder_2.requires_grad_(False)

    tokenizer_1 = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", use_fast=False
    )
    tokenizer_2 = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer_2", use_fast=False
    )

    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )

    # --- 3. LoRA on UNet -----------------------------------------------------
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.network_alpha,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        init_lora_weights="gaussian",
    )
    unet.add_adapter(lora_config)
    try:
        unet.enable_xformers_memory_efficient_attention()
        logger.info("xformers enabled")
    except Exception as e:
        logger.warning(f"xformers not available: {e}")
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
        text_encoder_1.gradient_checkpointing_enable()
        text_encoder_2.gradient_checkpointing_enable()

    # --- 4. Optimizer --------------------------------------------------------
    trainable = [p for p in unet.parameters() if p.requires_grad]  # LoRA params only
    n_train = sum(p.numel() for p in trainable)
    logger.info(f"LoRA trainable params: {n_train:,} (~{n_train/1e6:.2f}M)")

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                trainable, lr=args.learning_rate, betas=(0.9, 0.999),
                weight_decay=1e-2, eps=1e-8,
            )
            logger.info("Optimizer: AdamW8bit (bitsandbytes)")
        except ImportError:
            logger.warning("bitsandbytes not installed, falling back to AdamW")
            optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)

    # --- 5. Dataset ----------------------------------------------------------
    dataset = StyleLoRADataset(
        root=args.instance_data_dir,
        resolution=args.resolution,
        instance_prompt=args.instance_prompt,
        center_crop=args.center_crop,
        flip_prob=args.flip_prob,
    )
    logger.info(f"Dataset: {len(dataset)} images from {args.instance_data_dir}")
    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # --- 6. Prepare with accelerate -----------------------------------------
    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler
    )
    vae.to("cpu")  # keep on CPU, encode() runs in no_grad
    vae.enable_slicing()
    text_encoder_1.to(accelerator.device, dtype=weight_dtype)
    text_encoder_2.to(accelerator.device, dtype=weight_dtype)

    # --- 7. Training loop ----------------------------------------------------
    global_step = 0
    progress_log_every = 25
    logger.info(
        f"Starting training: {args.max_train_steps} steps × "
        f"effective batch {args.train_batch_size * args.gradient_accumulation_steps}"
    )

    while global_step < args.max_train_steps:
        for batch in dataloader:
            with accelerator.accumulate(unet):
                pixel_values_cpu = batch["pixel_values"].to("cpu", dtype=torch.float32)
                with torch.no_grad():
                    latents = vae.encode(pixel_values_cpu).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                    latents = latents.to(accelerator.device, dtype=weight_dtype)

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (bsz,), device=latents.device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                prompt_embeds, pooled_prompt_embeds = _encode_sdxl_prompt(
                    batch["prompts"],
                    tokenizer_1, text_encoder_1,
                    tokenizer_2, text_encoder_2,
                )

                # SDXL conditioning time ids
                add_time_ids = torch.cat(
                    [
                        torch.tensor(list(orig) + list(crop) + list(target),
                                     dtype=weight_dtype, device=accelerator.device).unsqueeze(0)
                        for orig, crop, target in zip(
                            batch["original_sizes"],
                            batch["crop_top_lefts"],
                            batch["target_sizes"],
                        )
                    ],
                    dim=0,
                )
                added_cond_kwargs = {"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids}

                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs,
                ).sample

                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="none")
                loss = loss.mean(dim=list(range(1, loss.ndim)))

                if args.snr_gamma > 0:
                    snr = _compute_snr(noise_scheduler, timesteps)
                    mse_weights = (
                        torch.stack([snr, args.snr_gamma * torch.ones_like(timesteps)], dim=1)
                        .min(dim=1).values / snr
                    )
                    loss = loss * mse_weights

                loss = loss.mean()
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                if global_step % progress_log_every == 0:
                    logger.info(
                        f"step={global_step}/{args.max_train_steps} "
                        f"loss={loss.item():.4f} lr={lr_scheduler.get_last_lr()[0]:.2e}"
                    )

                if global_step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                    _save_lora_state(unet, output_dir / f"checkpoint-{global_step}")

                if global_step >= args.max_train_steps:
                    break

    # --- 8. Final checkpoint -------------------------------------------------
    if accelerator.is_main_process:
        _save_lora_state(accelerator.unwrap_model(unet), output_dir)
        logger.info(f"Done. Final LoRA saved to {output_dir / 'pytorch_lora_weights.safetensors'}")

    accelerator.end_training()


def _load_text_encoder(repo: str, subfolder: str, dtype):
    from transformers import CLIPTextModel, CLIPTextModelWithProjection
    cls = CLIPTextModelWithProjection if subfolder == "text_encoder_2" else CLIPTextModel
    return cls.from_pretrained(repo, subfolder=subfolder, torch_dtype=dtype)


def _encode_sdxl_prompt(prompts, tok1, enc1, tok2, enc2):
    import torch
    prompt_embeds_list = []
    pooled = None
    for tok, enc in [(tok1, enc1), (tok2, enc2)]:
        ids = tok(
            prompts, padding="max_length", max_length=tok.model_max_length,
            truncation=True, return_tensors="pt",
        ).input_ids.to(enc.device)
        out = enc(ids, output_hidden_states=True)
        hs = out.hidden_states[-2]  # penultimate hidden state for SDXL
        prompt_embeds_list.append(hs)
        if hasattr(out, "text_embeds"):
            pooled = out.text_embeds  # из text_encoder_2 — pooled
    prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
    return prompt_embeds, pooled


def _compute_snr(scheduler, timesteps):
    import torch
    alphas_cumprod = scheduler.alphas_cumprod.to(timesteps.device)
    sqrt_alphas = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    return (sqrt_alphas / sqrt_one_minus) ** 2


def _save_lora_state(unet, target_dir: Path) -> None:
    from peft.utils import get_peft_model_state_dict
    from diffusers.utils import convert_state_dict_to_diffusers
    from safetensors.torch import save_file

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    unet_lora_state = get_peft_model_state_dict(unet)
    unet_lora_state = convert_state_dict_to_diffusers(unet_lora_state)
    out = target_dir / "pytorch_lora_weights.safetensors"
    save_file(unet_lora_state, str(out))
    logger.info(f"  saved {out} ({len(unet_lora_state)} tensors)")


if __name__ == "__main__":
    main()
