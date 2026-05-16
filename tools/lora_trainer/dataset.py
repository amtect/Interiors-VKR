# Dataset for SDXL Style LoRA training

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Training images folder not found: {folder}")
    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise ValueError(f"No images found in {folder} (extensions: {IMAGE_EXTS})")
    return files


def _read_caption(image_path: Path, default: str) -> str:
    """Читает .txt с тем же stem или возвращает default."""
    txt = image_path.with_suffix(".txt")
    if txt.exists():
        try:
            text = txt.read_text(encoding="utf-8").strip()
            if text:
                return text
        except Exception:
            pass
    return default


class StyleLoRADataset(Dataset):
    """Dataset for SDXL Style LoRA training. Supports per-image .txt captions or a single instance_prompt."""

    def __init__(
        self,
        root: str | Path,
        resolution: int = 1024,
        instance_prompt: str = "interior photograph",
        center_crop: bool = False,
        flip_prob: float = 0.0,
    ):
        self.root = Path(root)
        self.resolution = int(resolution)
        if self.resolution <= 0 or self.resolution % 8 != 0:
            raise ValueError(
                f"resolution must be positive and divisible by 8, got {resolution}"
            )
        self.instance_prompt = instance_prompt
        self.center_crop = center_crop
        self.flip_prob = float(flip_prob)
        if not (0.0 <= self.flip_prob <= 1.0):
            raise ValueError(f"flip_prob must be in [0, 1], got {flip_prob}")

        self.images = _list_images(root)

        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        path = self.images[idx]
        image = Image.open(path).convert("RGB")
        original_w, original_h = image.size

        # resize so shortest side = resolution
        scale = self.resolution / min(original_w, original_h)
        new_w = max(self.resolution, int(round(original_w * scale)))
        new_h = max(self.resolution, int(round(original_h * scale)))
        image = image.resize((new_w, new_h), Image.BICUBIC)

        # crop to resolution x resolution
        if self.center_crop:
            top = (new_h - self.resolution) // 2
            left = (new_w - self.resolution) // 2
        else:
            top = random.randint(0, new_h - self.resolution)
            left = random.randint(0, new_w - self.resolution)
        image = image.crop((left, top, left + self.resolution, top + self.resolution))

        if self.flip_prob > 0 and random.random() < self.flip_prob:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            left = new_w - left - self.resolution

        pixel_values = self.normalize(image)

        prompt = _read_caption(path, self.instance_prompt)

        return {
            "pixel_values": pixel_values,
            "prompt": prompt,
            "original_size": (original_h, original_w),
            "crop_top_left": (top, left),
            "target_size": (self.resolution, self.resolution),
        }


def collate_fn(batch: list[dict]) -> dict:
    """Collate batch for DataLoader."""
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "prompts": [b["prompt"] for b in batch],
        "original_sizes": [b["original_size"] for b in batch],
        "crop_top_lefts": [b["crop_top_left"] for b in batch],
        "target_sizes": [b["target_size"] for b in batch],
    }
