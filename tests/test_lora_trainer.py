# Tests for LoRA trainer — dataset, parse_args, validation

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "lora_trainer"))
sys.path.insert(0, str(ROOT / "shared"))


def _make_test_image(path: Path, w: int, h: int, color=(180, 100, 60)) -> None:
    from PIL import Image
    img = Image.new("RGB", (w, h), color)
    img.save(path)


def _make_test_dataset(tmp_dir: Path, count: int = 5, sizes=None) -> Path:
    sizes = sizes or [(1200, 800), (1024, 1024), (900, 1200), (1800, 900), (768, 768)]
    for i in range(count):
        w, h = sizes[i % len(sizes)]
        _make_test_image(tmp_dir / f"img_{i:03d}.png", w, h)
    return tmp_dir


def test_dataset_loads_files():
    from dataset import StyleLoRADataset
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_test_dataset(tmp_path, count=3)
        ds = StyleLoRADataset(root=tmp_path, resolution=512)
        assert len(ds) == 3


def test_dataset_resize_crop_correct_shape():
    """Each item should be 3xRxR after crop."""
    import torch
    from dataset import StyleLoRADataset
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_test_dataset(tmp_path, count=3, sizes=[(900, 1500), (1024, 1024), (2000, 800)])
        ds = StyleLoRADataset(root=tmp_path, resolution=512)
        for i in range(len(ds)):
            item = ds[i]
            assert item["pixel_values"].shape == (3, 512, 512), \
                f"item {i} shape: {item['pixel_values'].shape}"
            # Normalized to [-1, 1]
            assert item["pixel_values"].min() >= -1.0 - 1e-6
            assert item["pixel_values"].max() <= 1.0 + 1e-6


def test_dataset_caption_from_txt():
    """Если рядом с картинкой лежит .txt, его содержимое = caption."""
    from dataset import StyleLoRADataset
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        img_path = tmp_path / "img_001.png"
        _make_test_image(img_path, 1024, 1024)
        (tmp_path / "img_001.txt").write_text(
            "scandinavian bedroom, oak floor", encoding="utf-8"
        )
        ds = StyleLoRADataset(
            root=tmp_path, resolution=512,
            instance_prompt="default prompt",
        )
        assert ds[0]["prompt"] == "scandinavian bedroom, oak floor"


def test_dataset_default_prompt_when_no_txt():
    from dataset import StyleLoRADataset
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_test_image(tmp_path / "no_caption.png", 1024, 1024)
        ds = StyleLoRADataset(
            root=tmp_path, resolution=512,
            instance_prompt="interior in <s0> style",
        )
        assert ds[0]["prompt"] == "interior in <s0> style"


def test_dataset_empty_folder_raises():
    from dataset import StyleLoRADataset
    with tempfile.TemporaryDirectory() as tmp:
        try:
            StyleLoRADataset(root=tmp, resolution=512)
        except ValueError:
            return
        raise AssertionError("Should raise ValueError on empty folder")


def test_dataset_missing_folder_raises():
    from dataset import StyleLoRADataset
    try:
        StyleLoRADataset(root="/nonexistent/path/xyz", resolution=512)
    except FileNotFoundError:
        return
    raise AssertionError("Should raise FileNotFoundError")


def test_dataset_resolution_must_be_multiple_of_8():
    from dataset import StyleLoRADataset
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_test_image(tmp_path / "x.png", 1024, 1024)
        for bad in [0, -1, 100, 1023]:
            try:
                StyleLoRADataset(root=tmp_path, resolution=bad)
            except ValueError:
                continue
            raise AssertionError(f"resolution={bad} should raise ValueError")


def test_dataset_flip_prob_validated():
    from dataset import StyleLoRADataset
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_test_image(tmp_path / "x.png", 1024, 1024)
        for bad in [-0.1, 1.1, 5]:
            try:
                StyleLoRADataset(root=tmp_path, resolution=512, flip_prob=bad)
            except ValueError:
                continue
            raise AssertionError(f"flip_prob={bad} should raise ValueError")


def test_dataset_collate():
    import torch
    from dataset import StyleLoRADataset, collate_fn
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_test_dataset(tmp_path, count=4)
        ds = StyleLoRADataset(root=tmp_path, resolution=512)
        batch = collate_fn([ds[i] for i in range(4)])
        assert batch["pixel_values"].shape == (4, 3, 512, 512)
        assert len(batch["prompts"]) == 4
        assert len(batch["original_sizes"]) == 4


def test_parse_args_defaults():
    import train as trainer
    sys.argv = [
        "train.py",
        "--instance_data_dir", "/tmp/x",
        "--output_dir", "/tmp/y",
    ]
    args = trainer.parse_args()
    assert args.rank == 16
    assert args.network_alpha is None  # подставится в main() = rank
    assert args.resolution == 1024
    assert args.max_train_steps == 2000
    assert args.learning_rate == 1e-4


def test_parse_args_required_fields():
    """Missing --instance_data_dir or --output_dir should give SystemExit."""
    import train as trainer
    sys.argv = ["train.py"]
    try:
        trainer.parse_args()
    except SystemExit:
        return
    raise AssertionError("argparse should require --instance_data_dir/--output_dir")


def test_parse_args_validates_choices():
    """Invalid --lr_scheduler should give SystemExit."""
    import train as trainer
    sys.argv = [
        "train.py",
        "--instance_data_dir", "/tmp/x",
        "--output_dir", "/tmp/y",
        "--lr_scheduler", "invalid_choice",
    ]
    try:
        trainer.parse_args()
    except SystemExit:
        return
    raise AssertionError("argparse should reject unknown lr_scheduler")


if __name__ == "__main__":
    funcs = [
        v for k, v in list(globals().items())
        if k.startswith("test_") and callable(v)
    ]
    passed = 0
    failed = []
    for fn in funcs:
        try:
            fn()
            passed += 1
            print(f"  OK {fn.__name__}")
        except AssertionError as e:
            failed.append((fn.__name__, str(e)))
            print(f"  FAIL {fn.__name__}: {e}")
        except ImportError as e:
            failed.append((fn.__name__, f"ImportError: {e}"))
            print(f"  SKIP {fn.__name__}: {e} (missing dependencies)")
        except Exception as e:
            failed.append((fn.__name__, f"{type(e).__name__}: {e}"))
            print(f"  FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed} passed, {len(failed)} failed/skipped")
    sys.exit(0 if not failed else 1)
