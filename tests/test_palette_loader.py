# Tests for ADE20K palette parser from inpainting/app.py

import sys
import csv
import io
import tempfile
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT / "services" / "inpainting"))

import importlib.util

os.environ.setdefault("OUTPUT_ROOT", tempfile.mkdtemp())
os.environ.setdefault("METADATA_DB", os.path.join(tempfile.mkdtemp(), "test.sqlite"))
os.environ.setdefault("REFS_DIR", tempfile.mkdtemp())
os.environ.setdefault("CSV_PATH", "/nonexistent")
os.environ.setdefault("PROMPT_OVERRIDES_PATH", "/nonexistent")
os.environ.setdefault("HF_TOKEN", "")

APP_PATH = ROOT / "services" / "inpainting" / "app.py"
spec = importlib.util.spec_from_file_location("inpaint_app", APP_PATH)
inpaint_app = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(inpaint_app)
except Exception as e:
    print(f"Не удалось загрузить app.py (нужны torch/diffusers): {e}")
    print("Тесты парсера палитры пропущены — запусти их внутри Docker-окружения inpainting.")
    sys.exit(0)

load_color_table = inpaint_app.load_color_table
_parse_rgb = inpaint_app._parse_rgb


def test_parse_rgb_simple():
    assert _parse_rgb("(120, 120, 120)") == (120, 120, 120)


def test_parse_rgb_no_spaces():
    assert _parse_rgb("(80,50,50)") == (80, 50, 50)


def test_parse_rgb_extra_space():
    """Real ADE20K CSV sometimes has space before comma."""
    assert _parse_rgb("(255 ,82, 0)") == (255, 82, 0)


def test_parse_rgb_leading_zero():
    """CSV sometimes has leading zeros like '(0250, 10, 15)'."""
    assert _parse_rgb("(0250, 10, 15)") == (250, 10, 15)


def test_parse_rgb_garbage():
    assert _parse_rgb("not rgb") is None
    assert _parse_rgb("") is None


ADE_SAMPLE = """Idx,Ratio,Train,Val,Stuff,"Color_Code (R,G,B)",Color_Code(hex),Color,Name
1,0.1576,11664,1172,1,"(120, 120, 120)",#787878,,wall
2,0.1072,6046,612,1,"(180, 120, 120)",#B47878,,building;edifice
4,0.0621,9336,917,1,"(80, 50, 50)",#503232,,floor;flooring
8,0.0231,1906,199,0,"(204, 5, 255)",#CC05FF,,bed
20,0.0103,3261,318,0,"(204, 70, 3)",#CC4603,,chair
"""


def _write_temp_csv(content: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def test_load_basic_ade20k():
    path = _write_temp_csv(ADE_SAMPLE)
    try:
        table = load_color_table(path)
    finally:
        os.unlink(path)
    assert len(table) == 5
    # порядок строк должен сохраниться
    assert table[0]["class_name"] == "wall"
    assert table[0]["color"] == (120, 120, 120)
    assert table[0]["is_stuff"] is True
    assert table[0]["aliases"] == []
    assert table[0]["idx"] == 1


def test_aliases_extraction():
    path = _write_temp_csv(ADE_SAMPLE)
    try:
        table = load_color_table(path)
    finally:
        os.unlink(path)
    building = next(c for c in table if c["class_name"] == "building")
    assert building["aliases"] == ["edifice"]
    floor = next(c for c in table if c["class_name"] == "floor")
    assert floor["aliases"] == ["flooring"]


def test_stuff_things_classification():
    path = _write_temp_csv(ADE_SAMPLE)
    try:
        table = load_color_table(path)
    finally:
        os.unlink(path)
    is_stuff = {c["class_name"]: c["is_stuff"] for c in table}
    assert is_stuff["wall"] is True
    assert is_stuff["building"] is True
    assert is_stuff["floor"] is True
    assert is_stuff["bed"] is False
    assert is_stuff["chair"] is False


def test_default_prompt_generated():
    path = _write_temp_csv(ADE_SAMPLE)
    try:
        table = load_color_table(path)
    finally:
        os.unlink(path)
    chair = next(c for c in table if c["class_name"] == "chair")
    assert "chair" in chair["prompt_tag"]


def test_skip_invalid_rows():
    """Rows with invalid RGB should be skipped without error."""
    bad = (
        ADE_SAMPLE
        + '999,0,0,0,0,"not_rgb",#000000,,bogus\n'
        + ',,,,,,,,\n'  # пустая
    )
    path = _write_temp_csv(bad)
    try:
        table = load_color_table(path)
    finally:
        os.unlink(path)
    assert len(table) == 5  # битые строки скипнулись
    assert all(c["class_name"] != "bogus" for c in table)


def test_real_csv_if_present():
    """Optional: if full CSV exists in data/, check we get >= 100 classes."""
    real_csv = ROOT / "data" / "color_coding_semantic_segmentation_classes.csv"
    if not real_csv.exists():
        return
    table = load_color_table(str(real_csv))
    assert len(table) >= 100, f"Expected >=100 classes in ADE20K CSV, got {len(table)}"
    names = {c["class_name"] for c in table}
    assert "wall" in names
    assert "floor" in names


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
        except Exception as e:
            failed.append((fn.__name__, f"{type(e).__name__}: {e}"))
            print(f"  FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed} passed, {len(failed)} failed")

    real_csv = ROOT / "data" / "color_coding_semantic_segmentation_classes.csv"
    if real_csv.exists():
        print("\n--- First 5 classes from real CSV ---")
        try:
            table = load_color_table(str(real_csv))
            print(f"  Loaded: {len(table)} classes")
            for c in table[:5]:
                print(
                    f"    idx={c['idx']:3d}  rgb={c['color']}  "
                    f"stuff={c['is_stuff']}  "
                    f"name={c['class_name']!r}  aliases={c['aliases']}"
                )
        except Exception as e:
            print(f"  Error: {e}")

    sys.exit(0 if not failed else 1)
