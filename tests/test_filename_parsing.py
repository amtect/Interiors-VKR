# Tests for filename parsing from shared/utils.py

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "shared"))

from utils import (  # type: ignore
    parse_filename_metadata,
    base_name_from_path,
    split_kind_suffix,
    KIND_SUFFIXES,
    KIND_TO_MASK_TYPE,
)


def test_raw_input_canny():
    m = parse_filename_metadata("393_01_Спальня_canny.png")
    assert m["apartment_code"] == "393"
    assert m["view_no"] == "01"
    assert m["room_name"] == "Спальня"
    assert m["file_kind"] == "canny"
    assert m["mask_type"] == "canny"
    assert m["base_name"] == "393_01_Спальня"
    assert m["raw_stem"] == "393_01_Спальня_canny"


def test_raw_input_semseg():
    m = parse_filename_metadata("393_01_Спальня_semseg.png")
    assert m["apartment_code"] == "393"
    assert m["view_no"] == "01"
    assert m["room_name"] == "Спальня"
    assert m["file_kind"] == "semseg"
    assert m["mask_type"] == "semseg"


def test_kv_prefix():
    m = parse_filename_metadata("KV393_01_Спальня_canny.png")
    assert m["apartment_code"] == "393"
    assert m["view_no"] == "01"
    assert m["room_name"] == "Спальня"
    assert m["file_kind"] == "canny"


def test_no_suffix():
    m = parse_filename_metadata("393_01_Спальня.png")
    assert m["apartment_code"] == "393"
    assert m["room_name"] == "Спальня"
    assert m["file_kind"] is None
    assert m["mask_type"] is None
    assert m["base_name"] == "393_01_Спальня"


def test_canny_inv():
    m = parse_filename_metadata("393_01_Спальня_canny_inv.png")
    assert m["file_kind"] == "canny_inv"
    assert m["mask_type"] == "canny"
    assert m["base_name"] == "393_01_Спальня"


def test_canny_bin():
    m = parse_filename_metadata("393_01_Спальня_canny_bin.png")
    assert m["file_kind"] == "canny_bin"
    assert m["mask_type"] == "canny"


def test_semseg_clean():
    m = parse_filename_metadata("393_01_Спальня_semseg_clean.png")
    assert m["file_kind"] == "semseg_clean"
    assert m["mask_type"] == "semseg"
    assert m["base_name"] == "393_01_Спальня"


def test_base_render():
    m = parse_filename_metadata("393_01_Спальня_base.png")
    assert m["file_kind"] == "base"
    assert m["mask_type"] == "render"


def test_final_render():
    m = parse_filename_metadata("393_01_Спальня_final.png")
    assert m["file_kind"] == "final"
    assert m["mask_type"] == "render"


def test_backup():
    m = parse_filename_metadata("393_01_Спальня_backup.png")
    assert m["file_kind"] == "backup"
    assert m["mask_type"] == "render"


def test_multiword_room():
    """Room name can contain underscores."""
    m = parse_filename_metadata("405_03_Гостиная_часть_2_canny.png")
    assert m["apartment_code"] == "405"
    assert m["view_no"] == "03"
    assert m["room_name"] == "Гостиная_часть_2"
    assert m["file_kind"] == "canny"


def test_full_path():
    m = parse_filename_metadata("/data/canny/393_01_Спальня_canny.png")
    assert m["apartment_code"] == "393"
    assert m["file_kind"] == "canny"


def test_base_name_from_path_strip_canny():
    assert base_name_from_path("393_01_Спальня_canny.png") == "393_01_Спальня"


def test_base_name_from_path_strip_canny_inv():
    assert base_name_from_path("393_01_Спальня_canny_inv.png") == "393_01_Спальня"


def test_base_name_from_path_strip_semseg_clean():
    assert (
        base_name_from_path("393_01_Спальня_semseg_clean.png") == "393_01_Спальня"
    )


def test_base_name_from_path_no_suffix():
    assert base_name_from_path("393_01_Спальня.png") == "393_01_Спальня"


def test_split_canny_inv_priority():
    """canny_inv should match before canny."""
    base, kind = split_kind_suffix("393_01_Спальня_canny_inv")
    assert base == "393_01_Спальня"
    assert kind == "canny_inv"


def test_split_no_suffix():
    base, kind = split_kind_suffix("393_01_Спальня")
    assert base == "393_01_Спальня"
    assert kind is None


def test_all_kinds_have_mask_type():
    for kind in KIND_SUFFIXES:
        assert kind in KIND_TO_MASK_TYPE, f"Kind {kind} missing mask_type"


def test_kind_suffixes_sorted_by_length():
    """Longer suffixes must come first so matching is unambiguous."""
    canny_idx = KIND_SUFFIXES.index("canny")
    canny_inv_idx = KIND_SUFFIXES.index("canny_inv")
    assert canny_inv_idx < canny_idx
    semseg_idx = KIND_SUFFIXES.index("semseg")
    semseg_clean_idx = KIND_SUFFIXES.index("semseg_clean")
    assert semseg_clean_idx < semseg_idx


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

    print("\n--- Demo parsing ---")
    examples = [
        "393_01_Спальня_canny.png",
        "393_01_Спальня_semseg.png",
        "393_01_Спальня_canny_inv.png",
        "393_01_Спальня_semseg_clean.png",
        "393_01_Спальня_base.png",
        "393_01_Спальня_final.png",
        "KV405_03_Гостиная_часть_2_semseg.png",
    ]
    for fn in examples:
        m = parse_filename_metadata(fn)
        print(
            f"  {fn:<55} → "
            f"apt={m['apartment_code']} view={m['view_no']} "
            f"room={m['room_name']!r} kind={m['file_kind']} "
            f"mask={m['mask_type']}"
        )

    sys.exit(0 if not failed else 1)
