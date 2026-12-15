"""labels 模块测试。"""
import zipfile
from pathlib import Path

import numpy as np
import pytest

from app.labels import (build_zip, data_yaml, format_label_lines,
                        mask_to_polygon, parse_keywords, write_text)
from app.types import Instance


def test_parse_keywords_splits_and_dedups():
    assert parse_keywords("person, car，水尺;person\n dog ") == [
        "person", "car", "水尺", "dog"]


def test_parse_keywords_empty_raises():
    with pytest.raises(ValueError):
        parse_keywords(" , ，")


def test_detect_line_is_center_format_and_clipped():
    lines = format_label_lines([Instance(1, (0.1, 0.2, 0.5, 1.2))], "detect")
    assert lines == ["1 0.300000 0.600000 0.400000 0.800000"]


def test_segment_skips_instances_without_polygon():
    insts = [Instance(0, (0, 0, 1, 1), [0.1, 0.1, 0.9, 0.1, 0.5, 0.9]),
             Instance(1, (0, 0, 1, 1))]
    assert format_label_lines(insts, "segment") == [
        "0 0.100000 0.100000 0.900000 0.100000 0.500000 0.900000"]


def test_mask_to_polygon_square():
    mask = np.zeros((100, 200), np.uint8)
    mask[20:80, 50:150] = 1
    poly = mask_to_polygon(mask)
    xs, ys = poly[0::2], poly[1::2]
    assert min(xs) == pytest.approx(0.25, abs=0.01)
    assert max(ys) == pytest.approx(0.79, abs=0.01)


def test_mask_to_polygon_empty():
    assert mask_to_polygon(np.zeros((10, 10), np.uint8)) is None


def test_data_yaml_quotes_names():
    text = data_yaml(["person", '水"尺'])
    assert 'nc: 2' in text and '1: "水\\"尺"' in text


def test_build_zip_only_wanted(tmp_path):
    ds = tmp_path / "ds"
    for stem in ("a", "b"):
        write_text(ds / "images" / f"{stem}.jpg", "x")
        write_text(ds / "m" / "labels" / f"{stem}.txt", "")
    write_text(ds / "m" / "data.yaml", "nc: 0\n")
    write_text(ds / "m" / "classes.txt", "\n")
    out = tmp_path / "out.zip"
    assert build_zip(ds, out, {"m": ["a"]}) == 1
    assert sorted(zipfile.ZipFile(out).namelist()) == [
        "m/classes.txt", "m/data.yaml", "m/labels/a.txt"]


def test_data_yaml_resolves_from_any_cwd(tmp_path, monkeypatch):
    """ultralytics 从其他工作目录也能按 yaml 所在目录找到图片。"""
    from ultralytics.data.utils import check_det_dataset

    ds = tmp_path / "dataset"
    (ds / "images").mkdir(parents=True)
    write_text(ds / "data.yaml", data_yaml(["person"]))
    monkeypatch.chdir(tmp_path.parent)
    data = check_det_dataset(str(ds / "data.yaml"), autodownload=False)
    assert Path(data["train"]) == ds / "images"


def test_config_keeps_venv_symlink(settings, tmp_path):
    """vlx_python 指向软链接时不能被解析成链接目标。"""
    import sys
    from app.config import load_settings

    link = tmp_path / "data" / "python"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(sys.executable)
    loaded = load_settings(tmp_path / "config.ini")
    assert loaded.vlx_python == link
