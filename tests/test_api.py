"""接口与任务流程测试：用假模型代替真实模型，不需要 GPU。"""
import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.models import manager, sam
from app.types import ImageResult, Instance


class FakeDetector:
    """每个关键词返回一个固定框；关键词 "boom" 时抛异常。"""

    closed = 0

    def predict(self, image, keywords):
        if "boom" in keywords:
            raise RuntimeError("CUDA out of memory")
        return ImageResult([Instance(i, (0.1, 0.1, 0.5, 0.5))
                            for i, _ in enumerate(keywords)])

    def close(self):
        FakeDetector.closed += 1


@pytest.fixture()
def client(settings, monkeypatch):
    monkeypatch.setattr(manager, "FACTORIES", {
        "locate_anything": FakeDetector, "vlx_seek": FakeDetector})
    monkeypatch.setattr(main, "FACTORIES", manager.FACTORIES)
    monkeypatch.setattr(sam, "boxes_to_polygons", lambda img, boxes: [
        [0.1, 0.1, 0.5, 0.1, 0.3, 0.5] for _ in boxes])
    with TestClient(main.app) as c:
        yield c


def _png(color="red"):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, "PNG")
    return buf.getvalue()


def _wait(client, job_id):
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("任务未结束")


def _submit(client, keywords="person,car", model="locate_anything",
            task="detect", n=2):
    files = [("files", (f"a b{i}.png", _png(), "image/png")) for i in range(n)]
    data = {"keywords": keywords, "model": model, "task": task}
    return client.post("/api/jobs", files=files, data=data)


def test_detect_job_and_download(client):
    resp = _submit(client)
    assert resp.status_code == 200
    job = _wait(client, resp.json()["job_id"])
    assert job["status"] == "done" and job["done"] == 2
    dl = client.get(f"/api/jobs/{job['job_id']}/download")
    zf = zipfile.ZipFile(io.BytesIO(dl.content))
    assert sorted(zf.namelist()) == [
        "locate_anything/classes.txt", "locate_anything/data.yaml",
        "locate_anything/labels/a_b0.txt", "locate_anything/labels/a_b1.txt"]
    label = zf.read("locate_anything/labels/a_b0.txt").decode()
    assert label.splitlines()[1] == "1 0.300000 0.300000 0.400000 0.400000"
    assert "names:" in zf.read("locate_anything/data.yaml").decode()


def test_multi_model_job_outputs_one_set_per_model(client):
    job = _wait(client, _submit(
        client, model=["locate_anything", "vlx_seek", "vlx_seek"]).json()[
            "job_id"])
    assert job["status"] == "done" and job["total"] == 6
    assert job["models"] == ["locate_anything", "vlx_seek"]
    assert [r["model"] for r in job["images"]] == [
        "locate_anything"] * 2 + ["vlx_seek"] * 2 + ["fused"] * 2
    dl = client.get(f"/api/jobs/{job['job_id']}/download")
    zf = zipfile.ZipFile(io.BytesIO(dl.content))
    names = zf.namelist()
    assert "vlx_seek/labels/a_b1.txt" in names
    assert "locate_anything/labels/a_b1.txt" in names
    assert "fused/data.yaml" in names
    assert not any("images/" in n for n in names)
    # 两个假模型框完全相同 → 融合结果与单模型一致
    assert zf.read("fused/labels/a_b0.txt") == zf.read(
        "vlx_seek/labels/a_b0.txt")


def test_single_model_job_has_no_fusion(client):
    job = _wait(client, _submit(client).json()["job_id"])
    assert {r["model"] for r in job["images"]} == {"locate_anything"}


class ShiftedDetector(FakeDetector):
    """第 0 类框与 FakeDetector 重合，第 1 类框完全错开。"""

    def predict(self, image, keywords):
        return ImageResult([Instance(0, (0.1, 0.1, 0.5, 0.5)),
                            Instance(1, (0.6, 0.6, 0.9, 0.9))])


def test_fusion_keeps_only_agreed_objects(client, monkeypatch):
    monkeypatch.setitem(manager.FACTORIES, "vlx_seek", ShiftedDetector)
    job = _wait(client, _submit(
        client, model=["locate_anything", "vlx_seek"], task="segment",
        n=1).json()["job_id"])
    fused = [r for r in job["images"] if r["model"] == "fused"][0]
    assert fused["status"] == "done"
    assert [i["class_id"] for i in fused["instances"]] == [0]
    assert fused["instances"][0]["polygon"]       # segment 时重新生成多边形


def test_fusion_fails_when_source_model_fails(client, monkeypatch):
    monkeypatch.setitem(manager.FACTORIES, "vlx_seek", DyingDetector)
    job = _wait(client, _submit(
        client, model=["locate_anything", "vlx_seek"], n=1).json()["job_id"])
    fused = [r for r in job["images"] if r["model"] == "fused"][0]
    assert fused["status"] == "failed" and "vlx_seek" in fused["error"]
    dl = client.get(f"/api/jobs/{job['job_id']}/download")
    names = zipfile.ZipFile(io.BytesIO(dl.content)).namelist()
    assert not any(n.startswith("fused/") for n in names)


def test_segment_job_writes_polygons(client):
    job = _wait(client, _submit(client, task="segment").json()["job_id"])
    dl = client.get(f"/api/jobs/{job['job_id']}/download")
    label = zipfile.ZipFile(io.BytesIO(dl.content)).read(
        "locate_anything/labels/a_b0.txt").decode()
    assert label.splitlines()[0].split()[0] == "0"
    assert len(label.splitlines()[0].split()) == 7


def test_failed_inference_marks_job_failed(client):
    job = _wait(client, _submit(client, keywords="boom").json()["job_id"])
    assert job["status"] == "failed" and job["failed"] == 2
    assert "out of memory" in job["images"][0]["error"]
    dl = client.get(f"/api/jobs/{job['job_id']}/download")
    assert dl.status_code == 409


def test_switch_model_releases_previous(client):
    FakeDetector.closed = 0
    _wait(client, _submit(client).json()["job_id"])
    _wait(client, _submit(client, model="vlx_seek").json()["job_id"])
    assert FakeDetector.closed == 1


@pytest.mark.parametrize("kwargs,code", [
    ({"model": "yolo"}, 400), ({"task": "pose"}, 400),
    ({"keywords": " , "}, 400), ({"n": 4}, 400)])
def test_rejects_bad_requests(client, kwargs, code):
    assert _submit(client, **kwargs).status_code == code


def test_rejects_non_image(client):
    files = [("files", ("x.png", b"not image", "image/png"))]
    resp = client.post("/api/jobs", files=files, data={
        "keywords": "a", "model": "vlx_seek", "task": "detect"})
    assert resp.status_code == 400


def test_rejects_oversize_file(client):
    files = [("files", ("x.png", b"0" * (1024 * 1024 + 1), "image/png"))]
    resp = client.post("/api/jobs", files=files, data={
        "keywords": "a", "model": "vlx_seek", "task": "detect"})
    assert resp.status_code == 413


def test_image_route_blocks_unknown_names(client):
    job_id = _submit(client).json()["job_id"]
    assert client.get(f"/api/jobs/{job_id}/images/..%2Fx").status_code == 404


class DyingDetector(FakeDetector):
    """推理即崩溃、并报告自己已失效的模型。"""

    created = 0

    def __init__(self):
        DyingDetector.created += 1

    def predict(self, image, keywords):
        raise RuntimeError("子进程已退出")

    def alive(self):
        return False


def test_dead_model_is_reloaded_next_job(client, monkeypatch):
    monkeypatch.setitem(manager.FACTORIES, "vlx_seek", DyingDetector)
    DyingDetector.created = 0
    _wait(client, _submit(client, model="vlx_seek", n=1).json()["job_id"])
    _wait(client, _submit(client, model="vlx_seek", n=1).json()["job_id"])
    assert DyingDetector.created == 2
