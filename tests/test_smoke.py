"""Smoke tests that run on CPU with the `backend` extra (no GPU, no model weights)."""

import subprocess
import sys
import time

import numpy as np
import pytest

from depth_anything_3.specs import Prediction


def _fake_prediction(n=2, h=8, w=10) -> Prediction:
    rng = np.random.default_rng(0)
    ext = np.tile(np.eye(4)[:3], (n, 1, 1))
    ixt = np.tile(np.array([[10.0, 0, w / 2], [0, 10.0, h / 2], [0, 0, 1]]), (n, 1, 1))
    return Prediction(
        depth=rng.uniform(1, 5, (n, h, w)).astype(np.float32),
        is_metric=0,
        conf=rng.uniform(1, 3, (n, h, w)).astype(np.float32),
        extrinsics=ext,
        intrinsics=ixt,
        processed_images=rng.integers(0, 255, (n, h, w, 3), dtype=np.uint8),
    )


def test_package_import():
    import depth_anything_3  # noqa: F401
    from depth_anything_3.utils.export import SUPPORTED_EXPORT_FORMATS

    assert "mini_npz" in SUPPORTED_EXPORT_FORMATS and "colmap" in SUPPORTED_EXPORT_FORMATS


def test_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "depth_anything_3.cli", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "backend" in proc.stdout


def test_backend_status():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from depth_anything_3.services.backend import create_app

    app = create_app("depth-anything/DA3-SMALL", device="cpu")  # model is loaded lazily
    with TestClient(app) as client:
        resp = client.get("/status")
    assert resp.status_code == 200
    assert isinstance(resp.json(), dict)


def test_export_mini_npz(tmp_path):
    from depth_anything_3.utils.export import export

    pred = _fake_prediction()
    export(pred, "mini_npz", str(tmp_path))
    out = tmp_path / "exports" / "mini_npz" / "results.npz"
    deadline = time.time() + 30
    while time.time() < deadline:  # the npz export runs in a background thread
        try:
            data = np.load(out)
            keys = set(data.files)
            break
        except Exception:
            time.sleep(0.1)
    else:
        pytest.fail("mini_npz export was not written")
    assert {"depth", "conf", "extrinsics", "intrinsics"} <= keys
    np.testing.assert_allclose(data["depth"], pred.depth, atol=1e-7)


def test_colmap_export_without_pycolmap(tmp_path, monkeypatch):
    # Simulate a missing optional package regardless of what is installed.
    monkeypatch.setitem(sys.modules, "pycolmap", None)
    from depth_anything_3.utils.export import export

    with pytest.raises(ImportError, match=r"depth-anything-3\[colmap\]"):
        export(
            _fake_prediction(),
            "colmap",
            str(tmp_path),
            colmap={"image_paths": ["a.png", "b.png"]},
        )
