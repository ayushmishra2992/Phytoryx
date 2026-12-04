"""PHYTORYX backend error-handling tests (no models are loaded; the engine is a stub).
Checks: unexpected errors become JSON responses that still carry CORS headers, GPU errors are recognised (503 + recovery hint),
no traceback/internal text reaches the client, HTTPException responses are unchanged, /health reports a degraded state.
Run: python tests/run_tests_reliability.py
"""
import contextlib
import io
import json
import logging
import os
import struct
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["PHYLLO_RATE_LIMIT"] = "0"

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import check_model_weights as weights  # noqa: E402
from api import main as api_main  # noqa: E402
from api.v2_app import app  # noqa: E402

ORIGIN = "http://localhost:3000"
RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append(True)
        print(f"  PASS  {name}")
    except Exception:  # noqa: BLE001
        RESULTS.append(False)
        print(f"  FAIL  {name}\n{traceback.format_exc()}")


class StubEngine:
    classes = ["Alternate", "Opposite", "Whorled", "Not_a_leaf"]

    def __init__(self, exc):
        self.exc = exc

    def info(self):
        return {"device": "cuda", "cuda": True, "load_seconds": 0.0}

    def read_image(self, data):
        return Image.open(io.BytesIO(data)).convert("RGB")

    def predict(self, *a, **k):
        raise self.exc


def jpeg():
    b = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 140, 40)).save(b, "JPEG")
    return b.getvalue()


@app.get("/_test/boom")
def _boom():
    raise ValueError("secret internal path C:\\Users\\someone\\project\\model.safetensors")


client = TestClient(app, raise_server_exceptions=False)
logging.getLogger("phyllo.api").setLevel(logging.CRITICAL)   # keep the expected tracebacks out of the test output


def reset(exc=None):
    api_main.STATE.clear()
    if exc is not None:
        api_main.STATE["engine"] = StubEngine(exc)


def t_generic_500():
    reset()
    r = client.get("/_test/boom", headers={"Origin": ORIGIN})
    assert r.status_code == 500, r.status_code
    assert r.headers.get("access-control-allow-origin") == ORIGIN, r.headers
    b = r.json()
    assert b["code"] == "INTERNAL_ERROR" and len(b["error_ref"]) == 8
    assert "secret" not in r.text and "Traceback" not in r.text and "safetensors" not in r.text and "ValueError" not in r.text


def t_disallowed_origin_not_granted():
    reset()
    r = client.get("/_test/boom", headers={"Origin": "https://evil.example"})
    assert r.status_code == 500 and "access-control-allow-origin" not in r.headers


def t_gpu_error_analyze():
    reset(RuntimeError("CUDA error: unknown error"))
    r = client.post("/v2/analyze", files={"file": ("leaf.jpg", jpeg(), "image/jpeg")}, headers={"Origin": ORIGIN})
    assert r.status_code == 503, (r.status_code, r.text)
    assert r.headers.get("access-control-allow-origin") == ORIGIN
    b = r.json()
    assert b["code"] == "GPU_ERROR" and "restart" in b["detail"].lower() and b["error_ref"]
    assert "unknown error" not in r.text and "Traceback" not in r.text


def t_gpu_error_predict_and_health_degraded():
    reset(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
    r = client.post("/predict", files={"file": ("leaf.jpg", jpeg(), "image/jpeg")}, headers={"Origin": ORIGIN})
    assert r.status_code == 503 and r.json()["code"] == "GPU_ERROR"
    h = client.get("/health", headers={"Origin": ORIGIN}).json()
    assert h["status"] == "degraded" and h["gpu_errors"] == 1 and "restart" in h["recovery"].lower()


def t_non_gpu_engine_error_is_500_and_health_stays_healthy():
    reset(ZeroDivisionError("division by zero"))
    r = client.post("/v2/analyze", files={"file": ("leaf.jpg", jpeg(), "image/jpeg")}, headers={"Origin": ORIGIN})
    assert r.status_code == 500 and r.json()["code"] == "INTERNAL_ERROR"
    assert "division" not in r.text
    assert client.get("/health").json()["status"] == "healthy"


def t_http_exceptions_unchanged():
    reset(RuntimeError("never reached"))
    r = client.post("/v2/analyze", files={"file": ("x.txt", b"hello", "text/plain")}, headers={"Origin": ORIGIN})
    assert r.status_code == 400 and "Unsupported file type" in r.json()["detail"]
    assert r.headers.get("access-control-allow-origin") == ORIGIN
    r = client.post("/v2/analyze", files={"file": ("e.jpg", b"", "image/jpeg")}, headers={"Origin": ORIGIN})
    assert r.status_code == 400
    assert client.get("/health").json()["status"] == "healthy"


def t_gpu_classifier():
    assert api_main._is_gpu_error(RuntimeError("CUDA error: unknown error"))
    assert api_main._is_gpu_error(RuntimeError("CUDA out of memory"))
    assert not api_main._is_gpu_error(ValueError("bad image"))


def t_messages_environment_neutral():
    words = ("run_v2", "run_me", "localhost", "127.0.0.1", "laptop", "nvidia", "uvicorn", ".bat")
    texts = [api_main.GPU_RECOVERY]
    reset()
    texts.append(client.get("/_test/boom").json()["detail"])
    texts.append((ROOT / "frontend" / "lib" / "errors.ts").read_text(encoding="utf-8"))
    for t in texts:
        hit = [w for w in words if w in t.lower()]
        assert not hit, (hit, t[:80])


def _fixture(root, contents):
    """Write tiny stand-in checkpoints into a temporary directory (the real model files are never touched)."""
    for rel, data in zip(weights.CHECKPOINTS, contents):
        if data is not None:
            p = Path(root) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)


def _safetensors(n=16):
    header = json.dumps({"t": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
    return struct.pack("<Q", len(header)) + header + b"\0" * n


def t_weight_check_fixtures():
    good = _safetensors()
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 343230128\n"
    cases = [((good, good), 0, ""), ((good, pointer), 1, "Git LFS pointer"), ((pointer, good), 1, "Git LFS pointer"),
             ((good, None), 1, "missing"), ((None, None), 1, "missing"), ((good, good[:-5]), 1, "truncated"),
             ((good, b"\xff" * 64), 1, "not a valid safetensors")]
    for contents, code, text in cases:
        with tempfile.TemporaryDirectory() as d:
            _fixture(d, contents)
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                got = weights.main(["--root", d, "--min-bytes", "8"])
            assert got == code and text in err.getvalue(), (code, text, got, err.getvalue())
    with tempfile.TemporaryDirectory() as d:     # with the default size floor a tiny file is rejected as well
        _fixture(d, (good, good))
        with contextlib.redirect_stderr(io.StringIO()):
            assert weights.main(["--root", d]) == 1


def t_weight_check_real_files():
    with contextlib.redirect_stdout(io.StringIO()):
        assert weights.main([]) == 0


if __name__ == "__main__":
    print("PHYTORYX reliability / error-handling tests")
    for n, f in [("unexpected error -> JSON 500 with CORS, no internals leaked", t_generic_500),
                 ("disallowed origin is still not granted CORS on a 500", t_disallowed_origin_not_granted),
                 ("GPU error on /v2/analyze -> 503 GPU_ERROR + recovery text + CORS", t_gpu_error_analyze),
                 ("GPU error on /predict -> 503; /health reports degraded", t_gpu_error_predict_and_health_degraded),
                 ("non-GPU engine error -> 500; health stays healthy", t_non_gpu_engine_error_is_500_and_health_stays_healthy),
                 ("HTTPException (400) responses unchanged", t_http_exceptions_unchanged),
                 ("GPU error classifier", t_gpu_classifier),
                 ("error messages are hosting-neutral", t_messages_environment_neutral),
                 ("weight check: pointer / missing / truncated / invalid fixtures", t_weight_check_fixtures),
                 ("weight check: the real checkpoints pass (read-only)", t_weight_check_real_files)]:
        check(n, f)
    failed = RESULTS.count(False)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} passed, {failed} failed")
    sys.exit(1 if failed else 0)
