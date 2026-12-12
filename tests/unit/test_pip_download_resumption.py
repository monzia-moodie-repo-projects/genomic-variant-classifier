"""CI-PIP-RESUME-BYPASS-1 (ruling D3, 2026-12-07): the pip of THIS environment resumes a download whose body is cut short, and
refuses a resume that restarts at the wrong byte -- measured against a local index, not assumed from a changelog.

pip 26.1.2 let a cut-short body escape as a ProtocolError traceback without resuming (CI run #1032 on main lost the xgboost 2.1.4
wheel that way; 20 fault scenarios measured on Linux and on Windows). Every locked environment is installed with the toolchain
record's pip (deps/profiles.py PIP), so this file tests the pip that installs the science. A local HTTP server serves a wheel built
here; nothing leaves the machine. Author: Monzia Moodie
"""
from __future__ import annotations

import hashlib
import http.server
import logging
import os
import random
import subprocess
import threading
import zipfile
from pathlib import Path

import pip
import pytest

from genomic_variant_classifier.deps.profiles import PIP, RESUME_RETRIES
from genomic_variant_classifier.deps.wmi_containment import verification_child_argv

logger = logging.getLogger(__name__)

NAME, VERSION = "gvcresume", "1.0"
WHEEL = "{}-{}-py3-none-any.whl".format(NAME, VERSION)
CUT = 200_000


def _wheel(directory: Path) -> bytes:
    """A valid wheel of about 600 kB: incompressible payload, so a cut at CUT bytes is mid-body."""
    path = directory / WHEEL
    payload = random.Random(20261207).randbytes(600_000)
    info = "{}-{}.dist-info".format(NAME, VERSION)
    files = {"{}/payload.bin".format(NAME): payload,
             info + "/METADATA": "Metadata-Version: 2.1\nName: {}\nVersion: {}\n".format(NAME, VERSION).encode(),
             info + "/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = "".join("{},,\n".format(n) for n in files) + info + "/RECORD,,\n"
    files[info + "/RECORD"] = record.encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for n, data in files.items():
            z.writestr(n, data)
    return path.read_bytes()


def _serve(body: bytes, steps: list):
    """steps[i] is the behaviour of the i-th GET of the wheel: 'cut' (200, full length announced, CUT bytes, clean close),
    'range' (honour Range with 206) or 'wrong' (206 starting 1000 bytes early)."""
    count, seen = [0], []
    digest = hashlib.sha256(body).hexdigest()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.rstrip("/") in ("/simple", "/simple/" + NAME):
                page = '<a href="/files/{0}#sha256={1}">{0}</a>'.format(WHEEL, digest).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            step = steps[count[0]] if count[0] < len(steps) else "range"
            count[0] += 1
            rng = self.headers.get("Range")
            seen.append((step, rng))
            start = 0
            if rng and step in ("range", "wrong"):
                start = int(rng[6:].split("-")[0]) - (1000 if step == "wrong" else 0)
            payload = body[start:]
            self.send_response(206 if rng and step in ("range", "wrong") else 200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", '"v1"')
            if rng and step in ("range", "wrong"):
                self.send_header("Content-Range", "bytes {}-{}/{}".format(start, len(body) - 1, len(body)))
            self.end_headers()
            if step == "cut":
                self.wfile.write(payload[:CUT])
                self.close_connection = True
            else:
                self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    server.block_on_close = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen, digest


def _download(tmp_path: Path, steps: list, *extra: str):
    body = _wheel(tmp_path)
    server, seen, digest = _serve(body, steps)
    dest = tmp_path / "dest"
    dest.mkdir()
    req = tmp_path / "req.txt"
    req.write_text("{}=={} --hash=sha256:{}\n".format(NAME, VERSION, digest), encoding="ascii")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"))}
    env.update(PIP_CONFIG_FILE=os.devnull, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", PIP_RESUME_RETRIES=str(RESUME_RETRIES))
    try:
        done = subprocess.run(verification_child_argv("-m", "pip", "download", "--no-deps", "--no-cache-dir", "--require-hashes",
                                                      "--disable-pip-version-check", "--no-input", "--retries", "0", "--timeout", "10",
                                                      "--progress-bar", "off",
                                                      "--index-url", "http://127.0.0.1:{}/simple/".format(server.server_address[1]),
                                                      "-d", str(dest), "-r", str(req), *extra, interpreter_flags=("-I",))[0],
                              env=env, capture_output=True, text=True, timeout=120)
    finally:
        server.shutdown()
        server.server_close()
    got = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir()}
    return done, seen, got, digest


def test_this_environment_runs_the_toolchain_records_pip():
    assert pip.__version__ == PIP[1], "this environment's pip {} is not the toolchain record's {}".format(pip.__version__, PIP[1])


def test_a_cut_short_download_is_resumed_from_the_bytes_received(tmp_path):
    done, seen, got, digest = _download(tmp_path, ["cut", "range"])
    assert done.returncode == 0, done.stdout + done.stderr
    assert got == {WHEEL: digest}
    assert [s for s, _ in seen] == ["cut", "range"] and seen[1][1] == "bytes={}-".format(CUT)


def test_a_resume_at_the_wrong_offset_is_refused_and_leaves_nothing(tmp_path):
    done, seen, got, _ = _download(tmp_path, ["cut", "wrong"])
    assert done.returncode != 0 and "incomplete-download" in done.stderr, done.stdout + done.stderr
    assert got == {} and len(seen) == 2


@pytest.mark.parametrize("budget", ["0"])
def test_without_a_resumption_budget_a_cut_short_download_is_refused_cleanly(tmp_path, budget):
    done, seen, got, _ = _download(tmp_path, ["cut"], "--resume-retries", budget)
    assert done.returncode != 0 and "incomplete-download" in done.stderr and "Traceback" not in done.stderr, done.stderr
    assert got == {} and len(seen) == 1
