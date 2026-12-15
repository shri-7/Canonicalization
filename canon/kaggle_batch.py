"""Submit a one-shot, private Kaggle notebook via the authenticated official CLI."""
import base64
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time
import zlib

from flask import current_app, has_app_context, has_request_context, request


class BatchError(Exception):
    pass


def cli_path():
    return shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle")


_status_lock = Lock()
_last_check = None


def connection(refresh=False):
    """Keep account checks off the critical path for local-only readers."""
    if has_app_context() and current_app.testing:
        return {}
    if has_request_context() and request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        return {}
    global _last_check
    with _status_lock:
        now = time.monotonic()
        if not refresh and _last_check and now < _last_check[0]:
            return _last_check[1]
        status = _probe()
        _last_check = (now + (300 if status.get("connected") else 30), status)
        return status


def _probe():
    if not cli_path():
        return {"error": "Cloud processing is not set up on this device."}
    try:
        config = _command("config", "view", timeout=5)
    except BatchError:
        return {"error": "Sign in to the cloud service on this device."}
    match = re.search(r"^- username: ([a-zA-Z0-9_]{2,50})\s*$", config, re.M)
    if not match or match[1] == "None":
        return {"error": "Sign in to the cloud service on this device."}
    try:
        data = _command("quota", "--csv", timeout=10)
        gpu = next(row for row in csv.DictReader(data.splitlines()) if row["resource"] == "GPU")
        return dict(connected=True, username=match[1].lower(), remaining=gpu["remaining"],
                    total=gpu["total"], refresh_at=gpu["refreshAt"])
    except (BatchError, KeyError, StopIteration, csv.Error):
        return {"error": "Could not check your cloud allowance. Check your connection and try again."}


def has_time(status):
    try:
        return float(status["remaining"].removesuffix("h")) > 0
    except (KeyError, AttributeError, ValueError):
        return False


def owner():
    status = connection()
    return status.get("username") if has_time(status) else None


def _cli(*args):
    return _command("kernels", *args)


def _command(*args, timeout=60):
    cli = cli_path()
    if not cli:
        raise BatchError("Cloud processing is unavailable on this device.")
    try:
        completed = subprocess.run([cli, *args], capture_output=True,
                                   stdin=subprocess.DEVNULL, timeout=timeout, text=True, check=True)
    except (subprocess.SubprocessError, OSError, UnicodeError) as exc:
        raise BatchError("Cloud processing is unavailable. Check your connection and try again.") from exc
    return completed.stdout


def submit(kernel, payload):
    code = Path(__file__).with_name("study_rank.py").read_text(encoding="utf8")
    encoded = base64.b64encode(zlib.compress(json.dumps(payload).encode())).decode("ascii")
    if len(encoded) > 800_000:
        raise BatchError("Select fewer books or choose This device.")
    code += f"\nimport base64, json, zlib\nrun_job(json.loads(zlib.decompress(base64.b64decode('{encoded}'))))\n"
    metadata = dict(id=kernel, title=kernel.split("/")[1].replace("-", " "),
                    code_file="rank.ipynb", language="python", kernel_type="notebook",
                    is_private=True, enable_gpu=True, enable_internet=False)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        spec = dict(name="python3", display_name="Python 3", language="python")
        notebook = dict(nbformat=4, nbformat_minor=4, metadata={"kernelspec": spec, "accelerator": "GPU"}, cells=[
            dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=code.splitlines(True))
        ])
        (root / "rank.ipynb").write_text(json.dumps(notebook), encoding="utf8")
        (root / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf8")
        result = _cli("push", "--accelerator", "NvidiaTeslaT4", "-p", directory)
    if "successfully pushed" not in result or kernel not in result:
        raise BatchError("We couldn’t confirm submission. Check your cloud account before retrying.")


def check(kernel):
    output = _cli("status", kernel)
    match = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"', output)
    if not match:
        raise BatchError("We couldn’t check progress. Refresh to try again.")
    state = match.group(1)
    if state in ("QUEUED", "NEW_SCRIPT", "RUNNING"):
        return ("running" if state == "RUNNING" else "queued"), None
    if state != "COMPLETE":
        return "failed", None
    with TemporaryDirectory() as directory:
        _cli("output", kernel, "-p", directory, "--file-pattern", r"^canon-result\.json$")
        path = Path(directory) / "canon-result.json"
        try:
            if path.stat().st_size > 1_000_000:
                return "failed", None
            return "ready", json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError) as exc:
            raise BatchError("Your result is not available yet. Refresh to try again.") from exc
