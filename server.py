#!/usr/bin/env python3
"""Entrenador LoRA SDXL seguro para SaladCloud. Solo biblioteca estandar.

Endpoints:
  GET  /health                 sin auth (probe Salad)
  GET  /ready                  sin auth (probe Salad; exige token configurado)
  GET  /status                 Bearer
  POST /upload                 Bearer, cuerpo = zip del dataset (png/jpg/webp + txt)
  POST /start                  Bearer, cuerpo JSON vacio {} (sin overrides)
  POST /stop                   Bearer
  GET  /files                  Bearer
  GET  /download?name=<rel>    Bearer, solo bajo OUTPUT_DIR, con Range
  GET  /logs?tail=200          Bearer, texto plano

Auth: Authorization: Bearer $TRAINER_TOKEN. Sin token, los endpoints
protegidos responden 503 (fail-closed), salvo TRAINER_ALLOW_NO_AUTH=1
(pensado solo para prueba local).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

# --- Modelo base: misma URL y sha256 que ya verificaba entrypoint.sh ---
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/MIUProject/VNCCS_v3.0/resolve/main/models/"
    "checkpoints/Illustrious/waiIllustriousSDXL_v170.safetensors",
)
MODEL_SHA256 = os.environ.get(
    "MODEL_SHA256",
    "f116b0c78ff441467b0cdc8f1936e1ed18ea31e9997c7b132b1b8db533f0bd04",
).lower()

PORT = int(os.environ.get("PORT", "3000"))
HOST = os.environ.get("HOST", "0.0.0.0")
TOKEN = os.environ.get("TRAINER_TOKEN", "")
ALLOW_NO_AUTH = os.environ.get("TRAINER_ALLOW_NO_AUTH", "") == "1"
DRY_RUN = os.environ.get("TRAINER_DRY_RUN", "") == "1"

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data/reina-fujimura"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/output"))
MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", "/models/waiIllustriousSDXL_v170.safetensors")
)
CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/config"))
SD_SCRIPTS_DIR = Path(os.environ.get("SD_SCRIPTS_DIR", "/opt/sd-scripts"))
TRAIN_CONFIG = Path(os.environ.get("TRAIN_CONFIG", str(CONFIG_DIR / "train_config.toml")))
SAMPLE_PROMPTS = Path(
    os.environ.get("SAMPLE_PROMPTS", str(CONFIG_DIR / "sample_prompts.txt"))
)
EXPECTED_COUNT = int(os.environ.get("EXPECTED_DATASET_COUNT", "0"))  # 50 en Docker
TOTAL_STEPS = int(os.environ.get("TOTAL_STEPS", "2500"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "500")) * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = int(os.environ.get("MAX_UNCOMPRESSED_MB", "2048")) * 1024 * 1024
MAX_FILES = int(os.environ.get("MAX_DATASET_FILES", "500"))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
DATASET_EXTS = IMAGE_EXTS | {".txt"}
DOWNLOAD_EXTS = {".safetensors", ".png", ".jpg", ".jpeg", ".webp",
                 ".log", ".txt", ".json", ".jsonl"}
LOG_DIR = OUTPUT_DIR / "logs"
TRAIN_LOG = LOG_DIR / "train.log"
PROGRESS_JSONL = LOG_DIR / "progress.jsonl"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    for d in (DATA_DIR, OUTPUT_DIR, LOG_DIR, MODEL_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- estado
class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.phase = "idle"  # idle|downloading_model|verifying_model|training|stopping|done|failed
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.started_monotonic: float | None = None
        self.finished_monotonic: float | None = None
        self.pid: int | None = None
        self.exit_code: int | None = None
        self.error: str | None = None
        self.step = 0
        self.total_steps = TOTAL_STEPS
        self.loss: float | None = None
        self.epoch: int | None = None
        self.total_epochs: int | None = None
        self.download_bytes = 0
        self.download_total: int | None = None
        self.model_verified = False
        self.tail: deque[str] = deque(maxlen=120)
        self.proc: subprocess.Popen | None = None
        self.cancel = threading.Event()
        self.booted_at = now_iso()

    @property
    def running(self) -> bool:
        return self.phase in ("downloading_model", "verifying_model",
                              "training", "stopping")

    def snapshot(self) -> dict:
        with self.lock:
            elapsed = None
            if self.started_monotonic is not None:
                end = time.monotonic() if self.running else (
                    self.finished_monotonic or time.monotonic())
                elapsed = round(max(0.0, end - self.started_monotonic), 1)
            pct = (round(100.0 * self.step / self.total_steps, 2)
                   if self.total_steps else None)
            return {
                "ok": True,
                "service": "lora-trainer",
                "booted_at": self.booted_at,
                "phase": self.phase,
                "running": self.running,
                "dry_run": DRY_RUN,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_s": elapsed,
                "pid": self.pid,
                "exit_code": self.exit_code,
                "error": self.error,
                "progress": {
                    "step": self.step,
                    "total_steps": self.total_steps,
                    "percent": pct,
                    "loss": self.loss,
                    "epoch": self.epoch,
                    "total_epochs": self.total_epochs,
                },
                "model": {
                    "path": str(MODEL_PATH),
                    "present": MODEL_PATH.is_file(),
                    "bytes": MODEL_PATH.stat().st_size if MODEL_PATH.is_file() else 0,
                    "sha256_expected": MODEL_SHA256,
                    "verified": self.model_verified,
                    "download_bytes": self.download_bytes,
                    "download_total": self.download_total,
                },
                "dataset": dataset_counts(),
                "config": config_summary(),
                "last_log_lines": list(self.tail)[-30:],
            }


STATE = State()
ACTION_LOCK = threading.Lock()  # upload/start/stop excluyentes


def config_summary() -> dict:
    """Lee dim/alpha/epochs del toml existente sin dependencias."""
    out = {"train_config": str(TRAIN_CONFIG), "exists": TRAIN_CONFIG.is_file()}
    try:
        text = TRAIN_CONFIG.read_text(encoding="utf-8", errors="ignore")
        for key in ("network_dim", "network_alpha", "max_train_epochs",
                    "train_batch_size", "output_name"):
            m = re.search(rf"^\s*{key}\s*=\s*\"?([^\"\n#]+)\"?", text, re.M)
            if m:
                v = m.group(1).strip()
                out[key] = int(v) if v.isdigit() else v
    except OSError:
        pass
    out["total_steps_expected"] = TOTAL_STEPS
    return out


def dataset_counts() -> dict:
    images, captions = [], []
    if DATA_DIR.is_dir():
        for p in sorted(DATA_DIR.iterdir()):
            if p.is_file() and not p.is_symlink():
                if p.suffix.lower() in IMAGE_EXTS:
                    images.append(p.stem)
                elif p.suffix.lower() == ".txt":
                    captions.append(p.stem)
    return {
        "dir": str(DATA_DIR),
        "images": len(images),
        "captions": len(captions),
        "paired": len(set(images) & set(captions)),
        "missing_captions": sorted(set(images) - set(captions))[:20],
        "orphan_captions": sorted(set(captions) - set(images))[:20],
        "expected": EXPECTED_COUNT or None,
    }


def log_event(event: str, **fields) -> None:
    """Evento JSON parseable a stdout y a progress.jsonl."""
    rec = {"ts": now_iso(), "event": event, **fields}
    line = json.dumps(rec, ensure_ascii=False)
    print(line, flush=True)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(PROGRESS_JSONL, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# ------------------------------------------------------------- progreso
# tqdm kohya: "steps:  10%|██ | 250/2500 [12:34<1:52:00,  2.10s/it, avr_loss=0.123]"
# variantes: "epoch 2/10", "loss=0.123", "avr_loss=..."
RE_STEP = re.compile(r"(\d+)\s*/\s*(\d+)\s*\[")
RE_LOSS = re.compile(r"(?:avr_loss|loss)\s*=\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)")
RE_EPOCH = re.compile(r"epoch\s+(\d+)\s*/\s*(\d+)", re.I)


def parse_progress_line(line: str) -> dict | None:
    out: dict = {}
    m = RE_STEP.search(line)
    if m and ("steps" in line or "%|" in line or "it/s" in line or "s/it" in line):
        step, total = int(m.group(1)), int(m.group(2))
        if 0 <= step <= total and total >= 10:
            out["step"], out["total_steps"] = step, total
    m = RE_LOSS.search(line)
    if m:
        try:
            out["loss"] = float(m.group(1))
        except ValueError:
            pass
    m = RE_EPOCH.search(line)
    if m:
        out["epoch"], out["total_epochs"] = int(m.group(1)), int(m.group(2))
    return out or None


# ---------------------------------------------------------------- modelo
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model() -> None:
    """Descarga WAI v17 con reanudacion .part y verifica sha256. Lanza en error."""
    ensure_dirs()
    if MODEL_PATH.is_file():
        with STATE.lock:
            STATE.phase = "verifying_model"
        log_event("model_verify_start", path=str(MODEL_PATH))
        digest = sha256_file(MODEL_PATH)
        if digest == MODEL_SHA256:
            with STATE.lock:
                STATE.model_verified = True
            log_event("model_verified", sha256=digest, cached=True)
            return
        log_event("model_sha_mismatch", got=digest, expected=MODEL_SHA256)
        MODEL_PATH.unlink()
    part = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, 4):
        if STATE.cancel.is_set():
            raise RuntimeError("cancelled")
        try:
            with STATE.lock:
                STATE.phase = "downloading_model"
            offset = part.stat().st_size if part.is_file() else 0
            req = urllib.request.Request(
                MODEL_URL, headers={"User-Agent": "lora-trainer/1.0"})
            if offset:
                req.add_header("Range", f"bytes={offset}-")
            log_event("model_download_start", attempt=attempt, resume_from=offset)
            with urllib.request.urlopen(req, timeout=120) as resp:
                resumed = offset > 0 and getattr(resp, "status", 200) == 206
                if offset and not resumed:
                    offset = 0
                total = resp.headers.get("Content-Length")
                with STATE.lock:
                    STATE.download_total = (offset + int(total)) if total else None
                    STATE.download_bytes = offset
                mode = "ab" if resumed else "wb"
                done = offset
                last_report = 0
                with open(part, mode) as fh:
                    while True:
                        if STATE.cancel.is_set():
                            raise RuntimeError("cancelled")
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        with STATE.lock:
                            STATE.download_bytes = done
                        if done - last_report >= 256 * 1024 * 1024:
                            last_report = done
                            log_event("model_download_progress", bytes=done,
                                      total=STATE.download_total)
            with STATE.lock:
                STATE.phase = "verifying_model"
            digest = sha256_file(part)
            if digest != MODEL_SHA256:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"sha256 mismatch: got {digest}")
            os.replace(part, MODEL_PATH)
            with STATE.lock:
                STATE.model_verified = True
            log_event("model_verified", sha256=digest, cached=False,
                      bytes=MODEL_PATH.stat().st_size)
            return
        except Exception as exc:  # reintenta; .part queda para reanudar
            last_err = exc
            log_event("model_download_error", attempt=attempt, error=str(exc)[:300])
            if STATE.cancel.is_set():
                raise
            time.sleep(min(30, 5 * attempt))
    raise RuntimeError(f"model download failed: {last_err}")


# ------------------------------------------------------------ entrenamiento
def run_training() -> None:
    try:
        ensure_dirs()
        if DRY_RUN:
            _dry_run()
            return
        download_model()
        if STATE.cancel.is_set():
            raise RuntimeError("cancelled")
        cmd = [
            "accelerate", "launch",
            "--num_processes", "1", "--num_machines", "1",
            "--mixed_precision", "bf16", "--dynamo_backend", "no",
            "--num_cpu_threads_per_process", "2",
            "sdxl_train_network.py",
            "--config_file", str(TRAIN_CONFIG),
            "--sample_prompts", str(SAMPLE_PROMPTS),
        ]
        env = dict(os.environ, PYTHONUNBUFFERED="1",
                   TOKENIZERS_PARALLELISM="false")
        with STATE.lock:
            STATE.phase = "training"
        log_event("training_start", cmd=cmd, cwd=str(SD_SCRIPTS_DIR),
                  total_steps=TOTAL_STEPS)
        proc = subprocess.Popen(
            cmd, cwd=str(SD_SCRIPTS_DIR), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True)
        with STATE.lock:
            STATE.proc, STATE.pid = proc, proc.pid
        last_jsonl_step, last_jsonl_at = -1, 0.0
        assert proc.stdout is not None
        with open(TRAIN_LOG, "a", encoding="utf-8") as logfh:
            for raw in proc.stdout:
                for line in raw.replace("\r", "\n").splitlines():
                    line = line.rstrip()
                    if not line:
                        continue
                    logfh.write(line + "\n")
                    logfh.flush()
                    with STATE.lock:
                        STATE.tail.append(line[-500:])
                    parsed = parse_progress_line(line)
                    if parsed:
                        with STATE.lock:
                            if "step" in parsed:
                                STATE.step = parsed["step"]
                                STATE.total_steps = parsed["total_steps"]
                            if "loss" in parsed:
                                STATE.loss = parsed["loss"]
                            if "epoch" in parsed:
                                STATE.epoch = parsed["epoch"]
                                STATE.total_epochs = parsed["total_epochs"]
                            snap = {"step": STATE.step,
                                    "total_steps": STATE.total_steps,
                                    "loss": STATE.loss, "epoch": STATE.epoch}
                        now = time.monotonic()
                        if snap["step"] != last_jsonl_step and (
                                now - last_jsonl_at >= 5 or snap["step"] % 50 == 0):
                            last_jsonl_step, last_jsonl_at = snap["step"], now
                            pct = (round(100.0 * snap["step"] / snap["total_steps"], 2)
                                   if snap["total_steps"] else None)
                            log_event("training_progress", percent=pct, **snap)
        code = proc.wait()
        with STATE.lock:
            STATE.exit_code, STATE.proc = code, None
            STATE.finished_at = now_iso()
            STATE.finished_monotonic = time.monotonic()
            STATE.phase = "done" if code == 0 else "failed"
            if code != 0:
                STATE.error = f"training exited with code {code}; see logs/train.log"
        log_event("training_finished", exit_code=code,
                  files=[f["name"] for f in list_files()])
    except Exception as exc:
        with STATE.lock:
            STATE.phase = "failed"
            STATE.error = str(exc)[:500]
            STATE.finished_at = now_iso()
            STATE.finished_monotonic = time.monotonic()
            STATE.proc = None
        log_event("training_failed", error=str(exc)[:500])


def _dry_run() -> None:
    """Solo con TRAINER_DRY_RUN=1 (prueba local sin GPU): simula progreso."""
    with STATE.lock:
        STATE.phase = "training"
    log_event("training_start", dry_run=True, total_steps=TOTAL_STEPS)
    with open(TRAIN_LOG, "a", encoding="utf-8") as logfh:
        for step in (0, TOTAL_STEPS // 2, TOTAL_STEPS):
            line = (f"steps: {100 * step // max(TOTAL_STEPS,1)}%| | "
                    f"{step}/{TOTAL_STEPS} [00:01<00:01, 1.00s/it, avr_loss=0.100]")
            logfh.write(line + "\n")
            parsed = parse_progress_line(line) or {}
            with STATE.lock:
                STATE.step = parsed.get("step", step)
                STATE.loss = parsed.get("loss")
                STATE.tail.append(line)
            log_event("training_progress", dry_run=True, step=STATE.step,
                      total_steps=TOTAL_STEPS, loss=STATE.loss,
                      percent=round(100.0 * STATE.step / max(TOTAL_STEPS, 1), 2))
            time.sleep(0.05)
    with STATE.lock:
        STATE.phase, STATE.exit_code = "done", 0
        STATE.finished_at = now_iso()
        STATE.finished_monotonic = time.monotonic()
    log_event("training_finished", dry_run=True, exit_code=0)


# ---------------------------------------------------------------- archivos
def list_files() -> list[dict]:
    out = []
    if not OUTPUT_DIR.is_dir():
        return out
    for p in sorted(OUTPUT_DIR.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        if p.suffix.lower() not in DOWNLOAD_EXTS or p.name.endswith(".part"):
            continue
        rel = p.relative_to(OUTPUT_DIR).as_posix()
        kind = ("checkpoint" if p.suffix.lower() == ".safetensors"
                else "sample" if rel.startswith("sample/")
                else "log" if rel.startswith("logs/") else "other")
        st = p.stat()
        out.append({"name": rel, "kind": kind, "bytes": st.st_size,
                    "mtime": datetime.fromtimestamp(
                        st.st_mtime, timezone.utc).isoformat(timespec="seconds")})
    return out


def resolve_download(name: str) -> Path | None:
    if not name or "\x00" in name:
        return None
    rel = Path(unquote(name).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        return None
    if rel.suffix.lower() not in DOWNLOAD_EXTS:
        return None
    target = (OUTPUT_DIR / rel).resolve()
    try:
        target.relative_to(OUTPUT_DIR.resolve())
    except ValueError:
        return None
    if target.is_symlink() or not target.is_file():
        return None
    return target


# ------------------------------------------------------------------ upload
class UploadError(ValueError):
    pass


def _magic_ok(ext: str, head: bytes) -> bool:
    if ext == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"):
        return head.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    return True


def validate_and_install_zip(zip_path: Path) -> dict:
    """Valida el zip (traversal, symlinks, bombas, pares imagen/caption)
    y reemplaza DATA_DIR atomicamente. No toca el dataset si algo falla."""
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise UploadError(f"not a valid zip: {exc}") from exc
    entries = []
    seen: dict[str, str] = {}
    total_uncompressed = 0
    with zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if info.is_dir() or name.endswith("/"):
                continue
            parts = [p for p in name.split("/") if p not in ("", ".")]
            if not parts or name.startswith("/") or ".." in parts \
                    or re.match(r"^[A-Za-z]:", name) or "\x00" in name:
                raise UploadError(f"unsafe path in zip: {info.filename!r}")
            if parts[0] == "__MACOSX" or parts[-1] == ".DS_Store":
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise UploadError(f"symlink in zip: {info.filename!r}")
            base = parts[-1]
            ext = Path(base).suffix.lower()
            if ext not in DATASET_EXTS:
                raise UploadError(
                    f"file type not allowed: {base!r} "
                    f"(only {sorted(DATASET_EXTS)})")
            key = base.lower()
            if key in seen:
                raise UploadError(f"duplicate file name in zip: {base!r}")
            seen[key] = base
            if info.file_size > 100 * 1024 * 1024:
                raise UploadError(f"file too large: {base!r}")
            if info.file_size > 10 * 1024 * 1024 and info.compress_size and \
                    info.file_size / info.compress_size > 100:
                raise UploadError(f"suspicious compression ratio: {base!r}")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                raise UploadError("dataset too large when uncompressed")
            entries.append((info, base, ext))
        if not entries:
            raise UploadError("zip contains no dataset files")
        if len(entries) > MAX_FILES:
            raise UploadError(f"too many files: {len(entries)} > {MAX_FILES}")
        images = {Path(b).stem for _, b, e in entries if e in IMAGE_EXTS}
        captions = {Path(b).stem for _, b, e in entries if e == ".txt"}
        if not images:
            raise UploadError("zip contains no images")
        if images != captions:
            raise UploadError(
                "image/caption mismatch: "
                f"missing_captions={sorted(images - captions)[:20]} "
                f"orphan_captions={sorted(captions - images)[:20]}")
        if EXPECTED_COUNT and len(images) != EXPECTED_COUNT:
            raise UploadError(
                f"expected {EXPECTED_COUNT} image/caption pairs, "
                f"got {len(images)}")
        staging = DATA_DIR.parent / f".staging-{uuid.uuid4().hex}"
        staging.mkdir(parents=True)
        try:
            for info, base, ext in entries:
                dest = staging / base
                written = 0
                head = b""
                with zf.open(info) as src, open(dest, "wb") as fh:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        if len(head) < 16:
                            head += chunk[:16 - len(head)]
                        written += len(chunk)
                        if written > info.file_size or written > 100 * 1024 * 1024:
                            raise UploadError(f"file expands beyond declared size: {base!r}")
                        fh.write(chunk)
                if ext in IMAGE_EXTS and not _magic_ok(ext, head):
                    raise UploadError(f"image content does not match extension: {base!r}")
                if ext == ".txt":
                    text = dest.read_bytes()
                    if not text.strip() or len(text) > 100 * 1024:
                        raise UploadError(f"caption empty or too large: {base!r}")
                    text.decode("utf-8")  # UnicodeDecodeError -> UploadError abajo
            backup = DATA_DIR.parent / f".backup-{uuid.uuid4().hex}"
            had_old = DATA_DIR.exists()
            if had_old:
                os.replace(DATA_DIR, backup)
            try:
                os.replace(staging, DATA_DIR)
            except OSError:
                if had_old and backup.exists():
                    os.replace(backup, DATA_DIR)
                raise
            if had_old:
                shutil.rmtree(backup, ignore_errors=True)
        except UnicodeDecodeError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            raise UploadError(f"caption is not valid UTF-8: {exc}") from exc
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return {"images": len(images), "captions": len(captions),
            "files": sorted(seen.values()),
            "uncompressed_bytes": total_uncompressed}


# ------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "lora-trainer"
    sys_version = ""
    timeout = 180

    # -- utilidades
    def _send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _auth_ok(self) -> bool:
        if ALLOW_NO_AUTH and not TOKEN:
            return True
        if not TOKEN:
            return False
        header = self.headers.get("Authorization", "")
        scheme, _, value = header.partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(value, TOKEN)

    def _require_auth(self) -> bool:
        if not TOKEN and not ALLOW_NO_AUTH:
            self._send_json(503, {"ok": False,
                                  "error": "TRAINER_TOKEN not configured"})
            return False
        if not self._auth_ok():
            self.send_response(401)
            self.send_header("WWW-Authenticate", "Bearer")
            self.send_header("Content-Type", "application/json")
            body = b'{"ok": false, "error": "unauthorized"}'
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return False
        return True

    def log_message(self, fmt, *args):  # sin query ni cabeceras sensibles
        path = urlparse(self.path).path
        print(json.dumps({"ts": now_iso(), "event": "http",
                          "method": self.command, "path": path}),
              flush=True)

    # -- GET
    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        path, qs = parsed.path.rstrip("/") or "/", parse_qs(parsed.query)
        if path == "/health":
            return self._send_json(200, {"ok": True, "service": "lora-trainer",
                                         "time": now_iso()})
        if path == "/ready":
            problems = []
            if not TOKEN and not ALLOW_NO_AUTH:
                problems.append("TRAINER_TOKEN not configured")
            try:
                ensure_dirs()
                probe = OUTPUT_DIR / ".ready-probe"
                probe.write_text("ok")
                probe.unlink()
            except OSError as exc:
                problems.append(f"output dir not writable: {exc}")
            if not TRAIN_CONFIG.is_file():
                problems.append(f"train config missing: {TRAIN_CONFIG}")
            code = 200 if not problems else 503
            return self._send_json(code, {"ok": not problems,
                                          "ready": not problems,
                                          "problems": problems,
                                          "phase": STATE.phase})
        if path == "/":
            return self._send_json(200, {
                "ok": True, "service": "lora-trainer",
                "endpoints": ["GET /health", "GET /ready", "GET /status",
                              "POST /upload", "POST /start", "POST /stop",
                              "GET /files", "GET /download?name=",
                              "GET /logs?tail="]})
        if not self._require_auth():
            return
        if path == "/status":
            return self._send_json(200, STATE.snapshot())
        if path == "/files":
            files = list_files()
            return self._send_json(200, {"ok": True, "count": len(files),
                                         "files": files})
        if path == "/logs":
            try:
                tail = max(1, min(1000, int(qs.get("tail", ["200"])[0])))
            except ValueError:
                return self._send_json(400, {"ok": False, "error": "tail must be int"})
            if not TRAIN_LOG.is_file():
                return self._send_json(404, {"ok": False, "error": "no train log yet"})
            lines = TRAIN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
            body = ("\n".join(lines[-tail:]) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(body)
        if path == "/download":
            names = qs.get("name", [])
            target = resolve_download(names[0]) if len(names) == 1 else None
            if target is None:
                return self._send_json(404, {"ok": False,
                                             "error": "file not found or not allowed"})
            return self._download(target)
        return self._send_json(404, {"ok": False, "error": "not found"})

    def _download(self, target: Path) -> None:
        size = target.stat().st_size
        start, end, code = 0, size - 1, 200
        range_header = self.headers.get("Range", "")
        m = re.match(r"bytes=(\d*)-(\d*)$", range_header.strip())
        if range_header and m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:  # sufijo: ultimos N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            end = min(end, size - 1)
            code = 206
        length = end - start + 1
        ctype = ("application/octet-stream" if target.suffix == ".safetensors"
                 else "image/png" if target.suffix == ".png"
                 else "text/plain; charset=utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", target.name)
        self.send_header("Content-Disposition",
                         f'attachment; filename="{safe_name}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        with open(target, "rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    # -- POST
    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path not in ("/upload", "/start", "/stop"):
            return self._send_json(404, {"ok": False, "error": "not found"})
        if not self._require_auth():
            return
        if path == "/upload":
            return self._upload()
        if path == "/start":
            return self._start()
        return self._stop()

    def _read_small_json(self) -> dict | None:
        length = self.headers.get("Content-Length")
        if length is None or int(length) == 0:
            return {}
        if int(length) > 64 * 1024:
            self._send_json(413, {"ok": False, "error": "body too large"})
            return None
        raw = self.rfile.read(int(length))
        try:
            obj = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"ok": False, "error": "body must be JSON"})
            return None
        if not isinstance(obj, dict):
            self._send_json(400, {"ok": False, "error": "body must be a JSON object"})
            return None
        return obj

    def _upload(self) -> None:
        if STATE.running:
            return self._send_json(409, {"ok": False,
                                         "error": "training in progress"})
        length_hdr = self.headers.get("Content-Length")
        if length_hdr is None:
            return self._send_json(411, {"ok": False,
                                         "error": "Content-Length required"})
        try:
            length = int(length_hdr)
        except ValueError:
            return self._send_json(400, {"ok": False, "error": "bad Content-Length"})
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            return self._send_json(413, {"ok": False,
                                         "error": f"zip must be 1..{MAX_UPLOAD_BYTES} bytes"})
        if not ACTION_LOCK.acquire(blocking=False):
            return self._send_json(409, {"ok": False, "error": "another action in progress"})
        tmp = None
        try:
            ensure_dirs()
            tmp = DATA_DIR.parent / f".upload-{uuid.uuid4().hex}.zip"
            digest = hashlib.sha256()
            remaining = length
            with open(tmp, "wb") as fh:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        return self._send_json(400, {"ok": False,
                                                     "error": "upload truncated"})
                    digest.update(chunk)
                    fh.write(chunk)
                    remaining -= len(chunk)
            result = validate_and_install_zip(tmp)
            log_event("dataset_uploaded", images=result["images"],
                      zip_bytes=length, zip_sha256=digest.hexdigest())
            return self._send_json(201, {"ok": True, "zip_bytes": length,
                                         "zip_sha256": digest.hexdigest(),
                                         **result,
                                         "dataset": dataset_counts()})
        except UploadError as exc:
            return self._send_json(400, {"ok": False, "error": str(exc)})
        except OSError as exc:
            return self._send_json(500, {"ok": False, "error": f"io error: {exc}"})
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            ACTION_LOCK.release()

    def _start(self) -> None:
        body = self._read_small_json()
        if body is None:
            return
        if body:
            return self._send_json(400, {
                "ok": False,
                "error": "no overrides allowed; POST {} to train with baked config"})
        if STATE.running:
            return self._send_json(409, {"ok": False, "error": "already running",
                                         "phase": STATE.phase})
        counts = dataset_counts()
        if counts["paired"] == 0 or counts["missing_captions"] \
                or counts["orphan_captions"]:
            return self._send_json(409, {"ok": False,
                                         "error": "dataset not uploaded or unpaired",
                                         "dataset": counts})
        if EXPECTED_COUNT and counts["paired"] != EXPECTED_COUNT:
            return self._send_json(409, {"ok": False,
                                         "error": f"expected {EXPECTED_COUNT} pairs",
                                         "dataset": counts})
        if not DRY_RUN and not (SD_SCRIPTS_DIR / "sdxl_train_network.py").is_file():
            return self._send_json(500, {"ok": False,
                                         "error": f"sd-scripts not found in {SD_SCRIPTS_DIR}"})
        if not ACTION_LOCK.acquire(blocking=False):
            return self._send_json(409, {"ok": False, "error": "another action in progress"})
        try:
            with STATE.lock:
                STATE.phase = "downloading_model" if not DRY_RUN else "training"
                STATE.started_at = now_iso()
                STATE.started_monotonic = time.monotonic()
                STATE.finished_at = None
                STATE.finished_monotonic = None
                STATE.exit_code = None
                STATE.error = None
                STATE.step, STATE.loss, STATE.epoch = 0, None, None
                STATE.total_steps = TOTAL_STEPS
                STATE.download_bytes, STATE.download_total = 0, None
                STATE.cancel.clear()
            thread = threading.Thread(target=self._run_and_release, daemon=True)
            thread.start()
        except BaseException:
            ACTION_LOCK.release()
            raise
        return self._send_json(202, {"ok": True, "accepted": True,
                                     **{k: STATE.snapshot()[k]
                                        for k in ("phase", "progress", "dataset")}})

    def _run_and_release(self) -> None:
        try:
            run_training()
        finally:
            ACTION_LOCK.release()

    def _stop(self) -> None:
        body = self._read_small_json()
        if body is None:
            return
        if not STATE.running:
            return self._send_json(409, {"ok": False, "error": "not running",
                                         "phase": STATE.phase})
        STATE.cancel.set()
        with STATE.lock:
            proc = STATE.proc
            STATE.phase = "stopping"
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
        log_event("training_stop_requested")
        return self._send_json(202, {"ok": True, "phase": "stopping"})

    def do_PUT(self):  # noqa: N802
        self._send_json(405, {"ok": False, "error": "method not allowed"})

    do_DELETE = do_PUT
    do_PATCH = do_PUT


def main() -> int:
    ensure_dirs()
    if not TOKEN and not ALLOW_NO_AUTH:
        print(json.dumps({"ts": now_iso(), "event": "fatal",
                          "error": "TRAINER_TOKEN not set; refusing to serve "
                                   "protected endpoints (set TRAINER_TOKEN, or "
                                   "TRAINER_ALLOW_NO_AUTH=1 for local test only)"}),
              flush=True)
        # Se sirve igualmente /health y /ready=503 para que el fallo sea
        # visible en Salad en vez de un crash-loop opaco.
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    log_event("server_start", host=HOST, port=PORT, dry_run=DRY_RUN,
              auth_configured=bool(TOKEN), expected_dataset=EXPECTED_COUNT,
              total_steps=TOTAL_STEPS, data_dir=str(DATA_DIR),
              output_dir=str(OUTPUT_DIR))
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
