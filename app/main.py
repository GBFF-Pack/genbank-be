import asyncio
import contextlib
import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
import tarfile
import zipfile
from collections import OrderedDict
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from gbff_toolbox.parser import GBFFParser

# ---------------------------------------------------------------------------
# Environment / config loading
# ---------------------------------------------------------------------------
APP_ENV = os.environ.get("APP_ENV", "local").strip().lower()
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, f".env.{APP_ENV}"), override=False)

# Reserved for the planned "Parse from NCBI" feature (see TopBar.tsx) -- not used yet.
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")


def _parse_max_upload_bytes(raw: str | None) -> int | None:
    """Parse GBFF_MAX_UPLOAD_BYTES.
    - Not set at all -> a safe 50MB default, so a bare `uvicorn app.main:app`
      run with no env file configured still has *some* cap.
    - Set to "" or "0" (what .env.local uses) -> None, meaning no cap.
    - Any other value -> that many bytes.
    """
    if raw is None:
        return 50 * 1024 * 1024
    raw = raw.strip()
    if raw in ("", "0"):
        return None
    return int(raw)


# ---------------------------------------------------------------------------
# Cache configuration
# ---------------------------------------------------------------------------
CACHE_MAX_ENTRIES = int(os.environ.get("GBFF_CACHE_MAX_ENTRIES", "50"))
CACHE_TTL_SECONDS = int(os.environ.get("GBFF_CACHE_TTL_SECONDS", str(30 * 60)))  # 30 minutes
CACHE_SWEEP_INTERVAL_SECONDS = int(os.environ.get("GBFF_CACHE_SWEEP_INTERVAL_SECONDS", "300"))
MAX_UPLOAD_BYTES = _parse_max_upload_bytes(os.environ.get("GBFF_MAX_UPLOAD_BYTES"))
CORS_ALLOW_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ALLOW_ORIGINS", "*").split(",")
    if origin.strip()
] or ["*"]


class TTLCache:
    """Thread-safe, size-bounded cache with per-entry expiry (LRU + TTL).

    Used to hold parsed GenBank records between the /api/parse call that
    creates them and the /api/extract* calls that read them back by
    file_id, without letting that state grow without bound.
    """

    def __init__(self, max_entries: int, ttl_seconds: int):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._store: "OrderedDict[str, tuple[float, object]]" = OrderedDict()
        self._lock = threading.Lock()

    def set(self, key: str, value) -> None:
        with self._lock:
            self._store[key] = (time.monotonic(), value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def get(self, key: str):
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            inserted_at, value = entry
            if time.monotonic() - inserted_at > self.ttl_seconds:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def purge_expired(self) -> int:
        """Drop entries older than the TTL. Returns how many were removed."""
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (t, _) in self._store.items() if now - t > self.ttl_seconds]
            for k in expired:
                del self._store[k]
            return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


parsed_records_cache = TTLCache(max_entries=CACHE_MAX_ENTRIES, ttl_seconds=CACHE_TTL_SECONDS)


async def _cache_sweeper() -> None:
    while True:
        await asyncio.sleep(CACHE_SWEEP_INTERVAL_SECONDS)
        parsed_records_cache.purge_expired()


@asynccontextmanager
async def lifespan(app: FastAPI):
    sweeper_task = asyncio.create_task(_cache_sweeper())
    try:
        yield
    finally:
        sweeper_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sweeper_task


app = FastAPI(title="GBFF Toolbox API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractRequest(BaseModel):
    file_id: str
    feature_index: int
    header_name: str


class ExtractMultipleRequest(BaseModel):
    file_id: str
    feature_indices: list[int] = Field(min_length=1)
    archive_format: str = Field(default="fasta")  # "zip", "targz", or "fasta" (single combined file)
    locus_name: str = Field(default="record")


def _sanitize_filename(value: str, default: str = "record") -> str:
    if not value:
        value = default
    value = value.strip()
    value = re.sub(r"[^\w\-.]+", "_", value, flags=re.UNICODE)
    value = re.sub(r"_+", "_", value).strip("._")
    if not value:
        value = default
    return value[:120]


def _record_to_dict(record) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
        GBFFParser.save_record(record, tmp.name, "json")
        tmp_path = tmp.name
    try:
        with open(tmp_path, "r", encoding="utf-8") as f:
            return json.load(f)
    finally:
        os.remove(tmp_path)


@app.get("/api/cache/stats")
def cache_stats():
    """Expose the cache's current size and bounds, mostly for debugging/verification."""
    return {
        "app_env": APP_ENV,
        "entries": len(parsed_records_cache),
        "max_entries": CACHE_MAX_ENTRIES,
        "ttl_seconds": CACHE_TTL_SECONDS,
        "sweep_interval_seconds": CACHE_SWEEP_INTERVAL_SECONDS,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "cors_allow_origins": CORS_ALLOW_ORIGINS,
    }


@app.get("/api/record/{file_id}")
def get_record(file_id: str):
    record = parsed_records_cache.get(file_id)
    if not record:
        raise HTTPException(status_code=404, detail="Session expired. Please re-upload the file.")

    data = _record_to_dict(record)
    data["file_id"] = file_id
    return data


@app.post("/api/parse")
async def parse_file(file: UploadFile = File(...)):
    if not file.filename.endswith((".gbff", ".gb", ".txt")):
        raise HTTPException(status_code=400, detail="Invalid file type.")

    try:
        content = await file.read()
        if MAX_UPLOAD_BYTES is not None and len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max allowed size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        decoded = content.decode("utf-8")

        record = GBFFParser.parse_record_string(decoded, seq_parse=True)

        file_id = str(uuid.uuid4())
        parsed_records_cache.set(file_id, record)

        data = _record_to_dict(record)
        data["file_id"] = file_id
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/extract")
def extract_feature(req: ExtractRequest):
    record = parsed_records_cache.get(req.file_id)
    if not record:
        raise HTTPException(status_code=404, detail="Session expired. Please re-upload the file.")

    if req.feature_index < 0 or req.feature_index >= len(record.features):
        raise HTTPException(status_code=400, detail=f"Invalid feature_index: {req.feature_index}")

    try:
        original_feature = record.features[req.feature_index]
        native_locations = original_feature.location
        origin_seq = record.origin

        extracted_seq = GBFFParser.parse_selected_feature_region(origin_seq, native_locations)
        safe_header = _sanitize_filename(req.header_name, default=f"feature_{req.feature_index}")

        fasta_content = f">{safe_header}\n{extracted_seq}"

        return {
            "sequence": extracted_seq,
            "fasta_content": fasta_content,
            "file_name": f"{safe_header}.fasta",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/extract-multiple")
def extract_multiple_features(req: ExtractMultipleRequest):
    record = parsed_records_cache.get(req.file_id)
    if not record:
        raise HTTPException(status_code=404, detail="Session expired. Please re-upload the file.")

    # Basic guardrails
    if len(req.feature_indices) > 1000:
        raise HTTPException(status_code=400, detail="Too many features requested (max 1000).")

    fmt = req.archive_format.lower()
    if fmt not in {"zip", "targz", "fasta"}:
        raise HTTPException(status_code=400, detail="archive_format must be 'zip', 'targz', or 'fasta'.")

    # Deduplicate while preserving order
    seen = set()
    indices = []
    for idx in req.feature_indices:
        if idx in seen:
            continue
        seen.add(idx)
        indices.append(idx)

    # Validate all indices first
    max_idx = len(record.features) - 1
    for idx in indices:
        if idx < 0 or idx > max_idx:
            raise HTTPException(status_code=400, detail=f"Invalid feature_index: {idx}")

    safe_locus = _sanitize_filename(req.locus_name, default="record")
    archive_base = f"{safe_locus}_features"

    # Build FASTA files in memory
    fasta_files: list[tuple[str, bytes]] = []
    for idx in indices:
        feature = record.features[idx]
        native_locations = feature.location
        origin_seq = record.origin
        extracted_seq = GBFFParser.parse_selected_feature_region(origin_seq, native_locations)

        feature_key = getattr(feature, "key", "feature")
        safe_key = _sanitize_filename(str(feature_key), default="feature")
        file_name = f"{idx:04d}_{safe_key}.fasta"
        header = f"{safe_locus}|idx={idx}|key={safe_key}"

        fasta_content = f">{header}\n{extracted_seq}\n".encode("utf-8")
        fasta_files.append((file_name, fasta_content))

    # Archive response
    try:
        buf = io.BytesIO()

        if fmt == "fasta":
            for _, content in fasta_files:
                buf.write(content)
            buf.seek(0)
            headers = {"Content-Disposition": f'attachment; filename="{archive_base}.fasta"'}
            return StreamingResponse(buf, media_type="text/x-fasta", headers=headers)

        if fmt == "zip":
            with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for name, content in fasta_files:
                    zf.writestr(name, content)
            buf.seek(0)
            headers = {"Content-Disposition": f'attachment; filename="{archive_base}.zip"'}
            return StreamingResponse(buf, media_type="application/zip", headers=headers)

        # targz
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, content in fasta_files:
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tf.addfile(tarinfo=info, fileobj=io.BytesIO(content))
        buf.seek(0)
        headers = {"Content-Disposition": f'attachment; filename="{archive_base}.tar.gz"'}
        return StreamingResponse(buf, media_type="application/gzip", headers=headers)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Archive creation failed: {e}")

