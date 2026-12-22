import asyncio
import contextlib
import io
import json
import os
import re
import tarfile
import tempfile
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from gbff_toolbox import GBFFParseError, GBFFSequenceError
from gbff_toolbox.parser import GBFFParser

# Works both when started from genbank-be (`uvicorn app.main:app`) and from
# inside the app folder (`uvicorn main:app`).
try:
    from app.schemas import (
        CacheStats,
        ErrorResponse,
        ExtractMultipleRequest,
        ExtractRequest,
        ExtractResponse,
        ParseErrorResponse,
        ParseTextRequest,
        RecordResponse,
    )
except ModuleNotFoundError:
    from schemas import (  # type: ignore[no-redef]
        CacheStats,
        ErrorResponse,
        ExtractMultipleRequest,
        ExtractRequest,
        ExtractResponse,
        ParseErrorResponse,
        ParseTextRequest,
        RecordResponse,
    )

# ---------------------------------------------------------------------------
# Environment / config loading
# ---------------------------------------------------------------------------
APP_ENV = os.environ.get("APP_ENV", "local").strip().lower()
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, f".env.{APP_ENV}"), override=False)


def _parse_limit(raw: str | None, default: int | None) -> int | None:
    """Parse a numeric limit from the environment.
    - Not set at all -> `default`.
    - Set to "" or "0" -> None, meaning no limit.
    - Any other value -> that number.
    """
    if raw is None:
        return default
    raw = raw.strip()
    if raw in ("", "0"):
        return None
    return int(raw)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CACHE_MAX_ENTRIES = int(os.environ.get("GBFF_CACHE_MAX_ENTRIES", "50"))
CACHE_TTL_SECONDS = int(os.environ.get("GBFF_CACHE_TTL_SECONDS", str(30 * 60)))  # 30 minutes
CACHE_SWEEP_INTERVAL_SECONDS = int(os.environ.get("GBFF_CACHE_SWEEP_INTERVAL_SECONDS", "300"))
# Memory budget for all cached records together, in MB (empty/0 = no budget).
CACHE_MAX_MEMORY_MB = _parse_limit(os.environ.get("GBFF_CACHE_MAX_MEMORY_MB"), default=1024)
# A parsed record (Rust structs + the Python views created on first access)
# takes roughly this many times the size of its GenBank text. Measured at
# about 3.5x on E. coli (11.9 MB); 4 leaves a margin.
CACHE_MEMORY_FACTOR = float(os.environ.get("GBFF_CACHE_MEMORY_FACTOR", "4"))
# Unset -> 50 MB; "" or "0" -> no limit.
MAX_UPLOAD_BYTES = _parse_limit(os.environ.get("GBFF_MAX_UPLOAD_BYTES"), default=50 * 1024 * 1024)
# Max features in one /api/extract-multiple request (unset, "" or "0" = no limit).
MAX_EXTRACT_FEATURES = _parse_limit(os.environ.get("GBFF_MAX_EXTRACT_FEATURES"), default=None)
CORS_ALLOW_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ALLOW_ORIGINS", "*").split(",")
    if origin.strip()
] or ["*"]


class CacheBudgetExceeded(Exception):
    """A single record is larger than the whole cache memory budget."""


class TTLCache:
    """Thread-safe cache with per-entry expiry, bounded by entries and memory.

    Holds parsed GenBank records between the /api/parse call that creates
    them and the /api/extract* calls that read them back by file_id.

    - Expiry is sliding: every successful `get` restarts the entry's timer,
      so a user who keeps working is not logged out after `ttl_seconds`.
    - Least recently used entries are evicted while there are more than
      `max_entries` of them or their estimated size exceeds `max_bytes`.
    """

    def __init__(self, max_entries: int, ttl_seconds: int, max_bytes: int | None):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.max_bytes = max_bytes
        # key -> (last_used, estimated_bytes, value)
        self._store: "OrderedDict[str, tuple[float, int, object]]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def _drop(self, key: str) -> None:
        _, size, _ = self._store.pop(key)
        self._bytes -= size

    def set(self, key: str, value, size_bytes: int) -> None:
        if self.max_bytes is not None and size_bytes > self.max_bytes:
            raise CacheBudgetExceeded(size_bytes)
        with self._lock:
            if key in self._store:
                self._drop(key)
            self._store[key] = (time.monotonic(), size_bytes, value)
            self._bytes += size_bytes
            while len(self._store) > self.max_entries or (
                self.max_bytes is not None and self._bytes > self.max_bytes
            ):
                oldest = next(iter(self._store))
                self._drop(oldest)

    def get(self, key: str):
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            last_used, size, value = entry
            now = time.monotonic()
            if now - last_used > self.ttl_seconds:
                self._drop(key)
                return None
            self._store[key] = (now, size, value)  # sliding expiry
            self._store.move_to_end(key)
            return value

    def purge_expired(self) -> int:
        """Drop entries unused for longer than the TTL. Returns how many were removed."""
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (t, _, _) in self._store.items() if now - t > self.ttl_seconds]
            for k in expired:
                self._drop(k)
            return len(expired)

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


parsed_records_cache = TTLCache(
    max_entries=CACHE_MAX_ENTRIES,
    ttl_seconds=CACHE_TTL_SECONDS,
    max_bytes=None if CACHE_MAX_MEMORY_MB is None else CACHE_MAX_MEMORY_MB * 1024 * 1024,
)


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


API_DESCRIPTION = """
Backend of **GBFF Toolbox**: parses one GenBank record with the `gbff-toolbox`
library and serves its feature sequences as FASTA.

**Workflow**

1. `POST /api/parse` (file upload) or `POST /api/parse-text` (pasted text)
   returns the parsed record and a `file_id`.
2. Use that `file_id` with `/api/extract` (one feature) or
   `/api/extract-multiple` (many features as ZIP, tar.gz or one FASTA file).
3. `GET /api/record/{file_id}` returns the record again, e.g. after a page refresh.

Parsed records live in an in-memory cache: they expire after a period without
use, and the least recently used ones are dropped when the cache's memory
budget is reached. An expired `file_id` gives 404.

Coordinates are 1-based and inclusive, as in GenBank files.
"""

OPENAPI_TAGS = [
    {"name": "parse", "description": "Load a GenBank record (one record per request)."},
    {"name": "extract", "description": "Feature sequences as FASTA."},
    {"name": "server", "description": "Cache state and configured limits."},
]

app = FastAPI(
    title="GBFF Toolbox API",
    version="0.1.0",
    description=API_DESCRIPTION,
    openapi_tags=OPENAPI_TAGS,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    # No cookies or auth headers are used, so credentials stay off. With a
    # "*" origin, credentials on would make Starlette echo any requesting
    # origin back, which is not wanted.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    # Lets the browser read the archive file name and the list of skipped
    # features on /api/extract-multiple downloads.
    expose_headers=["Content-Disposition", "X-Skipped-Features"],
)


# File extensions accepted by /api/parse (.gp = GenPept protein records).
ACCEPTED_SUFFIXES = (".gbff", ".gb", ".gbk", ".genbank", ".gbwithparts", ".gp", ".seq", ".txt")

# Line width of exported FASTA sequences: 0 = the whole sequence on one
# line (default); e.g. 70 wraps it like NCBI downloads.
FASTA_LINE_WIDTH = int(os.environ.get("GBFF_FASTA_LINE_WIDTH", "0"))

# Read uploads in chunks of this size so the size limit is enforced before
# the whole file is in memory.
_UPLOAD_CHUNK_BYTES = 1024 * 1024

# A GenBank record starts with a line beginning with "LOCUS". The web
# interface shows one record per upload, so files with several records are
# rejected instead of silently showing only the first one.
_RECORD_START = re.compile(r"^LOCUS", re.MULTILINE)


def _count_records(text: str) -> int:
    return len(_RECORD_START.findall(text.lstrip("﻿")))


# Error responses shared by several endpoints, for the OpenAPI docs.
_SESSION_EXPIRED = {404: {"model": ErrorResponse, "description": "Unknown or expired `file_id`: parse the record again."}}
_PARSE_ERRORS = {
    413: {"model": ErrorResponse, "description": "Input larger than the upload limit, or the record would not fit in the cache's memory budget."},
    422: {
        "model": ParseErrorResponse,
        "description": "Not a single GenBank record, or the record is malformed. "
                       "For parse errors, `error` gives the line, column, section and feature.",
    },
}


def _limit_mb(limit_bytes: int) -> str:
    return f"{limit_bytes / (1024 * 1024):g} MB"


def _sanitize_filename(value: str, default: str = "record") -> str:
    if not value:
        value = default
    value = value.strip()
    value = re.sub(r"[^\w\-.]+", "_", value, flags=re.UNICODE)
    value = re.sub(r"_+", "_", value).strip("._")
    if not value:
        value = default
    return value[:120]


def _feature_fasta(record, idx: int, protein: bool) -> tuple[str, str, str]:
    """(NCBI-style header, sequence, FASTA text) of one feature.

    Raises GBFFSequenceError if the sequence cannot be produced (protein
    requested for a feature without /translation, location in another
    record, record without ORIGIN).
    """
    sequence = GBFFParser.feature_sequence(record, idx, protein=protein)
    header = GBFFParser.ncbi_fasta_header(record, idx, protein=protein)
    return header, sequence, GBFFParser.format_fasta(header, sequence, FASTA_LINE_WIDTH)


def _fasta_file_stem(header: str, default: str) -> str:
    """File name stem from a definition line: its identifier without '>lcl|'."""
    identifier = header.split()[0].lstrip(">")
    if identifier.startswith("lcl|"):
        identifier = identifier[len("lcl|"):]
    return _sanitize_filename(identifier, default=default)


def _record_to_dict(record) -> dict:
    """The record as the JSON the frontend reads, plus a `location_string`
    per feature written in GenBank syntax (complement(), join(), order(),
    partial ends, remote parts...), so the table can show it as in the file.
    """
    fd, tmp_path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        GBFFParser.save_record(record, tmp_path, "json")
        with open(tmp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    finally:
        os.remove(tmp_path)

    features = record.features  # read once: older library builds copy on every access
    for item, feature in zip(data.get("features", []), features):
        item["location_string"] = GBFFParser.location_to_string(feature.location)
    return data


def _parse_and_store(text: str) -> dict:
    """Validate, parse and cache one GenBank record; return its JSON dict.

    Runs in a worker thread (see `asyncio.to_thread` in the endpoints).
    Raises HTTPException for input the web app cannot handle.
    """
    record_count = _count_records(text)
    if record_count == 0:
        raise HTTPException(
            status_code=422,
            detail="This does not look like a GenBank record: no line starts with LOCUS.",
        )
    if record_count > 1:
        raise HTTPException(
            status_code=422,
            detail=(
                f"The input contains {record_count} GenBank records, but only "
                "single records are supported. Split it into one file per "
                "record and load them separately."
            ),
        )

    record = GBFFParser.parse_record_string(text, seq_parse=True)

    file_id = str(uuid.uuid4())
    estimated_bytes = int(len(text) * CACHE_MEMORY_FACTOR)
    try:
        parsed_records_cache.set(file_id, record, estimated_bytes)
    except CacheBudgetExceeded:
        raise HTTPException(
            status_code=413,
            detail=(
                f"This record needs about {_limit_mb(estimated_bytes)} of server memory, "
                f"more than the limit of {CACHE_MAX_MEMORY_MB} MB."
            ),
        )

    data = _record_to_dict(record)
    data["file_id"] = file_id
    return data


async def _parse_response(text: str):
    """Parse off the event loop and turn parse errors into a 422 response."""
    try:
        return await asyncio.to_thread(_parse_and_store, text)
    except GBFFParseError as e:
        # 422 with the readable message in "detail" (what the frontend
        # shows) and the structured location in "error".
        return JSONResponse(status_code=422, content={"detail": str(e), "error": e.to_dict()})


@app.get("/api/cache/stats", tags=["server"], summary="Cache state and limits", response_model=CacheStats)
def cache_stats():
    """Current number of cached records, their estimated memory, and the
    configured limits (upload size, memory budget, expiry, CORS origins)."""
    return {
        "app_env": APP_ENV,
        "entries": len(parsed_records_cache),
        "max_entries": CACHE_MAX_ENTRIES,
        "estimated_memory_mb": round(parsed_records_cache.used_bytes / (1024 * 1024), 1),
        "max_memory_mb": CACHE_MAX_MEMORY_MB,
        "ttl_seconds": CACHE_TTL_SECONDS,
        "sweep_interval_seconds": CACHE_SWEEP_INTERVAL_SECONDS,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_extract_features": MAX_EXTRACT_FEATURES,
        "cors_allow_origins": CORS_ALLOW_ORIGINS,
    }


@app.get(
    "/api/record/{file_id}",
    tags=["parse"],
    summary="Get a parsed record again",
    responses={200: {"model": RecordResponse}, **_SESSION_EXPIRED},
)
async def get_record(file_id: str):
    """Returns the record parsed earlier under `file_id` (used by the
    frontend to restore the view after a page refresh). Restarts the
    record's expiry timer."""
    record = parsed_records_cache.get(file_id)
    if not record:
        raise HTTPException(status_code=404, detail="Session expired. Please re-upload the file.")

    data = await asyncio.to_thread(_record_to_dict, record)
    data["file_id"] = file_id
    return data


@app.post(
    "/api/parse",
    tags=["parse"],
    summary="Parse an uploaded GenBank file",
    responses={
        200: {"model": RecordResponse, "description": "The parsed record and its `file_id`."},
        400: {"model": ErrorResponse, "description": "Unsupported file extension, or the file is not UTF-8 text."},
        **_PARSE_ERRORS,
    },
)
async def parse_file(
    file: UploadFile = File(
        description="One GenBank record: .gb, .gbk, .gbff, .genbank, .gbwithparts, .gp (GenPept), .seq or .txt.",
    ),
):
    """Parses one GenBank record and keeps it in the cache.

    Each feature has its location both as a list of parts and as
    `location_string` in GenBank syntax. Files with more than one record
    are rejected with 422.
    """
    if not (file.filename or "").lower().endswith(ACCEPTED_SUFFIXES):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Accepted extensions: {', '.join(ACCEPTED_SUFFIXES)}.",
        )

    too_large = HTTPException(
        status_code=413,
        detail=f"File too large. Max allowed size is {_limit_mb(MAX_UPLOAD_BYTES or 0)}.",
    )
    if MAX_UPLOAD_BYTES is not None and file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise too_large

    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(_UPLOAD_CHUNK_BYTES):
        total += len(chunk)
        if MAX_UPLOAD_BYTES is not None and total > MAX_UPLOAD_BYTES:
            raise too_large
        chunks.append(chunk)

    try:
        text = b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="The file is not UTF-8 text. Is it compressed (e.g. .gz) or binary?",
        )
    return await _parse_response(text)


@app.post(
    "/api/parse-text",
    tags=["parse"],
    summary="Parse a GenBank record pasted as text",
    responses={
        200: {"model": RecordResponse, "description": "The parsed record and its `file_id`."},
        400: {"model": ErrorResponse, "description": "The text is empty."},
        **_PARSE_ERRORS,
    },
)
async def parse_text(req: ParseTextRequest):
    """Same as /api/parse, for a record sent as JSON text instead of a file.
    The same size limit and checks apply."""
    text = req.content
    if not text.strip():
        raise HTTPException(status_code=400, detail="The pasted text is empty.")
    if MAX_UPLOAD_BYTES is not None and len(text.encode("utf-8")) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Pasted text too large. Max allowed size is {_limit_mb(MAX_UPLOAD_BYTES)}.",
        )
    return await _parse_response(text)


@app.post(
    "/api/extract",
    tags=["extract"],
    summary="One feature as FASTA",
    response_model=ExtractResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid `feature_index`, or no sequence for this feature "
                                                     "(protein without /translation, part in another record, no ORIGIN)."},
        **_SESSION_EXPIRED,
    },
)
def extract_feature(req: ExtractRequest):
    """The feature's nucleotide sequence (strand-aware, joins and origin-spanning
    ranges resolved) or its protein `/translation`, with an NCBI-style
    definition line."""
    record = parsed_records_cache.get(req.file_id)
    if not record:
        raise HTTPException(status_code=404, detail="Session expired. Please re-upload the file.")

    if req.feature_index < 0 or req.feature_index >= len(record.features):
        raise HTTPException(status_code=400, detail=f"Invalid feature_index: {req.feature_index}")

    protein = req.sequence_type == "protein"
    try:
        header, extracted_seq, fasta_content = _feature_fasta(record, req.feature_index, protein)
    except GBFFSequenceError as e:
        raise HTTPException(status_code=400, detail=str(e))

    stem = _fasta_file_stem(header, default=f"feature_{req.feature_index}")
    return {
        "sequence": extracted_seq,
        "header": header,
        "fasta_content": fasta_content,
        "file_name": f"{stem}.fasta",
        "sequence_type": req.sequence_type,
    }


@app.post(
    "/api/extract-multiple",
    tags=["extract"],
    summary="Many features as one download",
    response_class=Response,
    responses={
        200: {
            "description": "The download. Features without a sequence of the requested type are left out "
                           "and listed in `X-Skipped-Features`.",
            "content": {
                "application/zip": {"schema": {"type": "string", "format": "binary"}},
                "application/gzip": {"schema": {"type": "string", "format": "binary"}},
                "text/x-fasta": {"schema": {"type": "string"}},
            },
            "headers": {
                "Content-Disposition": {"description": "Suggested file name.", "schema": {"type": "string"}},
                "X-Skipped-Features": {
                    "description": "Comma-separated feature indices that were skipped (empty if none).",
                    "schema": {"type": "string"},
                },
            },
        },
        400: {"model": ErrorResponse, "description": "Invalid index, too many features, or none of them has a sequence."},
        **_SESSION_EXPIRED,
    },
)
def extract_multiple_features(req: ExtractMultipleRequest):
    """FASTA of the selected features as a ZIP or tar.gz (one file per
    feature) or as one combined FASTA file. There is no limit on the number
    of features unless `GBFF_MAX_EXTRACT_FEATURES` is set."""
    record = parsed_records_cache.get(req.file_id)
    if not record:
        raise HTTPException(status_code=404, detail="Session expired. Please re-upload the file.")

    # Deduplicate while preserving order
    indices = list(dict.fromkeys(req.feature_indices))

    if MAX_EXTRACT_FEATURES is not None and len(indices) > MAX_EXTRACT_FEATURES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many features requested (max {MAX_EXTRACT_FEATURES}).",
        )

    # Validate all indices first
    feature_count = len(record.features)
    for idx in indices:
        if idx < 0 or idx >= feature_count:
            raise HTTPException(status_code=400, detail=f"Invalid feature_index: {idx}")

    protein = req.sequence_type == "protein"
    safe_locus = _sanitize_filename(req.locus_name, default="record")
    archive_base = f"{safe_locus}_{'proteins' if protein else 'features'}"

    # Build FASTA files in memory. Features whose sequence cannot be
    # produced (no /translation for a protein download, a location in
    # another record, ...) are skipped and reported in X-Skipped-Features.
    features = record.features
    fasta_files: list[tuple[str, bytes]] = []
    skipped: list[int] = []
    for idx in indices:
        try:
            _, _, fasta_content = _feature_fasta(record, idx, protein)
        except GBFFSequenceError:
            skipped.append(idx)
            continue

        safe_key = _sanitize_filename(str(features[idx].key), default="feature")
        suffix = "_protein" if protein else ""
        file_name = f"{idx:04d}_{safe_key}{suffix}.fasta"
        fasta_files.append((file_name, fasta_content.encode("utf-8")))

    if not fasta_files:
        what = "a /translation (protein sequence)" if protein else "an extractable sequence"
        raise HTTPException(status_code=400, detail=f"None of the selected features has {what}.")

    extra_headers = {"X-Skipped-Features": ",".join(str(i) for i in skipped)}

    if req.archive_format == "fasta":
        body = b"".join(content for _, content in fasta_files)
        file_name, media_type = f"{archive_base}.fasta", "text/x-fasta"
    elif req.archive_format == "zip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, content in fasta_files:
                zf.writestr(name, content)
        body = buf.getvalue()
        file_name, media_type = f"{archive_base}.zip", "application/zip"
    else:  # targz
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, content in fasta_files:
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tf.addfile(tarinfo=info, fileobj=io.BytesIO(content))
        body = buf.getvalue()
        file_name, media_type = f"{archive_base}.tar.gz", "application/gzip"

    headers = {"Content-Disposition": f'attachment; filename="{file_name}"', **extra_headers}
    return Response(content=body, media_type=media_type, headers=headers)
