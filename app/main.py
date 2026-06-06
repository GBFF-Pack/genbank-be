import io
import json
import os
import re
import tempfile
import uuid
import tarfile
import zipfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from gbff_toolbox.parser import GBFFParser

app = FastAPI(title="GBFF Toolbox API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache for parsed native records.
parsed_records_cache = {}


class ExtractRequest(BaseModel):
    file_id: str
    feature_index: int
    header_name: str


class ExtractMultipleRequest(BaseModel):
    file_id: str
    feature_indices: list[int] = Field(min_length=1)
    archive_format: str = Field(default="zip")  # "zip" or "targz"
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


@app.post("/api/parse")
async def parse_file(file: UploadFile = File(...)):
    if not file.filename.endswith((".gbff", ".gb", ".txt")):
        raise HTTPException(status_code=400, detail="Invalid file type.")

    try:
        content = await file.read()
        decoded = content.decode("utf-8")

        record = GBFFParser.parse_record_string(decoded, seq_parse=True)

        file_id = str(uuid.uuid4())
        parsed_records_cache[file_id] = record

        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
            GBFFParser.save_record(record, tmp.name, "json")
            tmp_path = tmp.name

        with open(tmp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        os.remove(tmp_path)

        data["file_id"] = file_id
        return data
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
    if fmt not in {"zip", "targz"}:
        raise HTTPException(status_code=400, detail="archive_format must be 'zip' or 'targz'.")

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

