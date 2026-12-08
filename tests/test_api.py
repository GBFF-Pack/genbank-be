import io
import tarfile
import zipfile

import pytest

from app import main
from tests.conftest import many_features_record, upload


# ---------------------------------------------------------------------------
# Parsing an uploaded file
# ---------------------------------------------------------------------------
def test_upload_parses_record(client, record_text):
    res = upload(client, record_text)
    assert res.status_code == 200
    data = res.json()
    assert data["file_id"]
    assert data["header"]["locus"]["name"] == "NC_005816"
    assert len(data["features"]) == 41


def test_features_carry_genbank_location_string(client, record_text):
    data = upload(client, record_text).json()
    locations = [f["location_string"] for f in data["features"]]
    assert locations[0] == "1..9609"
    # The table must show the strand and joins as written in the file.
    assert "complement(4815..5888)" in locations


@pytest.mark.parametrize("suffix", [".gb", ".gbk", ".gbff", ".genbank", ".gbwithparts", ".seq", ".gp", ".txt", ".GBK"])
def test_accepted_suffixes(client, record_text, suffix):
    assert upload(client, record_text, f"record{suffix}").status_code == 200


@pytest.mark.parametrize("name", ["record.fasta", "record.gb.gz", "record"])
def test_rejected_suffixes(client, record_text, name):
    res = upload(client, record_text, name)
    assert res.status_code == 400
    assert "Accepted extensions" in res.json()["detail"]


def test_genpept_protein_record(client, protein_text):
    res = upload(client, protein_text, "NP_034640.gp")
    assert res.status_code == 200
    assert res.json()["header"]["locus"]["unit"] == "aa"


def test_multi_record_file_rejected(client, record_text):
    res = upload(client, record_text + record_text)
    assert res.status_code == 422
    assert "2 GenBank records" in res.json()["detail"]


def test_text_without_locus_rejected(client):
    res = upload(client, "just some text\n")
    assert res.status_code == 422
    assert "LOCUS" in res.json()["detail"]


def test_parse_error_reports_position(client, record_text):
    broken = record_text.replace("complement(4815..5888)", "complement(4815..58x8)", 1)
    res = upload(client, broken)
    assert res.status_code == 422
    body = res.json()
    assert body["error"]["line"] is not None
    assert body["error"]["line"] > 1
    assert "line" in body["detail"].lower()


def test_non_utf8_rejected(client):
    res = client.post("/api/parse", files={"file": ("r.gb", b"\x1f\x8b\x08\x00binary", "application/gzip")})
    assert res.status_code == 400
    assert "UTF-8" in res.json()["detail"]


def test_upload_size_limit(client, record_text, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1000)
    res = upload(client, record_text)
    assert res.status_code == 413


def test_parsing_runs_in_worker_thread(client, record_text, monkeypatch):
    calls = []
    real_to_thread = main.asyncio.to_thread

    async def spy(func, *args, **kwargs):
        calls.append(func.__name__)
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(main.asyncio, "to_thread", spy)
    assert upload(client, record_text).status_code == 200
    assert "_parse_and_store" in calls


# ---------------------------------------------------------------------------
# Parsing pasted text
# ---------------------------------------------------------------------------
def test_paste_parses_record(client, record_text):
    res = client.post("/api/parse-text", json={"content": record_text})
    assert res.status_code == 200
    assert len(res.json()["features"]) == 41


def test_paste_with_windows_line_endings(client, record_text):
    res = client.post("/api/parse-text", json={"content": record_text.replace("\n", "\r\n")})
    assert res.status_code == 200


def test_paste_empty(client):
    res = client.post("/api/parse-text", json={"content": "   \n"})
    assert res.status_code == 400


def test_paste_not_genbank(client):
    res = client.post("/api/parse-text", json={"content": ">seq1\nACGT\n"})
    assert res.status_code == 422


def test_paste_multi_record(client, record_text):
    res = client.post("/api/parse-text", json={"content": record_text + record_text})
    assert res.status_code == 422


def test_paste_size_limit(client, record_text, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1000)
    assert client.post("/api/parse-text", json={"content": record_text}).status_code == 413


def test_paste_parse_error_reports_position(client, record_text):
    broken = record_text.replace("complement(4815..5888)", "complement(4815..58x8)", 1)
    res = client.post("/api/parse-text", json={"content": broken})
    assert res.status_code == 422
    assert res.json()["error"]["line"] is not None


# ---------------------------------------------------------------------------
# Session restore
# ---------------------------------------------------------------------------
def test_get_record_restores_session(client, record_text):
    file_id = upload(client, record_text).json()["file_id"]
    res = client.get(f"/api/record/{file_id}")
    assert res.status_code == 200
    assert res.json()["file_id"] == file_id
    assert "location_string" in res.json()["features"][1]


def test_unknown_record_is_404(client):
    assert client.get("/api/record/does-not-exist").status_code == 404


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def _first_cds(data):
    return next(i for i, f in enumerate(data["features"]) if f["key"] == "CDS")


def test_extract_nucleotide(client, record_text):
    data = upload(client, record_text).json()
    idx = _first_cds(data)
    res = client.post("/api/extract", json={"file_id": data["file_id"], "feature_index": idx})
    assert res.status_code == 200
    body = res.json()
    assert body["header"].startswith(">lcl|")
    assert body["sequence"].startswith("ATG")
    assert body["file_name"].endswith(".fasta")


def test_extract_protein(client, record_text):
    data = upload(client, record_text).json()
    idx = _first_cds(data)
    res = client.post(
        "/api/extract",
        json={"file_id": data["file_id"], "feature_index": idx, "sequence_type": "protein"},
    )
    assert res.status_code == 200
    assert res.json()["sequence"].startswith("M")


def test_extract_protein_without_translation(client, record_text):
    data = upload(client, record_text).json()
    res = client.post(
        "/api/extract",
        json={"file_id": data["file_id"], "feature_index": 0, "sequence_type": "protein"},
    )
    assert res.status_code == 400


def test_extract_invalid_index(client, record_text):
    file_id = upload(client, record_text).json()["file_id"]
    res = client.post("/api/extract", json={"file_id": file_id, "feature_index": 999})
    assert res.status_code == 400


def test_extract_expired_session(client):
    res = client.post("/api/extract", json={"file_id": "gone", "feature_index": 0})
    assert res.status_code == 404


def test_extract_multiple_has_no_1000_limit(client):
    data = client.post("/api/parse-text", json={"content": many_features_record(1500)}).json()
    indices = list(range(1, 1501))  # all 1,500 misc_features (index 0 is source)
    res = client.post(
        "/api/extract-multiple",
        json={"file_id": data["file_id"], "feature_indices": indices, "archive_format": "zip"},
    )
    assert res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        assert len(zf.namelist()) == 1500


def test_extract_multiple_optional_limit(client, record_text, monkeypatch):
    monkeypatch.setattr(main, "MAX_EXTRACT_FEATURES", 2)
    file_id = upload(client, record_text).json()["file_id"]
    res = client.post("/api/extract-multiple", json={"file_id": file_id, "feature_indices": [1, 2, 3]})
    assert res.status_code == 400
    assert "max 2" in res.json()["detail"]


@pytest.mark.parametrize("fmt", ["zip", "targz", "fasta"])
def test_extract_multiple_formats(client, record_text, fmt):
    data = upload(client, record_text).json()
    cds = [i for i, f in enumerate(data["features"]) if f["key"] == "CDS"]
    res = client.post(
        "/api/extract-multiple",
        json={"file_id": data["file_id"], "feature_indices": cds, "archive_format": fmt, "locus_name": "NC_005816"},
    )
    assert res.status_code == 200
    disposition = res.headers["content-disposition"]
    if fmt == "zip":
        assert disposition.endswith('.zip"')
        assert len(zipfile.ZipFile(io.BytesIO(res.content)).namelist()) == len(cds)
    elif fmt == "targz":
        with tarfile.open(fileobj=io.BytesIO(res.content), mode="r:gz") as tf:
            assert len(tf.getnames()) == len(cds)
    else:
        assert res.text.count(">") == len(cds)


def test_extract_multiple_reports_skipped(client, record_text):
    data = upload(client, record_text).json()
    cds = _first_cds(data)
    res = client.post(
        "/api/extract-multiple",
        json={"file_id": data["file_id"], "feature_indices": [0, cds], "sequence_type": "protein"},
    )
    assert res.status_code == 200
    assert res.headers["x-skipped-features"] == "0"


def test_extract_multiple_rejects_unknown_format(client, record_text):
    file_id = upload(client, record_text).json()["file_id"]
    res = client.post(
        "/api/extract-multiple",
        json={"file_id": file_id, "feature_indices": [1], "archive_format": "rar"},
    )
    assert res.status_code == 422


# ---------------------------------------------------------------------------
# Cache bounds
# ---------------------------------------------------------------------------
def test_cache_evicts_least_recently_used_over_memory_budget():
    cache = main.TTLCache(max_entries=100, ttl_seconds=60, max_bytes=100)
    cache.set("a", "A", 40)
    cache.set("b", "B", 40)
    cache.get("a")  # "a" is now the most recently used
    cache.set("c", "C", 40)  # 120 > 100: evicts the least recently used, "b"
    assert cache.get("b") is None
    assert cache.get("a") == "A"
    assert cache.get("c") == "C"
    assert cache.used_bytes == 80


def test_cache_rejects_entry_larger_than_budget():
    cache = main.TTLCache(max_entries=100, ttl_seconds=60, max_bytes=100)
    with pytest.raises(main.CacheBudgetExceeded):
        cache.set("big", "X", 101)


def test_cache_ttl_is_sliding(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(main.time, "monotonic", lambda: now[0])
    cache = main.TTLCache(max_entries=10, ttl_seconds=10, max_bytes=None)
    cache.set("k", "v", 1)
    now[0] += 8
    assert cache.get("k") == "v"  # used at t+8: timer restarts
    now[0] += 8
    assert cache.get("k") == "v"  # t+16, but only 8 s since last use
    now[0] += 11
    assert cache.get("k") is None  # 11 s idle: expired


def test_record_over_memory_budget_is_413(client, record_text, monkeypatch):
    monkeypatch.setattr(main, "parsed_records_cache", main.TTLCache(10, 60, max_bytes=1000))
    res = upload(client, record_text)
    assert res.status_code == 413
    assert "memory" in res.json()["detail"]


def test_cache_stats_reports_memory(client, record_text):
    upload(client, record_text)
    stats = client.get("/api/cache/stats").json()
    assert stats["entries"] == 1
    assert stats["estimated_memory_mb"] > 0


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
def test_cors_does_not_allow_credentials(client):
    res = client.options(
        "/api/parse",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-credentials" not in res.headers
    assert res.headers.get("access-control-allow-origin") == "*"


# ---------------------------------------------------------------------------
# API documentation
# ---------------------------------------------------------------------------
def test_swagger_and_redoc_pages(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200


def test_openapi_documents_every_endpoint(client):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    for path in ["/api/parse", "/api/parse-text", "/api/record/{file_id}", "/api/extract",
                 "/api/extract-multiple", "/api/cache/stats"]:
        assert path in paths
        for operation in paths[path].values():
            assert operation.get("summary"), path
    # The record schema documents the GenBank-syntax location of each feature.
    assert "location_string" in spec["components"]["schemas"]["Feature"]["properties"]
    assert "422" in paths["/api/parse"]["post"]["responses"]


def test_fasta_sequence_on_one_line(client, record_text):
    data = upload(client, record_text).json()
    idx = next(i for i, f in enumerate(data["features"]) if f["key"] == "CDS")
    body = client.post("/api/extract", json={"file_id": data["file_id"], "feature_index": idx}).json()
    lines = body["fasta_content"].rstrip("\n").split("\n")
    assert len(lines) == 2  # header + one sequence line
    assert lines[1] == body["sequence"]
    assert len(lines[1]) > 70


def test_combined_fasta_one_line_per_sequence(client, record_text):
    data = upload(client, record_text).json()
    cds = [i for i, f in enumerate(data["features"]) if f["key"] == "CDS"]
    res = client.post(
        "/api/extract-multiple",
        json={"file_id": data["file_id"], "feature_indices": cds, "archive_format": "fasta"},
    )
    lines = res.text.rstrip("\n").split("\n")
    assert len(lines) == 2 * len(cds)
    assert all(line.startswith(">") for line in lines[0::2])
