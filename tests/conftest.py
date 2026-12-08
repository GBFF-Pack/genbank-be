import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Make `app` importable when pytest runs from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture
def client(monkeypatch):
    """A test client with a fresh, empty cache for every test."""
    monkeypatch.setattr(
        main,
        "parsed_records_cache",
        main.TTLCache(max_entries=50, ttl_seconds=1800, max_bytes=1024 * 1024 * 1024),
    )
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def record_text() -> str:
    """NC_005816 (Yersinia pestis plasmid pPCP1): 9,609 bp, 41 features, from Biopython's test set."""
    return (DATA / "NC_005816.gb").read_text()


@pytest.fixture
def protein_text() -> str:
    """NP_034640, a GenPept protein record."""
    return (DATA / "protein_refseq.gp").read_text()


def upload(client, text: str, name: str = "record.gb"):
    return client.post("/api/parse", files={"file": (name, text.encode("utf-8"), "text/plain")})


def many_features_record(n: int) -> str:
    """A valid record with `n` misc_feature entries of 3 bp each."""
    length = 3 * n
    features = "".join(
        f"     misc_feature    {3 * i + 1}..{3 * i + 3}\n                     /note=\"f{i}\"\n" for i in range(n)
    )
    seq = "acg" * n
    origin = "".join(
        f"{i + 1:>9} " + " ".join(seq[j:j + 10] for j in range(i, min(i + 60, length), 10)) + "\n"
        for i in range(0, length, 60)
    )
    return (
        f"LOCUS       MANY                  {length:>7} bp    DNA     linear   SYN 01-JAN-2000\n"
        "DEFINITION  many features.\nACCESSION   MANY\nVERSION     MANY.1\nKEYWORDS    .\n"
        "SOURCE      synthetic\n  ORGANISM  synthetic\n            other.\n"
        "FEATURES             Location/Qualifiers\n"
        f"     source          1..{length}\n" + features + "ORIGIN\n" + origin + "//\n"
    )


os.environ.setdefault("APP_ENV", "test")
