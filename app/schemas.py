"""Request and response models of the API.

The request models are validated by FastAPI. The response models describe
what the endpoints return, for the OpenAPI schema behind Swagger UI (/docs)
and ReDoc (/redoc). The large record response is documented with
`responses={200: {"model": ...}}` instead of `response_model`, so FastAPI
does not re-validate a multi-megabyte record on every request.
"""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

SequenceType = Literal["nucleotide", "protein"]
ArchiveFormat = Literal["zip", "targz", "fasta"]


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------
class ParseTextRequest(BaseModel):
    content: str = Field(
        description="One whole GenBank record as text, from the LOCUS line to the closing `//`.",
        examples=["LOCUS       NC_005816               9609 bp    DNA     circular CON 21-JUL-2008\n...\n//\n"],
    )


class ExtractRequest(BaseModel):
    file_id: str = Field(description="`file_id` returned by /api/parse or /api/parse-text.")
    feature_index: int = Field(description="Position of the feature in the record's `features` list (0-based).", ge=0)
    sequence_type: SequenceType = Field(
        default="nucleotide",
        description="`nucleotide`: the feature's sequence cut from ORIGIN (strand-aware, joins resolved). "
                    "`protein`: the CDS `/translation` qualifier.",
    )

    model_config = ConfigDict(json_schema_extra={
        "examples": [{"file_id": "3f2b8c1e-0d4a-4e8b-9f6a-2c1d5e7f9a0b", "feature_index": 2, "sequence_type": "nucleotide"}],
    })


class ExtractMultipleRequest(BaseModel):
    file_id: str = Field(description="`file_id` returned by /api/parse or /api/parse-text.")
    feature_indices: list[int] = Field(
        min_length=1,
        description="Positions of the features to export. Duplicates are ignored; order is kept.",
    )
    archive_format: ArchiveFormat = Field(
        default="fasta",
        description="`fasta`: one combined FASTA file. `zip` / `targz`: one FASTA file per feature.",
    )
    locus_name: str = Field(default="record", description="Used in the download's file name.")
    sequence_type: SequenceType = Field(default="nucleotide", description="As in /api/extract.")

    model_config = ConfigDict(json_schema_extra={
        "examples": [{
            "file_id": "3f2b8c1e-0d4a-4e8b-9f6a-2c1d5e7f9a0b",
            "feature_indices": [2, 4, 6],
            "archive_format": "zip",
            "locus_name": "NC_005816",
            "sequence_type": "protein",
        }],
    })


# ---------------------------------------------------------------------------
# Parsed record (what /api/parse, /api/parse-text and /api/record return)
# ---------------------------------------------------------------------------
class Locus(BaseModel):
    name: str = Field(examples=["NC_005816"])
    length: int = Field(description="Sequence length in `unit`.", examples=[9609])
    unit: str = Field(description="`bp` for nucleotide records, `aa` for protein (GenPept) records.", examples=["bp"])
    molecule_type: str = Field(examples=["DNA"])
    topology: str = Field(examples=["circular"])
    division: str = Field(examples=["BCT"])
    date: str = Field(description="As written in the LOCUS line.", examples=["21-JUL-2008"])


class Source(BaseModel):
    name: str = Field(description="The SOURCE line.")
    organism: str = Field(examples=["Yersinia pestis biovar Microtus str. 91001"])
    organism_taxonomy: list[str] = Field(description="Lineage, one name per entry.", examples=[["Bacteria", "Proteobacteria"]])


class Reference(BaseModel):
    number: int
    range: str = Field(description="Bases or residues the reference covers.", examples=["(bases 1 to 9609)"])
    authors: str
    title: str
    journal: str
    pubmed: Optional[str] = None
    remark: Optional[str] = None


class Header(BaseModel):
    locus: Locus
    description: str = Field(description="DEFINITION line.")
    accession: list[str]
    version: str
    dblink: Optional[list[str]] = None
    datasource: Optional[str] = Field(default=None, description="DBSOURCE (protein records).")
    keywords: list[str]
    source: Source
    references: list[Reference]
    comment: Optional[str] = None


class LocationPart(BaseModel):
    start: int = Field(description="1-based, inclusive, as in the file.")
    end: int = Field(description="1-based, inclusive, as in the file.")
    location_atom_kind: str = Field(description="`Range` (5..10), `Single` (7), `Between` (5^6) or `Within` (5.9).")
    location_group_kind: str = Field(description="`Single`, or `Join` / `Order` when the part belongs to a group.")
    strand_type: str = Field(description="`Original` or `Complementary`.")
    strand_qual: str = Field(description="`Complete`, `PartialStart` (<), `PartialEnd` (>) or `Partial` (both).")
    remote: Optional[str] = Field(default=None, description="Accession.version when the part lies in another record.")


class Qualifier(BaseModel):
    key: str = Field(examples=["locus_tag"])
    value: Optional[str] = Field(default=None, examples=["YP_pPCP01"])


class Feature(BaseModel):
    key: str = Field(examples=["CDS"])
    location: list[LocationPart] = Field(description="The location as a flat list of parts.")
    location_string: str = Field(
        description="The same location in GenBank syntax.",
        examples=["complement(join(<1..10,20..>30))"],
    )
    qualifiers: list[Qualifier]
    strand_type: str = Field(description="`Original`, `Complementary` or `Mixed` (trans-spliced).")


class RecordResponse(BaseModel):
    file_id: str = Field(description="Id of the parsed record in the server cache; pass it to the other endpoints.")
    header: Header
    features: list[Feature]
    origin: Optional[str] = Field(default=None, description="The whole sequence, uppercase, or null if the record has no ORIGIN.")


# ---------------------------------------------------------------------------
# Other responses
# ---------------------------------------------------------------------------
class ErrorResponse(BaseModel):
    detail: str = Field(description="Readable reason, shown to the user.")


class ParseErrorPosition(BaseModel):
    message: str = Field(description="Full message, including the offending line and a `^` marker.")
    reason: str
    section: Optional[str] = Field(default=None, examples=["FEATURES"])
    feature: Optional[str] = Field(default=None, examples=["gene"])
    line: Optional[int] = Field(default=None, examples=[228])
    column: Optional[int] = Field(default=None, examples=[22])
    line_text: Optional[str] = None
    path: Optional[str] = None


class ParseErrorResponse(BaseModel):
    detail: str = Field(description="Readable message (same as `error.message`).")
    error: Optional[ParseErrorPosition] = Field(
        default=None,
        description="Where parsing failed. Absent for input rejected before parsing (no LOCUS line, several records).",
    )


class ExtractResponse(BaseModel):
    sequence: str = Field(examples=["ATGGTCTTAAAAGTAGC..."])
    header: str = Field(description="NCBI-style FASTA definition line.", examples=[">lcl|NC_005816.1_cds_NP_995567.1_1 [locus_tag=YP_pPCP01] ..."])
    fasta_content: str = Field(description="Header line plus the sequence on one line (or wrapped, if GBFF_FASTA_LINE_WIDTH is set).")
    file_name: str = Field(examples=["NC_005816.1_cds_NP_995567.1_1.fasta"])
    sequence_type: SequenceType


class CacheStats(BaseModel):
    app_env: str
    entries: int
    max_entries: int
    estimated_memory_mb: float
    max_memory_mb: Optional[int] = Field(description="null = no memory budget.")
    ttl_seconds: int
    sweep_interval_seconds: int
    max_upload_bytes: Optional[int] = Field(description="null = no size limit.")
    max_extract_features: Optional[int] = Field(description="null = no limit.")
    cors_allow_origins: list[str]
