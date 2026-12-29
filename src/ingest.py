"""Format-aware ingestion for Better Call Advoca's Indian legal corpus.

Replaces the original hackathon line-by-line splitter with structured parsers so
JSON Q&A pairs, TSV IPC sections, Supreme Court judgments, Constitution articles,
and bare acts stay intact with accurate source metadata.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from src.config import CHUNKS_FILE, DATASET_DIR, DATA_DIR, LEGAL_DATASETS, DatasetSpec

# Allow large judgment texts inside TSV cells
csv.field_size_limit(min(sys.maxsize, 10_000_000))

_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")
_SECTION_HEADER_RE = re.compile(
    r"(?:^|\n)\s*((?:CHAPTER|PART|ARTICLE|SECTION)\s+[IVXLC0-9]+[A-Z]?(?:\s*[.\-:]\s*[^\n]{0,80})?|"
    r"\d+[A-Z]?\.\s+[A-Z][^\n]{3,90})",
    re.MULTILINE,
)


@dataclass
class LegalChunk:
    chunk_id: str
    source_file: str
    title: str
    category: str
    section: str
    text: str


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return _MULTINEWLINE_RE.sub("\n\n", cleaned).strip()


def _split_with_overlap(text: str, max_chars: int = 1400, overlap: int = 200) -> list[str]:
    """Split long text into overlapping windows preferring paragraph/sentence breaks."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    total = len(text)

    while start < total:
        end = min(start + max_chars, total)
        if end < total:
            # Prefer breaking on paragraph, newline, or sentence end
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", "; ", " "):
                pos = window.rfind(sep, int(max_chars * 0.45))
                if pos != -1:
                    end = start + pos + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _extract_section_hint(text: str, fallback: str) -> str:
    match = _SECTION_HEADER_RE.search(text[:300])
    if match:
        hint = " ".join(match.group(1).split())
        return hint[:100]
    return fallback


def parse_json_faq(path: Path, spec: DatasetSpec) -> list[LegalChunk]:
    """Parse JSON array of {case_name, judgment_date, question, answer} records."""
    raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    chunks: list[LegalChunk] = []

    if not isinstance(raw, list):
        return chunks

    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        case_name = str(item.get("case_name", "")).strip() or "Unknown Case"
        judgment_date = str(item.get("judgment_date", "")).strip()
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if not question and not answer:
            continue

        header_bits = [case_name]
        if judgment_date:
            header_bits.append(f"({judgment_date})")
        section = " ".join(header_bits)[:120]

        body = (
            f"Case: {case_name}\n"
            + (f"Judgment Date: {judgment_date}\n" if judgment_date else "")
            + f"Question: {question}\n"
            + f"Answer: {answer}"
        )
        chunks.append(
            LegalChunk(
                chunk_id=f"{path.stem}:{idx}",
                source_file=spec.filename,
                title=spec.title,
                category=spec.category,
                section=section,
                text=_clean_text(body),
            )
        )
    return chunks


def parse_tsv_ipc(path: Path, spec: DatasetSpec) -> list[LegalChunk]:
    """Parse TSV with columns: Description, Offense, Punishment, Section."""
    chunks: list[LegalChunk] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader):
            section = (row.get("Section") or "").strip().replace("_", " ")
            offense = (row.get("Offense") or "").strip()
            punishment = (row.get("Punishment") or "").strip()
            description = _clean_text(row.get("Description") or "")

            if not (section or offense or description):
                continue

            parts = []
            if section:
                parts.append(f"Section: {section}")
            if offense:
                parts.append(f"Offense: {offense}")
            if punishment:
                parts.append(f"Punishment: {punishment}")
            if description:
                parts.append(description)

            text = "\n".join(parts)
            # Keep IPC sections compact; split only unusually huge entries
            pieces = _split_with_overlap(text, max_chars=1800, overlap=180)
            for part_idx, piece in enumerate(pieces):
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{path.stem}:{idx}:{part_idx}",
                        source_file=spec.filename,
                        title=spec.title,
                        category=spec.category,
                        section=section or f"Entry {idx + 1}",
                        text=piece,
                    )
                )
    return chunks


def parse_tsv_cases(path: Path, spec: DatasetSpec, max_chars: int = 1600) -> list[LegalChunk]:
    """Parse Supreme Court TSV (Text, Summary). Prioritizes concise Summary + key excerpt."""
    chunks: list[LegalChunk] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader):
            full_text = _clean_text(row.get("Text") or "")
            summary = _clean_text(row.get("Summary") or "")
            if not summary and not full_text:
                continue

            # Extract a short case heading from the first meaningful line
            first_line = ""
            for line in full_text.split("\n"):
                if len(line.strip()) > 6:
                    first_line = line.strip()[:100]
                    break
            section = first_line or f"Judgment #{idx + 1}"

            if summary:
                # Index summary as primary chunk; add compact head excerpt of full judgment
                body = f"Case Summary ({section}):\n{summary}"
                if full_text:
                    excerpt = full_text[:700].rsplit(" ", 1)[0]
                    body += f"\n\nJudgment Opening Excerpt:\n{excerpt}"
                pieces = _split_with_overlap(body, max_chars=max_chars, overlap=180)
            else:
                pieces = _split_with_overlap(full_text[:3200], max_chars=max_chars, overlap=180)

            for part_idx, piece in enumerate(pieces):
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{path.stem}:{idx}:{part_idx}",
                        source_file=spec.filename,
                        title=spec.title,
                        category=spec.category,
                        section=section,
                        text=piece,
                    )
                )
    return chunks


def parse_tsv_constitution(path: Path, spec: DatasetSpec) -> list[LegalChunk]:
    """Parse Constitution TSV keeping multi-line Article blocks intact."""
    chunks: list[LegalChunk] = []
    rows_text: list[str] = []

    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)  # skip "Articles" header
        _ = header
        for row in reader:
            joined = " ".join(cell.strip() for cell in row if cell and cell.strip())
            if joined:
                rows_text.append(_clean_text(joined))

    full_text = "\n\n".join(rows_text)
    # Split cleanly at each numbered Article start (e.g., "21. Protection of life...")
    article_blocks = re.split(r"\n{2,}(?=\d+[A-Z]?\.\s+[A-Z])", full_text)

    chunk_idx = 0
    for block in article_blocks:
        block = block.strip()
        if len(block) < 25:
            continue
        for piece in _split_with_overlap(block, max_chars=1600, overlap=200):
            section = _extract_section_hint(piece, "Constitution Article")
            chunks.append(
                LegalChunk(
                    chunk_id=f"{path.stem}:{chunk_idx}",
                    source_file=spec.filename,
                    title=spec.title,
                    category=spec.category,
                    section=section,
                    text=piece,
                )
            )
            chunk_idx += 1

    return chunks


def parse_bare_act(path: Path, spec: DatasetSpec) -> list[LegalChunk]:
    """Parse statutory bare act plain text into overlapping section-aware chunks."""
    raw = _clean_text(path.read_text(encoding="utf-8", errors="replace"))
    # Strip decorative underline lines like "____________" or "–––––––––"
    raw = re.sub(r"(?m)^[_\-–—=]{4,}\s*$", "", raw)
    raw = _MULTINEWLINE_RE.sub("\n\n", raw).strip()

    pieces = _split_with_overlap(raw, max_chars=1400, overlap=200)
    chunks: list[LegalChunk] = []
    current_section = "General Provisions"

    for idx, piece in enumerate(pieces):
        # Ignore tiny stub chunks (e.g., lone cover headers)
        if len(piece) < 80:
            continue
        detected = _extract_section_hint(piece, "")
        if detected:
            current_section = detected
        chunks.append(
            LegalChunk(
                chunk_id=f"{path.stem}:{idx}",
                source_file=spec.filename,
                title=spec.title,
                category=spec.category,
                section=current_section,
                text=piece,
            )
        )
    return chunks


def parse_dataset(spec: DatasetSpec, dataset_dir: Path = DATASET_DIR) -> list[LegalChunk]:
    path = dataset_dir / spec.filename
    if not path.exists():
        return []

    if spec.parser == "json_faq":
        return parse_json_faq(path, spec)
    if spec.parser == "tsv_ipc":
        return parse_tsv_ipc(path, spec)
    if spec.parser == "tsv_cases":
        return parse_tsv_cases(path, spec)
    if spec.parser == "tsv_constitution":
        return parse_tsv_constitution(path, spec)
    return parse_bare_act(path, spec)


def build_all_chunks(
    dataset_dir: Path = DATASET_DIR,
    specs: Iterable[DatasetSpec] = LEGAL_DATASETS,
) -> tuple[list[LegalChunk], dict[str, int]]:
    """Build all deduplicated legal chunks and per-file counts."""
    all_chunks: list[LegalChunk] = []
    stats: dict[str, int] = {}
    seen_hashes: set[str] = set()

    for spec in specs:
        parsed = parse_dataset(spec, dataset_dir=dataset_dir)
        kept = 0
        for chunk in parsed:
            norm_key = " ".join(chunk.text.lower().split())[:260]
            if norm_key in seen_hashes:
                continue
            seen_hashes.add(norm_key)
            all_chunks.append(chunk)
            kept += 1
        stats[spec.filename] = kept

    return all_chunks, stats


def save_chunks(chunks: list[LegalChunk], output_path: Path = CHUNKS_FILE) -> Path:
    """Save chunks as compact gzip-compressed JSONL (GitHub & Streamlit Cloud friendly)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    return output_path


def load_chunks(input_path: Path = CHUNKS_FILE) -> list[LegalChunk]:
    """Load prebuilt chunks from gzip-compressed JSONL."""
    chunks: list[LegalChunk] = []
    with gzip.open(input_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            chunks.append(LegalChunk(**data))
    return chunks


def ensure_chunks(
    chunks_path: Path = CHUNKS_FILE,
    dataset_dir: Path = DATASET_DIR,
) -> list[LegalChunk]:
    """Load prebuilt chunks if present, otherwise parse dataset/ on first run."""
    if chunks_path.exists():
        return load_chunks(chunks_path)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunks, _ = build_all_chunks(dataset_dir=dataset_dir)
    if chunks:
        save_chunks(chunks, chunks_path)
    return chunks
