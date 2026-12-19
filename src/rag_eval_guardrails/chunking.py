"""Chunking strategies for RAG document ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A document chunk with provenance metadata."""

    chunk_id: str
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, str]


def chunk_fixed(
    text: str,
    doc_id: str = "doc",
    chunk_size: int = 400,
    overlap: int = 60,
) -> list[Chunk]:
    """Split text into fixed-length character windows with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    idx = 0
    pos = 0
    while pos < len(cleaned):
        end = min(pos + chunk_size, len(cleaned))
        piece = cleaned[pos:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{idx}",
                    text=piece,
                    start_char=pos,
                    end_char=end,
                    metadata={"doc_id": doc_id, "strategy": "fixed"},
                )
            )
            idx += 1
        if end == len(cleaned):
            break
        pos += step
    return chunks


def chunk_sentences(
    text: str,
    doc_id: str = "doc",
    max_chars: int = 450,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Group sentences into bounded chunks with sentence-level overlap."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")

    cleaned = text.strip()
    if not cleaned:
        return []

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    chunks: list[Chunk] = []
    cursor = 0
    idx = 0

    while cursor < len(sentences):
        current: list[str] = []
        length = 0
        start_cursor = cursor

        while cursor < len(sentences):
            sent = sentences[cursor]
            projected = length + len(sent) + (1 if current else 0)
            if current and projected > max_chars:
                break
            current.append(sent)
            length = projected
            cursor += 1

        joined = " ".join(current)
        start_char = cleaned.find(current[0])
        end_char = start_char + len(joined) if start_char >= 0 else len(joined)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::s{idx}",
                text=joined,
                start_char=max(start_char, 0),
                end_char=end_char,
                metadata={"doc_id": doc_id, "strategy": "sentence"},
            )
        )
        idx += 1

        if cursor >= len(sentences):
            break
        # Slide back for overlap while guaranteeing forward progress.
        next_cursor = max(cursor - overlap_sentences, start_cursor + 1)
        cursor = next_cursor

    return chunks


def chunk_markdown_headers(
    markdown: str,
    doc_id: str = "doc",
    max_chars: int = 800,
) -> list[Chunk]:
    """Split Markdown by heading boundaries, subdividing oversized sections."""
    if not markdown.strip():
        return []

    heading_pattern = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(markdown))
    if not matches:
        return chunk_fixed(markdown, doc_id=doc_id, chunk_size=max_chars, overlap=min(80, max_chars // 5))

    chunks: list[Chunk] = []
    idx = 0

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        section = markdown[start:end].strip()
        if not section:
            continue

        if len(section) <= max_chars:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::h{idx}",
                    text=section,
                    start_char=start,
                    end_char=end,
                    metadata={"doc_id": doc_id, "strategy": "markdown", "heading": heading},
                )
            )
            idx += 1
        else:
            for sub in chunk_sentences(section, doc_id=f"{doc_id}::h{idx}", max_chars=max_chars):
                chunks.append(
                    Chunk(
                        chunk_id=sub.chunk_id,
                        text=sub.text,
                        start_char=start + sub.start_char,
                        end_char=start + sub.end_char,
                        metadata={"doc_id": doc_id, "strategy": "markdown", "heading": heading},
                    )
                )
            idx += 1

    return chunks
