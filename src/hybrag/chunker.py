"""Chunking: markdown-aware, ~fixed token windows with overlap."""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"\S+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    ordinal: int
    text: str
    heading: str = ""


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) sections."""
    parts = re.split(r"(?m)^(#{1,3}\s+.+)$", text)
    sections: list[tuple[str, str]] = []
    if parts[0].strip():
        sections.append(("", parts[0]))
    for i in range(1, len(parts), 2):
        heading = parts[i].lstrip("#").strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        sections.append((heading, body))
    return sections


def chunk_document(doc_id: str, title: str, text: str,
                   size: int = 120, overlap: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0
    for heading, body in _split_sections(text):
        words = _WORD.findall(body)
        if not words:
            continue
        step = max(1, size - overlap)
        starts = list(range(0, len(words), step))
        for i, start in enumerate(starts):
            window = words[start:start + size]
            if len(window) < 15 and i > 0 and chunks and \
                    chunks[-1].doc_id == doc_id and \
                    chunks[-1].heading == heading:
                # tail fragment too small — merge into previous chunk
                chunks[-1].text += " " + " ".join(window)
                break
            prefix = f"{heading}\n" if heading else ""
            chunks.append(Chunk(
                chunk_id=f"{doc_id}#c{ordinal:03d}", doc_id=doc_id,
                doc_title=title, ordinal=ordinal,
                heading=heading,
                text=prefix + " ".join(window)))
            ordinal += 1
            if start + size >= len(words):
                break
    return chunks
