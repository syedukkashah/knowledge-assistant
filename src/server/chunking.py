"""Deterministic titled section chunks; never silently truncate E5 input."""
import re
from collections import defaultdict

PREFIX = "passage: "


def chunk_document(filename, content, tokenizer, max_tokens):
    """Keep a complete section when possible, including all its qualifiers.

    Large sections split on paragraphs/sentences, with one sentence overlap.
    An oversized sentence falls back to word boundaries, then character
    boundaries. Every emitted string is checked with special tokens included.
    """
    blocks = re.split(r"\n\s*\n", content.strip())
    if not blocks or not blocks[0]:
        return []
    def is_heading(block):
        return block.isupper() and len(block.splitlines()) == 1 and len(block) <= 120
    first = blocks[0].strip()
    has_title = (len(blocks) > 1 and len(first.splitlines()) == 1 and len(first) <= 160
                 and any(is_heading(block.strip()) for block in blocks[1:]))
    title, section = first if has_title else filename, "Introduction"
    sections, paragraphs = [], []
    for block in blocks[1:] if has_title else blocks:
        block = block.strip()
        if is_heading(block):
            if paragraphs:
                sections.append((section, paragraphs))
            section, paragraphs = block, []
        else:
            paragraphs.append(block)
    if paragraphs:
        sections.append((section, paragraphs))
    if not sections:
        sections = [(section, [title])]

    def size(text):
        return len(tokenizer.encode(text, add_special_tokens=True))

    chunks, counts = [], defaultdict(int)
    for section, paragraphs in sections:
        header = f"{PREFIX}{title}\n\n{section}\n\n"
        if size(header) >= max_tokens:
            raise ValueError("Title/section exceeds embedding limit")
        body = "\n\n".join(paragraphs)
        pieces = []
        if size(header + body) <= max_tokens:
            pieces = [body]
        else:
            units = re.split(r"(?<=[.!?])\s+|\n\s*\n", body)
            current, previous = "", ""
            for unit in units:
                candidate = (current + "\n\n" + unit).strip()
                if size(header + candidate) <= max_tokens:
                    current, previous = candidate, unit
                    continue
                if current:
                    pieces.append(current)
                current = previous if previous and size(header + previous + "\n\n" + unit) <= max_tokens else ""
                # Word fallback for an exceptionally large sentence; no text lost.
                for word in unit.split():
                    candidate = (current + " " + word).strip()
                    if size(header + candidate) <= max_tokens:
                        current = candidate
                    else:
                        if current:
                            pieces.append(current)
                        current = ""
                        for character in word:
                            if size(header + current + character) > max_tokens:
                                pieces.append(current)
                                current = ""
                            current += character
                previous = unit
            if current:
                pieces.append(current)
        slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-") or "section"
        for body in pieces:
            text = header + body
            assert size(text) <= max_tokens
            index = counts[slug]
            counts[slug] += 1
            chunks.append({"id": f"{filename}::{slug}::{index}", "text": text,
                           "metadata": {"source": filename, "title": title,
                                        "section": section, "chunk_index": index,
                                        "token_count": size(text)}})
    return chunks
