"""Split document text into overlapping chunks, preferring natural boundaries."""


def chunk_text(text: str, chunk_size: int = 1600, overlap: int = 200) -> list[dict]:
    """Return chunks as dicts with text, char_start, char_end, position.

    char_start/char_end index into the original text so the source passage
    can be highlighted later.
    """
    chunk_size = max(200, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size // 2))
    n = len(text)
    chunks: list[dict] = []
    start = 0
    position = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer to cut at a paragraph, sentence, or line break in the
            # second half of the window so chunks stay semantically coherent.
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > chunk_size // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                {"text": piece, "char_start": start, "char_end": end, "position": position}
            )
            position += 1
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks
