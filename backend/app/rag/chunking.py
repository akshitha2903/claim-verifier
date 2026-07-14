def parse_wiki_lines(lines: str) -> list[tuple[int, str]]:
    """Parse FEVER wiki `lines` field into (sentence_index, text) pairs."""
    sentences: list[tuple[int, str]] = []
    for raw_line in lines.splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t", maxsplit=1)
        if len(parts) != 2:
            continue
        index_str, text = parts
        try:
            index = int(index_str)
        except ValueError:
            continue
        text = text.strip()
        if text:
            sentences.append((index, text))
    return sentences


def chunk_sentences(
    sentences: list[tuple[int, str]],
    chunk_size: int,
) -> list[tuple[int, str]]:
    if chunk_size <= 1:
        return sentences
    if not sentences:
        return []
    chunks: list[tuple[int, str]] = []
    for start in range(0, len(sentences), chunk_size):
        group = sentences[start : start + chunk_size]
        text = " ".join(text for _, text in group)
        chunks.append((group[0][0], text))
    return chunks
