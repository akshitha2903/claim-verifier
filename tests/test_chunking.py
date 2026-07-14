from app.rag.chunking import chunk_sentences, parse_wiki_lines


def test_parse_wiki_lines() -> None:
    lines = "0\tFirst sentence.\n1\tSecond sentence.\n"
    parsed = parse_wiki_lines(lines)
    assert parsed == [(0, "First sentence."), (1, "Second sentence.")]


def test_chunk_sentences_single() -> None:
    sentences = [(0, "A."), (1, "B.")]
    assert chunk_sentences(sentences, 1) == sentences


def test_chunk_sentences_grouped() -> None:
    sentences = [(0, "A."), (1, "B."), (2, "C.")]
    assert chunk_sentences(sentences, 2) == [(0, "A. B."), (2, "C.")]
