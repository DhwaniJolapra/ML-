from app.ingest import chunk_text, extract_text

def test_chunk_text_empty():
    assert chunk_text("") == []

def test_chunk_text_single_chunk():
    assert chunk_text("one two three", chunk_size=10, overlap=2) == ["one two three"]

def test_chunk_text_overlaps():
    chunks = chunk_text("one two three four five six", chunk_size=4, overlap=1)
    assert chunks == ["one two three four", "four five six"]

def test_extract_text_plain():
    assert extract_text(b"hello world", ".txt") == "hello world"
