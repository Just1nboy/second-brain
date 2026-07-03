from secondbrain.chunker import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_is_a_single_chunk():
    chunks = chunk_text("Just a short note.", chunk_size=1600, overlap=200)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Just a short note."
    assert chunks[0]["position"] == 0
    assert chunks[0]["char_start"] == 0


def test_long_text_is_split_with_sequential_positions():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) > 1
    assert [c["position"] for c in chunks] == list(range(len(chunks)))


def test_char_offsets_map_back_into_original_text():
    text = "\n\n".join(f"Paragraph {i}. " + "Content sentence. " * 20 for i in range(10))
    for chunk in chunk_text(text, chunk_size=600, overlap=150):
        assert text[chunk["char_start"]:chunk["char_end"]].strip() == chunk["text"]


def test_chunks_cover_the_whole_text():
    text = "Sentence number {}. ".format(0) + " ".join(
        f"Sentence number {i}." for i in range(1, 300)
    )
    chunks = chunk_text(text, chunk_size=400, overlap=80)
    assert chunks[0]["char_start"] == 0
    assert chunks[-1]["char_end"] == len(text)
    # No gaps: each chunk starts at or before the previous chunk's end.
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur["char_start"] <= prev["char_end"]


def test_prefers_paragraph_boundary_cut():
    first = "A" * 300 + "."
    second = "B" * 300 + "."
    chunks = chunk_text(f"{first}\n\n{second}", chunk_size=500, overlap=0)
    assert len(chunks) == 2
    assert chunks[0]["text"] == first
    assert chunks[1]["text"] == second


def test_overlap_is_clamped_to_half_chunk_size():
    # overlap > chunk_size/2 must not make the walk go backwards forever
    text = "x" * 5000
    chunks = chunk_text(text, chunk_size=400, overlap=5000)
    assert len(chunks) < 30  # terminates with sane strides
