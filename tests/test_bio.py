from appraisal_ner.data import Span
from appraisal_ner.models.bio import bio_label_set, decode_tags, tag_tokens

TEXT = "very bad idea"
# whitespace-style tokens: "very" "bad" "idea" plus a special token with (0, 0) offsets
OFFSETS = [(0, 0), (0, 4), (5, 8), (9, 13)]


def test_label_set_order():
    assert bio_label_set(["a", "b"]) == ["O", "B-a", "I-a", "B-b", "I-b"]


def test_tag_tokens_marks_begin_inside_outside():
    spans = [Span(0, 8, "force"), Span(9, 13, "appreciation")]
    assert tag_tokens(TEXT, spans, OFFSETS) == [None, "B-force", "I-force", "B-appreciation"]


def test_roundtrip():
    spans = [Span(0, 8, "force")]
    tags = [t for t in tag_tokens(TEXT, spans, OFFSETS) if t is not None]
    assert decode_tags(TEXT, OFFSETS, ["O", *tags]) == spans


def test_adjacent_spans_with_same_label_stay_separate():
    spans = [Span(0, 4, "force"), Span(5, 8, "force")]
    tags = tag_tokens(TEXT, spans, OFFSETS)
    assert tags[1:3] == ["B-force", "B-force"]


def test_lenient_decoding_of_stray_inside_tag():
    assert decode_tags(TEXT, OFFSETS, ["O", "I-force", "O", "O"]) == [Span(0, 4, "force")]
