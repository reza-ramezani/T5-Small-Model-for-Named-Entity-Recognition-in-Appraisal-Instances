from appraisal_ner.data import Example, Span
from appraisal_ner.linearize import align_spans, delinearize, linearize


def make_example():
    text = "The regime's brutal policy was very harmful."
    return Example(
        "a",
        text,
        [
            Span(text.index("brutal"), text.index("brutal") + 6, "judgement"),
            Span(text.index("very"), text.index("very") + 4, "force"),
            Span(text.index("harmful"), text.index("harmful") + 7, "appreciation"),
        ],
    )


def test_linearize_format():
    assert linearize(make_example()) == "judgement = brutal ; force = very ; appreciation = harmful"


def test_empty_document_roundtrip():
    ex = Example("b", "Nothing evaluative here.", [])
    assert linearize(ex) == "none"
    assert delinearize("none") == []


def test_roundtrip_recovers_gold_spans():
    ex = make_example()
    result = align_spans(ex.text, delinearize(linearize(ex)))
    assert result.spans == sorted(ex.spans)
    assert result.unaligned == 0


def test_semicolon_inside_span_survives():
    items = delinearize("affect = we are afraid; ok ; force = very")
    assert items == [("affect", "we are afraid; ok"), ("force", "very")]


def test_malformed_chunks_are_skipped():
    assert delinearize("garbage ; judgement = brutal ; = ; force =") == [("judgement", "brutal")]


def test_repeated_surface_forms_map_left_to_right():
    text = "very good and very bad"
    result = align_spans(text, [("force", "very"), ("force", "very")])
    assert [(s.start, s.end) for s in result.spans] == [(0, 4), (14, 18)]


def test_hallucinated_and_unknown_labels_are_counted():
    result = align_spans(
        "a fine day",
        [("appreciation", "fine"), ("affect", "joyful"), ("bogus", "day")],
        labels={"appreciation", "affect"},
    )
    assert [s.label for s in result.spans] == ["appreciation"]
    assert result.unaligned == 1
    assert result.invalid_label == 1


def test_whitespace_and_case_insensitive_fallback():
    result = align_spans("Of  course it failed", [("contract", "of course")])
    assert [(s.start, s.end) for s in result.spans] == [(0, 10)]
