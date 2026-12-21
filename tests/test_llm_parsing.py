from appraisal_ner.data import Example, Span
from appraisal_ner.models.llm import build_messages, build_system_prompt, parse_response


def test_parse_clean_json():
    raw = '[{"text": "brutal", "label": "Judgement"}]'
    assert parse_response(raw) == [("judgement", "brutal")]


def test_parse_json_inside_markdown_fence_and_chatter():
    raw = 'Sure!\n```json\n[{"text": "very", "label": "force"}]\n```\nHope that helps.'
    assert parse_response(raw) == [("force", "very")]


def test_parse_failures_return_none_and_bad_items_are_dropped():
    assert parse_response("no list here") is None
    assert parse_response("[not json]") is None
    mixed = '[{"text": 3, "label": "x"}, {"text": "ok", "label": "x"}]'
    assert parse_response(mixed) == [("x", "ok")]


def test_prompt_contains_definitions_and_few_shot_turns():
    system = build_system_prompt(["affect", "force"], {"affect": "emotion"})
    assert "- affect: emotion" in system and "- force:" in system
    shot = Example("s", "so happy", [Span(3, 8, "affect")])
    msgs = build_messages(system, [shot], "query text")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert '"label": "affect"' in msgs[2]["content"] and msgs[-1]["content"] == "Text: query text"
