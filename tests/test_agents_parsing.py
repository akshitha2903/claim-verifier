from app.agents.parsing import extract_json_object


def test_extract_json_object_from_fenced_block() -> None:
    payload = extract_json_object('```json\n{"assertions": ["A", "B"]}\n```')
    assert payload["assertions"] == ["A", "B"]
