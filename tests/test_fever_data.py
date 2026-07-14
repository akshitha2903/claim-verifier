from app.rag.fever_data import collect_wiki_ids, gold_evidence_keys


def test_collect_wiki_ids_from_nested_evidence() -> None:
    claims = [
        {
            "claim": "x",
            "evidence": [[[1, 2, "Barack_Obama", 3]]],
        }
    ]
    assert collect_wiki_ids(claims) == {"Barack_Obama"}


def test_gold_evidence_keys_from_flat_claim() -> None:
    claim = {
        "evidence_wiki_url": "Barack_Obama",
        "evidence_sentence_id": 7,
    }
    assert gold_evidence_keys(claim) == [("Barack_Obama", 7)]
