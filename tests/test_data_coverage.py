"""Focused branch tests for JSON ingestion and Chroma persistence boundaries."""
from types import SimpleNamespace

import pytest
from backend import data


def test_safe_text_and_dataset_discovery(monkeypatch, tmp_path):
    """ Verify the safe text and dataset discovery behavior and its expected result. """
    assert data._safe_text(None) == ""
    assert data._safe_text({"a": 1}) == '{"a": 1}'
    assert data._safe_text([1, 2]) == "[1, 2]"
    assert data._safe_text("  hi  ") == "hi"
    monkeypatch.setattr(data, "DATASET_DIR", tmp_path / "missing")
    assert data._resolve_dataset_files() == []
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "z.json").write_text("{}")
    (folder / "a.json").write_text("{}")
    (folder / "ignore.txt").write_text("{}")
    monkeypatch.setattr(data, "DATASET_DIR", folder)
    assert [p.name for p in data._resolve_dataset_files()] == ["a.json", "z.json"]


def test_load_json_valid_repaired_and_invalid(tmp_path):
    """ Verify the load json valid repaired and invalid behavior and its expected result. """
    good = tmp_path / "good.json"
    good.write_text('{"ok": true}', encoding="utf-8")
    assert data.load_json(good) == {"ok": True}
    repaired = tmp_path / "repaired.json"
    repaired.write_text(r'{"path":"C:\temp\folder", "items":[1,2,],}', encoding="utf-8")
    assert data.load_json(repaired)["items"] == [1, 2]
    bad = tmp_path / "bad.json"
    bad.write_text('{ invalid', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON in bad.json"):
        data.load_json(bad)


def test_create_documents_list_ticket_and_qa_variants():
    """ Verify the create documents list ticket and qa variants behavior and its expected result. """
    docs, ids = data.create_documents([
        {"ID": 7, "Question": "Policy?", "Answer": "Yes", "Category": "HR"},
        {"ticketId": "T-1", "subject": "VPN", "description": "Cannot connect", "priority": "High", "requesterEmail": "a@x.com", "createdAt": "today"},
        {"question": "lower?", "answer": "lower answer"},
        {"id": "empty"}, "skip-me",
    ], "source")
    assert len(docs) == 3
    assert ids == ["source:7", "source:T-1", "source:record_2"]
    assert docs[1].metadata["record_type"] == "it_support_ticket"
    assert docs[1].metadata["priority"] == "High"
    assert docs[2].metadata["category"] == "General"


def test_create_documents_category_structure_and_invalid_shapes():
    """ Verify the create documents category structure and invalid shapes behavior and its expected result. """
    docs, ids = data.create_documents({"categories": [
        {"category": "IT", "items": [{"id": "1", "question": "Q", "answer": "A"}, "skip"]},
        {"items": [{"ID": "2", "Question": "Q2", "Answer": "A2"}]},
    ]}, "kb")
    assert ids == ["kb:1", "kb:2"]
    assert docs[0].metadata["category"] == "IT"
    with pytest.raises(ValueError, match="categories.*must be a list"):
        data.create_documents({"categories": {}}, "bad")
    with pytest.raises(ValueError, match="Unsupported JSON structure"):
        data.create_documents("bad", "bad")


def test_load_all_files_batches_and_empty(monkeypatch, tmp_path):
    """ Verify the load all files batches and empty behavior and its expected result. """
    (tmp_path / "one.json").write_text("[]")
    monkeypatch.setattr(data, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(data, "load_json", lambda _p: [{"id": str(i), "question": "q", "answer": "a"} for i in range(5)])
    batches = []
    collection = SimpleNamespace(count=lambda: 5)
    monkeypatch.setattr(data, "vector_db", SimpleNamespace(add_documents=lambda **kw: batches.append(kw), _collection=collection))
    assert data.load_all_files(batch_size=2) == 5
    assert [len(x["ids"]) for x in batches] == [2, 2, 1]
    monkeypatch.setattr(data, "_resolve_dataset_files", lambda: [])
    assert data.load_all_files() == 0



def test_collection_count(monkeypatch):
    """ Verify the collection count behavior and its expected result. """
    from types import SimpleNamespace
    monkeypatch.setattr(data, "vector_db", SimpleNamespace(_collection=SimpleNamespace(count=lambda: 7)))
    assert data.collection_count() == 7
