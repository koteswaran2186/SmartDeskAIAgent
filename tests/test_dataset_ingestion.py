"""Regression tests for the four shipped knowledge-base datasets."""

from pathlib import Path

from backend.data import create_documents, load_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RECORDS = {
    "ITSupportDataset.json": 91,
    "hr-policies.json": 64,
    "onboarding.json": 25,
    "payroll_Comp.json": 20,
}


def test_all_knowledge_datasets_parse_and_normalize():
    dataset_dir = PROJECT_ROOT / "dataset"
    observed = {}
    for filename, expected_count in EXPECTED_RECORDS.items():
        path = dataset_dir / filename
        assert path.is_file(), f"Missing required knowledge dataset: {filename}"
        payload = load_json(path)
        documents, ids = create_documents(payload, path.stem)
        assert len(documents) == expected_count
        assert len(ids) == expected_count
        assert len(set(ids)) == expected_count
        observed[filename] = len(documents)

    assert sum(observed.values()) == 200
