from langchain_core.documents import Document

from backend.data import domain_for_source, source_group_for_source
from backend import rag


def test_dataset_sources_are_assigned_to_expected_domains():
    assert domain_for_source("ITSupportDataset") == "it"
    assert domain_for_source("hr-policies") == "hr"
    assert domain_for_source("onboarding") == "hr"
    assert domain_for_source("payroll_Comp") == "hr"
    assert source_group_for_source("ITSupportDataset") == "it_support"
    assert source_group_for_source("hr-policies") == "hr_policy"
    assert source_group_for_source("onboarding") == "onboarding"
    assert source_group_for_source("payroll_Comp") == "payroll_compensation"


def test_record_documents_include_domain_metadata():
    docs, _ids = __import__("backend.data", fromlist=["create_documents"]).create_documents(
        [{"Question": "How do I reset my password?", "Answer": "Use the portal."}],
        "ITSupportDataset",
    )
    assert docs[0].metadata["domain"] == "it"
    assert docs[0].metadata["source_group"] == "it_support"
    assert docs[0].metadata["source_label"] == "IT Support Knowledge Base"


def test_reranker_prefers_query_term_coverage_when_hybrid_scores_tie():
    relevant = Document(page_content="VPN configuration and VPN connection steps", metadata={})
    unrelated = Document(page_content="Office cafeteria menu and lunch timings", metadata={})
    candidates = [
        (unrelated, 0.02, 0.0, 0.0),
        (relevant, 0.02, 0.0, 0.0),
    ]
    ranked = rag._rerank_candidates("VPN connection configuration", candidates)
    assert ranked[0][0].page_content == relevant.page_content


def test_source_group_inference_routes_stock_option_questions_to_payroll():
    assert rag.infer_source_group("How do I accept my stock option grant letter?", "hr") == "payroll_compensation"


def test_source_group_inference_routes_buddy_programme_to_onboarding():
    assert rag.infer_source_group("How long does the buddy programme last?", "hr") == "onboarding"


def test_source_group_inference_keeps_ambiguous_hr_query_broad():
    assert rag.infer_source_group("Can someone help me with a company question?", "hr") is None


def test_source_group_inference_does_not_cross_specialist_domain():
    assert rag.infer_source_group("How do I accept my stock option grant letter?", "it") is None
