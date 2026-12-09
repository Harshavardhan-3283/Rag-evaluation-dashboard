import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline
from src.evaluator import RAGEvaluator

@pytest.fixture(scope="module")
def rag_pipeline():
    """Initializes standard production RAG pipeline."""
    p = RAGPipeline(chunk_strategy="section", top_k=3)
    p.ingest_documents("data/documents/enterprise_cloud_docs.txt")
    return p

@pytest.fixture(scope="module")
def evaluator():
    return RAGEvaluator()

def test_pipeline_quality_gate(rag_pipeline, evaluator):
    """
    Automated CI/CD Quality Gate:
    Runs against benchmark queries and asserts that accuracy & retrieval
    do not regress below production SLA thresholds.
    """
    benchmark_queries = [
        {
            "question": "What is the uptime SLA guarantee for Enterprise tier customers?",
            "expected_section": "1. Platform Architecture & Availability",
            "ground_truth": "The platform guarantees an uptime SLA of 99.95% for Enterprise tier customers."
        },
        {
            "question": "What are the API rate limits and daily caps for the Starter tier?",
            "expected_section": "2. API Rate Limits & Quotas",
            "ground_truth": "Starter Tier: 60 requests per minute (RPM), maximum 10,000 requests per day."
        },
        {
            "question": "What encryption standard is used for data at rest?",
            "expected_section": "3. Data Privacy, Encryption & Security Standards",
            "ground_truth": "All customer data at rest is encrypted using AES-256 with AWS KMS managed keys."
        }
    ]

    hit_rates = []
    faithfulness_scores = []
    latencies = []

    for q in benchmark_queries:
        out = rag_pipeline.query(q["question"])
        ret_metrics = evaluator.evaluate_retrieval(out["retrieved_contexts"], q["expected_section"])
        hit_rates.append(ret_metrics["hit_rate"])
        latencies.append(out["total_latency"])

        # LLM Judge
        joined_ctx = "\n---\n".join(out["retrieved_contexts"])
        j_res = evaluator.evaluate_answer_unified(
            question=q["question"],
            retrieved_context=joined_ctx,
            ground_truth=q["ground_truth"],
            answer=out["answer"]
        )
        faithfulness_scores.append(j_res["faithfulness"])

    avg_hit_rate = sum(hit_rates) / len(hit_rates)
    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
    avg_latency = sum(latencies) / len(latencies)

    print(f"\n[CI Gate Report] Hit Rate: {avg_hit_rate*100:.1f}%, Faithfulness: {avg_faithfulness*100:.1f}%, Latency: {avg_latency:.2f}s")

    # Production Threshold Assertions (Fail the CI pipeline if regressions occur!)
    assert avg_hit_rate >= 0.80, f"REGRESSION: Retrieval Hit Rate dropped below 80% ({avg_hit_rate*100:.1f}%)"
    assert avg_faithfulness >= 0.80, f"REGRESSION: LLM Faithfulness dropped below 80% ({avg_faithfulness*100:.1f}%)"
    assert avg_latency <= 12.0, f"LATENCY SLA BREACH: Average query latency exceeded 12s ({avg_latency:.2f}s)"
