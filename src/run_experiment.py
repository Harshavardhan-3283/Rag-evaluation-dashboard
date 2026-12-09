import argparse
import json
import time
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline
from src.evaluator import RAGEvaluator
from src.database import save_run

def run_eval(
    run_name: str,
    doc_target: str = "data/documents",
    chunk_strategy: str = "section",
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    top_k: int = 3,
    limit: int = 15,
    notes: str = ""
):
    print(f"\n=======================================================")
    print(f"🚀 Starting RAG Evaluation Run: '{run_name}'")
    print(f"Target Document: {doc_target}")
    print(f"Config: strategy={chunk_strategy}, chunk_size={chunk_size}, top_k={top_k}")
    print(f"=======================================================")

    # 1. Initialize Pipeline & Evaluator
    pipeline = RAGPipeline(
        chunk_strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k
    )
    num_indexed = pipeline.ingest_documents(doc_target)
    print(f"Indexed {num_indexed} chunks for target: {doc_target}")
    evaluator = RAGEvaluator()

    # 2. Load Golden Test Dataset
    with open("data/golden_dataset.json", "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    if limit > 0:
        golden_set = golden_set[:limit]

    print(f"Loaded {len(golden_set)} benchmark questions for evaluation.\n")

    query_results = []
    total_latency = 0.0

    # 3. Execute Pipeline and Evaluate each query
    for idx, item in enumerate(golden_set, start=1):
        q_id = item["id"]
        question = item["question"]
        expected_sec = item.get("expected_section", "")
        ground_truth = item["ground_truth"]
        q_type = item.get("question_type", "factual")

        print(f"[{idx}/{len(golden_set)}] Evaluating: {question[:60]}...")

        # Run RAG
        rag_output = pipeline.query(question)
        retrieved_contexts = rag_output["retrieved_contexts"]
        generated_answer = rag_output["answer"]
        latency = rag_output["total_latency"]
        total_latency += latency

        # Evaluate Retrieval
        ret_metrics = evaluator.evaluate_retrieval(retrieved_contexts, expected_sec)

        # Evaluate Faithfulness & Correctness via unified LLM Judge call
        joined_context = "\n---\n".join(retrieved_contexts)
        judge_res = evaluator.evaluate_answer_unified(
            question=question,
            retrieved_context=joined_context,
            ground_truth=ground_truth,
            answer=generated_answer
        )

        query_results.append({
            "id": q_id,
            "question": question,
            "question_type": q_type,
            "ground_truth": ground_truth,
            "generated_answer": generated_answer,
            "retrieved_contexts": retrieved_contexts,
            "hit_rate": ret_metrics["hit_rate"],
            "mrr": ret_metrics["mrr"],
            "faithfulness": judge_res["faithfulness"],
            "correctness": judge_res["correctness"],
            "faithfulness_reasoning": judge_res["reasoning"],
            "correctness_reasoning": judge_res["reasoning"],
            "latency_sec": latency
        })

        # Respect Free-tier 15 RPM rate limit
        time.sleep(3)

    # 4. Compute Aggregates
    n = len(query_results)
    avg_hit_rate = round(sum(q["hit_rate"] for q in query_results) / n, 3)
    avg_mrr = round(sum(q["mrr"] for q in query_results) / n, 3)
    avg_faithfulness = round(sum(q["faithfulness"] for q in query_results) / n, 3)
    avg_correctness = round(sum(q["correctness"] for q in query_results) / n, 3)
    avg_latency = round(total_latency / n, 3)

    agg_metrics = {
        "avg_hit_rate": avg_hit_rate,
        "avg_mrr": avg_mrr,
        "avg_faithfulness": avg_faithfulness,
        "avg_correctness": avg_correctness,
        "avg_latency_sec": avg_latency
    }

    config = {
        "chunk_strategy": chunk_strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "model_name": pipeline.model_name
    }

    run_id = f"run_{int(time.time())}"
    save_run(
        run_id=run_id,
        run_name=run_name,
        config=config,
        aggregate_metrics=agg_metrics,
        query_evaluations=query_results,
        notes=notes
    )

    print(f"\n✅ Completed Run: '{run_name}' (ID: {run_id})")
    print(f"📊 Summary Results:")
    print(f"   • Hit Rate@k:     {avg_hit_rate * 100:.1f}%")
    print(f"   • MRR:            {avg_mrr:.3f}")
    print(f"   • Faithfulness:   {avg_faithfulness * 100:.1f}%")
    print(f"   • Correctness:    {avg_correctness * 100:.1f}%")
    print(f"   • Avg Latency:    {avg_latency:.2f}s")
    print(f"=======================================================\n")
    return run_id, agg_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG Evaluation Experiment")
    parser.add_argument("--name", type=str, default="Baseline Run", help="Name of the experiment run")
    parser.add_argument("--strategy", type=str, default="fixed", choices=["fixed", "section"], help="Chunking strategy")
    parser.add_argument("--chunk-size", type=int, default=300, help="Chunk character length")
    parser.add_argument("--top-k", type=int, default=2, help="Number of retrieved context chunks")
    parser.add_argument("--limit", type=int, default=10, help="Number of test questions to evaluate (0 for all)")
    parser.add_argument("--notes", type=str, default="", help="Experimental notes")

    args = parser.parse_args()
    run_eval(
        run_name=args.name,
        chunk_strategy=args.strategy,
        chunk_size=args.chunk_size,
        top_k=args.top_k,
        limit=args.limit,
        notes=args.notes
    )
