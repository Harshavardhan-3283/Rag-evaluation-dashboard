import os
import json
import re
import time
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Prompts for LLM Judge with structured output
FAITHFULNESS_PROMPT = """You are an impartial, highly rigorous evaluation judge assessing whether a generated answer is FAITHFUL to the provided context.

Context:
{context}

Question:
{question}

Generated Answer:
{answer}

Instructions:
1. Break down the generated answer into individual factual claims.
2. Check if each claim is directly supported by the Context.
3. If ANY claim contradicts the context, adds unmentioned facts, or makes assumptions, score 0.
4. If the answer states that the information is not present and the context indeed lacks it, score 1.
5. Provide a brief 1-sentence reasoning and output a JSON object with keys "score" (0 or 1) and "reasoning".

Output strictly valid JSON:
{{"score": 0 or 1, "reasoning": "brief explanation"}}
"""

CORRECTNESS_PROMPT = """You are an impartial evaluation judge assessing the FACTUAL CORRECTNESS of an answer compared to a reference ground truth.

Question:
{question}

Ground Truth Answer:
{ground_truth}

Generated Answer:
{answer}

Instructions:
1. Compare the factual assertions in the generated answer with the ground truth.
2. Minor wording differences or paraphrasing are acceptable if the factual meaning is identical.
3. If key numbers, conditions, or facts are missing or incorrect, score 0.
4. Provide a brief 1-sentence reasoning and output a JSON object with keys "score" (0 or 1) and "reasoning".

Output strictly valid JSON:
{{"score": 0 or 1, "reasoning": "brief explanation"}}
"""

COMBINED_JUDGE_PROMPT = """You are an expert, impartial evaluation judge assessing a RAG-generated answer.

User Question:
{question}

Retrieved Context:
{context}

Ground Truth Answer:
{ground_truth}

Generated Answer:
{answer}

Evaluate the generated answer on two criteria:
1. FAITHFULNESS (Groundedness):
   - Score 1 if every factual claim in the generated answer is directly supported by the Retrieved Context.
   - Score 0 if it contains hallucinations, contradictions, or claims not found in the Context.
   - If the answer correctly states that the information is missing from the context, score 1.

2. CORRECTNESS (Accuracy against Ground Truth):
   - Score 1 if the answer conveys the same factual information as the Ground Truth (paraphrasing is fine).
   - Score 0 if key numbers, facts, or meanings are inaccurate or missing.

Output strictly valid JSON with no markdown wrapping:
{{"faithfulness": 0 or 1, "correctness": 0 or 1, "reasoning": "1-2 sentence explanation"}}
"""

class RAGEvaluator:
    def __init__(self, model_name: str = "gemini-3.1-flash-lite"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def evaluate_answer_unified(
        self,
        question: str,
        retrieved_context: str,
        ground_truth: str,
        answer: str
    ) -> Dict[str, Any]:
        """Unified single-call evaluation for Faithfulness + Correctness with retry backoff."""
        prompt = COMBINED_JUDGE_PROMPT.format(
            question=question,
            context=retrieved_context,
            ground_truth=ground_truth,
            answer=answer
        )
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                )
                data = json.loads(response.text.strip())
                return {
                    "faithfulness": int(data.get("faithfulness", 0)),
                    "correctness": int(data.get("correctness", 0)),
                    "reasoning": data.get("reasoning", "")
                }
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait_time = 15 * (attempt + 1)
                    print(f"   [Rate Limit 429] Backing off for {wait_time}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    return {
                        "faithfulness": 0,
                        "correctness": 0,
                        "reasoning": f"Judge error: {err_str[:100]}"
                    }

        return {"faithfulness": 0, "correctness": 0, "reasoning": "Rate limit exhausted after retries"}

    # 1. Retrieval Metrics
    @staticmethod
    def evaluate_retrieval(retrieved_contexts: List[str], expected_keywords_or_section: str) -> Dict[str, float]:
        """Calculates Hit Rate and Mean Reciprocal Rank (MRR)."""
        if not retrieved_contexts:
            return {"hit_rate": 0.0, "mrr": 0.0, "rank": 0}

        # Normalize search keyword / section title
        target = expected_keywords_or_section.lower().replace("##", "").strip()
        first_hit_rank = 0

        for rank, ctx in enumerate(retrieved_contexts, start=1):
            ctx_lower = ctx.lower()
            # If target section or core terms appear in context
            terms = [t for t in target.split() if len(t) > 3]
            match_count = sum(1 for t in terms if t in ctx_lower)
            if match_count >= max(1, len(terms) // 2):
                first_hit_rank = rank
                break

        hit_rate = 1.0 if first_hit_rank > 0 else 0.0
        mrr = 1.0 / first_hit_rank if first_hit_rank > 0 else 0.0

        return {
            "hit_rate": hit_rate,
            "mrr": round(mrr, 3),
            "rank": first_hit_rank
        }

    # 2. Generative Metrics via LLM Judge
    def evaluate_faithfulness(self, question: str, retrieved_context: str, answer: str) -> Dict[str, Any]:
        prompt = FAITHFULNESS_PROMPT.format(
            context=retrieved_context,
            question=question,
            answer=answer
        )
        return self._call_judge(prompt)

    def evaluate_correctness(self, question: str, ground_truth: str, answer: str) -> Dict[str, Any]:
        prompt = CORRECTNESS_PROMPT.format(
            question=question,
            ground_truth=ground_truth,
            answer=answer
        )
        return self._call_judge(prompt)

    # 3. Judge Calibration vs Human Labels
    def calibrate_against_human_labels(self, human_labels_path: str = "data/human_labels.json") -> Dict[str, Any]:
        """Runs the LLM judge against 30 human ground truth pairs to compute agreement %."""
        with open(human_labels_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        total = len(dataset)
        agreements = 0
        details = []

        print(f"Calibrating LLM Judge against {total} human-labeled pairs...")
        for item in dataset:
            judge_res = self.evaluate_faithfulness(
                question=item["question"],
                retrieved_context=item["retrieved_context"],
                answer=item["generated_answer"]
            )
            judge_score = judge_res["score"]
            human_score = item["human_faithfulness"]
            is_match = (judge_score == human_score)
            if is_match:
                agreements += 1

            details.append({
                "id": item["id"],
                "human": human_score,
                "judge": judge_score,
                "match": is_match,
                "reasoning": judge_res["reasoning"]
            })

        agreement_pct = round((agreements / total) * 100, 2)
        return {
            "total_samples": total,
            "agreements": agreements,
            "agreement_rate_pct": agreement_pct,
            "is_trustworthy": agreement_pct >= 80.0,
            "details": details
        }

if __name__ == "__main__":
    evaluator = RAGEvaluator()
    print("Testing single evaluation...")
    f_res = evaluator.evaluate_faithfulness(
        question="What is the SLA?",
        retrieved_context="The SLA is 99.95% for Enterprise tier.",
        answer="The SLA is 99.95%."
    )
    print("Faithfulness:", f_res)

    print("\nRunning Human Calibration on 5 test items...")
    # Quick calibration check on a slice
    calib = evaluator.calibrate_against_human_labels()
    print(f"Judge Agreement Rate: {calib['agreement_rate_pct']}% (Trustworthy: {calib['is_trustworthy']})")
