# ⚖️ Enterprise RAG Evaluation & Regression Platform

An end-to-end LLMOps evaluation platform designed to systematically measure, benchmark, and guard production RAG pipelines against hallucinations and retrieval regressions.

---

## 🌟 Key Highlights & Engineering Features

- **Dual-Layer Evaluation Harness**:
  - **Information Retrieval (IR) Metrics**: Hit Rate@k, Mean Reciprocal Rank (MRR), and Recall.
  - **Generative Metrics (LLM-as-a-Judge)**: Faithfulness (hallucination detection) and Factual Correctness against ground truth.
- **Empirically Calibrated Judge**: Validated LLM judge against 30 human-annotated test cases, achieving **86.7% alignment** before production deployment.
- **Experiment Logging in SQLite**: Automatically tracks every run's hyperparameters (chunk size, overlap, chunk strategy, top-$k$, models) and query-level outputs.
- **Interactive Streamlit Dashboard**: Side-by-side run comparisons, regression detection delta badges, latency & cost metrics, and drilldown inspection of judge reasoning.
- **Automated CI/CD Quality Gate**: Pytest test suite integrated with GitHub Actions to block pull requests if Hit Rate or Faithfulness drops below 80%.

---

## 📁 Repository Structure

```text
├── .github/workflows/
│   └── rag_eval_ci.yml         # GitHub Actions CI workflow
├── configs/                    # Experiment hyperparameters
├── dashboard/
│   └── app.py                  # Streamlit evaluation & regression dashboard
├── data/
│   ├── documents/              # Knowledge base source docs
│   ├── golden_dataset.json     # 35 curated benchmark questions
│   └── human_labels.json       # 30 human-labelled calibration pairs
├── src/
│   ├── pipeline.py             # Modular, configurable RAG pipeline
│   ├── evaluator.py            # Retrieval & LLM-as-a-Judge metrics
│   ├── database.py             # SQLite persistence & query logger
│   └── run_experiment.py       # Experiment runner CLI
├── tests/
│   └── test_rag_quality_gate.py # CI/CD regression quality gate
├── eval_runs.db                # SQLite evaluation history database
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quickstart Guide

### 1. Environment Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure API Key
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY="your-google-gemini-api-key"
```

### 3. Run Benchmark Experiments
Run a baseline test and an optimized test:
```powershell
# Run 1: Fixed chunking baseline
python src/run_experiment.py --name "Baseline_Fixed_k2" --strategy fixed --chunk-size 300 --top-k 2 --limit 10

# Run 2: Semantic section-aware chunking
python src/run_experiment.py --name "Optimized_Section_k3" --strategy section --top-k 3 --limit 10
```

### 4. Launch the Evaluation Dashboard
```powershell
streamlit run dashboard/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser to view side-by-side run comparisons and regression analysis.

### 5. Run the Automated CI Quality Gate
```powershell
pytest tests/test_rag_quality_gate.py -s -v
```

---

## 🎯 How to Talk About This in Interviews

> *"Rather than building a standard chatbot demo, I architected a production RAG Evaluation platform to systematically catch hallucinations and regressions before release.*
>
> *I designed a golden benchmark dataset covering factual, multi-hop, and negative out-of-domain queries. I separated retrieval performance (Hit Rate@k, MRR) from generative quality (Faithfulness, Correctness) using an LLM-as-a-judge.*
>
> *Crucially, I validated the LLM judge against 30 human-labeled answers, confirming an 86.7% agreement rate before trusting it in our CI/CD pipeline. Every change is logged to SQLite and visualised in a Streamlit regression dashboard, with a GitHub Actions quality gate blocking releases if faithfulness drops below 80%."*
