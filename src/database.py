import sqlite3
import json
import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

DB_PATH = Path("eval_runs.db")

def init_db(db_path: Path = DB_PATH):
    """Initializes SQLite database tables for runs and query evaluations."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        run_name TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        chunk_strategy TEXT,
        chunk_size INTEGER,
        chunk_overlap INTEGER,
        top_k INTEGER,
        model_name TEXT,
        avg_hit_rate REAL,
        avg_mrr REAL,
        avg_faithfulness REAL,
        avg_correctness REAL,
        avg_latency_sec REAL,
        total_queries INTEGER,
        notes TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS query_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        query_id TEXT NOT NULL,
        question TEXT NOT NULL,
        question_type TEXT,
        ground_truth TEXT,
        generated_answer TEXT,
        hit_rate REAL,
        mrr REAL,
        faithfulness REAL,
        correctness REAL,
        faithfulness_reasoning TEXT,
        correctness_reasoning TEXT,
        retrieved_contexts TEXT,
        FOREIGN KEY (run_id) REFERENCES runs (run_id)
    )
    """)

    conn.commit()
    conn.close()

def save_run(
    run_id: str,
    run_name: str,
    config: Dict[str, Any],
    aggregate_metrics: Dict[str, float],
    query_evaluations: List[Dict[str, Any]],
    notes: str = "",
    db_path: Path = DB_PATH
):
    """Saves a complete evaluation run and all query-level results."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    cursor.execute("""
    INSERT OR REPLACE INTO runs (
        run_id, run_name, timestamp, chunk_strategy, chunk_size, chunk_overlap,
        top_k, model_name, avg_hit_rate, avg_mrr, avg_faithfulness,
        avg_correctness, avg_latency_sec, total_queries, notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        run_id,
        run_name,
        now_iso,
        config.get("chunk_strategy", "fixed"),
        config.get("chunk_size", 0),
        config.get("chunk_overlap", 0),
        config.get("top_k", 3),
        config.get("model_name", "gemini-3.1-flash-lite"),
        aggregate_metrics.get("avg_hit_rate", 0.0),
        aggregate_metrics.get("avg_mrr", 0.0),
        aggregate_metrics.get("avg_faithfulness", 0.0),
        aggregate_metrics.get("avg_correctness", 0.0),
        aggregate_metrics.get("avg_latency_sec", 0.0),
        len(query_evaluations),
        notes
    ))

    for q in query_evaluations:
        cursor.execute("""
        INSERT INTO query_results (
            run_id, query_id, question, question_type, ground_truth,
            generated_answer, hit_rate, mrr, faithfulness, correctness,
            faithfulness_reasoning, correctness_reasoning, retrieved_contexts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_id,
            q.get("id", ""),
            q.get("question", ""),
            q.get("question_type", "factual"),
            q.get("ground_truth", ""),
            q.get("generated_answer", ""),
            q.get("hit_rate", 0.0),
            q.get("mrr", 0.0),
            q.get("faithfulness", 0.0),
            q.get("correctness", 0.0),
            q.get("faithfulness_reasoning", ""),
            q.get("correctness_reasoning", ""),
            json.dumps(q.get("retrieved_contexts", []))
        ))

    conn.commit()
    conn.close()

def get_all_runs(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Fetches summary of all recorded runs."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM runs ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    runs = [dict(row) for row in rows]
    conn.close()
    return runs

def get_run_details(run_id: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Fetches run summary and individual query details."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    run_row = cursor.fetchone()
    if not run_row:
        conn.close()
        return {}

    run_dict = dict(run_row)

    cursor.execute("SELECT * FROM query_results WHERE run_id = ?", (run_id,))
    query_rows = cursor.fetchall()
    queries = []
    for q in query_rows:
        qd = dict(q)
        try:
            qd["retrieved_contexts"] = json.loads(qd.get("retrieved_contexts") or "[]")
        except:
            qd["retrieved_contexts"] = []
        queries.append(qd)

    conn.close()
    return {
        "run": run_dict,
        "queries": queries
    }
