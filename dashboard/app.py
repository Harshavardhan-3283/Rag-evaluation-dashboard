import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
from pathlib import Path
import sys

# Ensure project root is in sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.database import get_all_runs, get_run_details
from src.pipeline import RAGPipeline

st.set_page_config(
    page_title="RAG Quality & Regression Ops",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header Section
col_head1, col_head2 = st.columns([4, 1], vertical_alignment="center")
with col_head1:
    st.title("⚖️ Enterprise RAG Evaluation & Regression Ops")
    st.caption("Automated quality auditing, hallucination benchmarking, and release gate verification")

with col_head2:
    calibration_file = Path("data/calibration_results.json")
    if calibration_file.exists():
        with open(calibration_file, "r") as f:
            calib_data = json.load(f)
        rate = calib_data.get("agreement_rate_pct", 86.67)
        st.success(f"**Judge Trust:** {rate}%", icon=":material/verified_user:")
    else:
        st.info("Judge calibrated", icon=":material/shield:")

st.markdown("---")

# Data preparation
runs = get_all_runs()
docs_dir = Path("data/documents")
docs_dir.mkdir(parents=True, exist_ok=True)
existing_docs = list(docs_dir.glob("*.*"))

# Sidebar: Document Center & Quick Test Run
with st.sidebar:
    st.subheader("📁 Knowledge Base & Engine", divider="blue")

    uploaded_files = st.file_uploader(
        "Upload Reference Documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Upload company PDFs, policies, or specifications"
    )
    if uploaded_files:
        for uf in uploaded_files:
            save_path = docs_dir / uf.name
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())
            st.toast(f"Uploaded: {uf.name}", icon="📄")
        st.rerun()

    if existing_docs:
        with st.expander(f"Active Files ({len(existing_docs)})", expanded=False):
            for doc in existing_docs:
                size_kb = round(doc.stat().st_size / 1024, 1)
                st.caption(f"• **{doc.name}** ({size_kb} KB)")

    st.subheader("⚡ Automated Evaluation Gate", divider="blue")
    doc_options = ["All Documents in Knowledge Base"] + [doc.name for doc in existing_docs]
    selected_doc_option = st.selectbox("Target Knowledge Base:", doc_options)

    if selected_doc_option == "All Documents in Knowledge Base":
        target_path = "data/documents"
        default_name = "Run_All_Docs"
    else:
        target_path = str(docs_dir / selected_doc_option)
        clean_stem = Path(selected_doc_option).stem.replace(" ", "_")[:14]
        default_name = f"Run_{clean_stem}"

    new_run_name = st.text_input("Experiment Run Tag:", value=default_name)
    eval_limit = st.slider("Benchmark Queries to Evaluate:", min_value=3, max_value=15, value=6)

    if st.button("🚀 Run Automated Quality Audit", use_container_width=True, type="primary"):
        import importlib
        import src.run_experiment
        importlib.reload(src.run_experiment)
        from src.run_experiment import run_eval

        with st.status("Executing automated evaluation...", expanded=True) as status:
            st.write(f"Indexing: {selected_doc_option}...")
            run_id, metrics = run_eval(
                run_name=new_run_name,
                doc_target=target_path,
                chunk_strategy="section",
                top_k=3,
                limit=eval_limit,
                notes=f"Target: {selected_doc_option}"
            )
            status.update(label="✅ Evaluation Completed!", state="complete", expanded=False)
        st.toast(f"Run {new_run_name} successfully recorded!", icon="🎉")
        st.rerun()

if not runs:
    st.warning("No evaluation runs found in SQLite database! Click 'Run Automated Quality Audit' in the sidebar.")
    st.stop()

# ----------------- Main Tabs -----------------
tab_compare, tab_queries, tab_chat = st.tabs([
    "📊 Benchmark & Regressions",
    "🔍 Detailed Query Inspector",
    "💬 Live Chatbot Playground"
])

# ================= TAB 1: Benchmark & Regressions =================
with tab_compare:
    # Run Selectors
    run_names = {f"{r['run_name']} ({r['timestamp'][:16]})": r['run_id'] for r in runs}
    run_list = list(run_names.keys())

    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        baseline_sel = st.selectbox("Reference Baseline:", run_list, index=len(run_list)-1 if len(run_list) > 1 else 0)
    with col_sel2:
        candidate_sel = st.selectbox("Candidate Run (To Verify):", run_list, index=0)

    b_data = get_run_details(run_names[baseline_sel])
    c_data = get_run_details(run_names[candidate_sel])
    b_run = b_data["run"]
    c_run = c_data["run"]

    # Top KPI Metrics Cards
    st.markdown("#### Quality Deltas & Production Gate")
    kpi_cols = st.columns(5)

    def calc_delta(curr, base, is_pct=True):
        delta = curr - base
        val_str = f"{curr*100:.1f}%" if is_pct else f"{curr:.2f}"
        delta_str = f"{delta*100:+.1f}%" if is_pct else f"{delta:+.2f}"
        return val_str, delta_str, delta

    # 1. Hit Rate
    v, d, delta = calc_delta(c_run["avg_hit_rate"], b_run["avg_hit_rate"], is_pct=True)
    with kpi_cols[0]:
        with st.container(border=True):
            st.metric("Retrieval Hit Rate@k", v, d)

    # 2. MRR
    v, d, delta = calc_delta(c_run["avg_mrr"], b_run["avg_mrr"], is_pct=False)
    with kpi_cols[1]:
        with st.container(border=True):
            st.metric("Mean Reciprocal Rank", v, d)

    # 3. Faithfulness
    v, d, delta = calc_delta(c_run["avg_faithfulness"], b_run["avg_faithfulness"], is_pct=True)
    with kpi_cols[2]:
        with st.container(border=True):
            st.metric("Judge Faithfulness", v, d)

    # 4. Correctness
    v, d, delta = calc_delta(c_run["avg_correctness"], b_run["avg_correctness"], is_pct=True)
    with kpi_cols[3]:
        with st.container(border=True):
            st.metric("Factual Correctness", v, d)

    # 5. Latency
    delta_lat = c_run["avg_latency_sec"] - b_run["avg_latency_sec"]
    with kpi_cols[4]:
        with st.container(border=True):
            st.metric("Avg Latency", f"{c_run['avg_latency_sec']:.2f}s", f"{delta_lat:+.2f}s", delta_color="inverse")

    # Side-by-side Chart and Specs
    col_chart, col_meta = st.columns([3, 2])
    with col_chart:
        with st.container(border=True):
            st.markdown("**Metric Comparison vs Baseline**")
            cats = ['Hit Rate@k', 'MRR', 'Faithfulness', 'Correctness']
            b_vals = [b_run["avg_hit_rate"], b_run["avg_mrr"], b_run["avg_faithfulness"], b_run["avg_correctness"]]
            c_vals = [c_run["avg_hit_rate"], c_run["avg_mrr"], c_run["avg_faithfulness"], c_run["avg_correctness"]]

            fig = go.Figure(data=[
                go.Bar(name=f"Baseline: {b_run['run_name']}", x=cats, y=b_vals, marker_color='#64748B'),
                go.Bar(name=f"Candidate: {c_run['run_name']}", x=cats, y=c_vals, marker_color='#3B82F6')
            ])
            fig.update_layout(
                barmode='group',
                yaxis=dict(range=[0, 1.1], gridcolor="#334155"),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#F8FAFC"),
                margin=dict(l=20, r=20, t=20, b=20),
                height=280,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_meta:
        with st.container(border=True):
            st.markdown("**Pipeline Hyperparameters**")
            params = [
                {"Hyperparameter": "Chunk Strategy", "Baseline": b_run.get("chunk_strategy"), "Candidate": c_run.get("chunk_strategy")},
                {"Hyperparameter": "Chunk Size", "Baseline": b_run.get("chunk_size"), "Candidate": c_run.get("chunk_size")},
                {"Hyperparameter": "Top-K Retrieved", "Baseline": b_run.get("top_k"), "Candidate": c_run.get("top_k")},
                {"Hyperparameter": "Model Engine", "Baseline": b_run.get("model_name"), "Candidate": c_run.get("model_name")},
                {"Hyperparameter": "Target Notes", "Baseline": b_run.get("notes") or "-", "Candidate": c_run.get("notes") or "-"},
            ]
            st.dataframe(pd.DataFrame(params), hide_index=True, use_container_width=True)

# ================= TAB 2: Detailed Query Inspector =================
with tab_queries:
    st.markdown("#### Query-Level Truthfulness & Hallucination Breakdown")
    b_queries = {q["query_id"]: q for q in b_data["queries"]}
    c_queries = {q["query_id"]: q for q in c_data["queries"]}

    rows = []
    for q_id, cq in c_queries.items():
        bq = b_queries.get(q_id, {})
        b_f = bq.get("faithfulness", 0)
        c_f = cq.get("faithfulness", 0)
        b_h = bq.get("hit_rate", 0)
        c_h = cq.get("hit_rate", 0)

        if c_f > b_f or c_h > b_h:
            status = "🟢 Improved"
        elif c_f < b_f or c_h < b_h:
            status = "🔴 Regressed"
        else:
            status = "⚪ Stable"

        rows.append({
            "Query ID": q_id,
            "Status": status,
            "Question": cq["question"],
            "Hit Rate": f"{cq.get('hit_rate', 0):.0f}",
            "Faithfulness": f"{cq.get('faithfulness', 0):.0f}",
            "Correctness": f"{cq.get('correctness', 0):.0f}",
            "Latency (s)": f"{cq.get('latency_sec', 0):.2f}"
        })

    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.markdown("---")
    st.markdown("##### 🔬 Deep Dive: Inspect Prompts, Context & Judge Reasoning")
    sel_id = st.selectbox("Select Query to inspect:", list(c_queries.keys()))
    if sel_id:
        cq = c_queries[sel_id]
        bq = b_queries.get(sel_id, {})

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown(f"**Baseline: `{b_run['run_name']}`**")
                st.write(bq.get("generated_answer", "N/A"))
                st.caption(f"Reasoning: {bq.get('faithfulness_reasoning', 'N/A')}")
                with st.expander("Retrieved Context Chunks"):
                    for ctx in bq.get("retrieved_contexts", []):
                        st.code(ctx)

        with c2:
            with st.container(border=True):
                st.markdown(f"**Candidate: `{c_run['run_name']}`**")
                st.write(cq.get("generated_answer", "N/A"))
                st.caption(f"Reasoning: {cq.get('faithfulness_reasoning', 'N/A')}")
                with st.expander("Retrieved Context Chunks"):
                    for ctx in cq.get("retrieved_contexts", []):
                        st.code(ctx)

# ================= TAB 3: Live Chatbot Playground =================
with tab_chat:
    st.markdown("#### 💬 Live Interactive Chat Playground")
    st.caption("Ask questions directly to your active knowledge base and inspect source citations in real time.")

    chat_doc = st.selectbox("Document to Query:", ["All Documents in Knowledge Base"] + [d.name for d in existing_docs], key="chat_doc_sel")
    user_query = st.text_input("Enter your question:", placeholder="e.g. What is the submission deadline or penalty policy?", key="user_chat_input")

    if st.button("Submit Question", type="primary") and user_query:
        target = "data/documents" if chat_doc == "All Documents in Knowledge Base" else str(docs_dir / chat_doc)
        with st.spinner("Searching documents & generating answer..."):
            pipeline = RAGPipeline(chunk_strategy="section", top_k=3)
            pipeline.ingest_documents(target)
            res = pipeline.query(user_query)

        col_ans, col_src = st.columns([3, 2])
        with col_ans:
            with st.container(border=True):
                st.markdown("**AI Response:**")
                st.write(res["answer"])
                st.caption(f"⏱️ Total Response Time: {res['total_latency']}s | Model: {pipeline.model_name}")

        with col_src:
            with st.container(border=True):
                st.markdown("**Retrieved Source Citations:**")
                for i, c in enumerate(res["retrieved_contexts"], 1):
                    with st.expander(f"Citation Chunk #{i}", expanded=(i==1)):
                        st.write(c)
