import os
import time
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from google import genai

load_dotenv()

DEFAULT_SYSTEM_PROMPT = """You are a helpful and precise technical support AI for CloudScale AI.
Use the following retrieved context snippets to answer the user question.
If the answer cannot be determined strictly from the provided context, respond:
"The provided documentation does not contain this information."
Do not make up facts or extrapolate beyond the provided text.

Context:
{context}

Question:
{question}

Answer:"""

class RAGPipeline:
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        chunk_strategy: str = "section",  # "section" or "fixed"
        top_k: int = 3,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        model_name: str = "gemini-3.1-flash-lite",
        collection_name: Optional[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_strategy = chunk_strategy
        self.top_k = top_k
        self.system_prompt = system_prompt
        self.model_name = model_name

        # Initialize Gemini client
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables.")
        self.llm_client = genai.Client(api_key=api_key)

        # Initialize ChromaDB in-memory client
        self.chroma_client = chromadb.Client()
        self.collection_id = collection_name or f"rag_col_{uuid.uuid4().hex[:8]}"
        self.collection = self.chroma_client.create_collection(
            name=self.collection_id,
            metadata={"hnsw:space": "cosine"}
        )

    def _chunk_text(self, text: str) -> List[str]:
        """Supports section-based semantic splitting or fixed-length chunking."""
        if self.chunk_strategy == "section":
            # Split logically by markdown headers '## '
            raw_sections = text.split("\n## ")
            chunks = []
            for i, sec in enumerate(raw_sections):
                header = f"## {sec}" if i > 0 else sec
                if header.strip():
                    chunks.append(header.strip())
            return chunks

        # Fallback to fixed character chunking with overlap
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= text_len:
                break
            start += (self.chunk_size - self.chunk_overlap)
        return chunks

    def extract_text_from_file(self, file_path: Path) -> str:
        """Extracts text content from .txt, .md, or .pdf files."""
        if file_path.suffix.lower() == ".pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(str(file_path))
                text = "\n".join([page.extract_text() or "" for page in reader.pages])
                return text
            except Exception as e:
                print(f"Error reading PDF {file_path}: {e}")
                return ""
        else:
            return file_path.read_text(encoding="utf-8", errors="ignore")

    def ingest_documents(self, doc_path: str = "data/documents"):
        """Reads document file or all documents in a directory, chunks, and indexes into ChromaDB."""
        path = Path(doc_path)
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        files = []
        if path.is_file():
            files.append(path)
        else:
            for ext in ["*.txt", "*.md", "*.pdf"]:
                files.extend(list(path.glob(ext)))

        if not files:
            print(f"No documents found in {path}")
            return 0

        all_chunks = []
        all_ids = []
        all_metas = []

        for f in files:
            content = self.extract_text_from_file(f)
            chunks = self._chunk_text(content)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{f.stem}_{uuid.uuid4().hex[:6]}_{i}"
                all_chunks.append(chunk)
                all_ids.append(chunk_id)
                all_metas.append({"source": f.name, "chunk_index": i})

        if all_chunks:
            self.collection.add(
                documents=all_chunks,
                ids=all_ids,
                metadatas=all_metas
            )
        return len(all_chunks)

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Retrieves top_k context chunks with cosine distance scores."""
        results = self.collection.query(
            query_texts=[query],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"]
        )
        retrieved = []
        if results and results["documents"]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
            dists = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

            for doc, meta, dist in zip(docs, metas, dists):
                retrieved.append({
                    "content": doc,
                    "metadata": meta,
                    "distance": dist
                })
        return retrieved

    def generate_answer(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Synthesizes an answer using Gemini with retry backoff for transient 503/429."""
        joined_context = "\n---\n".join([c["content"] for c in contexts]) if contexts else "No relevant context found."
        formatted_prompt = self.system_prompt.format(
            context=joined_context,
            question=query
        )

        start_time = time.perf_counter()
        answer_text = ""
        max_retries = 3

        for attempt in range(max_retries):
            try:
                response = self.llm_client.models.generate_content(
                    model=self.model_name,
                    contents=formatted_prompt
                )
                answer_text = response.text.strip() if response.text else ""
                break
            except Exception as e:
                err_str = str(e)
                if ("503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str) and attempt < max_retries - 1:
                    wait_sec = 4 * (attempt + 1)
                    print(f"   [API Demand/Limit] Retrying generation in {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    answer_text = f"Error during generation: {err_str[:120]}"

        latency = time.perf_counter() - start_time
        return {
            "answer": answer_text,
            "latency_seconds": round(latency, 3),
            "prompt_used": formatted_prompt
        }

    def query(self, question: str) -> Dict[str, Any]:
        """End-to-end execution: Retrieve + Generate."""
        t0 = time.perf_counter()
        retrieved_contexts = self.retrieve(question)
        gen_result = self.generate_answer(question, retrieved_contexts)
        total_latency = round(time.perf_counter() - t0, 3)

        return {
            "question": question,
            "retrieved_contexts": [c["content"] for c in retrieved_contexts],
            "answer": gen_result["answer"],
            "generation_latency": gen_result["latency_seconds"],
            "total_latency": total_latency,
            "config": {
                "chunk_strategy": self.chunk_strategy,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "top_k": self.top_k,
                "model_name": self.model_name
            }
        }

if __name__ == "__main__":
    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=50, top_k=2)
    num_chunks = pipeline.ingest_documents()
    print(f"Indexed {num_chunks} chunks.")
    res = pipeline.query("What is the uptime SLA for Enterprise tier?")
    print("Question:", res["question"])
    print("Answer:", res["answer"])
    print("Latency:", res["total_latency"], "s")
