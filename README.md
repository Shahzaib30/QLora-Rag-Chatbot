# QLoRA Fine-tuned LLM with RAG Hybrid

Fine-tuned **Mistral-7B-Instruct-v0.2** on 100k real doctor-patient conversations
using QLoRA (4-bit quantization, ~75% less VRAM than full fine-tuning), then
benchmarked three generation strategies to identify the most accurate configuration.

---

## Three Approaches Compared

| # | Approach | Description |
|---|----------|-------------|
| A | **Base** | Mistral-7B-Instruct — zero-shot, no adaptation |
| B | **QLoRA Fine-tuned** | LoRA adapter (r=16) trained on ChatDoctor-100k |
| C | **Fine-tuned + Modern RAG** | Adapter + Hybrid BM25/Dense retrieval + BGE reranker |

---

## Results

| Approach | ROUGE-L | BERTScore F1 | Avg Latency |
|----------|---------|--------------|-------------|
| Base | — | — | — |
| Fine-tuned | — | — | — |
| Fine-tuned + RAG | — | — | — |

RAGAS (RAG approach):

| Metric | Score | What it measures |
|--------|-------|-----------------|
| Faithfulness | — | Answer grounded in retrieved docs? |
| Answer Relevancy | — | Answer addresses the question? |
| Context Precision | — | Retrieved chunks actually relevant? |

*Fill in after running evaluate.py*

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Base model | mistralai/Mistral-7B-Instruct-v0.2 |
| Fine-tuning | QLoRA · PEFT (r=16) · bitsandbytes NF4 · TRL SFTTrainer |
| Dataset | lavita/ChatDoctor-HealthCareMagic-100k |
| Dense retrieval | ChromaDB · sentence-transformers/all-MiniLM-L6-v2 |
| Sparse retrieval | BM25 (rank-bm25) |
| Hybrid merge | LangChain EnsembleRetriever (Reciprocal Rank Fusion) |
| Reranking | BAAI/bge-reranker-base (cross-encoder) |
| RAG evaluation | RAGAS (faithfulness · answer relevancy · context precision) |
| Standard eval | ROUGE-L · BERTScore |
| API | FastAPI · Uvicorn |

---

## Why Modern RAG (not naive)?

**Naive RAG** — embed question → cosine similarity → top 3 chunks. Fails because:
- Dense search misses exact medical terms ("metformin", "HbA1c")
- Cosine similarity scores each chunk independently — no understanding of relevance

**This project uses:**
- **Hybrid search** — BM25 catches exact terms, dense catches semantic meaning
- **Reranker** — BGE cross-encoder reads (question + chunk) together, not separately
- **RAGAS** — measures retriever and generator independently, not just final score

---

## Project Structure

```
qlora-rag-chatbot/
├── src/
│   ├── config.py          # All hyperparameters — change here only
│   ├── finetune.py        # QLoRA training
│   ├── rag_pipeline.py    # Modern RAG + MedicalQASystem class
│   └── evaluate.py        # Three-way benchmark + RAGAS
├── api/
│   └── main.py            # FastAPI server
├── notebooks/
│   └── kaggle_train.py    # Self-contained Kaggle notebook
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Fine-tune (run on GPU)
python src/finetune.py

# 2. Evaluate
python src/evaluate.py

# 3. Serve API
uvicorn api.main:app --reload
```

### API example

```bash
# Single approach
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"question": "I have chest pain and shortness of breath.", "approach": "rag"}'

# All three side-by-side
curl "http://localhost:8000/compare?question=I+have+a+fever+and+cough"
```

---

## LoRA Config

```
r=16, alpha=32
target: q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
trainable params: ~0.2% of 7B total
```

## Training Setup
- GPU: Kaggle T4 x2 (32GB total)
- Quantization: 4-bit NF4 (fp16 compute)
- Effective batch: 16 (2 per device × 2 GPUs × 4 grad accumulation)
- Sequence length: 1024
- Epochs: 1 (~3h on T4 x2)
