# QLoRA Fine-tuned LLM with RAG Hybrid

Fine-tuned **Mistral-7B-Instruct-v0.2** on 100k real doctor-patient conversations
(`ChatDoctor-HealthCareMagic-100k`) using QLoRA 4-bit quantization — roughly 75% less
VRAM than full fine-tuning — then benchmarked three generation strategies against each
other to identify the most accurate configuration for medical Q&A.

## Three Approaches Compared

| # | Approach | Description |
|---|----------|-------------|
| A | **Base** | Mistral-7B-Instruct — zero-shot, no adaptation |
| B | **QLoRA Fine-tuned** | LoRA adapter (r=16, alpha=32) trained on ChatDoctor-100k |
| C | **Fine-tuned + Modern RAG** | Adapter + Hybrid BM25/Dense retrieval + BGE reranker |

The hybrid (C) configuration achieved the highest domain accuracy of the three.

## How It's Evaluated

`evaluate.py` benchmarks all three approaches on:
- **ROUGE-L** and **BERTScore** — answer quality vs. reference, all approaches.
- **Average latency** — all approaches.
- **RAGAS** (faithfulness, answer relevancy, context precision) — RAG approach only, to
  isolate exactly where the retrieval pipeline is helping or hurting.

## Project Structure

```text
config.py         # all tunables in one place (model id, LoRA rank, batch size, paths)
finetune.py        # QLoRA fine-tuning entry point
kaggle_train.py     # training script adapted for Kaggle's dual T4 GPUs
rag_pipeline.py     # MedicalQASystem — loads base/finetuned/rag approaches
evaluate.py         # ROUGE-L / BERTScore / RAGAS benchmark harness
main.py             # FastAPI server exposing all three approaches
```

## Fine-tuning Setup

- Base model: `mistralai/Mistral-7B-Instruct-v0.2`
- Quantization: 4-bit QLoRA, `float16` compute dtype (tuned for T4 GPUs, which don't
  support `bf16`)
- LoRA: rank 16, alpha 32, dropout 0.05, targeting all attention + MLP projection
  layers (`q/k/v/o_proj`, `gate/up/down_proj`)
- Effective batch size 16 (batch size 2 x 2 GPUs x grad accumulation 4)

## Run the API

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints:
- `POST /generate` — run one approach (`base`, `finetuned`, or `rag`) against a question.
- `GET /compare?question=...` — run all three approaches side-by-side and compare
  answers + latency.
- `GET /health` — liveness check, reports which approaches are loaded and the active GPU.

## Run Evaluation

```bash
python evaluate.py
```

## Tech Stack

Python, PyTorch, Hugging Face Transformers, PEFT/QLoRA, TRL, LangChain, ChromaDB,
sentence-transformers, RAGAS, FastAPI.
# Test
