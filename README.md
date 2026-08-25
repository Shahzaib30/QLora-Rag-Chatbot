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

### In progress ...
