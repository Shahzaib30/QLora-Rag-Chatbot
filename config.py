"""
config.py — single place to change anything.
Updated for Kaggle T4 x2 (32GB VRAM total).
"""
import os
import torch

# ── Environment ───────────────────────────────────────────────────────────────
IS_KAGGLE = os.path.exists("/kaggle/working")
BASE_DIR  = "/kaggle/working" if IS_KAGGLE else os.path.dirname(os.path.dirname(__file__))

# ── Model ─────────────────────────────────────────────────────────────────────
BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH  = os.path.join(BASE_DIR, "outputs", "mistral-chatdoctor-qlora")

# ── Dataset ───────────────────────────────────────────────────────────────────
DATASET_ID    = "lavita/ChatDoctor-HealthCareMagic-100k"
TEST_SET_PATH = os.path.join(BASE_DIR, "data", "test_set")

# ── Fine-tuning (T4 x2 settings) ─────────────────────────────────────────────
MAX_SEQ_LEN  = 1024   # T4 x2 can handle this comfortably
TRAIN_EPOCHS = 1      # ~3h on T4 x2 for 100k samples. Set to 2 if quota allows.
BATCH_SIZE   = 2      # Per device. 2 GPUs = 4 total. With grad_accum=4: effective=16
GRAD_ACCUM   = 4
LEARNING_RATE = 2e-4
WARMUP_RATIO  = 0.03

# ── LoRA (r=16 because we have more VRAM) ────────────────────────────────────
LORA_R       = 16
LORA_ALPHA   = 32     # Always 2x r
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ── QLoRA (4-bit) ─────────────────────────────────────────────────────────────
# T4 supports fp16 only — NOT bf16
COMPUTE_DTYPE = torch.float16

# ── Modern RAG ────────────────────────────────────────────────────────────────
EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "BAAI/bge-reranker-base"
CHROMA_DIR     = os.path.join(BASE_DIR, "data", "chroma_db")
KB_SIZE        = 5000   # Docs indexed in vector store
RETRIEVAL_K    = 6      # Retrieve 6, reranker picks best 3
RERANK_TOP_N   = 3

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_SAMPLES = 50
RESULTS_PATH = os.path.join(BASE_DIR, "outputs", "comparison_results.csv")
