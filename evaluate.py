"""
evaluate.py — Benchmarks all three approaches.

Metrics:
  All three  → ROUGE-L, BERTScore, average latency
  RAG only   → RAGAS (faithfulness, answer relevancy, context precision)

RAGAS tells you WHERE the RAG pipeline is failing:
  - Faithfulness:       Is the answer actually grounded in retrieved docs?
  - Answer Relevancy:   Does the answer address what was asked?
  - Context Precision:  Are retrieved chunks relevant (not noise)?

Run:
    python src/evaluate.py
"""

import os
import gc
import sys
import json
import time
import torch
import pandas as pd
from datasets import load_from_disk, Dataset

from rouge_score import rouge_scorer as rouge_lib
from bert_score import score as bert_score_fn

# RAGAS
from ragas import evaluate as ragas_evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

sys.path.append(os.path.dirname(__file__))
from config import TEST_SET_PATH, RESULTS_PATH, EVAL_SAMPLES
from rag_pipeline import MedicalQASystem


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def parse_sample(sample: dict) -> tuple[str, str]:
    """Pull question + reference answer out of a formatted sample."""
    text = sample.get("text", "")
    try:
        # Text format: "<s>[INST] ...Patient: {q} [/INST] {a} </s>"
        question  = text.split("[/INST]")[0].split("Patient:")[-1].strip()
        reference = text.split("[/INST]")[1].replace("</s>", "").strip()
        return question, reference
    except Exception:
        return sample.get("input", ""), sample.get("output", "")


# ─────────────────────────────────────────────────────────────────────────────
# Core evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_approach(system: MedicalQASystem, samples: list) -> dict:
    """
    Runs the system on EVAL_SAMPLES questions.
    Returns ROUGE-L, BERTScore F1, average latency.
    Also returns raw predictions/references/contexts for RAGAS.
    """
    scorer = rouge_lib.RougeScorer(["rougeL"], use_stemmer=True)

    predictions, references, all_contexts, latencies = [], [], [], []

    for i, sample in enumerate(samples[:EVAL_SAMPLES]):
        question, reference = parse_sample(sample)
        if not question or not reference:
            continue

        t0 = time.time()
        result = system.answer(question)
        latencies.append(time.time() - t0)

        # answer() returns (text, contexts) for RAG, (text, []) for others
        if isinstance(result, tuple):
            pred, contexts = result
        else:
            pred, contexts = result, []

        predictions.append(pred)
        references.append(reference)
        all_contexts.append(contexts if contexts else [""])

        if (i + 1) % 10 == 0:
            print(f"    [{i+1}/{EVAL_SAMPLES}] latency: {latencies[-1]:.1f}s")

    # ROUGE-L
    rouge_scores = [
        scorer.score(ref, pred)["rougeL"].fmeasure
        for ref, pred in zip(references, predictions)
    ]

    # BERTScore
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, bert_f1 = bert_score_fn(
        predictions, references,
        lang="en", device=device, verbose=False,
    )

    return {
        "rouge_l":       round(sum(rouge_scores) / len(rouge_scores), 4),
        "bert_f1":       round(bert_f1.mean().item(), 4),
        "avg_latency_s": round(sum(latencies) / len(latencies), 2),
        "n_evaluated":   len(predictions),
        # Keep raw data for RAGAS
        "_questions":    [parse_sample(s)[0] for s in samples[:EVAL_SAMPLES]],
        "_predictions":  predictions,
        "_references":   references,
        "_contexts":     all_contexts,
    }


def run_ragas(eval_data: dict) -> dict:
    """
    Run RAGAS metrics on the RAG approach only.
    Needs: questions, generated answers, retrieved contexts, ground truth.
    """
    print("\n  Running RAGAS evaluation …")

    ragas_dataset = Dataset.from_dict({
        "question":   eval_data["_questions"],
        "answer":     eval_data["_predictions"],
        "contexts":   eval_data["_contexts"],
        "ground_truth": eval_data["_references"],
    })

    result = ragas_evaluate(
        ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )

    return {
        "faithfulness":      round(result["faithfulness"], 4),
        "answer_relevancy":  round(result["answer_relevancy"], 4),
        "context_precision": round(result["context_precision"], 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(TEST_SET_PATH):
        raise FileNotFoundError(
            f"Test set not at {TEST_SET_PATH}. Run finetune.py first."
        )

    samples = list(load_from_disk(TEST_SET_PATH))
    print(f"Test set: {len(samples):,} samples. Evaluating {EVAL_SAMPLES}.\n")

    results      = {}
    ragas_scores = {}

    for approach in ["base", "finetuned", "rag"]:
        print(f"\n{'='*50}")
        print(f"  APPROACH: {approach.upper()}")
        print(f"{'='*50}")

        system          = MedicalQASystem(approach=approach)
        results[approach] = evaluate_approach(system, samples)

        # Run RAGAS only for RAG approach (needs contexts)
        if approach == "rag":
            ragas_scores = run_ragas(results[approach])
            print(f"  RAGAS → {ragas_scores}")

        # Print summary (hide raw data keys starting with _)
        summary = {k: v for k, v in results[approach].items() if not k.startswith("_")}
        print(f"  Result → {summary}")

        del system
        free_gpu()

    # ── Save results ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)

    # Clean results (remove raw data before saving)
    clean = {
        approach: {k: v for k, v in metrics.items() if not k.startswith("_")}
        for approach, metrics in results.items()
    }

    df = pd.DataFrame(clean).T
    df.index.name = "approach"
    df.to_csv(RESULTS_PATH)

    output = {"comparison": clean, "ragas": ragas_scores}
    with open(RESULTS_PATH.replace(".csv", ".json"), "w") as f:
        json.dump(output, f, indent=2)

    # ── Print final table ─────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  FINAL COMPARISON")
    print("=" * 50)
    print(df.to_string())

    if ragas_scores:
        print("\n  RAGAS (RAG approach only):")
        for k, v in ragas_scores.items():
            print(f"    {k}: {v}")

    print(f"\n  Best ROUGE-L  → {df['rouge_l'].idxmax()}")
    print(f"  Best BERTScore → {df['bert_f1'].idxmax()}")
    print(f"\n✓ Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
