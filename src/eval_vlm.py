"""Day 4 Evaluation: Text-Only LLM vs Image-Only VLM vs Zero-Shot VLM vs Shuffled-Image Ablation (Check #2).

Evaluates local Qwen/Qwen3.5-2B (4-bit NF4) on all Task 1 (A/B/C/D) and Task 2 (A/B) samples
using exact calibrated first-token probabilities (`Answer: A/B/C/D`), plus runs Anti-Red-Flag
Check #2 (deterministic image derangement across different subjects/states) to verify whether
the VLM genuinely relies on the 3-panel EIT dashboard images.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from tqdm import tqdm

from src.baseline_classical import PHENOTYPE_CLASSES, bootstrap_ci
from src.vlm_utils import build_benchmark_examples, load_qwen35, score_choice_probs


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    if num_classes == 2:
        p1 = probs[:, 1]
        auroc = float(roc_auc_score(y_true, p1))
        auprc = float(average_precision_score(y_true, p1))
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            "n_samples": int(len(y_true)),
            "auroc": round(auroc, 4),
            "auroc_ci95": list(bootstrap_ci(y_true, p1, roc_auc_score)),
            "auprc": round(auprc, 4),
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "sensitivity": round(float(tp / (tp + fn + 1e-8)), 4),
            "specificity": round(float(tn / (tn + fp + 1e-8)), 4),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }
    else:
        macro_auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        per_cls = f1_score(y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        return {
            "n_samples": int(len(y_true)),
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "macro_auroc_ovr": round(macro_auroc, 4),
            "per_class_f1": {PHENOTYPE_CLASSES[i]: round(float(per_cls[i]), 4) for i in range(num_classes)},
            "confusion_matrix": cm.tolist(),
        }


def make_derangement(n: int, seed: int = 42) -> np.ndarray:
    """Deterministic permutation where perm[i] != i for all i (for Anti-Red-Flag Check #2)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    # Cyclic shift by a random offset + shuffle guaranteeing no fixed points
    perm = rng.permutation(n)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    assert np.all(perm != idx)
    return perm


def evaluate_mode(
    model: Any,
    processor: Any,
    examples: list[dict[str, Any]],
    mode: str,
    image_cache: dict[str, Image.Image],
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one task under one modality mode: text_only | image_only | vlm_zero_shot | vlm_shuffled_image."""
    n = len(examples)
    num_classes = len(examples[0]["candidate_letters"])
    y_true = np.array([ex["label"] for ex in examples], dtype=np.int64)
    probs_all = np.zeros((n, num_classes), dtype=np.float64)
    perm = make_derangement(n, seed=seed) if mode == "vlm_shuffled_image" else None

    pred_rows: list[dict[str, Any]] = []
    t0 = time.time()

    for i, ex in enumerate(tqdm(examples, desc=f"{mode}", leave=False)):
        if mode == "text_only":
            imgs = None
            prompt = ex["prompt_text_only"]
        elif mode == "image_only":
            imgs = [image_cache[str(p)] for p in ex["image_paths"]]
            prompt = ex["prompt_image_only"]
        elif mode == "vlm_zero_shot":
            imgs = [image_cache[str(p)] for p in ex["image_paths"]]
            prompt = ex["prompt_multimodal"]
        elif mode == "vlm_shuffled_image":
            # Anti-Red-Flag Check #2: keep text prompt identical, replace image(s) with another example's image(s)
            shuf_ex = examples[int(perm[i])]
            imgs = [image_cache[str(p)] for p in shuf_ex["image_paths"]]
            prompt = ex["prompt_multimodal"]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        p = score_choice_probs(
            model,
            processor,
            user_text=prompt,
            candidate_letters=ex["candidate_letters"],
            images=imgs,
            assistant_prefix="Answer:",
        )
        probs_all[i] = p
        pred_rows.append(
            {
                "id": ex["id"],
                "subject_id": ex["subject_id"],
                "fold": ex["fold"],
                "label": int(ex["label"]),
                "pred": int(np.argmax(p)),
                "probs": [round(float(x), 5) for x in p],
            }
        )

    elapsed = time.time() - t0
    metrics = compute_metrics(y_true, probs_all, num_classes=num_classes)
    metrics["elapsed_s"] = round(elapsed, 2)
    metrics["ms_per_sample"] = round(1000.0 * elapsed / max(1, n), 1)
    return metrics, pred_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 4: Qwen3.5-2B Text-Only, Zero-Shot VLM, and Image-Shuffle Ablation")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["text_only", "image_only", "vlm_zero_shot", "vlm_shuffled_image"],
    )
    parser.add_argument("--tasks", nargs="+", default=None)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    all_tasks = build_benchmark_examples(args.processed_dir)
    selected_tasks = args.tasks if args.tasks else list(all_tasks.keys())

    # Preload all unique 768x384 PNG dashboards into RAM (~316 images = ~60 MB)
    image_cache: dict[str, Image.Image] = {}
    for tname in selected_tasks:
        for ex in all_tasks[tname]:
            for p in ex["image_paths"]:
                sp = str(p)
                if sp not in image_cache:
                    image_cache[sp] = Image.open(p).convert("RGB")
    print(f"Preloaded {len(image_cache)} dashboard images.", flush=True)

    model, processor = load_qwen35(quantization="4bit")
    model.eval()

    # Warmup 1 pass so timings are steady-state
    warm_ex = all_tasks[selected_tasks[0]][0]
    _ = score_choice_probs(
        model, processor, warm_ex["prompt_multimodal"], warm_ex["candidate_letters"],
        images=[image_cache[str(p)] for p in warm_ex["image_paths"]],
    )
    print("Model warmed up. Starting Day 4 evaluation...", flush=True)

    out_path = args.results_dir / "vlm_zeroshot_ablation.json"
    results: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    )
    all_preds: dict[str, Any] = {}

    for tname in selected_tasks:
        results.setdefault(tname, {})
        all_preds.setdefault(tname, {})
        exs = all_tasks[tname]
        print(f"\n=== {tname} (n={len(exs)}) ===", flush=True)
        for mode in args.modes:
            m, prows = evaluate_mode(model, processor, exs, mode=mode, image_cache=image_cache)
            results[tname][mode] = m
            all_preds[tname][mode] = prows
            auroc_val = m.get("auroc", m.get("macro_auroc_ovr"))
            print(
                f"  {mode:20s} | AUROC={auroc_val:.3f} | BalAcc={m['balanced_accuracy']:.3f} | "
                f"Acc={m['accuracy']:.3f} | MacroF1={m['macro_f1']:.3f} | {m['ms_per_sample']:.0f} ms/ex",
                flush=True,
            )
            # Save incrementally after every mode
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Anti-Red-Flag Check #2 Summary: Image-Shuffle Drop
    print("\n================ ANTI-RED-FLAG CHECK #2: IMAGE-SHUFFLE ABLATION ================", flush=True)
    for tname in selected_tasks:
        if "vlm_zero_shot" in results[tname] and "vlm_shuffled_image" in results[tname]:
            zs = results[tname]["vlm_zero_shot"]
            sh = results[tname]["vlm_shuffled_image"]
            k = "auroc" if "auroc" in zs else "macro_auroc_ovr"
            d_auc = zs[k] - sh[k]
            d_acc = zs["balanced_accuracy"] - sh["balanced_accuracy"]
            print(
                f"  {tname:22s} | VLM={zs[k]:.3f} -> Shuffled={sh[k]:.3f} (delta AUROC={d_auc:+.3f}, delta BalAcc={d_acc:+.3f})",
                flush=True,
            )

    (args.results_dir / "vlm_zeroshot_predictions.json").write_text(
        json.dumps(all_preds), encoding="utf-8"
    )
    print(f"\nSaved Day 4 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
