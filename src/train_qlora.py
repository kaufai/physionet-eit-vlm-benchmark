"""Day 5-6: Strict 5-Fold Subject-Stratified 4-Bit QLoRA Fine-Tuning of Qwen/Qwen3.5-2B.

- Zero subject leakage enforced via assertion in every fold against `splits_5fold.json`.
- Multi-task class-balanced grounded CoT training (`Answer: <L>\nRegional Pattern: ...\nMechanics Alignment: ...\nConclusion: ...`).
- Evaluates every fold's held-out test subjects on ALL 6 benchmark tasks (both true-image AND
  Anti-Red-Flag Check #2 shuffled-image ablation!), pools out-of-fold probabilities across all 5 folds,
  saves fold LoRA adapters to `models/qlora_adapters/fold_{k}`, and captures sample CoT generations.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from tqdm import tqdm

from src.eval_vlm import compute_metrics, make_derangement
from src.splits import load_splits
from src.vlm_utils import (
    QWEN35_LORA_TARGETS,
    build_benchmark_examples,
    build_multimodal_inputs,
    generate_cot,
    load_qwen35,
    score_choice_probs,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sample_balanced_binary(items: list[dict[str, Any]], n_per_class: int, rng: random.Random) -> list[dict[str, Any]]:
    pos = [x for x in items if x["label"] == 1]
    neg = [x for x in items if x["label"] == 0]
    out: list[dict[str, Any]] = []
    for grp in (pos, neg):
        if not grp:
            continue
        if len(grp) >= n_per_class:
            out.extend(rng.sample(grp, n_per_class))
        else:
            # Repeat whole list + remainder to balance without extreme duplication
            reps, rem = divmod(n_per_class, len(grp))
            out.extend(grp * reps + rng.sample(grp, rem))
    return out


def build_fold_train_set(
    all_tasks: dict[str, list[dict[str, Any]]],
    train_subjects: set[int],
    seed: int,
) -> list[dict[str, Any]]:
    """Construct a compact, class-balanced multi-task training set (~320 examples/fold) strictly from `train_subjects`."""
    rng = random.Random(seed)
    train_items: list[dict[str, Any]] = []

    # 1. T1A: balanced 48 ZEEP / 48 High-PEEP from train subjects
    t1a = [x for x in all_tasks["T1A_peep_state"] if x["subject_id"] in train_subjects]
    train_items.extend(_sample_balanced_binary(t1a, 48, rng))

    # 2. T1B: balanced 24 pos / 24 neg from train transition pairs
    t1b = [x for x in all_tasks["T1B_dorsal_increase"] if x["subject_id"] in train_subjects]
    train_items.extend(_sample_balanced_binary(t1b, 24, rng))

    # 3. T1C: balanced 24 pos / 24 neg from train transition pairs
    t1c = [x for x in all_tasks["T1C_sd_rvd_decrease"] if x["subject_id"] in train_subjects]
    train_items.extend(_sample_balanced_binary(t1c, 24, rng))

    # 4. T1D: balanced 24 pos / 24 neg (upsamples minority artifact class so model learns QC!)
    t1d = [x for x in all_tasks["T1D_eit_flow_qc"] if x["subject_id"] in train_subjects]
    train_items.extend(_sample_balanced_binary(t1d, 24, rng))

    # 5. T2A: balanced 20 Healthy / 20 Risk
    t2a = [x for x in all_tasks["T2A_binary_screening"] if x["subject_id"] in train_subjects]
    train_items.extend(_sample_balanced_binary(t2a, 20, rng))

    # 6. T2B: all train subjects (~16 per class, already balanced)
    t2b = [x for x in all_tasks["T2B_4class_phenotype"] if x["subject_id"] in train_subjects]
    train_items.extend(t2b)

    # Final leak check
    for item in train_items:
        assert item["subject_id"] in train_subjects
    rng.shuffle(train_items)
    return train_items


def prepare_sft_tensors(
    processor: Any,
    ex: dict[str, Any],
    image_cache: dict[str, Image.Image],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int, int]:
    """Build prompt + CoT target tensors; returns (batch, target_labels, prompt_len, ans_rel_idx)."""
    imgs = [image_cache[str(p)] for p in ex["image_paths"]]
    prompt_inputs = build_multimodal_inputs(processor, user_text=ex["prompt_multimodal"], images=imgs)
    prompt_len = int(prompt_inputs["input_ids"].shape[1])

    # Split target into "Answer:" + " <L>" + rest so we know exact relative index of answer letter token
    prefix_ids = processor.tokenizer.encode("Answer:", add_special_tokens=False)
    ans_rel_idx = len(prefix_ids)

    target_text = ex["cot_target"] + processor.tokenizer.eos_token
    target_ids = processor.tokenizer.encode(target_text, add_special_tokens=False)
    target_tensor = torch.tensor([target_ids], dtype=torch.long)

    full_input_ids = torch.cat([prompt_inputs["input_ids"], target_tensor], dim=1)
    full_attn = torch.ones_like(full_input_ids)

    batch = dict(prompt_inputs)
    batch["input_ids"] = full_input_ids
    batch["attention_mask"] = full_attn
    if "mm_token_type_ids" in batch:
        mm_pad = torch.zeros_like(target_tensor, dtype=batch["mm_token_type_ids"].dtype)
        batch["mm_token_type_ids"] = torch.cat([batch["mm_token_type_ids"], mm_pad], dim=1)
    return batch, target_tensor, prompt_len, ans_rel_idx


def train_one_fold(
    fold_idx: int,
    train_items: list[dict[str, Any]],
    image_cache: dict[str, Image.Image],
    adapter_out_dir: Path,
    epochs: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    lora_r: int = 16,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load fresh 4-bit base model, train LoRA adapter on fold train items, return (peft_model, processor, stats)."""
    set_seed(42 + fold_idx)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    base_model, processor = load_qwen35(quantization="4bit")
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=QWEN35_LORA_TARGETS,
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"[Fold {fold_idx}] Trainable LoRA params: {trainable/1e6:.2f}M / {total/1e6:.1f}M "
        f"({100.0*trainable/total:.2f}%) | n_train={len(train_items)} | epochs={epochs}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, math.ceil((len(train_items) * epochs) / grad_accum))
    warmup_steps = max(4, int(0.10 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    losses: list[float] = []
    opt_step = 0
    micro_step = 0

    for ep in range(epochs):
        rng = random.Random(1000 + fold_idx * 10 + ep)
        order = list(train_items)
        rng.shuffle(order)
        ep_losses = []
        pbar = tqdm(order, desc=f"Fold {fold_idx} Ep {ep+1}/{epochs}", leave=False)
        for ex in pbar:
            batch, target_labels, prompt_len, ans_rel_idx = prepare_sft_tensors(processor, ex, image_cache)
            batch = {k: v.to(model.device) for k, v in batch.items()}
            target_labels = target_labels.to(model.device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Compute lm_head ONLY on the ~70 target positions (avoids 248k-vocab matmul on ~650 prompt tokens!)
                base_out = model.base_model.model.model(**batch, use_cache=False)
                target_hidden = base_out.last_hidden_state[:, prompt_len - 1 : -1, :]
                target_logits = model.base_model.model.lm_head(target_hidden).float()
                loss_per_tok = torch.nn.functional.cross_entropy(
                    target_logits.reshape(-1, target_logits.size(-1)),
                    target_labels.reshape(-1),
                    reduction="none",
                )
                weights = torch.ones_like(loss_per_tok)
                if 0 <= ans_rel_idx < weights.numel():
                    weights[ans_rel_idx] = 8.0
                weighted_loss = (loss_per_tok * weights).sum() / weights.sum().clamp(min=1.0)
                loss = weighted_loss / grad_accum

            loss.backward()
            raw_loss = float(weighted_loss.detach().item())
            losses.append(raw_loss)
            ep_losses.append(raw_loss)
            micro_step += 1

            if micro_step % grad_accum == 0 or micro_step == len(order) * (ep + 1):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                pbar.set_postfix(loss=f"{np.mean(ep_losses[-16:]):.3f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        print(f"  [Fold {fold_idx}] Epoch {ep+1}/{epochs} mean_loss={np.mean(ep_losses):.4f}", flush=True)

    train_time_s = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out_dir))
    model.eval()
    model.config.use_cache = True

    stats = {
        "fold": fold_idx,
        "n_train_examples": len(train_items),
        "epochs": epochs,
        "opt_steps": opt_step,
        "final_loss_mean": round(float(np.mean(losses[-32:])), 4),
        "train_time_s": round(train_time_s, 1),
        "train_peak_vram_gb": round(peak_vram_gb, 3),
        "trainable_params": trainable,
    }
    print(
        f"  [Fold {fold_idx}] Saved adapter -> {adapter_out_dir} | "
        f"time={train_time_s:.1f}s | peak_VRAM={peak_vram_gb:.2f} GB | final_loss={stats['final_loss_mean']:.4f}",
        flush=True,
    )
    return model, processor, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 5-6: 5-Fold Subject-Stratified 4-bit QLoRA VLM")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--adapters-dir", type=Path, default=Path("models/qlora_adapters"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Optional subset of folds (default: 0..4)")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.processed_dir / "splits_5fold.json")
    all_tasks = build_benchmark_examples(args.processed_dir)
    task_names = list(all_tasks.keys())

    # Preload all unique dashboard PNGs
    image_cache: dict[str, Image.Image] = {}
    for tname in task_names:
        for ex in all_tasks[tname]:
            for p in ex["image_paths"]:
                sp = str(p)
                if sp not in image_cache:
                    image_cache[sp] = Image.open(p).convert("RGB")
    print(f"Preloaded {len(image_cache)} dashboard images.", flush=True)

    # Storage for pooled out-of-fold predictions across all 5 folds
    oof_store: dict[str, dict[str, dict[str, Any]]] = {
        tname: {"qlora_vlm": {}, "qlora_shuffled_image": {}} for tname in task_names
    }
    fold_stats: list[dict[str, Any]] = []
    sample_cots: list[dict[str, Any]] = []

    target_folds = args.folds if args.folds is not None else [0, 1, 2, 3, 4]
    total_t0 = time.time()

    for f in splits["folds"]:
        fid = int(f["fold"])
        if fid not in target_folds:
            continue

        tr_subj = set(f["train_subjects_eit"])
        te_subj = set(f["test_subjects_eit"])
        # Anti-Red-Flag Check #3 right before training starts
        assert len(tr_subj & te_subj) == 0, f"LEAKAGE DETECTED IN FOLD {fid}!"

        train_items = build_fold_train_set(all_tasks, tr_subj, seed=42 + fid)
        model, processor, stats = train_one_fold(
            fold_idx=fid,
            train_items=train_items,
            image_cache=image_cache,
            adapter_out_dir=args.adapters_dir / f"fold_{fid}",
            epochs=args.epochs,
            grad_accum=args.grad_accum,
            lr=args.lr,
            lora_r=args.lora_r,
        )
        fold_stats.append(stats)

        # Evaluate on strictly held-out test subjects for every task (True image + Shuffled image Check #2!)
        for tname in task_names:
            test_exs = [x for x in all_tasks[tname] if x["subject_id"] in te_subj]
            perm = make_derangement(len(test_exs), seed=100 + fid)
            for idx_i, ex in enumerate(test_exs):
                imgs = [image_cache[str(p)] for p in ex["image_paths"]]
                p_true = score_choice_probs(
                    model, processor, ex["prompt_multimodal"], ex["candidate_letters"],
                    images=imgs, assistant_prefix="Answer:",
                )
                oof_store[tname]["qlora_vlm"][ex["id"]] = {
                    "id": ex["id"],
                    "subject_id": ex["subject_id"],
                    "fold": fid,
                    "label": int(ex["label"]),
                    "pred": int(np.argmax(p_true)),
                    "probs": [float(v) for v in p_true],
                }

                # Anti-Red-Flag Check #2 on fine-tuned QLoRA VLM
                shuf_ex = test_exs[int(perm[idx_i])]
                shuf_imgs = [image_cache[str(p)] for p in shuf_ex["image_paths"]]
                p_shuf = score_choice_probs(
                    model, processor, ex["prompt_multimodal"], ex["candidate_letters"],
                    images=shuf_imgs, assistant_prefix="Answer:",
                )
                oof_store[tname]["qlora_shuffled_image"][ex["id"]] = {
                    "id": ex["id"],
                    "subject_id": ex["subject_id"],
                    "fold": fid,
                    "label": int(ex["label"]),
                    "pred": int(np.argmax(p_shuf)),
                    "probs": [float(v) for v in p_shuf],
                }

            # Generate 2 grounded CoT examples per fold for qualitative inspection
            if tname in ("T1A_peep_state", "T1B_dorsal_increase", "T1D_eit_flow_qc", "T2A_binary_screening"):
                ex0 = test_exs[0]
                gen = generate_cot(
                    model, processor, ex0["prompt_multimodal"],
                    images=[image_cache[str(p)] for p in ex0["image_paths"]],
                    max_new_tokens=96,
                )
                sample_cots.append(
                    {
                        "fold": fid,
                        "task": tname,
                        "id": ex0["id"],
                        "subject_id": ex0["subject_id"],
                        "ground_truth_letter": ex0["answer_letter"],
                        "ground_truth_cot": ex0["cot_target"],
                        "generated_cot": gen,
                    }
                )

        # Free GPU cleanly before next fold
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # Checkpoint partial OOF predictions after each fold
        (args.results_dir / "qlora_oof_predictions.json").write_text(
            json.dumps(oof_store, indent=2), encoding="utf-8"
        )

    # Compute pooled 5-fold OOF metrics
    summary: dict[str, Any] = {
        "config": {
            "base_model": "Qwen/Qwen3.5-2B",
            "quantization": "4bit_nf4_double_quant",
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_r * 2,
            "target_modules": QWEN35_LORA_TARGETS,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "total_wall_time_s": round(time.time() - total_t0, 1),
        },
        "fold_stats": fold_stats,
        "metrics": {},
    }

    print("\n================ 5-FOLD 4-BIT QLoRA VLM RESULTS (POOLED OOF) ================", flush=True)
    for tname in task_names:
        summary["metrics"][tname] = {}
        num_cls = len(all_tasks[tname][0]["candidate_letters"])
        for mode in ("qlora_vlm", "qlora_shuffled_image"):
            recs = list(oof_store[tname][mode].values())
            if not recs:
                continue
            yt = np.array([r["label"] for r in recs], dtype=np.int64)
            pr = np.array([r["probs"] for r in recs], dtype=np.float64)
            m = compute_metrics(yt, pr, num_classes=num_cls)
            summary["metrics"][tname][mode] = m

        m_true = summary["metrics"][tname].get("qlora_vlm")
        m_shuf = summary["metrics"][tname].get("qlora_shuffled_image")
        if m_true and m_shuf:
            k = "auroc" if "auroc" in m_true else "macro_auroc_ovr"
            print(
                f"  {tname:22s} | QLoRA AUROC={m_true[k]:.3f} BalAcc={m_true['balanced_accuracy']:.3f} "
                f"MacroF1={m_true['macro_f1']:.3f} | Shuffled AUROC={m_shuf[k]:.3f} "
                f"(delta={m_true[k]-m_shuf[k]:+.3f})",
                flush=True,
            )

    (args.results_dir / "qlora_5fold_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.results_dir / "qlora_sample_cots.json").write_text(
        json.dumps(sample_cots, indent=2), encoding="utf-8"
    )
    print(f"\nSaved 5-fold QLoRA results to {args.results_dir / 'qlora_5fold_results.json'}", flush=True)


if __name__ == "__main__":
    main()
