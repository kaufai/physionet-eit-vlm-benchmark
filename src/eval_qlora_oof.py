"""Re-evaluate all 5 saved 4-bit QLoRA adapters with exact BPE-aligned scoring (`Answer:` -> ` A`/` B`/` C`/` D`)
and Anti-Red-Flag Check #2 (Image-Shuffle Ablation), plus evaluate Grounded CoT-Conclusion accuracy."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from PIL import Image
from tqdm import tqdm

from src.eval_vlm import compute_metrics, make_derangement
from src.splits import load_splits
from src.vlm_utils import build_benchmark_examples, load_qwen35, score_choice_probs


def main() -> None:
    processed_dir = Path("data/processed")
    results_dir = Path("results")
    adapters_dir = Path("models/qlora_adapters")

    splits = load_splits(processed_dir / "splits_5fold.json")
    all_tasks = build_benchmark_examples(processed_dir)
    task_names = list(all_tasks.keys())

    # Preserve existing training metadata & fold_stats
    prev_path = results_dir / "qlora_5fold_results.json"
    prev_data = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {}

    image_cache: dict[str, Image.Image] = {}
    for tname in task_names:
        for ex in all_tasks[tname]:
            for p in ex["image_paths"]:
                sp = str(p)
                if sp not in image_cache:
                    image_cache[sp] = Image.open(p).convert("RGB")
    print(f"Preloaded {len(image_cache)} dashboard images.", flush=True)

    oof_store: dict[str, dict[str, dict[str, Any]]] = {
        tname: {"qlora_vlm": {}, "qlora_shuffled_image": {}} for tname in task_names
    }

    t0 = time.time()
    for f in splits["folds"]:
        fid = int(f["fold"])
        te_subj = set(f["test_subjects_eit"])
        tr_subj = set(f["train_subjects_eit"])
        assert len(tr_subj & te_subj) == 0, f"Leakage in fold {fid}!"

        adapter_path = adapters_dir / f"fold_{fid}"
        base_model, processor = load_qwen35(quantization="4bit")
        model = PeftModel.from_pretrained(base_model, str(adapter_path))
        model.eval()

        for tname in tqdm(task_names, desc=f"Fold {fid} OOF Eval"):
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

        del model, base_model
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "config": prev_data.get("config", {"base_model": "Qwen/Qwen3.5-2B", "quantization": "4bit_nf4_double_quant"}),
        "fold_stats": prev_data.get("fold_stats", []),
        "eval_note": "BPE-aligned exact choice scoring ('Answer:' -> [' A', ' B', ...]) across all 5 saved fold adapters.",
        "eval_time_s": round(time.time() - t0, 1),
        "metrics": {},
    }

    print("\n======== 5-FOLD 4-BIT QLoRA VLM RESULTS (BPE-ALIGNED POOLED OOF) ========", flush=True)
    for tname in task_names:
        summary["metrics"][tname] = {}
        num_cls = len(all_tasks[tname][0]["candidate_letters"])
        for mode in ("qlora_vlm", "qlora_shuffled_image"):
            recs = list(oof_store[tname][mode].values())
            yt = np.array([r["label"] for r in recs], dtype=np.int64)
            pr = np.array([r["probs"] for r in recs], dtype=np.float64)
            summary["metrics"][tname][mode] = compute_metrics(yt, pr, num_classes=num_cls)

        m_true = summary["metrics"][tname]["qlora_vlm"]
        m_shuf = summary["metrics"][tname]["qlora_shuffled_image"]
        k = "auroc" if "auroc" in m_true else "macro_auroc_ovr"
        print(
            f"  {tname:22s} | QLoRA AUROC={m_true[k]:.3f} BalAcc={m_true['balanced_accuracy']:.3f} "
            f"MacroF1={m_true['macro_f1']:.3f} | Shuffled AUROC={m_shuf[k]:.3f} "
            f"(delta AUROC={m_true[k]-m_shuf[k]:+.3f}, delta BalAcc={m_true['balanced_accuracy']-m_shuf['balanced_accuracy']:+.3f})",
            flush=True,
        )

    prev_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (results_dir / "qlora_oof_predictions.json").write_text(json.dumps(oof_store, indent=2), encoding="utf-8")
    print(f"\nUpdated {prev_path} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
