"""Vision-Only 2D-CNN Baselines (Small 2D-CNN & ResNet-18) on raw 32x32 TV + RVD numerical arrays.

Runs on the exact same 5-fold subject-stratified CV splits (`splits_5fold.json`) with ZERO text,
ZERO PQ numbers, and ZERO demographics — isolating pure spatial EIT vision performance on:
  - Task 1A: ZEEP vs PEEP_HIGH from a single state's 32x32 [TV, RVD, Mask] (3ch)
  - Task 1B: Dorsal ventilation increase from State A + State B + Diff [9ch, 32x32]
  - Task 1C: SD_RVD reduction from State A + State B + Diff [9ch, 32x32]
  - Task 1D: EIT-Flow consistency QC from single state's 32x32 [TV, RVD, Mask] (3ch)
  - Task 2A: Binary Respiratory Risk Screening from all 4 PEEP states stacked [12ch, 32x32]
  - Task 2B: 4-Class Phenotype Breakdown from all 4 PEEP states stacked [12ch, 32x32]
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18

from src.baseline_classical import PHENOTYPE_CLASSES, bootstrap_ci
from src.features import PEEP_STATES
from src.splits import load_splits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _state_to_3ch(npz_data: Any, state: str) -> np.ndarray:
    """Convert one PEEP state's 32x32 maps to float32 (3, 32, 32): [tv_norm, rvd_norm, mask]."""
    tv = np.nan_to_num(npz_data[f"{state}_tv_norm"].astype(np.float32), nan=0.0)
    rvd_raw = npz_data[f"{state}_rvd_map"].astype(np.float32)
    mask = npz_data[f"{state}_lung_mask"].astype(np.float32)
    rvd_norm = np.where(np.isfinite(rvd_raw), np.clip((rvd_raw - 10.0) / 60.0, 0.0, 1.0), 0.0).astype(np.float32)
    return np.stack([tv, rvd_norm, mask], axis=0)


def load_all_eit_tensors(npz_dir: Path, subject_ids: list[int]) -> dict[tuple[int, str], np.ndarray]:
    tensors: dict[tuple[int, str], np.ndarray] = {}
    for sid in subject_ids:
        with np.load(npz_dir / f"S{sid:02d}.npz") as z:
            for st in PEEP_STATES:
                tensors[(sid, st)] = _state_to_3ch(z, st)
    return tensors


class SmallEIT2DCNN(nn.Module):
    """Compact regularized 2D-CNN (~48K params) tailored for 32x32 EIT maps under small-N CV."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 4, 32),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_resnet18_eit(in_channels: int, num_classes: int) -> nn.Module:
    """ResNet-18 adapted for 32x32 C-channel EIT arrays (3x3 stride-1 stem, no initial maxpool)."""
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Sequential(nn.Dropout(0.35), nn.Linear(model.fc.in_features, num_classes))
    return model


def _augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Anatomically valid EIT augmentation: horizontal flip (L<->R) + mild sensor noise.
    NEVER flips vertically because Ventral vs Dorsal gravity orientation is physiologically directional.
    """
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-1])
    noise = torch.randn_like(x) * 0.02
    return x + noise


def train_eval_cnn_cv(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    folds: list[dict[str, Any]],
    num_classes: int,
    arch: str = "small_cnn",
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run strict 5-fold subject-level CV for a 2D-CNN on 32x32 EIT tensors."""
    n = len(y)
    in_ch = X.shape[1]
    oof_probs = np.full((n, num_classes), np.nan, dtype=np.float64)
    oof_preds = np.full(n, -1, dtype=np.int64)

    for f in folds:
        fid = int(f["fold"])
        set_seed(100 + fid)
        tr_subj = set(f["train_subjects_eit"])
        te_subj = set(f["test_subjects_eit"])
        assert len(tr_subj & te_subj) == 0, f"Leakage in fold {fid}!"

        tr_mask = np.isin(subject_ids, list(tr_subj))
        te_mask = np.isin(subject_ids, list(te_subj))

        X_tr = torch.from_numpy(X[tr_mask])
        y_tr = torch.from_numpy(y[tr_mask]).long()
        X_te = torch.from_numpy(X[te_mask]).to(device)

        # In-fold channel standardization (fit ONLY on X_tr!)
        ch_mean = X_tr.mean(dim=(0, 2, 3), keepdim=True)
        ch_std = X_tr.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-5)
        X_tr_norm = (X_tr - ch_mean) / ch_std
        X_te_norm = (X_te - ch_mean.to(device)) / ch_std.to(device)

        # Class-balanced weights from training fold only
        counts = np.bincount(y[tr_mask], minlength=num_classes).astype(np.float32)
        weights = len(y[tr_mask]) / (num_classes * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))

        if arch == "small_cnn":
            model = SmallEIT2DCNN(in_ch, num_classes).to(device)
        elif arch == "resnet18":
            model = build_resnet18_eit(in_ch, num_classes).to(device)
        else:
            raise ValueError(f"Unknown arch: {arch}")

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        ds = TensorDataset(X_tr_norm, y_tr)
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb = _augment_batch(xb.to(device))
                yb = yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            logits_te = model(X_te_norm)
            probs_te = torch.softmax(logits_te, dim=-1).cpu().numpy()

        oof_probs[te_mask] = probs_te
        oof_preds[te_mask] = np.argmax(probs_te, axis=1)

    valid = oof_preds >= 0
    yt = y[valid]
    yp = oof_preds[valid]
    ys = oof_probs[valid]

    if num_classes == 2:
        p1 = ys[:, 1]
        auroc = float(roc_auc_score(yt, p1))
        auprc = float(average_precision_score(yt, p1))
        acc = float(accuracy_score(yt, yp))
        bal_acc = float(balanced_accuracy_score(yt, yp))
        macro_f1 = float(f1_score(yt, yp, average="macro"))
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        metrics = {
            "n_samples": int(valid.sum()),
            "input_shape": list(X.shape[1:]),
            "auroc": round(auroc, 4),
            "auroc_ci95": list(bootstrap_ci(yt, p1, roc_auc_score)),
            "auprc": round(auprc, 4),
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "balanced_accuracy_ci95": list(bootstrap_ci(yt, yp, balanced_accuracy_score)),
            "macro_f1": round(macro_f1, 4),
            "sensitivity": round(float(tp / (tp + fn + 1e-8)), 4),
            "specificity": round(float(tn / (tn + fp + 1e-8)), 4),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }
    else:
        acc = float(accuracy_score(yt, yp))
        bal_acc = float(balanced_accuracy_score(yt, yp))
        macro_f1 = float(f1_score(yt, yp, average="macro"))
        per_class_f1 = f1_score(yt, yp, average=None, labels=list(range(num_classes)))
        macro_auroc = float(roc_auc_score(yt, ys, multi_class="ovr", average="macro"))
        cm = confusion_matrix(yt, yp, labels=list(range(num_classes)))
        metrics = {
            "n_samples": int(valid.sum()),
            "input_shape": list(X.shape[1:]),
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "macro_auroc_ovr": round(macro_auroc, 4),
            "per_class_f1": {PHENOTYPE_CLASSES[i]: round(float(per_class_f1[i]), 4) for i in range(num_classes)},
            "confusion_matrix": cm.tolist(),
        }
    return metrics, oof_probs, oof_preds


def run_cnn_baselines(
    processed_dir: Path = Path("data/processed"),
    results_dir: Path = Path("results"),
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Vision-Only 2D-CNN baselines on device: {device}", flush=True)

    splits = load_splits(processed_dir / "splits_5fold.json")
    folds = splits["folds"]

    subj_df = pd.read_csv(processed_dir / "task2_subjects.csv")
    tab1_df = pd.read_csv(processed_dir / "task1_tabular.csv")
    subject_ids = subj_df["subject_id"].astype(int).tolist()
    tensors = load_all_eit_tensors(processed_dir / "npz", subject_ids)

    all_results: dict[str, Any] = {"device": str(device), "task1": {}, "task2_binary": {}, "task2_4class": {}}
    oof_export = subj_df[["subject_id", "subject_code", "fold", "phenotype_4class", "phenotype_binary"]].copy()

    # ------------------------------------------------------------------
    # Task 1A: ZEEP vs PEEP_HIGH (single-state 3ch 32x32)
    # ------------------------------------------------------------------
    sub_1a = tab1_df[tab1_df["subtask"] == "T1A_peep_state"].reset_index(drop=True)
    X_1a = np.stack([tensors[(int(r["subject_id"]), r["state_a"])] for _, r in sub_1a.iterrows()], axis=0)
    y_1a = sub_1a["label"].to_numpy(dtype=np.int64)
    s_1a = sub_1a["subject_id"].to_numpy(dtype=np.int64)

    all_results["task1"]["T1A_peep_state"] = {}
    for arch in ("small_cnn", "resnet18"):
        m, _, _ = train_eval_cnn_cv(X_1a, y_1a, s_1a, folds, num_classes=2, arch=arch, epochs=45, device=device)
        all_results["task1"]["T1A_peep_state"][arch] = m

    # ------------------------------------------------------------------
    # Task 1B (Dorsal increase) & Task 1C (SD_RVD decrease) — paired [A, B, B-A] (9ch 32x32)
    # ------------------------------------------------------------------
    for subtask in ("T1B_dorsal_increase", "T1C_sd_rvd_decrease"):
        sub = tab1_df[tab1_df["subtask"] == subtask].reset_index(drop=True)
        X_pair = np.stack(
            [
                np.concatenate(
                    [
                        tensors[(int(r["subject_id"]), r["state_a"])],
                        tensors[(int(r["subject_id"]), r["state_b"])],
                        tensors[(int(r["subject_id"]), r["state_b"])] - tensors[(int(r["subject_id"]), r["state_a"])],
                    ],
                    axis=0,
                )
                for _, r in sub.iterrows()
            ],
            axis=0,
        )
        y_pair = sub["label"].to_numpy(dtype=np.int64)
        s_pair = sub["subject_id"].to_numpy(dtype=np.int64)

        all_results["task1"][subtask] = {}
        for arch in ("small_cnn", "resnet18"):
            m, _, _ = train_eval_cnn_cv(X_pair, y_pair, s_pair, folds, num_classes=2, arch=arch, epochs=45, device=device)
            all_results["task1"][subtask][arch] = m

    # ------------------------------------------------------------------
    # Task 1D: EIT-Flow consistency QC (single-state 3ch 32x32)
    # ------------------------------------------------------------------
    sub_1d = tab1_df[tab1_df["subtask"] == "T1D_eit_flow_qc"].reset_index(drop=True)
    X_1d = np.stack([tensors[(int(r["subject_id"]), r["state_a"])] for _, r in sub_1d.iterrows()], axis=0)
    y_1d = sub_1d["label"].to_numpy(dtype=np.int64)
    s_1d = sub_1d["subject_id"].to_numpy(dtype=np.int64)
    all_results["task1"]["T1D_eit_flow_qc"] = {}
    for arch in ("small_cnn", "resnet18"):
        m, _, _ = train_eval_cnn_cv(X_1d, y_1d, s_1d, folds, num_classes=2, arch=arch, epochs=45, device=device)
        all_results["task1"]["T1D_eit_flow_qc"][arch] = m

    # ------------------------------------------------------------------
    # Task 2A (Binary) & Task 2B (4-Class) — all 4 PEEP states stacked (12ch 32x32)
    # ------------------------------------------------------------------
    X_t2 = np.stack(
        [np.concatenate([tensors[(sid, st)] for st in PEEP_STATES], axis=0) for sid in subject_ids],
        axis=0,
    )
    y_t2a = subj_df["phenotype_binary"].to_numpy(dtype=np.int64)
    class_to_idx = {c: i for i, c in enumerate(PHENOTYPE_CLASSES)}
    y_t2b = subj_df["phenotype_4class"].map(class_to_idx).to_numpy(dtype=np.int64)
    s_t2 = np.array(subject_ids, dtype=np.int64)

    for arch in ("small_cnn", "resnet18"):
        m_bin, p_bin, pred_bin = train_eval_cnn_cv(
            X_t2, y_t2a, s_t2, folds, num_classes=2, arch=arch, epochs=50, batch_size=16, device=device
        )
        all_results["task2_binary"][arch] = m_bin
        oof_export[f"t2a_prob_{arch}"] = p_bin[:, 1]
        oof_export[f"t2a_pred_{arch}"] = pred_bin

        m_4c, p_4c, pred_4c = train_eval_cnn_cv(
            X_t2, y_t2b, s_t2, folds, num_classes=4, arch=arch, epochs=50, batch_size=16, device=device
        )
        all_results["task2_4class"][arch] = m_4c
        oof_export[f"t2b_pred_{arch}"] = [PHENOTYPE_CLASSES[i] for i in pred_4c]

    out_json = results_dir / "cnn_baselines.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    oof_export.to_csv(results_dir / "cnn_oof_predictions.csv", index=False)

    print("\n================ VISION-ONLY 2D-CNN BASELINES (5-FOLD SUBJECT CV) ================")
    print("\n--- Task 1: Visual 32x32 TV+RVD Arrays ---")
    for task_name, runs in all_results["task1"].items():
        print(f"  [{task_name}]")
        for arch, m in runs.items():
            print(
                f"    {arch:14s} | n={m['n_samples']:3d} | AUROC={m['auroc']:.3f} {m['auroc_ci95']} | "
                f"BalAcc={m['balanced_accuracy']:.3f} | MacroF1={m['macro_f1']:.3f}"
            )
    print("\n--- Task 2A: Binary Screening (Healthy vs Risk, N=79, 12ch 32x32) ---")
    for arch, m in all_results["task2_binary"].items():
        print(
            f"  {arch:14s} | AUROC={m['auroc']:.3f} {m['auroc_ci95']} | AUPRC={m['auprc']:.3f} | "
            f"BalAcc={m['balanced_accuracy']:.3f} | MacroF1={m['macro_f1']:.3f} | "
            f"Sens={m['sensitivity']:.2f} Spec={m['specificity']:.2f}"
        )
    print("\n--- Task 2B: 4-Class Phenotype Breakdown (N=79, 12ch 32x32) ---")
    for arch, m in all_results["task2_4class"].items():
        print(
            f"  {arch:14s} | MacroAUROC={m['macro_auroc_ovr']:.3f} | "
            f"BalAcc={m['balanced_accuracy']:.3f} | Acc={m['accuracy']:.3f} | MacroF1={m['macro_f1']:.3f}"
        )
    print(f"\nSaved results to {out_json}")
    return all_results


if __name__ == "__main__":
    run_cnn_baselines()
