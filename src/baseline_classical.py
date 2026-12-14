"""Classical Physics Baselines (Logistic Regression & LightGBM) on 5-fold subject-stratified CV.

Evaluates Task 1 (PEEP recruitment & mechanics QA) and Task 2 (Respiratory phenotype screening:
binary Healthy vs Risk + 4-class breakdown) across feature ablations (EIT-only, PQ-only, EIT+PQ,
EIT+PQ+Demographics) with strict in-fold imputation/scaling and zero subject leakage.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.splits import load_splits

warnings.filterwarnings("ignore", category=UserWarning)

PHENOTYPE_CLASSES = ["healthy", "asthma", "smoker", "vaper"]


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            vals.append(float(metric_fn(yt, y_score[idx])))
        except Exception:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _make_model(model_name: str, n_classes: int = 2, seed: int = 42) -> Pipeline:
    if model_name == "logreg":
        clf = LogisticRegression(
            C=0.3,
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )
    if model_name == "lightgbm":
        params: dict[str, Any] = dict(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            min_child_samples=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
        if n_classes == 2:
            clf = lgb.LGBMClassifier(objective="binary", **params)
        else:
            clf = lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, **params)
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", clf),
            ]
        )
    raise ValueError(f"Unknown model {model_name}")


def _eval_binary_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    folds: list[dict[str, Any]],
    model_name: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run strict 5-fold subject-level CV for a binary classification task."""
    oof_prob = np.full(len(df), np.nan, dtype=np.float64)
    oof_pred = np.full(len(df), -1, dtype=np.int64)
    y_all = df[label_col].to_numpy(dtype=np.int64)

    for f in folds:
        tr_subj = set(f["train_subjects_eit"])
        te_subj = set(f["test_subjects_eit"])
        assert len(tr_subj & te_subj) == 0, f"Leakage in fold {f['fold']}!"

        tr_mask = df["subject_id"].isin(tr_subj).to_numpy()
        te_mask = df["subject_id"].isin(te_subj).to_numpy()

        X_tr = df.loc[tr_mask, feature_cols].to_numpy(dtype=np.float64)
        y_tr = y_all[tr_mask]
        X_te = df.loc[te_mask, feature_cols].to_numpy(dtype=np.float64)

        pipe = _make_model(model_name, n_classes=2, seed=42 + f["fold"])
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]
        oof_prob[te_mask] = probs
        oof_pred[te_mask] = (probs >= 0.5).astype(np.int64)

    valid = np.isfinite(oof_prob)
    yt = y_all[valid]
    yp = oof_pred[valid]
    ys = oof_prob[valid]

    auroc = float(roc_auc_score(yt, ys))
    auprc = float(average_precision_score(yt, ys))
    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro"))
    pos_f1 = float(f1_score(yt, yp, pos_label=1))
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn + 1e-8))
    spec = float(tn / (tn + fp + 1e-8))
    auroc_ci = bootstrap_ci(yt, ys, roc_auc_score)
    bacc_ci = bootstrap_ci(yt, yp, balanced_accuracy_score)

    metrics = {
        "n_samples": int(valid.sum()),
        "n_features": len(feature_cols),
        "auroc": round(auroc, 4),
        "auroc_ci95": list(auroc_ci),
        "auprc": round(auprc, 4),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "balanced_accuracy_ci95": list(bacc_ci),
        "macro_f1": round(macro_f1, 4),
        "pos_f1": round(pos_f1, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    return metrics, oof_prob, oof_pred


def _eval_multiclass_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    folds: list[dict[str, Any]],
    model_name: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run strict 5-fold subject-level CV for 4-class phenotype classification."""
    n_classes = len(PHENOTYPE_CLASSES)
    class_to_idx = {c: i for i, c in enumerate(PHENOTYPE_CLASSES)}
    y_all = df[label_col].map(class_to_idx).to_numpy(dtype=np.int64)

    oof_prob = np.full((len(df), n_classes), np.nan, dtype=np.float64)
    oof_pred = np.full(len(df), -1, dtype=np.int64)
    feature_importances = []

    for f in folds:
        tr_subj = set(f["train_subjects_eit"])
        te_subj = set(f["test_subjects_eit"])
        assert len(tr_subj & te_subj) == 0, f"Leakage in fold {f['fold']}!"

        tr_mask = df["subject_id"].isin(tr_subj).to_numpy()
        te_mask = df["subject_id"].isin(te_subj).to_numpy()

        X_tr = df.loc[tr_mask, feature_cols].to_numpy(dtype=np.float64)
        y_tr = y_all[tr_mask]
        X_te = df.loc[te_mask, feature_cols].to_numpy(dtype=np.float64)

        pipe = _make_model(model_name, n_classes=n_classes, seed=42 + f["fold"])
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)
        oof_prob[te_mask] = probs
        oof_pred[te_mask] = np.argmax(probs, axis=1)

        clf = pipe.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            feature_importances.append(clf.feature_importances_)
        elif hasattr(clf, "coef_"):
            feature_importances.append(np.mean(np.abs(clf.coef_), axis=0))

    valid = oof_pred >= 0
    yt = y_all[valid]
    yp = oof_pred[valid]
    ys = oof_prob[valid]

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro"))
    per_class_f1 = f1_score(yt, yp, average=None, labels=list(range(n_classes)))
    macro_auroc = float(roc_auc_score(yt, ys, multi_class="ovr", average="macro"))
    cm = confusion_matrix(yt, yp, labels=list(range(n_classes)))

    top_feats = []
    if feature_importances:
        mean_imp = np.mean(feature_importances, axis=0)
        order = np.argsort(mean_imp)[::-1][:10]
        top_feats = [
            {"feature": feature_cols[i], "importance": round(float(mean_imp[i]), 4)}
            for i in order
        ]

    metrics = {
        "n_samples": int(valid.sum()),
        "n_features": len(feature_cols),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_auroc_ovr": round(macro_auroc, 4),
        "per_class_f1": {PHENOTYPE_CLASSES[i]: round(float(per_class_f1[i]), 4) for i in range(n_classes)},
        "confusion_matrix": cm.tolist(),
        "top_features": top_feats,
    }
    return metrics, oof_prob, oof_pred


def run_classical_baselines(
    processed_dir: Path = Path("data/processed"),
    results_dir: Path = Path("results"),
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(processed_dir / "splits_5fold.json")
    folds = splits["folds"]

    state_df = pd.read_csv(processed_dir / "state_features.csv")
    subj_df = pd.read_csv(processed_dir / "task2_subjects.csv")
    tab1_df = pd.read_csv(processed_dir / "task1_tabular.csv")

    # Add binary sex numeric encoding for demographics ablation
    subj_df["sex_male"] = (subj_df["sex"] == "M").astype(float)

    all_results: dict[str, Any] = {"task1": {}, "task2_binary": {}, "task2_4class": {}}

    # ==================================================================
    # TASK 1: PEEP Recruitment & Mechanics QA (5-Fold Subject CV)
    # ==================================================================
    # NOTE: Exclude ZEEP-referenced features (eeli_shift_vt_units, eit_tv_ratio_vs_zeep) from
    # single-state T1A so models cannot shortcut via eeli_shift == 0.0 on ZEEP rows!
    eit_single_state_feats = [
        "cov_y_pct", "cov_x_pct", "ventral_share_pct", "dorsal_share_pct", "vd_ratio",
        "right_share_pct", "left_share_pct", "rl_ratio",
        "quad_vr_pct", "quad_vl_pct", "quad_dr_pct", "quad_dl_pct",
        "layer1_v_pct", "layer2_mv_pct", "layer3_md_pct", "layer4_d_pct",
        "gi_index", "roi_area_pct", "rvd_mean_pct", "sd_rvd_pct", "rvd_d_minus_v_pct",
    ]
    eit_state_feats = eit_single_state_feats + ["eeli_shift_vt_units", "eit_tv_ratio_vs_zeep"]
    pq_no_peep_feats = [
        "vt_l", "vt_cv", "rr_bpm", "ti_s", "te_s", "ie_ratio",
        "q_insp_peak_ls", "q_exp_peak_ls", "r_dyn_cmh2o_l_s", "r_reo_cmh2o_l_s",
        "tau_e_s", "c_proxy_l_cmh2o", "chest_exp_mm", "abd_exp_mm", "thoraco_abd_ratio",
    ]

    # T1A: ZEEP vs PEEP_HIGH (pressure AND ZEEP-referenced EELI/TV ratios redacted!)
    t1a_df = state_df[state_df["state"].isin(["ZEEP", "PEEP_HIGH"])].copy().reset_index(drop=True)
    t1a_df["label"] = (t1a_df["state"] == "PEEP_HIGH").astype(int)

    all_results["task1"]["T1A_peep_state"] = {}
    for feat_set_name, fcols in [
        ("EIT_spatial_only", eit_single_state_feats),
        ("EIT_plus_FlowNoPEEP", eit_single_state_feats + pq_no_peep_feats),
    ]:
        for model_name in ("logreg", "lightgbm"):
            m, _, _ = _eval_binary_cv(t1a_df, fcols, "label", folds, model_name)
            all_results["task1"]["T1A_peep_state"][f"{model_name}__{feat_set_name}"] = m

    # T1D: EIT-Flow Consistency QC (r >= 0.85, predicting without using eit_flow_r!)
    t1d_df = state_df.copy().reset_index(drop=True)
    t1d_df["label"] = (t1d_df["eit_flow_r"].fillna(0.0) >= 0.85).astype(int)
    t1d_feats = eit_state_feats + pq_no_peep_feats + ["peep_cmh2o", "p_swing_cmh2o"]
    all_results["task1"]["T1D_eit_flow_qc"] = {}
    for model_name in ("logreg", "lightgbm"):
        m, _, _ = _eval_binary_cv(t1d_df, t1d_feats, "label", folds, model_name)
        all_results["task1"]["T1D_eit_flow_qc"][f"{model_name}__EIT_plus_PQ"] = m

    # T1B & T1C: Predictive recruitment response from Baseline State A + delta_PEEP
    # (Avoids trivial algebraic leakage of feeding State B's dorsal_share/sd_rvd directly)
    by_key = {(int(r["subject_id"]), r["state"]): r for _, r in state_df.iterrows()}
    for subtask in ("T1B_dorsal_increase", "T1C_sd_rvd_decrease"):
        sub = tab1_df[tab1_df["subtask"] == subtask].copy().reset_index(drop=True)
        feat_rows = []
        base_cols = eit_state_feats + pq_no_peep_feats + ["peep_cmh2o", "p_swing_cmh2o", "eit_flow_r"]
        for _, row in sub.iterrows():
            ra = by_key[(int(row["subject_id"]), row["state_a"])]
            rb = by_key[(int(row["subject_id"]), row["state_b"])]
            d = {c: ra[c] for c in base_cols}
            d["delta_peep_cmh2o"] = float(rb["peep_cmh2o"] - ra["peep_cmh2o"])
            feat_rows.append(d)
        X_sub = pd.concat([sub[["subject_id", "label"]], pd.DataFrame(feat_rows)], axis=1)
        fcols = base_cols + ["delta_peep_cmh2o"]
        all_results["task1"][subtask] = {}
        for model_name in ("logreg", "lightgbm"):
            m, _, _ = _eval_binary_cv(X_sub, fcols, "label", folds, model_name)
            all_results["task1"][subtask][f"{model_name}__BaselineA_plus_dPEEP"] = m

    # ==================================================================
    # TASK 2: Respiratory Phenotype Screening (5-Fold Subject CV, N = 79)
    # ==================================================================
    eit_keywords = ("cov_", "ventral_", "dorsal_", "vd_ratio", "right_", "left_", "rl_ratio", "layer", "gi_index", "roi_area", "rvd", "eeli", "eit_tv", "eit_flow")
    pq_keywords = ("peep_cmh2o", "p_swing", "vt_l", "vt_cv", "rr_bpm", "ti_s", "te_s", "ie_ratio", "q_insp", "q_exp", "r_dyn", "r_reo", "tau_e", "c_proxy", "chest_exp", "abd_exp", "thoraco_abd")
    demo_cols = ["age", "sex_male", "bmi", "chest_depth_cm", "chest_width_cm"]

    all_num = [c for c in subj_df.columns if c not in {
        "subject_id", "subject_code", "sex", "height_cm", "weight_kg", "age", "bmi",
        "asthma_flag", "smoking_history", "current_smoker", "vaping_history", "current_vaper",
        "trial_class", "phenotype_4class", "phenotype_binary", "strat_group",
        "chest_depth_cm", "chest_width_cm", "has_eit", "eit_file_present", "fold", "sex_male",
    }]
    eit_subj_cols = [c for c in all_num if any(k in c for k in eit_keywords)]
    pq_subj_cols = [c for c in all_num if any(k in c for k in pq_keywords)]
    phys_subj_cols = sorted(set(eit_subj_cols + pq_subj_cols))
    full_subj_cols = phys_subj_cols + demo_cols

    compact_core_cols = [
        c for c in [
            "cov_y_pct_zeep", "cov_y_pct_peep_high", "delta_cov_y_pct_high_minus_zeep",
            "gi_index_zeep", "gi_index_peep_high", "delta_gi_index_high_minus_zeep",
            "sd_rvd_pct_zeep", "sd_rvd_pct_peep_high", "delta_sd_rvd_pct_high_minus_zeep",
            "eeli_shift_vt_units_peep_high", "roi_area_pct_zeep",
            "r_reo_cmh2o_l_s_zeep", "r_reo_cmh2o_l_s_peep_high",
            "tau_e_s_zeep", "tau_e_s_peep_high",
            "vt_l_zeep", "delta_vt_l_high_minus_zeep",
        ]
        if c in subj_df.columns
    ]

    feature_sets = {
        "Core_Physics_17": compact_core_cols,
        "EIT_only": eit_subj_cols,
        "PQ_only": pq_subj_cols,
        "EIT+PQ_physics": phys_subj_cols,
        "EIT+PQ+Demo": full_subj_cols,
    }

    oof_export = subj_df[["subject_id", "subject_code", "fold", "sex", "phenotype_4class", "phenotype_binary"]].copy()

    for fs_name, fcols in feature_sets.items():
        for model_name in ("logreg", "lightgbm"):
            key = f"{model_name}__{fs_name}"
            m_bin, p_bin, pred_bin = _eval_binary_cv(subj_df, fcols, "phenotype_binary", folds, model_name)
            all_results["task2_binary"][key] = m_bin
            oof_export[f"t2a_prob_{key}"] = p_bin
            oof_export[f"t2a_pred_{key}"] = pred_bin

            m_4c, p_4c, pred_4c = _eval_multiclass_cv(subj_df, fcols, "phenotype_4class", folds, model_name)
            all_results["task2_4class"][key] = m_4c
            oof_export[f"t2b_pred_{key}"] = [PHENOTYPE_CLASSES[i] for i in pred_4c]

    out_json = results_dir / "classical_baselines.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    oof_export.to_csv(results_dir / "classical_oof_predictions.csv", index=False)

    # Print crisp summary table
    print("\n================ CLASSICAL PHYSICS BASELINES (5-FOLD SUBJECT CV) ================")
    print("\n--- Task 1: PEEP Recruitment & Mechanics QA ---")
    for task_name, runs in all_results["task1"].items():
        print(f"  [{task_name}]")
        for run_name, m in runs.items():
            print(
                f"    {run_name:36s} | n={m['n_samples']:3d} | AUROC={m['auroc']:.3f} {m['auroc_ci95']} | "
                f"BalAcc={m['balanced_accuracy']:.3f} | MacroF1={m['macro_f1']:.3f}"
            )

    print("\n--- Task 2A: Binary Screening (Healthy vs Respiratory Risk, N=79) ---")
    for run_name, m in all_results["task2_binary"].items():
        print(
            f"  {run_name:30s} | AUROC={m['auroc']:.3f} {m['auroc_ci95']} | AUPRC={m['auprc']:.3f} | "
            f"BalAcc={m['balanced_accuracy']:.3f} | MacroF1={m['macro_f1']:.3f} | "
            f"Sens={m['sensitivity']:.2f} Spec={m['specificity']:.2f}"
        )

    print("\n--- Task 2B: 4-Class Phenotype Breakdown (Healthy / Asthma / Smoker / Vaper, N=79) ---")
    for run_name, m in all_results["task2_4class"].items():
        print(
            f"  {run_name:30s} | MacroAUROC={m['macro_auroc_ovr']:.3f} | "
            f"BalAcc={m['balanced_accuracy']:.3f} | Acc={m['accuracy']:.3f} | MacroF1={m['macro_f1']:.3f}"
        )
    print(f"\nSaved results to {out_json}")
    return all_results


if __name__ == "__main__":
    run_classical_baselines()
