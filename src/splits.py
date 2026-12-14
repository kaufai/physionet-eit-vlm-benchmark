"""Deterministic 5-fold subject-stratified cross-validation split generator with zero-leakage assertions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.metadata import load_subject_metadata


def create_stratified_5fold_splits(
    raw_dir: str | Path = "data/raw",
    out_path: str | Path = "data/processed/splits_5fold.json",
    n_splits: int = 5,
    seed: int = 42,
    eit_subject_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Create and persist 5-fold splits stratified by (phenotype_4class, sex) with zero subject overlap."""
    meta = load_subject_metadata(raw_dir)
    if eit_subject_ids is None:
        state_path = Path("data/processed/state_features.csv")
        if state_path.exists():
            eit_subject_ids = set(pd.read_csv(state_path)["subject_id"].unique().tolist())
        else:
            eit_subject_ids = set(meta.loc[meta["has_eit"], "subject_id"].tolist())

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[dict[str, Any]] = []
    subject_to_fold: dict[str, int] = {}

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(meta, meta["strat_group"])):
        train_all = sorted(meta.iloc[tr_idx]["subject_id"].astype(int).tolist())
        test_all = sorted(meta.iloc[te_idx]["subject_id"].astype(int).tolist())

        # Anti-Red-Flag Check #3: Zero leakage
        assert len(set(train_all) & set(test_all)) == 0, f"Leakage detected in fold {fold_idx}!"

        train_eit = [s for s in train_all if s in eit_subject_ids]
        test_eit = [s for s in test_all if s in eit_subject_ids]
        assert len(set(train_eit) & set(test_eit)) == 0, f"EIT leakage detected in fold {fold_idx}!"

        for s in test_all:
            subject_to_fold[str(s)] = fold_idx

        test_meta = meta[meta["subject_id"].isin(test_all)]
        folds.append(
            {
                "fold": fold_idx,
                "train_subjects_all": train_all,
                "test_subjects_all": test_all,
                "train_subjects_eit": train_eit,
                "test_subjects_eit": test_eit,
                "n_train_all": len(train_all),
                "n_test_all": len(test_all),
                "n_train_eit": len(train_eit),
                "n_test_eit": len(test_eit),
                "test_strata_counts": test_meta["strat_group"].value_counts().sort_index().to_dict(),
            }
        )

    payload = {
        "n_splits": n_splits,
        "seed": seed,
        "stratified_by": ["phenotype_4class", "sex"],
        "n_subjects_total": len(meta),
        "n_subjects_with_eit": len(eit_subject_ids),
        "missing_eit_subjects": sorted(set(meta["subject_id"].astype(int).tolist()) - set(eit_subject_ids)),
        "subject_to_fold": subject_to_fold,
        "folds": folds,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_splits(path: str | Path = "data/processed/splits_5fold.json") -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    data = create_stratified_5fold_splits()
    print(f"Locked 5-fold splits: {data['n_subjects_total']} total, {data['n_subjects_with_eit']} with EIT.")
    for f in data["folds"]:
        print(
            f"  Fold {f['fold']}: train={f['n_train_eit']} EIT ({f['n_train_all']} all) | "
            f"test={f['n_test_eit']} EIT ({f['n_test_all']} all)"
        )
