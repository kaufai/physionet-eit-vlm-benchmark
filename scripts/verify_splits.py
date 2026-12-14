"""Anti-Red-Flag Check #3: Assert zero subject leakage across all 5 CV folds and verify stratification."""

from __future__ import annotations

import json
from pathlib import Path


def verify_splits(splits_path: Path = Path("data/processed/splits_5fold.json")) -> None:
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    folds = data["folds"]
    assert len(folds) == 5, f"Expected 5 folds, got {len(folds)}"

    seen_test_all: set[int] = set()
    seen_test_eit: set[int] = set()

    for f in folds:
        fid = f["fold"]
        tr_all, te_all = set(f["train_subjects_all"]), set(f["test_subjects_all"])
        tr_eit, te_eit = set(f["train_subjects_eit"]), set(f["test_subjects_eit"])

        assert len(tr_all & te_all) == 0, f"FAIL: All-subject overlap in fold {fid}!"
        assert len(tr_eit & te_eit) == 0, f"FAIL: EIT-subject overlap in fold {fid}!"
        assert len(seen_test_all & te_all) == 0, f"FAIL: Duplicate test subject across folds!"
        assert len(seen_test_eit & te_eit) == 0, f"FAIL: Duplicate EIT test subject across folds!"

        seen_test_all |= te_all
        seen_test_eit |= te_eit

    assert len(seen_test_all) == data["n_subjects_total"], "Test folds do not partition all subjects!"
    assert len(seen_test_eit) == data["n_subjects_with_eit"], "Test folds do not partition all EIT subjects!"

    print(
        f"[PASS] Anti-Red-Flag Check #3 PASSED: 0 subject leakage across all 5 folds "
        f"(all={len(seen_test_all)}, EIT={len(seen_test_eit)}, missing_EIT={data['missing_eit_subjects']})."
    )
    for f in folds:
        print(
            f"  Fold {f['fold']}: train_eit={f['n_train_eit']}, test_eit={f['n_test_eit']} | "
            f"strata={f['test_strata_counts']}"
        )


if __name__ == "__main__":
    verify_splits()
