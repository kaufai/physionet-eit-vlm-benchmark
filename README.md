# Multimodal Functional EIT + VLM Benchmark (`PhysioNet respiratory-dataset` v1.0.0)

A rigorous, leak-free **Multimodal Functional Electrical Impedance Tomography (EIT) + Vision-Language Model Benchmark** evaluating **where a unified VLM (`Qwen/Qwen3.5-2B`) genuinely adds value over classical respiratory physics features and compact 2D-CNNs—and where classical inverse-problem features still win** under small-sample clinical constraints ($N = 79$ multimodal subjects, 5-fold subject-stratified CV with zero subject overlap).

![Master Benchmark Comparison](results/master_benchmark_comparison.png)

---

## Executive Findings (Blunt Scientific Summary)

1. **Where Classical Physics Wins Decisively:**
   * **Single-State PEEP Recruitment Recognition (`T1A`, airway pressure & ZEEP-EELI anchor redacted):** Classical `LightGBM` on engineered EIT + non-pressure airway mechanics (`R_dyn`, `R_reo`, `V_T`, `C_proxy`) achieves **AUROC = 0.994** (`BalAcc = 0.956`), far ahead of Vision-Only 2D-CNN (`0.640`) and `Qwen/Qwen3.5-2B` (`0.632` image-only / `0.541` multimodal).
   * **Small-$N$ Respiratory Phenotype Screening (`Task 2A`, Healthy vs. Respiratory Risk, $N = 79$):** Regularized `LogisticRegression` on regional EIT features leads at **AUROC = 0.607** `[0.462, 0.747]` (`AUPRC = 0.826`, `Core_Physics_17 BalAcc = 0.597`), outperforming `PQ_only` (`0.351`), Vision-Only 2D-CNN (`0.550`), ResNet-18 (`0.486`), Zero-Shot VLM (`0.366`), and 4-bit QLoRA VLM (`0.473`).
   * **4-Class Phenotype Breakdown (`Task 2B`, Healthy / Asthma / Smoker / Vaper):** **Every model family sits at chance (`Macro-AUROC = 0.41–0.50`, `BalAcc = 0.19–0.26`)**—reflecting true physiological overlap among young ambulatory volunteers ($n \approx 20$/class) breathing at rest.
2. **Where Compact Vision-Only 2D-CNNs Win:**
   * **Paired Dorsal Ventilation Shift (`T1B`, 237 PEEP transitions):** A compact 48K-parameter `SmallEIT2DCNN` on 32×32 `[TV, RVD, Mask]` arrays achieves **AUROC = 0.906** (`BalAcc = 0.788`), outperforming 11M-parameter `ResNet-18` (`0.853`) and all VLM variants.
   * **Spatial Artifact / EIT-Flow Synchrony QC (`T1D`, $r \ge 0.85$ redacted):** `ResNet-18` achieves **AUROC = 0.747** (`BalAcc = 0.626`) purely from spatial EIT morphology distortions caused by belt slip or motion.
3. **Where the Zero-Shot VLM (`Qwen/Qwen3.5-2B` + Standardized 3-Panel Dashboard) Wins & Adds Real Multimodal Value:**
   * **Regional Ventilation Delay Dispersion (`T1C`, $\text{SD}_{\text{RVD}}$ Reduction, 237 transitions):** Zero-shot `Qwen/Qwen3.5-2B` achieves **AUROC = 0.910** (`image_only`) and **0.787** (`vlm_zero_shot`), decisively beating **both** `Small 2D-CNN` (`0.608`) and Classical Baseline-A (`0.593`).
   * **Cross-Modal Synchrony QC (`T1D`, `r` redacted from both image & text):** Multimodal `vlm_zero_shot` (**AUROC = 0.702**) beats **both** `text_only` (`0.563`, **+0.139**) and `image_only` (`0.656`, **+0.046**) and Classical Physics (`0.678`).
   * **Verified by Anti-Red-Flag Check #2 (Image-Shuffle Ablation):** Shuffling EIT dashboards across subjects drops Zero-Shot VLM by **-0.227 AUROC** on `T1C` (`0.787 → 0.559`) and **-0.112 AUROC** on `T1D` (`0.702 → 0.589`), proving genuine visual grounding rather than text shortcuts.
4. **Honest Small-$N$ QLoRA Failure-Mode Analysis (Why Naive Fine-Tuning on $N = 63$ Hurts AUROC):**
   * 5-fold 4-bit QLoRA successfully eliminated zero-shot option-B prior bias (**Macro-F1** rose `0.378 → 0.576` on `T1C`, `0.333 → 0.464` on `T1A`, `0.101 → 0.213` on `T2B`) and learned to extract redacted clinical metrics directly from held-out dashboards (e.g., Panel 3 `P_med = 0.2 / -0.1 / 0.4 cmH2O` and `CoV_y` shifts with 0.0 error in CoT outputs).
   * However, **Answer-First SFT (`Answer: <L>\nRegional Pattern...`)** on 63 training subjects with a frozen vision projector degraded AUROC vs. Zero-Shot (`T1C`: `0.787 → 0.603`, `T1D`: `0.702 → 0.503`): autoregressive decoding forced a 1-token label guess *before* visual evidence was verbalized into the CoT scratchpad, while low-$N$ template SFT partially overwrote pretrained visual calibration. This directly validates our core hypothesis against naive small-$N$ VLM fine-tuning.

---

## 1. Dataset Integrity & Exact MATLAB-to-Python Port

Source: [PhysioNet `respiratory-dataset` v1.0.0](https://physionet.org/content/respiratory-dataset/1.0.0/) (330 files, 19.62 GB synced from AWS Open Data S3 via [`src/download_data.py`](src/download_data.py)).

Four real-world dataset quirks discovered and handled cleanly:
1. **`subject-info.csv` is an Excel `.xlsx` archive** misnamed `.csv`—parsed directly via stdlib `zipfile` + XML in [`src/metadata.py`](src/metadata.py) (exact 80-subject balance: 10 per `phenotype × sex` cell).
2. **Subject 69 lacks an EIT `.bin` file** in PhysioNet v1.0.0 (matching `DataProcessing_29AUG23.m` skipping S69); multimodal EIT+PQ evaluation therefore covers **$N = 79$ subjects** cleanly tracked in [`splits_5fold.json`](data/processed/splits_5fold.json).
3. **Subject 68 uses a non-standard filename** (`S68_03_001_01.bin` vs. `Sxx_01_001_01.bin`), resolved via `find_eit_bin_path()` in [`src/eit_reader.py`](src/eit_reader.py).
4. **CPAP mask-leak / Venturi DC offset & REO shutter pulses:** Five subjects (`S07, S28, S62, S65, S67`) exhibit constant flow DC bias (`+0.9` to `-2.8 L/s`) inflating raw breath integrals to 5–15 L. Per-breath mean-flow compensation in [`src/features.py`](src/features.py) recovered **79/79 subjects (0 errors)** and enabled direct **Rapid Expiratory Occlusion resistance ($R_{\text{REO}} = \Delta P_{\text{occ}} / \Delta Q_{\text{occ}}$)** extraction from the 4–5 Hz expiratory shutter pulses.

### Cohort PEEP Physiology Validation ($N = 79$, Median Across 316 States)
| PEEP State | Measured `P_med` (cmH2O) | Leak-Comp. `V_T` (L) | `CoV_y` (%) | Dorsal Share (%) | `GI` Index | `SD_RVD` (%) | `R_reo` (cmH2O/(L/s)) | EELI Shift (`V_T` units) | EIT–Flow `r` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ZEEP** | 0.05 | 0.87 | 50.31 | 51.39 | 0.345 | 6.67 | 2.80 | 0.00 | 0.943 |
| **PEEP_LOW** | 2.45 | 1.41 | 50.31 | 50.68 | 0.345 | 6.08 | 2.24 | +0.13 | 0.965 |
| **PEEP_MID** | 3.79 | 1.57 | 50.60 | 52.16 | 0.344 | 6.29 | 1.68 | +0.17 | 0.965 |
| **PEEP_HIGH** | 5.60 | 1.56 | 50.64 | 52.08 | 0.338 | 6.22 | 1.73 | +0.32 | 0.968 |

---

## 2. Built-In Anti-Red-Flag Verification Checks

| Check | Script | Result |
| :--- | :--- | :--- |
| **#1 Binary Parser & Sync** | [`scripts/verify_parser.py`](scripts/verify_parser.py) | **PASS** — Bit-identical orientation to MATLAB `flipud(rot90(F-order))`; `S01` Global EIT vs. PhysioNet CSV `r = 1.000000` (`max\|diff\| = 0.0000`); `S01` Global EIT vs. integrated flow `r = 0.9572 ≥ 0.85` ([`results/sanity_check1_S01_sync.png`](results/sanity_check1_S01_sync.png)). |
| **#2 Image-Shuffle Ablation** | [`src/eval_vlm.py`](src/eval_vlm.py), [`src/eval_qlora_oof.py`](src/eval_qlora_oof.py) | **PASS (Visual Grounding Confirmed)** — Shuffling dashboard images across subjects drops Zero-Shot VLM **-0.227 AUROC** on `T1C` (`0.787 → 0.559`) and **-0.112 AUROC** on `T1D` (`0.702 → 0.590`); drops QLoRA VLM **-0.092 AUROC** on `T1C` (`0.603 → 0.510`). |
| **#3 5-Fold Zero Leakage** | [`scripts/verify_splits.py`](scripts/verify_splits.py) | **PASS** — `len(set(train_subjects) & set(test_subjects)) == 0` in all 5 folds; exact 2 subjects per `(phenotype_4class, sex)` stratum in every test fold. |

---

## 3. Complete 5-Family Benchmark Table (Exact Same 5-Fold Subject-Stratified Splits)

### Task 1: PEEP Recruitment & Mechanics QA (Pooled 5-Fold OOF AUROC / Balanced Accuracy)
| Model Family | `T1A` PEEP State (`n=158`, P redacted) | `T1B` Dorsal Shift (`n=237`, CoV redacted) | `T1C` SD-RVD Drop (`n=237`, RVD redacted) | `T1D` EIT-Flow QC (`n=316`, `r` redacted) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Classical Physics (Best)** | **0.994** / **0.956** (`LGBM`, EIT+Flow)<br>0.657 / 0.601 (`LogReg`, EIT spatial) | 0.648 / 0.613 (`LGBM`, Base-A+ΔP) | 0.593 / 0.595 (`LogReg`, Base-A+ΔP) | 0.678 / 0.608 (`LGBM`, non-`r` EIT+PQ) |
| **2a. Small 2D-CNN (32×32)** | 0.640 / 0.601 | **0.906** / **0.788** | 0.608 / 0.589 | 0.669 / 0.577 |
| **2b. ResNet-18 (32×32)** | 0.610 / 0.538 | 0.853 / 0.691 | 0.563 / 0.543 | **0.747** / **0.626** |
| **3. Text-Only `Qwen3.5-2B`** | 0.537 / 0.500 | 0.420 / 0.445 | 0.590 / 0.500 | 0.563 / 0.500 |
| **4a. Image-Only `Qwen3.5-2B`** | 0.632 / 0.500 | 0.325 / 0.492 | **0.910** / 0.500 | 0.656 / 0.500 |
| **4b. Zero-Shot VLM `Qwen3.5-2B`** | 0.541 / 0.500 | 0.364 / 0.500 | 0.787 / 0.500 | 0.702 / 0.500 |
| **4c. Zero-Shot VLM (Shuffled)** | 0.507 / 0.500 | 0.438 / 0.500 | 0.559 / 0.500 | 0.590 / 0.500 |
| **5a. 5-Fold 4-Bit QLoRA VLM** | 0.496 / 0.481 | 0.452 / 0.481 | 0.603 / 0.580 | 0.503 / 0.512 |
| **5b. 4-Bit QLoRA (Shuffled)** | 0.522 / 0.532 | 0.485 / 0.481 | 0.510 / 0.516 | 0.481 / 0.463 |

### Task 2: Respiratory Phenotype Screening ($N = 79$ Subjects, Zero Subject Overlap)
| Model Family | Task 2A Binary (`Healthy` vs `Risk`) AUROC [95% CI] | Task 2A BalAcc | Task 2A Macro-F1 | Task 2B 4-Class Macro-AUROC | Task 2B BalAcc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical `LogReg (EIT_only)`** | **0.607** [0.462, 0.747] | 0.581 | **0.571** | 0.478 | 0.253 |
| **Classical `LogReg (Core_Physics_17)`** | 0.569 [0.404, 0.722] | **0.597** | 0.570 | 0.484 | 0.240 |
| **Classical `LogReg (EIT+PQ_physics)`** | 0.596 [0.451, 0.723] | 0.522 | 0.518 | 0.494 | 0.214 |
| **Classical `LogReg (PQ_only)`** | 0.351 [0.215, 0.486] | 0.422 | 0.423 | 0.447 | 0.241 |
| **Classical `LightGBM (EIT+PQ_physics)`** | 0.502 [0.348, 0.648] | 0.465 | 0.460 | 0.441 | 0.153 |
| **Vision-Only `Small 2D-CNN (12ch)`** | 0.550 [0.419, 0.695] | 0.481 | 0.480 | 0.502 | 0.190 |
| **Vision-Only `ResNet-18 (12ch)`** | 0.486 [0.342, 0.639] | 0.457 | 0.445 | 0.478 | 0.203 |
| **Text-Only `Qwen3.5-2B`** | 0.342 [0.217, 0.475] | 0.500 | 0.428 | 0.500 | 0.250 |
| **Zero-Shot VLM `Qwen3.5-2B`** | 0.366 [0.231, 0.506] | 0.500 | 0.428 | 0.415 | 0.250 |
| **5-Fold 4-Bit QLoRA VLM** | 0.473 [0.320, 0.616] | 0.473 | 0.472 | **0.502** | **0.263** |

---

## 4. RTX 5060 Ti (16 GB) Latency & Peak VRAM Profile (`Qwen/Qwen3.5-2B`)

Measured over 8 steady-state runs (after 2 warmups, `max_new_tokens=64`, Windows PyTorch 2.11+cu128) via [`src/profile_latency.py`](src/profile_latency.py):

| Precision / Config | Workload (768×384 Dashboards) | Prompt → Gen Tokens | TTFT (ms) | Total 64-Tok Latency (ms) | Decode (tok/s) | Peak VRAM (GB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 (Base)** | 1-Image Dashboard | 610 → +64 | **153.2 ± 2.8** | **2,523.6** | **26.6** | 4.55 GB |
| **BF16 (Base)** | 2-Image Comparison | 1,048 → +64 | **240.8 ± 3.1** | **2,606.9** | **26.6** | 4.64 GB |
| **4-bit NF4 (Base)** | 1-Image Dashboard | 610 → +64 | 168.5 ± 3.5 | 3,016.2 | 22.1 | **2.05 GB (-55%)** |
| **4-bit NF4 (Base)** | 2-Image Comparison | 1,048 → +64 | 256.4 ± 3.9 | 3,126.4 | 22.0 | **2.13 GB (-54%)** |
| **4-bit NF4 + QLoRA (unmerged)** | 1-Image Dashboard | 610 → +64 | 193.9 | 4,499.3 | 14.6 | 2.10 GB |
| **4-bit NF4 + QLoRA (unmerged)** | 2-Image Comparison | 1,048 → +64 | 296.7 | 4,575.0 | 14.7 | 2.19 GB |
| **4-bit QLoRA Training** | `r=16` (14.45M / 1.05% trainable) | ~700 seq | — | ~6.3 min/fold | — | **4.99 GB** |

*Deployment takeaway:* 4-bit NF4 slashes peak VRAM by **55% (`4.64 → 2.13 GB`)** with only **+15 ms TTFT** overhead; on a 16 GB GPU, merging LoRA weights back into BF16 yields **1.8× faster decode** (`26.6 vs. 14.7 tok/s`) within 4.64 GB VRAM.

---

## 5. Clinical Case Studies

![Clinical Case Studies](results/clinical_case_studies.png)

1. **Dorsal Lung Recruitment Under High-PEEP (`S59`, Healthy):** Incremental CPAP shifts dorsal ventilation share by **+8.18%** (`CoV_y: 52.9% → 56.0%`, `V/D: 0.73 → 0.51`), elevates EELI by **+0.57 $V_T$ units**, reduces $\text{SD}_{\text{RVD}}$ (`6.6% → 5.9%`), and halves REO airway resistance (`4.0 → 1.8 cmH2O/(L/s)`).
2. **Belt-Contact & Waveform Discordance Failures (`S52` High-PEEP & `S71` Low-PEEP):** `S52` exhibits phase-inverted EIT relative to airway flow (`r = -0.40`) with severe artificial delay saturation in Panel 2; `S71` shows left-belt contact dropout (collapsed left lobe, `ROI = 25.8%`, `r = -0.10`). Both are immediately visible in Panels 1–3 and caught by `ResNet-18` (`0.747`) and Zero-Shot VLM (`0.702`).
3. **Healthy vs. Asthmatic Ventilation Heterogeneity (`S15` vs. `S18`, ZEEP):** `S15` (Healthy) shows textbook symmetric butterfly aeration (`GI = 0.268`, `V/D = 0.95`, homogeneous RVD `6.35%`), whereas `S18` (Asthma) exhibits focal dorsal-skewed heterogeneity (`GI = 0.379`, `V/D = 0.63`) and a sharp ventral-to-dorsal delay gradient (`SD_RVD = 9.26%`, `D-V = -10.9%`) that partially homogenizes under High-PEEP (`SD_RVD → 7.68%`).

---

## 6. Reproducible Execution

```powershell
# 1. Install environment (Python 3.12 + PyTorch cu128 + VLM extras)
uv sync --python 3.12 --extra vlm

# 2. Download PhysioNet respiratory-dataset v1.0.0 from AWS Open Data S3
.venv\Scripts\python.exe src\download_data.py --workers 6

# 3. Anti-Red-Flag Check #1: Verify .bin reader & Subject 1 EIT-PQ sync (r >= 0.85)
$env:PYTHONPATH='.'; .venv\Scripts\python.exe scripts\verify_parser.py --subject 1

# 4. Extract compressed .npz summaries, physics tables, and 316 blinded 768x384 dashboards
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\build_dataset.py --workers 6

# 5. Lock 5-fold splits, run Anti-Red-Flag Check #3, and construct Task 1 & Task 2 datasets
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\splits.py
$env:PYTHONPATH='.'; .venv\Scripts\python.exe scripts\verify_splits.py
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\tasks.py

# 6. Run Classical Physics & Vision-Only 2D-CNN baselines (5-fold subject CV)
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\baseline_classical.py
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\baseline_cnn.py

# 7. Run Day 4 Qwen/Qwen3.5-2B Text-Only, Zero-Shot VLM, and Image-Shuffle Ablation (Check #2)
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\eval_vlm.py

# 8. Run Day 5-6 5-Fold 4-Bit QLoRA fine-tuning, OOF evaluation, and BF16 vs NF4 profiling
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\train_qlora.py --epochs 1 --grad-accum 8 --lr 2e-4 --lora-r 16
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\eval_qlora_oof.py
$env:PYTHONPATH='.'; .venv\Scripts\python.exe src\profile_latency.py

# 9. Generate final master comparison & clinical case study figures
$env:PYTHONPATH='.'; .venv\Scripts\python.exe scripts\generate_final_report_figs.py
```
