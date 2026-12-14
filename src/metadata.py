"""Parse PhysioNet respiratory-dataset v1.0.0 `subject-info.csv` (actually an .xlsx archive)."""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from src.eit_reader import find_eit_bin_path

XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_letter(cell_ref: str) -> str:
    m = re.match(r"[A-Z]+", cell_ref)
    return m.group(0) if m else ""


def _parse_xlsx_sheet1(path: Path) -> list[dict[str, str]]:
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("s:si", XLSX_NS):
                shared_strings.append("".join(t.text or "" for t in si.findall(".//s:t", XLSX_NS)))

        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows: list[dict[str, str]] = []
        for row_el in sheet_root.findall(".//s:sheetData/s:row", XLSX_NS):
            row_dict: dict[str, str] = {}
            for c_el in row_el.findall("s:c", XLSX_NS):
                col = _col_letter(c_el.attrib.get("r", ""))
                cell_type = c_el.attrib.get("t")
                v_el = c_el.find("s:v", XLSX_NS)
                if v_el is not None and v_el.text is not None:
                    val = shared_strings[int(v_el.text)] if cell_type == "s" else v_el.text
                else:
                    val = ""
                row_dict[col] = val.strip()
            rows.append(row_dict)
    return rows


def load_subject_metadata(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load and normalize subject demographics and phenotype labels for S01..S80."""
    raw_dir = Path(raw_dir)
    info_path = raw_dir / "subject-info.csv"

    if zipfile.is_zipfile(info_path):
        raw_rows = _parse_xlsx_sheet1(info_path)
        data_rows = [r for r in raw_rows[1:] if r.get("A", "").isdigit()]
        records = []
        for r in data_rows:
            sid = int(r["A"])
            sex = r.get("B", "").upper()
            height_cm = float(r["C"]) if r.get("C") else np.nan
            weight_kg = float(r["D"]) if r.get("D") else np.nan
            age = float(r["E"]) if r.get("E") else np.nan
            trial_class = r.get("S", "").strip()
            # Map Trial Classification -> canonical 4-class phenotype
            tc_low = trial_class.lower()
            if "normal" in tc_low:
                phenotype_4 = "healthy"
            elif "asthma" in tc_low:
                phenotype_4 = "asthma"
            elif "smoker" in tc_low:
                phenotype_4 = "smoker"
            elif "vaper" in tc_low:
                phenotype_4 = "vaper"
            else:
                raise ValueError(f"Unknown trial classification '{trial_class}' for subject {sid}")

            bmi = weight_kg / ((height_cm / 100.0) ** 2) if (height_cm and weight_kg) else np.nan
            eit_path = find_eit_bin_path(raw_dir, sid)
            records.append(
                {
                    "subject_id": sid,
                    "subject_code": f"S{sid:02d}",
                    "sex": sex,
                    "height_cm": height_cm,
                    "weight_kg": weight_kg,
                    "bmi": round(bmi, 2) if np.isfinite(bmi) else np.nan,
                    "age": age,
                    "asthma_flag": r.get("F", "").upper() == "Y",
                    "smoking_history": r.get("I", "").upper() == "Y",
                    "current_smoker": r.get("J", "").upper() == "Y",
                    "vaping_history": r.get("N", "").upper() == "Y",
                    "current_vaper": r.get("O", "").upper() == "Y",
                    "trial_class": trial_class,
                    "phenotype_4class": phenotype_4,
                    "phenotype_binary": 0 if phenotype_4 == "healthy" else 1,  # 0=Healthy, 1=Respiratory Risk
                    "strat_group": f"{phenotype_4}_{sex}",
                    # Note: header says [mm], actual values (~20-38) are cm per DataProcessing_29AUG23.m
                    "chest_depth_cm": float(r["T"]) if r.get("T") else np.nan,
                    "chest_width_cm": float(r["U"]) if r.get("U") else np.nan,
                    "has_eit": sid != 69,
                    "eit_file_present": eit_path is not None,
                }
            )
        df = pd.DataFrame(records).sort_values("subject_id").reset_index(drop=True)
    else:
        df = pd.read_csv(info_path)

    return df
