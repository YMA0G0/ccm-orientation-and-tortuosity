"""The ONLY module allowed to read diabetic status. Refuses to run unless the
gate decision (results/gate.json) exists and passed."""
import json
import os

import pandas as pd

from .xlsx_reader import load_xlsx_sheets


def load_subject_labels(dataset_dir: str, results_dir: str, xlsx_name: str = "data.xlsx",
                        label_column: str = "Healthy") -> pd.DataFrame:
    gate_path = os.path.join(results_dir, "gate.json")
    if not os.path.exists(gate_path):
        raise RuntimeError("gate.json missing: labels may not be read before the gate decision")
    with open(gate_path) as f:
        if not json.load(f).get("pass", False):
            raise RuntimeError("gate failed: labels may not be read")
    subj = load_xlsx_sheets(os.path.join(dataset_dir, xlsx_name))["Subjects"]
    out = subj[["Set ID", "Subject ID", label_column]].copy()
    out["Set ID"] = out["Set ID"].astype(int)
    out["Subject ID"] = out["Subject ID"].astype(int)
    out["subject_key"] = out["Set ID"].astype(str) + "_" + out["Subject ID"].astype(str)
    return out
