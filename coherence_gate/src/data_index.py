"""BLIND image index: Filename, Set ID, Subject ID, Image ID only.

All clinical / label columns are dropped at read time. Steps 1-4 and the feature
pipeline must use only this module for metadata.
"""
import os

import pandas as pd

from .xlsx_reader import load_xlsx_sheets

KEEP_COLUMNS = ["Filename", "Set ID", "Subject ID", "Image ID"]


def load_image_index(dataset_dir: str, xlsx_name: str = "data.xlsx") -> pd.DataFrame:
    sheets = load_xlsx_sheets(os.path.join(dataset_dir, xlsx_name))
    img = sheets["Images"][KEEP_COLUMNS].copy()
    del sheets  # labels never leave this function
    img["Set ID"] = img["Set ID"].astype(int)
    img["Subject ID"] = img["Subject ID"].astype(int)
    img["subject_key"] = img["Set ID"].astype(str) + "_" + img["Subject ID"].astype(str)
    return img.sort_values("Filename").reset_index(drop=True)
