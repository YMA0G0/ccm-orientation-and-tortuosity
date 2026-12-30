import os
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd


def load_xlsx_sheets(xlsx_path: str) -> dict[str, pd.DataFrame]:
    """Read an .xlsx workbook into a dict of DataFrames using stdlib zipfile + xml."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as z:
        wb_root = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = [
            s.attrib.get("name")
            for s in wb_root.findall(".//main:sheet", ns)
        ]
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        result: dict[str, pd.DataFrame] = {}
        for idx, sname in enumerate(sheets, 1):
            sroot = ET.fromstring(z.read(f"xl/worksheets/sheet{idx}.xml"))
            rows = []
            for row in sroot.findall(".//main:row", ns):
                rvals = []
                for c in row.findall("main:c", ns):
                    t = c.attrib.get("t")
                    v_el = c.find("main:v", ns)
                    val = v_el.text if v_el is not None else None
                    if t == "s" and val is not None:
                        val = shared_strings[int(val)]
                    rvals.append(val)
                rows.append(rvals)
            if rows:
                header = rows[0]
                n_cols = len(header)
                norm_rows = [r + [None] * (n_cols - len(r)) for r in rows[1:]]
                result[sname] = pd.DataFrame(norm_rows, columns=header)
            else:
                result[sname] = pd.DataFrame()
    return result


def load_dataset_metadata(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Subjects and Images tables and build unique subject_key = SetID_SubjectID."""
    ds_dir = cfg["data"]["dataset_dir"]
    xlsx_path = os.path.join(ds_dir, cfg["data"]["metadata_xlsx"])
    sheets = load_xlsx_sheets(xlsx_path)
    subjects_df = sheets["Subjects"].copy()
    images_df = sheets["Images"].copy()

    subjects_df["subject_key"] = (
        subjects_df["Set ID"].astype(str) + "_" + subjects_df["Subject ID"].astype(str)
    )
    images_df["subject_key"] = (
        images_df["Set ID"].astype(str) + "_" + images_df["Subject ID"].astype(str)
    )
    return subjects_df, images_df
