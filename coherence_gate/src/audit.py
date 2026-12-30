"""Step 1 — data audit (aggregate counts only).

This is the single pre-gate exception that reads the `Healthy` column. It must
only ever output AGGREGATE counts: no per-image or per-subject label is written
to any file, log or stdout. Labels are kept in memory and reduced to group counts.

Run:  python3 run_all.py --steps audit     or     python3 -m src.audit
Outputs: results/audit_report.md, results/audit_counts.json
         results/zenodo_18779434_metadata.json (cached public record metadata)
"""
import hashlib
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

from .xlsx_reader import load_xlsx_sheets

ZENODO_ID = "18779434"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_ID}"
LICENCE_PAT = re.compile(r"(licen[cs]e|copying|readme|terms|notice)", re.I)
FNAME_PAT = re.compile(r"^(\d)(\d{2})(\d{2})\.png$")
KEY_COLUMNS = ["ID", "Filename", "Set ID", "Subject ID", "Image ID"]


# ----------------------------------------------------------------------------- helpers
def _to_int(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f == int(f) else None


def _dist(values):
    a = np.asarray(list(values), dtype=float)
    if a.size == 0:
        return {"n": 0}
    hist = Counter(int(x) for x in a)
    return {
        "n": int(a.size),
        "min": int(a.min()),
        "median": float(np.median(a)),
        "max": int(a.max()),
        "mean": round(float(a.mean()), 3),
        "histogram": {str(k): int(hist[k]) for k in sorted(hist)},
    }


def _col_index(ref: str) -> int:
    letters = re.match(r"([A-Z]+)", ref).group(1)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _load_xlsx_with_refs(xlsx_path):
    """Reference-aware reader (uses each cell's `r` attribute) used only to verify
    that the positional src/xlsx_reader.py does not misalign columns on empty cells."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    out = {}
    with zipfile.ZipFile(xlsx_path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid2target = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("main:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//main:t", ns)))
        for s in wb.findall(".//main:sheet", ns):
            target = rid2target[s.attrib[rel_ns]].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            root = ET.fromstring(z.read(target))
            rows = []
            for row in root.findall(".//main:row", ns):
                d = {}
                for c in row.findall("main:c", ns):
                    v_el = c.find("main:v", ns)
                    val = v_el.text if v_el is not None else None
                    if c.attrib.get("t") == "s" and val is not None:
                        val = ss[int(val)]
                    elif c.attrib.get("t") == "inlineStr":
                        val = "".join(t.text or "" for t in c.findall(".//main:t", ns))
                    d[_col_index(c.attrib["r"])] = val
                rows.append(d)
            if not rows:
                out[s.attrib["name"]] = pd.DataFrame()
                continue
            ncol = max(max(r.keys(), default=-1) for r in rows) + 1
            mat = [[r.get(i) for i in range(ncol)] for r in rows]
            out[s.attrib["name"]] = pd.DataFrame(mat[1:], columns=mat[0])
    return out


def _image_stats(folder, names):
    size_mode = Counter()
    value_sets = Counter()
    n_empty = 0
    for n in names:
        with Image.open(os.path.join(folder, n)) as im:
            size_mode[f"{im.size[0]}x{im.size[1]} {im.mode}"] += 1
            arr = np.asarray(im)
        u = np.unique(arr)
        value_sets[str(u.tolist()) if u.size <= 4 else f"{u.size} distinct values"] += 1
        if u.size == 1 and u[0] == 0:
            n_empty += 1
    return {"size_mode": dict(size_mode), "value_sets": dict(value_sets), "n_all_zero": n_empty}


def _grey_range(folder, names):
    lo, hi, n_ch = 255, 0, Counter()
    for n in names:
        with Image.open(os.path.join(folder, n)) as im:
            arr = np.asarray(im)
        n_ch[1 if arr.ndim == 2 else arr.shape[2]] += 1
        lo, hi = min(lo, int(arr.min())), max(hi, int(arr.max()))
    return {"min_value": lo, "max_value": hi, "channels": {str(k): v for k, v in n_ch.items()}}


def _zenodo_record(cache_path):
    rec, source = None, None
    try:
        with urllib.request.urlopen(ZENODO_API, timeout=20) as r:
            d = json.load(r)
        m = d.get("metadata", {})
        rec = {
            "id": ZENODO_ID,
            "title": m.get("title"),
            "doi": m.get("doi") or d.get("doi"),
            "license": m.get("license"),
            "publication_date": m.get("publication_date"),
            "description_html": m.get("description"),
            "files": [f.get("key") for f in d.get("files", [])],
        }
        with open(cache_path, "w") as f:
            json.dump(rec, f, indent=1)
        source = "Zenodo REST API (live, cached to results/)"
    except Exception as e:  # noqa: BLE001
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                rec = json.load(f)
            source = f"cached copy (live fetch failed: {type(e).__name__})"
        else:
            source = f"unavailable ({type(e).__name__})"
    return rec, source


def _healthy_doc(desc_html):
    if not desc_html:
        return None
    txt = re.sub(r"<[^>]+>", " ", desc_html)
    txt = re.sub(r"\s+", " ", txt)
    m = re.search(r"Healthy\s+(Subject diagnosis[^)]*\))", txt)
    return m.group(1) if m else None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- main
def main(cfg):
    ds = cfg["data"]["dataset_dir"]
    res_dir = cfg.get("outputs", {}).get("results_dir", "results")
    os.makedirs(res_dir, exist_ok=True)
    label_col = cfg["data"].get("label_column", "Healthy")
    xlsx_path = os.path.join(ds, cfg["data"]["metadata_xlsx"])
    zip_path = os.path.join(os.path.dirname(ds.rstrip("/")), "Dataset.zip")
    C = {}
    anomalies = []

    # ---------------------------------------------------------------- 1. files
    folders = {}
    for sub in ["annotations", "images", "re-annotations"]:
        names = sorted(os.listdir(os.path.join(ds, sub)))
        folders[sub] = names
    top_entries = sorted(os.listdir(ds))
    C["files"] = {
        sub: {
            "n_files": len(n),
            "extensions": dict(Counter(os.path.splitext(x)[1].lower() for x in n)),
            "n_not_SPPII_pattern": sum(1 for x in n if not FNAME_PAT.match(x)),
        }
        for sub, n in folders.items()
    }
    C["files"]["dataset_dir_top_level_entries"] = top_entries
    ann, img, rea = (set(folders[k]) for k in ["annotations", "images", "re-annotations"])

    # zip
    zinfo = {"exists": os.path.exists(zip_path)}
    if zinfo["exists"]:
        with zipfile.ZipFile(zip_path) as z:
            members = [m for m in z.namelist() if not m.endswith("/")]
            crc_bad = z.testzip()
        per_dir = Counter(m.split("/")[1] if m.count("/") >= 2 else "(top-level file)" for m in members)
        zip_sets = {sub: {m.split("/")[-1] for m in members if m.split("/")[1:2] == [sub]}
                    for sub in folders}
        zinfo.update({
            "n_files": len(members),
            "files_per_subdir": dict(per_dir),
            "top_level_files": sorted(m for m in members if m.count("/") <= 1),
            "crc_test_first_bad_member": crc_bad,
            "filename_sets_identical_to_extracted_dir": {
                sub: zip_sets[sub] == set(folders[sub]) for sub in folders},
            "licence_like_members": sorted(m for m in members if LICENCE_PAT.search(m.split("/")[-1])),
            "data_xlsx_identical_to_extracted": None,
        })
        with zipfile.ZipFile(zip_path) as z:
            xm = [m for m in members if m.endswith("data.xlsx")]
            if xm:
                zinfo["data_xlsx_identical_to_extracted"] = (
                    hashlib.sha256(z.read(xm[0])).hexdigest() == _sha256(xlsx_path))
    C["zip"] = zinfo

    # ---------------------------------------------------------------- 2. sheets
    sheets = load_xlsx_sheets(xlsx_path)
    ref_sheets = _load_xlsx_with_refs(xlsx_path)
    reader_check = {}
    for name in sheets:
        a, b = sheets[name], ref_sheets.get(name)
        same_shape = b is not None and a.shape == b.shape and list(a.columns) == list(b.columns)
        n_diff, diff_cols, key_aff = None, {}, None
        if same_shape:
            dmat = a.fillna("<NA>") != b.fillna("<NA>")
            n_diff = int(dmat.values.sum())
            per_col = dmat.sum()
            diff_cols = {str(k): int(v) for k, v in per_col[per_col > 0].items()}
            key_aff = sorted(set(diff_cols) & set(KEY_COLUMNS + [label_col]))
        reader_check[name] = {"shape": list(a.shape), "same_shape_and_columns_as_ref_reader": same_shape,
                              "n_cells_differing_from_ref_reader": n_diff,
                              "differing_cells_per_column": diff_cols,
                              "key_or_label_columns_affected": key_aff}
        if not same_shape or n_diff:
            anomalies.append(
                f"src/xlsx_reader.py ignores cell references, so values after an empty cell shift left: "
                f"sheet {name}, {n_diff} cells in columns {list(diff_cols)} differ from a reference-aware "
                f"parse. Key/label columns affected: {key_aff or 'none'} (Filename/Set/Subject/Image ID/"
                f"{label_col} are safe; clinical lab columns from this reader must NOT be used). "
                f"audit.py uses the reference-aware parse.")
    C["xlsx"] = {"sheets": list(sheets), "reader_check": reader_check,
                 "columns": {k: list(v.columns) for k, v in sheets.items()}}
    S = ref_sheets["Subjects"].copy()  # reference-aware (identical if check passes)
    I = ref_sheets["Images"].copy()
    for df in (S, I):
        df["_set"] = df["Set ID"].map(_to_int)
        df["_subj"] = df["Subject ID"].map(_to_int)
        df["_lab"] = df[label_col].map(_to_int)
    I["_img"] = I["Image ID"].map(_to_int)

    # filename matching
    sheet_fn = I["Filename"].astype(str).tolist()
    sfn = set(sheet_fn)
    C["filename_matching"] = {
        "n_sheet_rows": len(sheet_fn),
        "n_duplicate_filenames_in_sheet": len(sheet_fn) - len(sfn),
        "images_and_annotations_identical_sets": img == ann,
        "n_images_without_annotation": len(img - ann),
        "n_annotations_without_image": len(ann - img),
        "n_sheet_filenames_missing_from_images": len(sfn - img),
        "n_sheet_filenames_missing_from_annotations": len(sfn - ann),
        "n_image_files_not_in_sheet": len(img - sfn),
        "n_annotation_files_not_in_sheet": len(ann - sfn),
    }
    # filename code vs ID columns
    mism = Counter()
    for fn, s, p, i in zip(I["Filename"], I["_set"], I["_subj"], I["_img"]):
        m = FNAME_PAT.match(str(fn))
        if not m:
            mism["unparseable"] += 1
            continue
        mism["set"] += int(m.group(1)) != s
        mism["subject"] += int(m.group(2)) != p
        mism["image"] += int(m.group(3)) != i
    C["filename_matching"]["n_filename_code_vs_ID_column_mismatches"] = {
        k: int(mism[k]) for k in ["unparseable", "set", "subject", "image"]}
    C["filename_matching"]["n_duplicate_(set,subject,image)_in_sheet"] = int(
        I.duplicated(["_set", "_subj", "_img"]).sum())

    # ---------------------------------------------------------------- 3. image stats
    C["image_stats"] = {
        "annotations": _image_stats(os.path.join(ds, "annotations"), folders["annotations"]),
        "re-annotations": _image_stats(os.path.join(ds, "re-annotations"), folders["re-annotations"]),
    }
    im_sm = Counter()
    for n in folders["images"]:
        with Image.open(os.path.join(ds, "images", n)) as im:
            im_sm[f"{im.size[0]}x{im.size[1]} {im.mode}"] += 1
    C["image_stats"]["images"] = {"size_mode": dict(im_sm),
                                  **_grey_range(os.path.join(ds, "images"), folders["images"])}
    # size agreement image vs annotation
    n_size_mismatch = 0
    for n in sorted(img & ann):
        with Image.open(os.path.join(ds, "images", n)) as a, Image.open(os.path.join(ds, "annotations", n)) as b:
            n_size_mismatch += a.size != b.size
    C["image_stats"]["n_image_annotation_size_mismatch"] = n_size_mismatch

    # ---------------------------------------------------------------- 4. subjects
    S_keys = list(zip(S["_set"], S["_subj"]))
    I_keys = set(zip(I["_set"], I["_subj"]))
    sk = set(S_keys)
    C["subjects"] = {
        "n_rows_Subjects_sheet": len(S),
        "n_unique_subject_keys_Subjects_sheet": len(sk),
        "n_duplicate_keys_Subjects_sheet": len(S_keys) - len(sk),
        "n_unique_subject_keys_Images_sheet": len(I_keys),
        "n_Images_keys_not_in_Subjects": len(I_keys - sk),
        "n_Subjects_keys_without_images": len(sk - I_keys),
        "n_unique_Subject_ID_values_ignoring_Set": int(S["_subj"].nunique()),
        "n_Subject_ID_values_shared_by_both_Sets": len(
            set(S.loc[S["_set"] == 1, "_subj"]) & set(S.loc[S["_set"] == 2, "_subj"])),
        "subjects_per_set": {str(k): int(v) for k, v in sorted(Counter(s for s, _ in sk).items())},
        "images_per_set": {str(k): int(v) for k, v in sorted(Counter(I["_set"]).items())},
    }
    ips = I.groupby(["_set", "_subj"]).size()
    C["images_per_subject"] = {"overall": _dist(ips.values)}
    for s in sorted(I["_set"].dropna().unique()):
        C["images_per_subject"][f"set_{int(s)}"] = _dist(ips.loc[int(s)].values)
    # image IDs contiguous 1..n within subject?
    n_noncontig = sum(
        1 for _, g in I.groupby(["_set", "_subj"])
        if sorted(g["_img"].tolist()) != list(range(1, len(g) + 1)))
    C["images_per_subject"]["n_subjects_with_noncontiguous_image_ids"] = n_noncontig

    # ---------------------------------------------------------------- 5. label (aggregate only)
    zen, zen_src = _zenodo_record(os.path.join(res_dir, "zenodo_18779434_metadata.json"))
    doc = _healthy_doc(zen.get("description_html") if zen else None)
    lab = {
        "column": label_col,
        "distinct_values_Subjects_sheet": {str(k): int(v) for k, v in
                                           sorted(Counter(S[label_col].astype(str)).items())},
        "distinct_values_Images_sheet": {str(k): int(v) for k, v in
                                         sorted(Counter(I[label_col].astype(str)).items())},
        "n_missing_Subjects_sheet": int(S["_lab"].isna().sum()),
        "documented_coding": doc,
        "documentation_source": f"Zenodo record {ZENODO_ID} description, via {zen_src}" if doc else None,
    }
    # data-internal plausibility: diabetes duration ('Course') and HbA1c by label value (group-level)
    plaus = {}
    for v in sorted(S["_lab"].dropna().unique()):
        g = S[S["_lab"] == v]
        course = pd.to_numeric(g.get("Course"), errors="coerce")
        hba = pd.to_numeric(g.get("HBA1C"), errors="coerce")
        fbg = pd.to_numeric(g.get("FBG"), errors="coerce")
        plaus[str(int(v))] = {
            "n_subjects": int(len(g)),
            "Course_n_nonmissing": int(course.notna().sum()),
            "Course_n_gt0": int((course > 0).sum()),
            "HBA1C_n_nonmissing": int(hba.notna().sum()),
            "HBA1C_median": None if hba.notna().sum() == 0 else round(float(hba.median()), 2),
            "FBG_median": None if fbg.notna().sum() == 0 else round(float(fbg.median()), 2),
        }
    lab["group_level_plausibility_by_value"] = plaus
    vals = set(int(v) for v in S["_lab"].dropna().unique())
    meaning = {"1": "healthy", "0": "diabetic"} if doc and "1 = healthy" in doc and "0 = diabetic" in doc else None
    lab["meaning"] = meaning
    lab["coding_confirmed"] = bool(meaning) and vals <= {0, 1}

    # subjects per Set x status
    sxs = Counter()
    for s, v in zip(S["_set"], S["_lab"]):
        name = meaning.get(str(v), f"value_{v}") if meaning else f"value_{v}"
        sxs[(s, name)] += 1
    groups = sorted({g for _, g in sxs})
    lab["subjects_per_set_x_status"] = {
        f"set_{int(s)}": {g: int(sxs[(s, g)]) for g in groups} for s in sorted({s for s, _ in sxs})}
    ixs = Counter()
    for s, v in zip(I["_set"], I["_lab"]):
        ixs[(s, meaning.get(str(v), f"value_{v}") if meaning else f"value_{v}")] += 1
    lab["images_per_set_x_status"] = {
        f"set_{int(s)}": {g: int(ixs[(s, g)]) for g in groups} for s in sorted({s for s, _ in ixs})}

    # consistency Subjects vs Images sheet (count only)
    s_lab = dict(zip(S_keys, S["_lab"]))
    n_incons, n_multi = 0, 0
    for key, g in I.groupby(["_set", "_subj"]):
        u = set(g["_lab"].tolist())
        n_multi += len(u) > 1
        n_incons += (len(u) != 1) or (key not in s_lab) or (next(iter(u)) != s_lab[key])
    lab["n_subjects_label_inconsistent_between_sheets"] = int(n_incons)
    lab["n_subjects_with_multiple_label_values_in_Images_sheet"] = int(n_multi)
    del s_lab

    min_g = cfg["clinical"]["min_subjects_per_group"]
    cset = cfg["clinical"]["set_id"]
    gcounts = lab["subjects_per_set_x_status"].get(f"set_{cset}", {})
    lab["prereg_step5_rule"] = {
        "set": cset, "min_subjects_per_group": min_g,
        "group_counts": gcounts,
        "each_group_ge_min": bool(gcounts) and all(v >= min_g for v in gcounts.values())
                             and len(gcounts) == 2,
    }
    lab["prereg_step5_rule"]["step5_mode"] = (
        "inferential" if lab["prereg_step5_rule"]["each_group_ge_min"] else "descriptive only")
    C["label"] = lab

    # ---------------------------------------------------------------- 6. re-annotations
    rset = Counter()
    for n in folders["re-annotations"]:
        m = FNAME_PAT.match(n)
        rset[m.group(1) if m else "unparseable"] += 1
    r_subj = {(int(FNAME_PAT.match(n).group(1)), int(FNAME_PAT.match(n).group(2)))
              for n in folders["re-annotations"] if FNAME_PAT.match(n)}
    n_same_size = 0
    for n in sorted(rea & ann):
        with Image.open(os.path.join(ds, "re-annotations", n)) as a, Image.open(os.path.join(ds, "annotations", n)) as b:
            n_same_size += a.size == b.size
    C["re_annotations"] = {
        "n_files": len(rea),
        "per_set": {f"set_{k}": int(v) for k, v in sorted(rset.items())},
        "n_with_matching_annotation": len(rea & ann),
        "n_without_matching_annotation": len(rea - ann),
        "n_in_Images_sheet": len(rea & sfn),
        "n_distinct_subjects_covered": len(r_subj),
        "n_same_size_as_annotation": n_same_size,
    }

    # ---------------------------------------------------------------- 7. licence
    lic_files_dir = []
    for root, _, files in os.walk(ds):
        lic_files_dir += [os.path.relpath(os.path.join(root, f), ds) for f in files if LICENCE_PAT.search(f)]
    lic_files_parent = [f for f in os.listdir(os.path.dirname(ds.rstrip("/"))) if LICENCE_PAT.search(f)]
    zl = zen.get("license") if zen else None
    zl_id = zl.get("id") if isinstance(zl, dict) else zl
    C["licence"] = {
        "licence_files_in_dataset_dir": sorted(lic_files_dir),
        "licence_files_next_to_dataset": sorted(lic_files_parent),
        "licence_files_in_zip": zinfo.get("licence_like_members", []),
        "zenodo_record": ZENODO_ID,
        "zenodo_title": zen.get("title") if zen else None,
        "zenodo_license_id": zl_id,
        "zenodo_source": zen_src,
        "status": (f"{zl_id.upper()} confirmed from Zenodo record metadata (no licence file shipped "
                   "with the local data)" if zl_id else "UNVERIFIED"),
    }
    if not lic_files_dir and not zinfo.get("licence_like_members"):
        anomalies.append("no licence/README file inside the dataset dir or zip; licence known only from Zenodo")
    if zen and zen.get("description_html"):
        txt = re.sub(r"<[^>]+>", " ", zen["description_html"])
        m = re.search(r"includes\s+(\d+)\s+images selected from each of Set1 and Set2", txt)
        if m:
            C["re_annotations"]["zenodo_documented_per_set"] = int(m.group(1))

    # ---------------------------------------------------------------- anomalies
    fm = C["filename_matching"]
    if not fm["images_and_annotations_identical_sets"] or fm["n_sheet_filenames_missing_from_annotations"] \
            or fm["n_annotation_files_not_in_sheet"]:
        anomalies.append("filename sets differ between images/annotations/Images sheet")
    if any(fm["n_filename_code_vs_ID_column_mismatches"].values()):
        anomalies.append("filename SPPII code disagrees with Set/Subject/Image ID columns for some rows")
    for k in ["annotations", "re-annotations"]:
        vs = C["image_stats"][k]["value_sets"]
        if set(vs) - {"[0, 255]"}:
            anomalies.append(f"{k}: mask value sets other than {{0,255}}: {vs}")
        if C["image_stats"][k]["n_all_zero"]:
            anomalies.append(f"{k}: {C['image_stats'][k]['n_all_zero']} all-zero masks")
    if len(C["image_stats"]["annotations"]["size_mode"]) > 1:
        anomalies.append("annotations: more than one size/mode")
    if lab["n_subjects_label_inconsistent_between_sheets"]:
        anomalies.append("Healthy inconsistent between Subjects and Images sheets for some subjects")
    if C["subjects"]["n_Images_keys_not_in_Subjects"] or C["subjects"]["n_Subjects_keys_without_images"]:
        anomalies.append("subject keys differ between Subjects and Images sheets")
    if C["subjects"]["n_Subject_ID_values_shared_by_both_Sets"]:
        anomalies.append(f"{C['subjects']['n_Subject_ID_values_shared_by_both_Sets']} Subject ID values occur "
                         "in both Sets (expected; key must be (Set ID, Subject ID), not Subject ID alone)")
    if n_noncontig:
        anomalies.append(f"{n_noncontig} subjects have non-contiguous Image IDs")
    if not lab["coding_confirmed"]:
        anomalies.append("Healthy coding NOT confirmed from documentation")
    zd = C["re_annotations"].get("zenodo_documented_per_set")
    if zd is not None and any(v != zd for v in rset.values()):
        anomalies.append("re-annotation per-Set counts differ from Zenodo documentation")
    extra_top = [e for e in top_entries if e not in ("images", "annotations", "data.xlsx")]
    if zen and "re-annotations" in extra_top:
        anomalies.append("Zenodo user guide says 'two folders and an Excel file' but a third folder "
                         "'re-annotations' exists (it is described later in the same guide) - documentation nit")
    C["anomalies"] = anomalies

    # ---------------------------------------------------------------- write
    with open(os.path.join(res_dir, "audit_counts.json"), "w") as f:
        json.dump(C, f, indent=1, default=str)
    with open(os.path.join(res_dir, "audit_report.md"), "w") as f:
        f.write(_report(C))
    print(f"audit: wrote {res_dir}/audit_report.md and {res_dir}/audit_counts.json "
          f"({len(anomalies)} anomalies/notes)")
    return C


def _report(C):
    L = ["# Step 1 — Data audit (aggregate counts only)", "",
         "Generated by `src/audit.py`. Contains **only aggregate counts**; no per-image or",
         "per-subject label is written anywhere.", ""]
    f = C["files"]
    L += ["## Files", "| folder | files | extensions | names not matching SPPII.png |", "|---|---|---|---|"]
    for k in ["annotations", "images", "re-annotations"]:
        L.append(f"| {k} | {f[k]['n_files']} | {f[k]['extensions']} | {f[k]['n_not_SPPII_pattern']} |")
    L += ["", f"Top-level entries of Dataset/: {f['dataset_dir_top_level_entries']}", ""]
    z = C["zip"]
    if z.get("exists"):
        L += [f"Dataset.zip: {z['n_files']} files; per subdir {z['files_per_subdir']}; CRC test first bad "
              f"member: {z['crc_test_first_bad_member']}; filename sets identical to extracted dir: "
              f"{z['filename_sets_identical_to_extracted_dir']}; data.xlsx identical: "
              f"{z['data_xlsx_identical_to_extracted']}.", ""]
    L += ["## Filename matching", ""] + [f"- {k}: {v}" for k, v in C["filename_matching"].items()] + [""]
    L += ["## xlsx", f"Sheets: {C['xlsx']['sheets']}", ""]
    L += [f"- {k}: {v}" for k, v in C["xlsx"]["reader_check"].items()] + [""]
    L += ["## Image sizes / modes / mask values", ""]
    for k, v in C["image_stats"].items():
        L.append(f"- {k}: {v}")
    L += ["", "## Subjects", ""] + [f"- {k}: {v}" for k, v in C["subjects"].items()] + [""]
    L += ["## Images per subject", "| scope | n subjects | min | median | max | mean | histogram (n_images: n_subjects) |",
          "|---|---|---|---|---|---|---|"]
    for k, d in C["images_per_subject"].items():
        if isinstance(d, dict):
            L.append(f"| {k} | {d['n']} | {d['min']} | {d['median']} | {d['max']} | {d['mean']} | {d['histogram']} |")
    L += ["", f"Subjects with non-contiguous Image IDs: "
          f"{C['images_per_subject']['n_subjects_with_noncontiguous_image_ids']}", ""]
    lab = C["label"]
    L += ["## Diabetic status (`Healthy`) — group counts only", "",
          f"- distinct values (Subjects sheet, value: n subjects): {lab['distinct_values_Subjects_sheet']}",
          f"- distinct values (Images sheet, value: n images): {lab['distinct_values_Images_sheet']}",
          f"- missing in Subjects sheet: {lab['n_missing_Subjects_sheet']}",
          f"- documented coding: \"{lab['documented_coding']}\" ({lab['documentation_source']})",
          f"- meaning used: {lab['meaning']}; coding confirmed: {lab['coding_confirmed']}",
          f"- group-level plausibility (by raw value): {lab['group_level_plausibility_by_value']}",
          "", "| Set | " + " | ".join(next(iter(lab['subjects_per_set_x_status'].values())).keys()) + " |",
          "|---|" + "---|" * len(next(iter(lab['subjects_per_set_x_status'].values())))]
    for s, d in lab["subjects_per_set_x_status"].items():
        L.append(f"| {s} (subjects) | " + " | ".join(str(v) for v in d.values()) + " |")
    for s, d in lab["images_per_set_x_status"].items():
        L.append(f"| {s} (images) | " + " | ".join(str(v) for v in d.values()) + " |")
    r = lab["prereg_step5_rule"]
    L += ["", f"- subjects whose label is inconsistent between Subjects and Images sheets: "
          f"{lab['n_subjects_label_inconsistent_between_sheets']}",
          f"- PREREG step-5 rule (Set {r['set']}, each group >= {r['min_subjects_per_group']}): "
          f"{r['group_counts']} -> each_group_ge_min = {r['each_group_ge_min']} -> step 5 **{r['step5_mode']}**", ""]
    L += ["## Re-annotations", ""] + [f"- {k}: {v}" for k, v in C["re_annotations"].items()] + [""]
    L += ["## Licence", ""] + [f"- {k}: {v}" for k, v in C["licence"].items()] + [""]
    L += ["## Anomalies / notes", ""] + ([f"- {a}" for a in C["anomalies"]] or ["- none"]) + [""]
    return "\n".join(L)


if __name__ == "__main__":
    import yaml
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    with open(os.path.join(here, "config.yaml")) as fh:
        _cfg = yaml.safe_load(fh)
    os.chdir(here)
    sys.path.insert(0, here)
    main(_cfg)
