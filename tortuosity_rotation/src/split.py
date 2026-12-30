import json
import os
import numpy as np
import yaml
from src.data_loader import load_dataset_metadata


def create_splits(config_path: str = "config.yaml", out_path: str = "splits.json") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seed"]
    subjs, imgs = load_dataset_metadata(cfg)
    ds_dir = cfg["data"]["dataset_dir"]
    img_dir = os.path.join(ds_dir, cfg["data"]["images_subdir"])
    ann_dir = os.path.join(ds_dir, cfg["data"]["annotations_subdir"])

    disk_imgs = set(os.listdir(img_dir))
    disk_anns = set(os.listdir(ann_dir))
    assert len(disk_imgs) == 410 and len(disk_anns) == 410
    assert disk_imgs == disk_anns == set(imgs["Filename"])

    rng = np.random.default_rng(seed)
    subjs["strata"] = subjs["Set ID"].astype(str) + "_" + subjs["Healthy"].astype(str)

    train_subjs, val_subjs, test_subjs = [], [], []
    for _, grp in subjs.groupby("strata", sort=True):
        keys = sorted(grp["subject_key"].tolist())
        rng.shuffle(keys)
        n = len(keys)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        train_subjs.extend(keys[:n_train])
        val_subjs.extend(keys[n_train : n_train + n_val])
        test_subjs.extend(keys[n_train + n_val :])

    train_set, val_set, test_set = set(train_subjs), set(val_subjs), set(test_subjs)
    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0
    assert len(train_set | val_set | test_set) == len(subjs)

    def files_for(s_set):
        sub = imgs[imgs["subject_key"].isin(s_set)]
        return sorted(sub["Filename"].tolist())

    splits = {
        "seed": seed,
        "stratified_by": "Set ID + Healthy",
        "counts": {
            "train_subjects": len(train_set),
            "val_subjects": len(val_set),
            "test_subjects": len(test_set),
            "train_images": len(files_for(train_set)),
            "val_images": len(files_for(val_set)),
            "test_images": len(files_for(test_set)),
        },
        "subjects": {
            "train": sorted(train_set),
            "val": sorted(val_set),
            "test": sorted(test_set),
        },
        "images": {
            "train": files_for(train_set),
            "val": files_for(val_set),
            "test": files_for(test_set),
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits


if __name__ == "__main__":
    sp = create_splits()
    print("Created splits.json:", sp["counts"])
