import json
import os
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import yaml

from src.arc_cnn import CurvatureSteeredCNN
from src.eval_metrics import compute_broken_components, compute_cldice, compute_dice
from src.geometry import extract_skeleton_segments, inscribed_circle_mask, rotate_mask
from src.losses import BCEDiceClDiceLoss
from src.metrics import compute_image_metrics
from src.stats import compute_icc_2_1
from src.unet import MatchedUNet


class CCMSegDataset(Dataset):
    def __init__(
        self,
        filenames: list[str],
        img_dir: str,
        ann_dir: str,
        crop_size: int | None = 192,
        augment: bool = True,
        seed: int = 42,
    ):
        self.filenames = filenames
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        fname = self.filenames[idx]
        img = np.array(Image.open(os.path.join(self.img_dir, fname)).convert("RGB"), dtype=np.float32) / 255.0
        mask = (np.array(Image.open(os.path.join(self.ann_dir, fname))) > 0).astype(np.float32)

        if self.crop_size is not None:
            H, W, _ = img.shape
            ch = self.crop_size
            # Bias 75% of crops to center on a foreground pixel so nerves are present
            if self.rng.random() < 0.75 and mask.sum() > 0:
                ys, xs = np.where(mask > 0.5)
                pick = int(self.rng.integers(0, len(ys)))
                cy, cx = int(ys[pick]), int(xs[pick])
                y0 = int(np.clip(cy - ch // 2 + int(self.rng.integers(-24, 25)), 0, H - ch))
                x0 = int(np.clip(cx - ch // 2 + int(self.rng.integers(-24, 25)), 0, W - ch))
            else:
                y0 = int(self.rng.integers(0, H - ch + 1))
                x0 = int(self.rng.integers(0, W - ch + 1))
            img = img[y0 : y0 + ch, x0 : x0 + ch]
            mask = mask[y0 : y0 + ch, x0 : x0 + ch]

        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k > 0:
                img = np.rot90(img, k=k, axes=(0, 1)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
            if self.rng.random() < 0.5:
                img = np.flip(img, axis=1).copy()
                mask = np.flip(mask, axis=1).copy()

        # [3, H, W], [1, H, W]
        img_t = torch.from_numpy(img.transpose(2, 0, 1))
        mask_t = torch.from_numpy(mask[None, :, :])
        return img_t, mask_t, fname


def build_model(model_name: str, cfg: dict) -> torch.nn.Module:
    mcfg = cfg["model"]
    if model_name in ("zero", "learned_const", "estimated"):
        return CurvatureSteeredCNN(
            in_channels=mcfg["in_channels"],
            channels=mcfg["channels"],
            n_layers=mcfg["n_layers"],
            n_orientations=mcfg["n_orientations"],
            s_points=mcfg["s_points"],
            n_points=mcfg["n_points"],
            kappa_mode=model_name,
            kmax=mcfg["kmax"],
            j_candidates=mcfg["j_candidates"],
            use_checkpoint=mcfg["use_checkpoint"],
        )
    elif model_name == "unet":
        return MatchedUNet(
            in_channels=mcfg["in_channels"],
            base_channels=mcfg["unet_base_channels"],
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def profile_one_step(cfg: dict, device: torch.device) -> dict:
    """Profile 1 forward+backward step on 192x192 batch=2 with AMP + checkpointing."""
    model = build_model("estimated", cfg).to(device)
    model.train()
    B = cfg["training"]["batch_size"]
    C_in = cfg["model"]["in_channels"]
    H = W = cfg["training"]["crop_size"]
    x = torch.randn(B, C_in, H, W, device=device)
    y = (torch.rand(B, 1, H, W, device=device) > 0.9).float()
    crit = BCEDiceClDiceLoss(lambda_cldice=cfg["training"]["lambda_cldice"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and cfg["training"]["amp"]))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and cfg["training"]["amp"])):
        logits = model(x)
        loss = crit(logits, y)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        peak_mb = 0.0
    dt = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    assert peak_mb < 5120.0, f"Peak memory {peak_mb:.1f} MB exceeds 5 GB limit!"
    return {"n_params": n_params, "step_time_s": dt, "peak_mem_mb": peak_mb}


def evaluate_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp: bool = True):
    model.eval()
    dices, cldices, brokens = [], [], []
    with torch.no_grad():
        for bx, by, _ in loader:
            bx = bx.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and amp)):
                probs = torch.sigmoid(model(bx)).float().cpu().numpy()
            gts = by.numpy()
            for p, g in zip(probs, gts):
                pb = p[0] > 0.5
                gb = g[0] > 0.5
                dices.append(compute_dice(pb, gb))
                cldices.append(compute_cldice(pb, gb))
                brokens.append(compute_broken_components(pb, gb))
    return {
        "dice": float(np.mean(dices)),
        "cldice": float(np.mean(cldices)),
        "broken_components": float(np.mean(brokens)),
    }


def evaluate_rotation_tortuosity_icc(
    model: torch.nn.Module,
    filenames: list[str],
    img_dir: str,
    device: torch.device,
    amp: bool = True,
    angles: list[int] | None = None,
) -> float:
    """Measure ICC(2,1) of predicted mask mean_abs_curvature across rotation angles."""
    if angles is None:
        angles = [0, 30, 45, 90, 180]
    model.eval()
    circle_roi = inscribed_circle_mask((384, 384))
    mat = []
    with torch.no_grad():
        for fname in filenames[:20]:  # 20 test images for fast rotation stability eval
            pil_img = Image.open(os.path.join(img_dir, fname)).convert("RGB")
            row_vals = []
            for ang in angles:
                rot_pil = pil_img if ang == 0 else pil_img.rotate(ang, resample=Image.BILINEAR)
                arr = np.array(rot_pil, dtype=np.float32) / 255.0
                t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and amp)):
                    prob = torch.sigmoid(model(t)).float().cpu().numpy()[0, 0]
                pred_mask = (prob > 0.5) & circle_roi
                _, segs = extract_skeleton_segments(pred_mask, min_length=20.0)
                m = compute_image_metrics(segs, s_per_point=4.0, turning_angle_sigma=4.0)
                row_vals.append(m["mean_abs_curvature"])
            if all(np.isfinite(row_vals)):
                mat.append(row_vals)
    if len(mat) < 3:
        return float("nan")
    icc, _ = compute_icc_2_1(np.array(mat, dtype=np.float64))
    return icc


def train_one_run(
    model_name: str,
    seed: int,
    cfg: dict,
    splits: dict,
    device: torch.device,
    epochs_override: int | None = None,
    subset_train: int | None = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds_dir = cfg["data"]["dataset_dir"]
    img_dir = os.path.join(ds_dir, cfg["data"]["images_subdir"])
    ann_dir = os.path.join(ds_dir, cfg["data"]["annotations_subdir"])

    train_files = splits["images"]["train"][:subset_train] if subset_train else splits["images"]["train"]
    val_files = splits["images"]["val"]

    train_ds = CCMSegDataset(
        train_files, img_dir, ann_dir,
        crop_size=cfg["training"]["crop_size"], augment=True, seed=seed,
    )
    val_ds = CCMSegDataset(
        val_files, img_dir, ann_dir,
        crop_size=None, augment=False, seed=seed,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    model = build_model(model_name, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    epochs = epochs_override if epochs_override is not None else cfg["training"]["epochs"]
    accum = cfg["training"]["grad_accum_steps"]
    amp = (device.type == "cuda") and cfg["training"]["amp"]

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = BCEDiceClDiceLoss(lambda_cldice=cfg["training"]["lambda_cldice"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ckpt_dir = cfg["training"]["checkpoints_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{model_name}_seed{seed}.pt")
    best_path = os.path.join(ckpt_dir, f"{model_name}_seed{seed}_best.pt")

    start_epoch = 0
    best_val_cldice = -1.0
    no_improve = 0
    if os.path.exists(ckpt_path) and subset_train is None and epochs_override is None:
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch = state["epoch"] + 1
        best_val_cldice = state["best_val_cldice"]
        no_improve = state["no_improve"]

    epoch_times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, (bx, by, _) in enumerate(train_loader):
            bx, by = bx.to(device), by.to(device)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(bx)
                loss = crit(logits, by) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        sched.step()
        ep_time = time.perf_counter() - t0
        epoch_times.append(ep_time)

        val_m = evaluate_loader(model, val_loader, device, amp=amp)
        if val_m["cldice"] > best_val_cldice:
            best_val_cldice = val_m["cldice"]
            no_improve = 0
            if subset_train is None and epochs_override is None:
                torch.save(model.state_dict(), best_path)
        else:
            no_improve += 1

        if subset_train is None and epochs_override is None:
            torch.save(
                {
                    "epoch": ep,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "best_val_cldice": best_val_cldice,
                    "no_improve": no_improve,
                },
                ckpt_path,
            )

        print(
            f"[{model_name} s={seed}] ep {ep+1}/{epochs} ({ep_time:.1f}s): "
            f"val_clDice={val_m['cldice']:.4f}, val_Dice={val_m['dice']:.4f}, best={best_val_cldice:.4f}",
            flush=True,
        )
        if subset_train is None and no_improve >= cfg["training"]["early_stop_patience"]:
            print(f"Early stopping at epoch {ep+1}", flush=True)
            break

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "model": model_name,
        "seed": seed,
        "n_params": n_params,
        "mean_epoch_time_s": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "peak_mem_mb": peak_mb,
        "best_val_cldice": best_val_cldice,
        "best_path": best_path,
    }
