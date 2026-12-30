import math
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, TensorDataset

from src.arc_cnn import CurvatureSteeredCNN
from src.eval_metrics import compute_cldice, compute_dice
from src.losses import BCEDiceClDiceLoss


def generate_synthetic_sample_variants(
    rng: np.random.Generator,
    H: int = 96,
    W: int = 96,
    n_orientations: int = 8,
    noise_std: float = 0.40,
):
    """
    Generate synthetic image + GT mask + 3 oracle kappa variants:
      (a) current oracle (0 off fibres)
      (b) nearest-fibre kappa extended to every pixel & orientation
      (c) smooth random background matched to kappa distribution
    """
    yy, xx = np.mgrid[:H, :W]
    gt_mask = np.zeros((H, W), dtype=np.float32)
    img_signal = np.zeros((H, W), dtype=np.float32)

    # For (a) on-fibre only
    kappa_a = np.zeros((H, W), dtype=np.float32)
    phi_a = np.zeros((H, W), dtype=np.float32)
    best_d2_tube = np.full((H, W), np.inf, dtype=np.float32)

    # For (b) nearest fibre anywhere
    kappa_b = np.zeros((H, W), dtype=np.float32)
    phi_b = np.zeros((H, W), dtype=np.float32)
    best_d2_all = np.full((H, W), np.inf, dtype=np.float32)

    n_curves = rng.integers(2, 4)
    curve_kappas = []
    for _ in range(n_curves):
        R = float(rng.uniform(16.0, 40.0))
        sign = float(rng.choice([-1.0, 1.0]))
        kappa = sign / R
        curve_kappas.append(kappa)
        cx = float(rng.uniform(12.0, W - 12.0))
        cy = float(rng.uniform(12.0, H - 12.0))
        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        arc_len = float(rng.uniform(45.0, 80.0))

        n_pts = 200
        s_vals = np.linspace(-arc_len / 2.0, arc_len / 2.0, n_pts)
        gap_mask = np.ones(n_pts, dtype=bool)
        if rng.random() < 0.95:
            g_center = rng.uniform(-arc_len * 0.25, arc_len * 0.25)
            g_half = rng.uniform(5.5, 9.0)
            gap_mask &= np.abs(s_vals - g_center) > g_half

        for idx, s in enumerate(s_vals):
            ang = th0 + kappa * s
            px = cx + R * math.cos(ang)
            py = cy + R * math.sin(ang)
            tx = -sign * math.sin(ang)
            ty = sign * math.cos(ang)
            phi = math.atan2(ty, tx)

            d2 = (xx - px) ** 2 + (yy - py) ** 2
            tube = d2 <= (1.35 ** 2)
            gt_mask[tube] = 1.0
            if gap_mask[idx]:
                img_signal[tube] = 1.0

            closer_tube = tube & (d2 < best_d2_tube)
            best_d2_tube[closer_tube] = d2[closer_tube]
            kappa_a[closer_tube] = kappa
            phi_a[closer_tube] = phi

            closer_all = d2 < best_d2_all
            best_d2_all[closer_all] = d2[closer_all]
            kappa_b[closer_all] = kappa
            phi_b[closer_all] = phi

    img = img_signal + rng.normal(0.0, noise_std, size=(H, W)).astype(np.float32)

    # For (c): smooth random background drawn from same |kappa| distribution, spatially smooth at fibre scale
    raw_bg_R = rng.uniform(16.0, 40.0, size=(H, W))
    raw_bg_sign = rng.choice([-1.0, 1.0], size=(H, W))
    raw_bg_kap = (raw_bg_sign / raw_bg_R).astype(np.float32)
    smooth_bg_kap = gaussian_filter(raw_bg_kap, sigma=3.0)
    # Rescale to match on-fibre std
    target_std = float(np.std(kappa_a[gt_mask > 0.5])) if np.any(gt_mask > 0.5) else 0.04
    cur_std = float(np.std(smooth_bg_kap))
    if cur_std > 1e-8:
        smooth_bg_kap = smooth_bg_kap * (target_std / cur_std)

    bg_phi_x = gaussian_filter(rng.normal(0, 1, (H, W)).astype(np.float32), sigma=3.0)
    bg_phi_y = gaussian_filter(rng.normal(0, 1, (H, W)).astype(np.float32), sigma=3.0)
    smooth_bg_phi = np.arctan2(bg_phi_y, bg_phi_x)

    on_fibre = gt_mask > 0.5
    kappa_c = np.where(on_fibre, kappa_a, smooth_bg_kap)
    phi_c = np.where(on_fibre, phi_a, smooth_bg_phi)

    thetas = np.arange(n_orientations, dtype=np.float32) * (math.pi / n_orientations)

    def to_oriented(k_map, p_map, mask_only=False):
        out = np.zeros((n_orientations, H, W), dtype=np.float32)
        for i, th in enumerate(thetas):
            align = np.sign(np.cos(th - p_map))
            align[align == 0] = 1.0
            vals = k_map * align
            if mask_only:
                vals = np.where(on_fibre, vals, 0.0)
            out[i] = vals
        return out

    orc_a = to_oriented(kappa_a, phi_a, mask_only=True)
    orc_b = to_oriented(kappa_b, phi_b, mask_only=False)
    orc_c = to_oriented(kappa_c, phi_c, mask_only=False)
    return img[None, :, :], gt_mask[None, :, :], orc_a, orc_b, orc_c


def build_dataset_variants(n_samples: int, seed: int):
    rng = np.random.default_rng(seed)
    imgs, gts, oa, ob, oc = [], [], [], [], []
    for _ in range(n_samples):
        im, gt, a, b, c = generate_synthetic_sample_variants(rng)
        imgs.append(im)
        gts.append(gt)
        oa.append(a)
        ob.append(b)
        oc.append(c)
    return (
        torch.from_numpy(np.stack(imgs)),
        torch.from_numpy(np.stack(gts)),
        torch.from_numpy(np.stack(oa)),
        torch.from_numpy(np.stack(ob)),
        torch.from_numpy(np.stack(oc)),
    )


def train_kappa_probe(tr_k: torch.Tensor, tr_y: torch.Tensor, va_k: torch.Tensor, va_y: torch.Tensor, device: torch.device):
    """Train a small CNN probe that predicts GT mask from oracle kappa ALONE (no image)."""
    torch.manual_seed(0)
    probe = nn.Sequential(
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(16, 16, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(16, 1, kernel_size=1),
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3)
    crit = BCEDiceClDiceLoss(lambda_cldice=0.5, skel_iters=6)
    loader = DataLoader(TensorDataset(tr_k, tr_y), batch_size=4, shuffle=True)

    for _ in range(15):
        probe.train()
        for bk, by in loader:
            bk, by = bk.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(probe(bk), by)
            loss.backward()
            opt.step()

    probe.eval()
    dices, cldices = [], []
    with torch.no_grad():
        probs = torch.sigmoid(probe(va_k.to(device))).cpu().numpy()
        gts = va_y.numpy()
        for p, g in zip(probs, gts):
            dices.append(compute_dice(p[0] > 0.5, g[0] > 0.5))
            cldices.append(compute_cldice(p[0] > 0.5, g[0] > 0.5))
    return float(np.mean(dices)), float(np.mean(cldices))


def run_step1():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_x, tr_y, tr_a, tr_b, tr_c = build_dataset_variants(64, seed=1000)
    va_x, va_y, va_a, va_b, va_c = build_dataset_variants(24, seed=2000)

    print("=== Mask-from-kappa-ALONE Probe ===")
    probe_rows = []
    for name, tk, vk in [("a_current", tr_a, va_a), ("b_nearest", tr_b, va_b), ("c_smooth_bg", tr_c, va_c)]:
        d, c = train_kappa_probe(tk, tr_y, vk, va_y, device)
        print(f"  Probe {name:12s}: Dice={d:.4f}, clDice={c:.4f}", flush=True)
        probe_rows.append({"variant": name, "probe_Dice": d, "probe_clDice": c})

    seeds = [0, 1, 2]
    modes = [
        ("zero", "zero", tr_a, va_a),
        ("oracle_a_current", "oracle", tr_a, va_a),
        ("oracle_b_nearest", "oracle", tr_b, va_b),
        ("oracle_c_smooth_bg", "oracle", tr_c, va_c),
    ]

    rows = []
    for label, mode, tr_orc, va_orc in modes:
        tr_loader = DataLoader(TensorDataset(tr_x, tr_y, tr_orc), batch_size=2, shuffle=True)
        va_loader = DataLoader(TensorDataset(va_x, va_y, va_orc), batch_size=2, shuffle=False)
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = CurvatureSteeredCNN(
                in_channels=1, channels=12, n_layers=3, n_orientations=8,
                s_points=[-6.0, -3.0, 0.0, 3.0, 6.0], n_points=[-1.5, 0.0, 1.5],
                kappa_mode=mode, use_checkpoint=True,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = BCEDiceClDiceLoss(lambda_cldice=0.5, skel_iters=6)
            amp = device.type == "cuda"
            scaler = torch.amp.GradScaler("cuda", enabled=amp)

            best_cld, best_dice = -1.0, -1.0
            for ep in range(12):
                model.train()
                for bx, by, borc in tr_loader:
                    bx, by, borc = bx.to(device), by.to(device), borc.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=amp):
                        logits = model(bx, oracle_kappa=borc if mode == "oracle" else None)
                        loss = crit(logits, by)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()

                model.eval()
                clds, dices = [], []
                with torch.no_grad():
                    for bx, by, borc in va_loader:
                        bx, borc = bx.to(device), borc.to(device)
                        with torch.amp.autocast("cuda", enabled=amp):
                            probs = torch.sigmoid(model(bx, oracle_kappa=borc if mode == "oracle" else None)).float().cpu().numpy()
                        for p, g in zip(probs, by.numpy()):
                            clds.append(compute_cldice(p[0] > 0.5, g[0] > 0.5))
                            dices.append(compute_dice(p[0] > 0.5, g[0] > 0.5))
                if np.mean(clds) > best_cld:
                    best_cld = float(np.mean(clds))
                    best_dice = float(np.mean(dices))

            print(f"  {label:20s} seed={seed}: clDice={best_cld:.4f}, Dice={best_dice:.4f}", flush=True)
            rows.append({"variant": label, "seed": seed, "clDice": best_cld, "Dice": best_dice})
            del model, opt, scaler
            if device.type == "cuda":
                torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/gate2b_step1_leakage.csv", index=False)
    pd.DataFrame(probe_rows).to_csv("results/gate2b_step1_probe.csv", index=False)

    means = df.groupby("variant")["clDice"].mean()
    gain_a = means["oracle_a_current"] - means["zero"]
    gain_b = means["oracle_b_nearest"] - means["zero"]
    gain_c = means["oracle_c_smooth_bg"] - means["zero"]
    print(f"\nOracle gains over zero ({means['zero']:.4f}):")
    print(f"  (a) current:   {gain_a:+.4f} (mean {means['oracle_a_current']:.4f})")
    print(f"  (b) nearest:   {gain_b:+.4f} (mean {means['oracle_b_nearest']:.4f})")
    print(f"  (c) smooth_bg: {gain_c:+.4f} (mean {means['oracle_c_smooth_bg']:.4f})")
    passed = (gain_b >= 0.5 * gain_a) and (gain_c >= 0.5 * gain_a)
    print(f"STEP 1 CHECK (gain_b and gain_c >= 0.5 * gain_a = {0.5*gain_a:.4f}): {'PASS' if passed else 'STOP'}")


if __name__ == "__main__":
    run_step1()
