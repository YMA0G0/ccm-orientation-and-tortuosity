import math
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.arc_cnn import CurvatureSteeredCNN
from src.gate2b_step1 import build_dataset_variants
from src.losses import BCEDiceClDiceLoss


def generate_diag_sample(rng: np.random.Generator, H: int = 96, W: int = 96, n_orientations: int = 8, noise_std: float = 0.40):
    """Return img, gt_mask, is_gap, is_crossing, kappa_true[N,H,W], match_ori[H,W]."""
    yy, xx = np.mgrid[:H, :W]
    gt_mask = np.zeros((H, W), dtype=bool)
    img_signal = np.zeros((H, W), dtype=np.float32)
    curve_count = np.zeros((H, W), dtype=np.int32)

    kappa_map = np.zeros((H, W), dtype=np.float32)
    phi_map = np.zeros((H, W), dtype=np.float32)
    best_d2 = np.full((H, W), np.inf, dtype=np.float32)

    n_curves = rng.integers(2, 4)
    for _ in range(n_curves):
        R = float(rng.uniform(16.0, 40.0))
        sign = float(rng.choice([-1.0, 1.0]))
        kappa = sign / R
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

        this_curve = np.zeros((H, W), dtype=bool)
        for idx, s in enumerate(s_vals):
            ang = th0 + kappa * s
            px = cx + R * math.cos(ang)
            py = cy + R * math.sin(ang)
            tx = -sign * math.sin(ang)
            ty = sign * math.cos(ang)
            phi = math.atan2(ty, tx)

            d2 = (xx - px) ** 2 + (yy - py) ** 2
            tube = d2 <= (1.35 ** 2)
            this_curve |= tube
            gt_mask |= tube
            if gap_mask[idx]:
                img_signal[tube] = 1.0

            closer = tube & (d2 < best_d2)
            best_d2[closer] = d2[closer]
            kappa_map[closer] = kappa
            phi_map[closer] = phi
        curve_count += this_curve.astype(np.int32)

    img = img_signal + rng.normal(0.0, noise_std, size=(H, W)).astype(np.float32)
    is_gap = gt_mask & (img_signal < 0.5)
    is_crossing = curve_count >= 2

    thetas = np.arange(n_orientations, dtype=np.float32) * (math.pi / n_orientations)
    kappa_true = np.zeros((n_orientations, H, W), dtype=np.float32)
    align_abs = np.zeros((n_orientations, H, W), dtype=np.float32)
    for i, th in enumerate(thetas):
        c = np.cos(th - phi_map)
        align = np.sign(c)
        align[align == 0] = 1.0
        kappa_true[i] = kappa_map * align
        align_abs[i] = np.abs(c)
    match_ori = np.argmax(align_abs, axis=0)  # [H, W]
    return img[None, :, :], gt_mask, is_gap, is_crossing, kappa_true, match_ori


def run_step2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = "checkpoints/gate2_estimated_seed42.pt"

    model = CurvatureSteeredCNN(
        in_channels=1, channels=12, n_layers=3, n_orientations=8,
        s_points=[-6.0, -3.0, 0.0, 3.0, 6.0], n_points=[-1.5, 0.0, 1.5],
        kappa_mode="estimated", use_checkpoint=True,
    ).to(device)

    if not os.path.exists(ckpt_path):
        print("Training Gate 2 estimated seed=42 checkpoint for Step 2 diagnosis...", flush=True)
        tr_x, tr_y, _, _, _ = build_dataset_variants(64, seed=1000)
        tr_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=2, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        crit = BCEDiceClDiceLoss(lambda_cldice=0.5, skel_iters=6)
        amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        torch.manual_seed(42)
        for _ in range(12):
            model.train()
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp):
                    loss = crit(model(bx), by)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        torch.save(model.state_dict(), ckpt_path)
    else:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    model.eval()
    betas = [float(F.softplus(b.kappa_head.beta_raw).item()) for b in model.blocks]
    print("Layer beta values:", [round(b, 4) for b in betas])

    rng = np.random.default_rng(2000)
    buckets = {
        "all_fibre": {"pred": [], "true": [], "ent": []},
        "gaps": {"pred": [], "true": [], "ent": []},
        "crossings": {"pred": [], "true": [], "ent": []},
    }

    with torch.no_grad():
        for _ in range(24):
            img, gt, is_gap, is_cross, k_true, m_ori = generate_diag_sample(rng)
            bx = torch.from_numpy(img).unsqueeze(0).to(device)
            _, extras = model(bx, return_extras=True)
            # Use last layer's kappa estimate & probs
            k_pred = extras["kappas"][-1][0].cpu().numpy()  # [N, H, W]
            probs = model.blocks[-1].kappa_head.last_probs[0].cpu().numpy()  # [N, H, W, J]
            ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)  # [N, H, W]

            yy, xx = np.mgrid[:96, :96]
            kp_m = k_pred[m_ori, yy, xx]
            kt_m = k_true[m_ori, yy, xx]
            ent_m = ent[m_ori, yy, xx]

            for bname, mask in [("all_fibre", gt), ("gaps", is_gap), ("crossings", is_cross)]:
                if np.any(mask):
                    buckets[bname]["pred"].append(kp_m[mask])
                    buckets[bname]["true"].append(kt_m[mask])
                    buckets[bname]["ent"].append(ent_m[mask])

    diag_rows = []
    for bname, d in buckets.items():
        kp = np.concatenate(d["pred"])
        kt = np.concatenate(d["true"])
        en = np.concatenate(d["ent"])
        mae = float(np.mean(np.abs(kp - kt)))
        corr = float(np.corrcoef(kp, kt)[0, 1]) if np.std(kp) > 1e-9 else 0.0
        sign_acc = float(np.mean(np.sign(kp) == np.sign(kt)))
        mean_ent = float(np.mean(en))
        hist_p, edges = np.histogram(kp, bins=np.linspace(-0.10, 0.10, 9))
        hist_t, _ = np.histogram(kt, bins=edges)
        print(f"\n[{bname}] n={len(kp)}: MAE={mae:.4f}, corr={corr:.4f}, sign_acc={sign_acc:.4f}, "
              f"entropy={mean_ent:.4f} (max={math.log(7):.4f})")
        print(f"  pred std={np.std(kp):.4f}, true std={np.std(kt):.4f}")
        print(f"  hist bins [-0.1..0.1]: pred={hist_p.tolist()}, true={hist_t.tolist()}")
        diag_rows.append({
            "region": bname, "n_pixels": len(kp), "MAE": mae, "corr": corr,
            "sign_agreement": sign_acc, "entropy": mean_ent,
            "pred_std": float(np.std(kp)), "true_std": float(np.std(kt)),
        })

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(diag_rows).to_csv("results/gate2b_step2_diag.csv", index=False)


if __name__ == "__main__":
    run_step2()
