import math
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.arc_cnn import CurvatureSteeredCNN
from src.eval_metrics import compute_cldice, compute_dice
from src.losses import BCEDiceClDiceLoss


def generate_synthetic_sample(
    rng: np.random.Generator,
    H: int = 96,
    W: int = 96,
    n_orientations: int = 8,
    gap_prob: float = 0.25,
    noise_std: float = 0.40,
):
    """
    Generate one synthetic image with curved fibers (known signed kappa), crossings,
    intensity gaps, and Gaussian noise, plus clean GT mask and oracle kappa[N, H, W].
    """
    yy, xx = np.mgrid[:H, :W]
    gt_mask = np.zeros((H, W), dtype=np.float32)
    img_signal = np.zeros((H, W), dtype=np.float32)
    kappa_map = np.zeros((H, W), dtype=np.float32)
    phi_map = np.zeros((H, W), dtype=np.float32)
    best_dist = np.full((H, W), np.inf, dtype=np.float32)

    n_curves = rng.integers(2, 4)
    for _ in range(n_curves):
        # Arc of radius R in [16, 40] -> |kappa| in [0.025, 0.0625]
        R = float(rng.uniform(16.0, 40.0))
        sign = float(rng.choice([-1.0, 1.0]))
        kappa = sign / R
        cx = float(rng.uniform(12.0, W - 12.0))
        cy = float(rng.uniform(12.0, H - 12.0))
        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        arc_len = float(rng.uniform(45.0, 80.0))

        # Parameterize by arc length s in [-arc_len/2, arc_len/2]
        n_pts = 200
        s_vals = np.linspace(-arc_len / 2.0, arc_len / 2.0, n_pts)
        # Create 1-2 gaps along the curve in the input image (not in GT!)
        gap_mask = np.ones(n_pts, dtype=bool)
        if rng.random() < 0.95:
            g_center = rng.uniform(-arc_len * 0.25, arc_len * 0.25)
            g_half = rng.uniform(5.5, 9.0)
            gap_mask &= np.abs(s_vals - g_center) > g_half

        for idx, s in enumerate(s_vals):
            ang = th0 + kappa * s
            # Center of curvature at (cx, cy): point on circle
            px = cx + R * math.cos(th0 + kappa * s)
            py = cy + R * math.sin(th0 + kappa * s)
            # Tangent direction
            tx = -sign * math.sin(ang)
            ty = sign * math.cos(ang)
            phi = math.atan2(ty, tx)

            d2 = (xx - px) ** 2 + (yy - py) ** 2
            tube = d2 <= (1.35 ** 2)
            gt_mask[tube] = 1.0
            if gap_mask[idx]:
                img_signal[tube] = np.maximum(img_signal[tube], float(np.exp(-d2[tube] / 2.0).max()) if False else 1.0)

            closer = tube & (d2 < best_dist)
            best_dist[closer] = d2[closer]
            kappa_map[closer] = kappa
            phi_map[closer] = phi

    # Soften signal + add Gaussian noise
    img = img_signal + rng.normal(0.0, noise_std, size=(H, W)).astype(np.float32)

    # Oracle kappa[N, H, W] satisfying kappa(x, theta + pi) = -kappa(x, theta)
    thetas = np.arange(n_orientations, dtype=np.float32) * (math.pi / n_orientations)
    oracle = np.zeros((n_orientations, H, W), dtype=np.float32)
    for i, th in enumerate(thetas):
        align = np.sign(np.cos(th - phi_map))
        align[align == 0] = 1.0
        oracle[i] = kappa_map * align

    return img[None, :, :], gt_mask[None, :, :], oracle


def build_synthetic_dataset(n_samples: int, seed: int, H: int = 96, W: int = 96):
    rng = np.random.default_rng(seed)
    imgs, gts, oracles = [], [], []
    for _ in range(n_samples):
        im, gt, orc = generate_synthetic_sample(rng, H=H, W=W)
        imgs.append(im)
        gts.append(gt)
        oracles.append(orc)
    return (
        torch.from_numpy(np.stack(imgs)),
        torch.from_numpy(np.stack(gts)),
        torch.from_numpy(np.stack(oracles)),
    )


def run_gate2(
    seeds: list[int] | None = None,
    n_train: int = 64,
    n_val: int = 24,
    epochs: int = 12,
    batch_size: int = 2,
    lr: float = 2e-3,
):
    if seeds is None:
        seeds = [42, 43, 44]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Gate 2 running on device: {device}", flush=True)

    train_x, train_y, train_orc = build_synthetic_dataset(n_train, seed=1000)
    val_x, val_y, val_orc = build_synthetic_dataset(n_val, seed=2000)

    train_loader = DataLoader(TensorDataset(train_x, train_y, train_orc), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y, val_orc), batch_size=batch_size, shuffle=False)

    modes = ["zero", "learned_const", "estimated", "oracle"]
    results = []

    for mode in modes:
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = CurvatureSteeredCNN(
                in_channels=1,
                channels=12,
                n_layers=3,
                n_orientations=8,
                s_points=[-6.0, -3.0, 0.0, 3.0, 6.0],
                n_points=[-1.5, 0.0, 1.5],
                kappa_mode=mode,
                use_checkpoint=True,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            crit = BCEDiceClDiceLoss(lambda_cldice=0.5, skel_iters=6)
            amp = device.type == "cuda"
            scaler = torch.amp.GradScaler("cuda", enabled=amp)

            best_cldice = -1.0
            best_dice = -1.0
            for ep in range(epochs):
                model.train()
                for bx, by, borc in train_loader:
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
                cld_list, dice_list = [], []
                with torch.no_grad():
                    for bx, by, borc in val_loader:
                        bx, borc = bx.to(device), borc.to(device)
                        with torch.amp.autocast("cuda", enabled=amp):
                            probs = torch.sigmoid(model(bx, oracle_kappa=borc if mode == "oracle" else None)).float().cpu().numpy()
                        gts = by.numpy()
                        for p, g in zip(probs, gts):
                            pb = p[0] > 0.5
                            gb = g[0] > 0.5
                            cld_list.append(compute_cldice(pb, gb))
                            dice_list.append(compute_dice(pb, gb))
                mean_cld = float(np.mean(cld_list))
                mean_dice = float(np.mean(dice_list))
                if mean_cld > best_cldice:
                    best_cldice = mean_cld
                    best_dice = mean_dice

            print(f"  mode={mode:13s} seed={seed}: best_clDice={best_cldice:.4f}, Dice={best_dice:.4f}", flush=True)
            results.append({"mode": mode, "seed": seed, "clDice": best_cldice, "Dice": best_dice})
            del model, opt, scaler
            if device.type == "cuda":
                torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/gate2_synthetic.csv", index=False)

    # Check non-overlapping ranges: min(oracle, estimated) > max(zero, learned_const) on clDice
    est_min = df[df["mode"] == "estimated"]["clDice"].min()
    orc_min = df[df["mode"] == "oracle"]["clDice"].min()
    zero_max = df[df["mode"] == "zero"]["clDice"].max()
    const_max = df[df["mode"] == "learned_const"]["clDice"].max()
    passed = bool(min(est_min, orc_min) > max(zero_max, const_max))

    print("\nGate 2 summary:")
    print(df.groupby("mode")["clDice"].agg(["min", "mean", "max"]).to_string())
    print(f"\nGATE 2: min(est={est_min:.4f}, orc={orc_min:.4f}) vs max(zero={zero_max:.4f}, const={const_max:.4f}) -> "
          f"{'PASS' if passed else 'FAIL (STOP)'}")
    return {"passed": passed, "df": df}


if __name__ == "__main__":
    run_gate2()
