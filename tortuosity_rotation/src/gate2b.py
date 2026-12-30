import argparse
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.arc_cnn import CurvatureSteeredCNN
from src.eval_metrics import compute_cldice, compute_dice
from src.gate2b_step1 import build_dataset_variants
from src.gate2b_step2 import generate_diag_sample
from src.losses import BCEDiceClDiceLoss


def build_supervised_dataset(n_samples: int, seed: int):
    """Build synthetic dataset with oracle_b (nearest-fibre) and matching orientation indices."""
    # First get oracle_b from Step 1 generator (exact match for oracle_b_nearest)
    imgs, gts, _, orc_b, _ = build_dataset_variants(n_samples, seed=seed)
    # Also get matching orientation indices from diag generator with the same seed
    rng = np.random.default_rng(seed)
    m_oris = []
    for _ in range(n_samples):
        _, _, _, _, _, m_ori = generate_diag_sample(rng)
        m_oris.append(m_ori)
    return imgs, gts, orc_b, torch.from_numpy(np.stack(m_oris)).long()


def aux_kappa_loss(
    kappas: list[torch.Tensor],
    kappa_true: torch.Tensor,
    gt_mask: torch.Tensor,
    match_ori: torch.Tensor,
) -> torch.Tensor:
    """Mean |kappa_pred - kappa_true| over fibre pixels at matching orientation."""
    B, _, H, W = gt_mask.shape
    fibre = gt_mask[:, 0] > 0.5  # [B, H, W]
    if not torch.any(fibre):
        return torch.zeros((), device=gt_mask.device, dtype=torch.float32)

    idx = match_ori.unsqueeze(1)  # [B, 1, H, W]
    kt_m = torch.gather(kappa_true, dim=1, index=idx).squeeze(1)  # [B, H, W]
    losses = []
    for kp in kappas:
        kp_m = torch.gather(kp, dim=1, index=idx).squeeze(1)
        losses.append(torch.abs(kp_m[fibre] - kt_m[fibre]).mean())
    return torch.stack(losses).mean()


def run_single(
    model_label: str,
    seed: int,
    tr_data: tuple,
    va_data: tuple,
    device: torch.device,
    lambda_k: float = 0.0,
    epochs: int = 12,
    lr: float = 2e-3,
):
    tr_x, tr_y, tr_orc, tr_mori = tr_data
    va_x, va_y, va_orc, _ = va_data
    tr_loader = DataLoader(TensorDataset(tr_x, tr_y, tr_orc, tr_mori), batch_size=2, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_x, va_y, va_orc), batch_size=2, shuffle=False)

    kappa_mode = "estimated" if model_label == "estimated_supervised" else model_label
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CurvatureSteeredCNN(
        in_channels=1, channels=12, n_layers=3, n_orientations=8,
        s_points=[-6.0, -3.0, 0.0, 3.0, 6.0], n_points=[-1.5, 0.0, 1.5],
        kappa_mode=kappa_mode, use_checkpoint=True,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = BCEDiceClDiceLoss(lambda_cldice=0.5, skel_iters=6)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_cld, best_dice = -1.0, -1.0
    for _ in range(epochs):
        model.train()
        for bx, by, borc, bmori in tr_loader:
            bx, by, borc, bmori = bx.to(device), by.to(device), borc.to(device), bmori.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                if model_label == "estimated_supervised":
                    logits, extras = model(bx, oracle_kappa=None, return_extras=True)
                    loss = crit(logits, by) + lambda_k * aux_kappa_loss(extras["kappas"], borc, by, bmori)
                else:
                    logits = model(bx, oracle_kappa=borc if kappa_mode == "oracle" else None)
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
                    probs = torch.sigmoid(model(bx, oracle_kappa=borc if kappa_mode == "oracle" else None)).float().cpu().numpy()
                for p, g in zip(probs, by.numpy()):
                    clds.append(compute_cldice(p[0] > 0.5, g[0] > 0.5))
                    dices.append(compute_dice(p[0] > 0.5, g[0] > 0.5))
        if np.mean(clds) > best_cld:
            best_cld = float(np.mean(clds))
            best_dice = float(np.mean(dices))

    del model, opt, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_cld, best_dice


def main(step3_only: bool = False, step4_only: bool = False, lambda_k_override: float = 1.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    if not step4_only:
        # Step 3: Tune lambda_k in {0.1, 1.0} on separate validation set
        print("=== STEP 3: Tuning lambda_k in {0.1, 1.0} on separate validation set ===", flush=True)
        tune_tr = build_supervised_dataset(64, seed=3000)
        tune_va = build_supervised_dataset(24, seed=4000)
        tune_rows = []
        for lk in [0.1, 1.0]:
            cld, d = run_single("estimated_supervised", seed=42, tr_data=tune_tr, va_data=tune_va, device=device, lambda_k=lk)
            print(f"  lambda_k={lk}: val clDice={cld:.4f}, Dice={d:.4f}", flush=True)
            tune_rows.append({"lambda_k": lk, "clDice": cld, "Dice": d})
        tune_df = pd.DataFrame(tune_rows)
        tune_df.to_csv("results/gate2b_lambda_tune.csv", index=False)
        best_lk = float(tune_df.sort_values("clDice", ascending=False).iloc[0]["lambda_k"])
        print(f"Selected lambda_k = {best_lk}", flush=True)
        if step3_only:
            return
    else:
        best_lk = lambda_k_override

    # Step 4: Gate 2b on new synthetic data, new seeds 10-14
    print("\n=== STEP 4: Gate 2b (new data, seeds 10-14) ===", flush=True)
    g2b_tr = build_supervised_dataset(64, seed=5000)
    g2b_va = build_supervised_dataset(24, seed=6000)
    seeds = [10, 11, 12, 13, 14]
    models = ["zero", "learned_const", "estimated", "estimated_supervised", "oracle"]

    rows = []
    for m in models:
        for s in seeds:
            cld, d = run_single(m, seed=s, tr_data=g2b_tr, va_data=g2b_va, device=device, lambda_k=best_lk)
            print(f"  model={m:20s} seed={s}: clDice={cld:.4f}, Dice={d:.4f}", flush=True)
            rows.append({"model": m, "seed": s, "clDice": cld, "Dice": d})

    df = pd.DataFrame(rows)
    df.to_csv("results/gate2b_results.csv", index=False)

    piv = df.pivot(index="seed", columns="model", values="clDice")
    beats_all = bool(
        np.all(piv["estimated_supervised"] > piv["zero"])
        and np.all(piv["estimated_supervised"] > piv["learned_const"])
    )
    baseline_max = max(float(piv["zero"].mean()), float(piv["learned_const"].mean()))
    orc_gain = float(piv["oracle"].mean()) - baseline_max
    sup_gain = float(piv["estimated_supervised"].mean()) - baseline_max
    passed = beats_all and (sup_gain >= 0.25 * orc_gain)
    print(f"\nGate 2b: beats_all={beats_all}, sup_gain={sup_gain:+.4f}, orc_gain={orc_gain:+.4f} "
          f"(ratio={sup_gain/max(orc_gain, 1e-8):.2%}) -> {'PASS' if passed else 'FAIL (STOP)'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step3-only", action="store_true")
    parser.add_argument("--step4-only", action="store_true")
    parser.add_argument("--lambda-k", type=float, default=1.0)
    args = parser.parse_args()
    main(step3_only=args.step3_only, step4_only=args.step4_only, lambda_k_override=args.lambda_k)
