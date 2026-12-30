import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def unnorm_sinc(z: torch.Tensor) -> torch.Tensor:
    """Unnormalized sinc(z) = sin(z)/z with NaN-safe Taylor fallback near 0."""
    small = z.abs() < 1e-4
    z_safe = torch.where(small, torch.ones_like(z), z)
    return torch.where(
        small,
        1.0 - (z * z) / 6.0 + (z ** 4) / 120.0,
        torch.sin(z_safe) / z_safe,
    )


def compute_arc_sample_coords(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    theta_grid: torch.Tensor,
    kappa: torch.Tensor,
    s: float,
    n: float,
    delta: float,
    H: int,
    W: int,
    N: int,
) -> torch.Tensor:
    """
    Closed-form circular arc sampling coordinates in normalized [-1, 1] grid_sample space
    for a 5D tensor padded circularly in theta to N_pad = N + 2.
    All inputs broadcast to [B, N, H, W]. Returns grid [B, N, H, W, 3] = (x_norm, y_norm, theta_norm).
    """
    half_ks = 0.5 * kappa * s
    theta_mid = theta_grid + half_ks
    step = s * unnorm_sinc(half_ks)
    x_s = x_grid + step * torch.cos(theta_mid)
    y_s = y_grid + step * torch.sin(theta_mid)

    theta_end = theta_grid + kappa * s
    # e_perp(theta(s)) = (-sin(theta(s)), cos(theta(s)))
    x_p = x_s - n * torch.sin(theta_end)
    y_p = y_s + n * torch.cos(theta_end)
    theta_p = theta_end + delta

    x_norm = 2.0 * x_p / max(W - 1, 1) - 1.0
    y_norm = 2.0 * y_p / max(H - 1, 1) - 1.0

    delta_theta = math.pi / N
    theta_mod = torch.remainder(theta_p, math.pi)
    # Padded tensor has N+2 slices: index 1..N correspond to 0..(N-1)*delta_theta, N+1 is pi
    idx_pad = 1.0 + theta_mod / delta_theta
    theta_norm = 2.0 * idx_pad / (N + 1) - 1.0

    return torch.stack([x_norm, y_norm, theta_norm], dim=-1)


def sample_p1_features_padded(feat_pad: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Trilinear grid_sample on an already theta-padded [B, C, N+2, H, W] tensor."""
    return F.grid_sample(
        feat_pad,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


class SymmetricLifting7x7(nn.Module):
    """Lifts [B, in_ch, H, W] -> [B, C, N, H, W] using learned 7x7 filters with psi(y)=psi(-y)."""

    def __init__(self, in_channels: int, out_channels: int, n_orientations: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_orientations = n_orientations
        self.weight_raw = nn.Parameter(torch.randn(out_channels, in_channels, 7, 7) * 0.05)
        self.bias = nn.Parameter(torch.zeros(out_channels))

        # Precompute rotation sampling grids for the 7x7 kernel
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 7),
            torch.linspace(-1.0, 1.0, 7),
            indexing="ij",
        )
        # Circular support mask inside 7x7 disk so 90-deg & arbitrary rotations match cleanly
        disk = (xx ** 2 + yy ** 2) <= 1.0 + 1e-6
        self.register_buffer("disk_mask", disk.float().view(1, 1, 7, 7))

        grids = []
        for i in range(n_orientations):
            th = i * math.pi / n_orientations
            c, s = math.cos(th), math.sin(th)
            # Inverse rotation to sample base kernel at rotated coordinates
            gx = c * xx + s * yy
            gy = -s * xx + c * yy
            grids.append(torch.stack([gx, gy], dim=-1))
        self.register_buffer("rot_grids", torch.stack(grids, dim=0))  # [N, 7, 7, 2]

    def get_rotated_kernels(self) -> torch.Tensor:
        w_sym = 0.5 * (self.weight_raw + self.weight_raw.flip(-2, -1))
        w_sym = w_sym * self.disk_mask
        # Rotate each filter to each of the N orientations
        # w_sym: [C, in_ch, 7, 7] -> expand to [N, C*in_ch, 7, 7]
        w_flat = w_sym.view(1, self.out_channels * self.in_channels, 7, 7).expand(
            self.n_orientations, -1, -1, -1
        )
        w_rot = F.grid_sample(
            w_flat,
            self.rot_grids,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        # [N, C, in_ch, 7, 7] -> [C*N, in_ch, 7, 7]
        w_rot = w_rot.view(self.n_orientations, self.out_channels, self.in_channels, 7, 7)
        w_rot = w_rot.permute(1, 0, 2, 3, 4).contiguous().view(
            self.out_channels * self.n_orientations, self.in_channels, 7, 7
        )
        return w_rot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        kernels = self.get_rotated_kernels()
        bias = self.bias.unsqueeze(1).expand(self.out_channels, self.n_orientations).reshape(-1)
        out = F.conv2d(x, kernels, bias=bias, padding=3)
        return out.view(B, self.out_channels, self.n_orientations, H, W)


class KappaHead(nn.Module):
    """Estimates local curvature kappa(p) in [-kmax, kmax] using J=7 symmetric candidates."""

    def __init__(
        self,
        s_points: list[float],
        n_points: list[float],
        kmax: float = 0.10,
        j_candidates: int = 7,
        n_orientations: int = 8,
    ):
        super().__init__()
        self.s_points = list(s_points)
        self.n_points = list(n_points)
        self.n_orientations = n_orientations
        kappas = torch.linspace(-kmax, kmax, j_candidates)
        self.register_buffer("kappas", kappas)
        self.h_raw = nn.Parameter(torch.randn(len(s_points), len(n_points)) * 0.1)
        self.beta_raw = nn.Parameter(torch.tensor(2.0))

    def forward(
        self,
        feat: torch.Tensor,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        theta_grid: torch.Tensor,
    ) -> torch.Tensor:
        B, _, N, H, W = feat.shape
        f_mean = feat.mean(dim=1, keepdim=True)  # [B, 1, N, H, W]
        f_mean_pad = torch.cat([f_mean[:, :, -1:], f_mean, f_mean[:, :, :1]], dim=2)
        h_sym = 0.5 * (self.h_raw + self.h_raw.flip(0, 1))

        scores = []
        S_len = len(self.s_points)
        N_len = len(self.n_points)
        s_t = torch.tensor(self.s_points, device=feat.device, dtype=feat.dtype)
        n_t = torch.tensor(self.n_points, device=feat.device, dtype=feat.dtype)
        ss, nn_ = torch.meshgrid(s_t, n_t, indexing="ij")  # [S, N_perp]
        ss_flat = ss.reshape(S_len * N_len, 1, 1, 1, 1)
        nn_flat = nn_.reshape(S_len * N_len, 1, 1, 1, 1)

        for j in range(len(self.kappas)):
            kj = self.kappas[j].view(1, 1, 1, 1, 1)

            def _eval_j(f_pad, h_w, k_val):
                # Compute all S*N_perp grids for candidate j in one vectorized batch: [B, S*N_perp*N, H, W, 3]
                half_ks = 0.5 * k_val * ss_flat  # [K, 1, 1, 1, 1]
                th_mid = theta_grid.unsqueeze(0) + half_ks  # [K, B, N, H, W]
                step = ss_flat * unnorm_sinc(half_ks)
                x_s = x_grid.unsqueeze(0) + step * torch.cos(th_mid)
                y_s = y_grid.unsqueeze(0) + step * torch.sin(th_mid)
                th_end = theta_grid.unsqueeze(0) + k_val * ss_flat
                x_p = x_s - nn_flat * torch.sin(th_end)
                y_p = y_s + nn_flat * torch.cos(th_end)

                x_norm = 2.0 * x_p / max(W - 1, 1) - 1.0
                y_norm = 2.0 * y_p / max(H - 1, 1) - 1.0
                th_mod = torch.remainder(th_end, math.pi)
                idx_pad = 1.0 + th_mod / (math.pi / N)
                th_norm = 2.0 * idx_pad / (N + 1) - 1.0

                # [K, B, N, H, W, 3] -> [B, K*N, H, W, 3]
                grid = torch.stack([x_norm, y_norm, th_norm], dim=-1).permute(1, 0, 2, 3, 4, 5).reshape(
                    B, S_len * N_len * N, H, W, 3
                )
                sampled = sample_p1_features_padded(f_pad, grid)  # [B, 1, K*N, H, W]
                sampled = sampled.view(B, S_len * N_len, N, H, W)
                return torch.sum(h_w.reshape(1, S_len * N_len, 1, 1, 1) * sampled, dim=1)

            if self.training and f_mean_pad.requires_grad:
                s_j = checkpoint(_eval_j, f_mean_pad, h_sym, kj, use_reentrant=False)
            else:
                s_j = _eval_j(f_mean_pad, h_sym, kj)
            scores.append(s_j)  # [B, N, H, W]

        scores_t = torch.stack(scores, dim=-1)  # [B, N, H, W, J]
        beta = F.softplus(self.beta_raw)
        probs = F.softmax(beta * scores_t, dim=-1)
        kappa_est = torch.sum(probs * self.kappas.view(1, 1, 1, 1, -1), dim=-1)
        self.last_probs = probs.detach()
        return kappa_est


class CurvatureSteeredBlock(nn.Module):
    """One steered layer on Omega x P^1 with loop-accumulated trilinear sampling."""

    def __init__(
        self,
        channels: int,
        n_orientations: int,
        s_points: list[float],
        n_points: list[float],
        delta_points: list[float],
        kappa_mode: str = "estimated",
        kmax: float = 0.10,
        j_candidates: int = 7,
    ):
        super().__init__()
        self.channels = channels
        self.n_orientations = n_orientations
        self.s_points = list(s_points)
        self.n_points = list(n_points)
        self.delta_points = list(delta_points)
        self.kappa_mode = kappa_mode

        if kappa_mode == "estimated":
            self.kappa_head = KappaHead(s_points, n_points, kmax=kmax, j_candidates=j_candidates, n_orientations=n_orientations)
        elif kappa_mode == "learned_const":
            self.kappa_const = nn.Parameter(torch.zeros(1))

        self.w_raw = nn.Parameter(
            torch.randn(channels, len(s_points), len(n_points), len(delta_points)) * 0.05
        )
        self.mix = nn.Conv3d(channels, channels, kernel_size=1)
        # GroupNorm over channels is shared identically across all (theta, y, x)
        self.norm = nn.GroupNorm(num_groups=4 if channels >= 4 else 1, num_channels=channels)
        self.act = nn.GELU()

    def get_kappa(
        self,
        feat: torch.Tensor,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        theta_grid: torch.Tensor,
        oracle_kappa: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, _, N, H, W = feat.shape
        if self.kappa_mode == "zero":
            return torch.zeros(B, N, H, W, device=feat.device, dtype=feat.dtype)
        elif self.kappa_mode == "learned_const":
            return self.kappa_const.view(1, 1, 1, 1).expand(B, N, H, W).to(feat.dtype)
        elif self.kappa_mode == "oracle":
            assert oracle_kappa is not None, "oracle_kappa must be provided in oracle mode"
            return oracle_kappa.to(feat.dtype)
        elif self.kappa_mode == "estimated":
            return self.kappa_head(feat, x_grid, y_grid, theta_grid)
        else:
            raise ValueError(f"Unknown kappa_mode: {self.kappa_mode}")

    def forward(
        self,
        feat: torch.Tensor,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        theta_grid: torch.Tensor,
        oracle_kappa: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, N, H, W = feat.shape
        kappa = self.get_kappa(feat, x_grid, y_grid, theta_grid, oracle_kappa)

        # w(s, n, delta) = w(-s, -n, delta)
        w_sym = 0.5 * (self.w_raw + self.w_raw.flip(1, 2))
        feat_pad = torch.cat([feat[:, :, -1:], feat, feat[:, :, :1]], dim=2)
        acc = torch.zeros_like(feat)

        N_len = len(self.n_points)
        D_len = len(self.delta_points)
        n_t = torch.tensor(self.n_points, device=feat.device, dtype=feat.dtype)
        d_t = torch.tensor(self.delta_points, device=feat.device, dtype=feat.dtype)
        nn_, dd_ = torch.meshgrid(n_t, d_t, indexing="ij")
        nn_flat = nn_.reshape(N_len * D_len, 1, 1, 1, 1)
        dd_flat = dd_.reshape(N_len * D_len, 1, 1, 1, 1)

        for si, s_val in enumerate(self.s_points):
            def _eval_s(f_pad, kap_t, w_s, s_v=s_val):
                half_ks = 0.5 * kap_t * s_v
                th_mid = theta_grid + half_ks
                step = s_v * unnorm_sinc(half_ks)
                x_s = (x_grid + step * torch.cos(th_mid)).unsqueeze(0)
                y_s = (y_grid + step * torch.sin(th_mid)).unsqueeze(0)
                th_end = (theta_grid + kap_t * s_v).unsqueeze(0)

                x_p = x_s - nn_flat * torch.sin(th_end)
                y_p = y_s + nn_flat * torch.cos(th_end)
                th_p = th_end + dd_flat

                x_norm = 2.0 * x_p / max(W - 1, 1) - 1.0
                y_norm = 2.0 * y_p / max(H - 1, 1) - 1.0
                th_mod = torch.remainder(th_p, math.pi)
                idx_pad = 1.0 + th_mod / (math.pi / N)
                th_norm = 2.0 * idx_pad / (N + 1) - 1.0

                grid = torch.stack([x_norm, y_norm, th_norm], dim=-1).permute(1, 0, 2, 3, 4, 5).reshape(
                    B, N_len * D_len * N, H, W, 3
                )
                sampled = sample_p1_features_padded(f_pad, grid)  # [B, C, K*N, H, W]
                sampled = sampled.view(B, C, N_len * D_len, N, H, W)
                w_flat = w_s.reshape(1, C, N_len * D_len, 1, 1, 1)
                return torch.sum(w_flat * sampled, dim=2)

            if self.training and feat_pad.requires_grad:
                acc = acc + checkpoint(_eval_s, feat_pad, kappa, w_sym[:, si], use_reentrant=False)
            else:
                acc = acc + _eval_s(feat_pad, kappa, w_sym[:, si])

        out = self.mix(acc)
        out = self.norm(out)
        out = self.act(out)
        return feat + out, kappa


class CurvatureSteeredCNN(nn.Module):
    """Full Omega x P^1 curvature-steered segmentation network."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 16,
        n_layers: int = 4,
        n_orientations: int = 8,
        s_points: list[float] | None = None,
        n_points: list[float] | None = None,
        delta_points: list[float] | None = None,
        kappa_mode: str = "estimated",
        kmax: float = 0.10,
        j_candidates: int = 7,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        if s_points is None:
            s_points = [-6.0, -3.0, 0.0, 3.0, 6.0]
        if n_points is None:
            n_points = [-1.5, 0.0, 1.5]
        if delta_points is None:
            dth = math.pi / n_orientations
            delta_points = [-dth, 0.0, dth]

        self.n_orientations = n_orientations
        self.use_checkpoint = use_checkpoint
        self.lifting = SymmetricLifting7x7(in_channels, channels, n_orientations=n_orientations)
        self.blocks = nn.ModuleList(
            [
                CurvatureSteeredBlock(
                    channels=channels,
                    n_orientations=n_orientations,
                    s_points=s_points,
                    n_points=n_points,
                    delta_points=delta_points,
                    kappa_mode=kappa_mode,
                    kmax=kmax,
                    j_candidates=j_candidates,
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Linear(channels, 1)

    def _make_coord_grids(self, B: int, H: int, W: int, device: torch.device, dtype: torch.dtype):
        N = self.n_orientations
        thetas = torch.arange(N, device=device, dtype=dtype) * (math.pi / N)
        ys = torch.arange(H, device=device, dtype=dtype)
        xs = torch.arange(W, device=device, dtype=dtype)
        th_g, y_g, x_g = torch.meshgrid(thetas, ys, xs, indexing="ij")
        x_grid = x_g.unsqueeze(0).expand(B, N, H, W)
        y_grid = y_g.unsqueeze(0).expand(B, N, H, W)
        theta_grid = th_g.unsqueeze(0).expand(B, N, H, W)
        return x_grid, y_grid, theta_grid

    def forward(
        self,
        img: torch.Tensor,
        oracle_kappa: torch.Tensor | None = None,
        return_extras: bool = False,
    ):
        B, _, H, W = img.shape
        feat = self.lifting(img)
        x_grid, y_grid, theta_grid = self._make_coord_grids(B, H, W, feat.device, feat.dtype)

        kappas = []
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                feat, kap = checkpoint(
                    blk, feat, x_grid, y_grid, theta_grid, oracle_kappa, use_reentrant=False
                )
            else:
                feat, kap = blk(feat, x_grid, y_grid, theta_grid, oracle_kappa)
            kappas.append(kap)

        # Linear on channels, max over theta, sigmoid
        # feat: [B, C, N, H, W] -> [B, N, H, W, C]
        logits_theta = self.head(feat.permute(0, 2, 3, 4, 1)).squeeze(-1)  # [B, N, H, W]
        logits, _ = logits_theta.max(dim=1, keepdim=True)  # [B, 1, H, W]
        if return_extras:
            return logits, {"features": feat, "kappas": kappas, "logits_theta": logits_theta}
        return logits
