import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def compute_dice(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-8) -> float:
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    inter = np.logical_and(p, g).sum()
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float((2.0 * inter + eps) / (denom + eps))


def compute_cldice(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-8) -> float:
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    if not p.any() and not g.any():
        return 1.0
    if not p.any() or not g.any():
        return 0.0
    skel_p = skeletonize(p)
    skel_g = skeletonize(g)
    tprec = (np.logical_and(skel_p, g).sum() + eps) / (skel_p.sum() + eps)
    tsens = (np.logical_and(skel_g, p).sum() + eps) / (skel_g.sum() + eps)
    return float(2.0 * tprec * tsens / (tprec + tsens + eps))


def compute_broken_components(pred_bin: np.ndarray, gt_bin: np.ndarray) -> int:
    """Excess connected components (n_pred_components - n_gt_components) as a fragmentation measure."""
    _, n_pred = ndimage.label(pred_bin.astype(bool), structure=np.ones((3, 3), dtype=int))
    _, n_gt = ndimage.label(gt_bin.astype(bool), structure=np.ones((3, 3), dtype=int))
    return int(n_pred - n_gt)
