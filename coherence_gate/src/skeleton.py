import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def inscribed_circle_mask(shape: tuple[int, int]) -> np.ndarray:
    """Return boolean mask of the central inscribed circle for a 2D image shape."""
    h, w = shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    radius = (min(h, w) - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2


def rotate_mask(
    mask: np.ndarray,
    angle_deg: float,
    interpolation_order: int = 1,
    threshold: float = 0.5,
) -> np.ndarray:
    """Rotate a binary mask. Uses exact array rotation for 0/90/180/270 deg."""
    angle_int = int(round(angle_deg))
    if np.isclose(angle_deg, angle_int) and angle_int % 360 == 0:
        return mask.astype(bool, copy=True)
    if np.isclose(angle_deg, angle_int) and angle_int in (90, 180, 270):
        return np.rot90(mask.astype(bool), k=angle_int // 90).copy()

    rotated = ndimage.rotate(
        mask.astype(np.float64),
        angle=angle_deg,
        reshape=False,
        order=interpolation_order,
        mode="constant",
        cval=0.0,
    )
    return rotated >= threshold


def _order_component_pixels(coords: np.ndarray) -> tuple[np.ndarray, bool]:
    """Order an 8-connected simple path or closed loop of (y, x) pixels."""
    n = len(coords)
    if n <= 2:
        return coords, False

    coord_to_idx = {(int(r), int(c)): i for i, (r, c) in enumerate(coords)}
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, (r, c) in enumerate(coords):
        r, c = int(r), int(c)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                j = coord_to_idx.get((r + dr, c + dc))
                if j is not None:
                    adj[i].append(j)

    endpoints = [i for i in range(n) if len(adj[i]) <= 1]
    is_closed = len(endpoints) == 0
    start = endpoints[0] if endpoints else 0

    ordered_idx = [start]
    visited = {start}
    curr = start
    while len(ordered_idx) < n:
        nxt = None
        for nb in adj[curr]:
            if nb not in visited:
                nxt = nb
                break
        if nxt is None:
            break
        ordered_idx.append(nxt)
        visited.add(nxt)
        curr = nxt

    ordered = coords[ordered_idx]
    if is_closed and len(ordered) >= 3:
        ordered = np.vstack([ordered, ordered[0:1]])
    return ordered, is_closed


def extract_skeleton_segments(
    binary_mask: np.ndarray, min_length: float = 0.0
) -> tuple[np.ndarray, list[dict]]:
    """
    Skeletonize a binary mask, split at junctions (8-connected degree >= 3),
    and return (skeleton, list of segment dicts with coords, length, is_closed).
    """
    skel = skeletonize(binary_mask.astype(bool))
    if not np.any(skel):
        return skel, []

    kernel = np.ones((3, 3), dtype=np.int32)
    kernel[1, 1] = 0
    deg = ndimage.convolve(skel.astype(np.int32), kernel, mode="constant", cval=0)
    junctions = skel & (deg >= 3)
    branches = skel & ~junctions

    labeled, num_features = ndimage.label(branches, structure=np.ones((3, 3), dtype=np.int32))
    segments: list[dict] = []
    for comp_id in range(1, num_features + 1):
        coords = np.argwhere(labeled == comp_id)
        if len(coords) < 2:
            continue
        ordered, is_closed = _order_component_pixels(coords)
        diffs = np.diff(ordered.astype(np.float64), axis=0)
        length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        if length >= min_length:
            segments.append(
                {
                    "coords": ordered.astype(np.float64),
                    "length": length,
                    "is_closed": is_closed,
                }
            )
    return skel, segments
