"""Measure recto signal and cross-sheet leakage on already computed 3D ink scores."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.ndimage as ndi
from scipy.stats import rankdata


def _round_finite(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None and np.isfinite(value) else None


@dataclass
class SheetGeometry:
    offsets: list[int]
    ct_profile_median: list[float]
    d_recto: int
    d_gap_neg: int | None
    d_gap_pos: int | None
    d_nbr_neg: int | None
    d_nbr_pos: int | None
    estimated_sheet_spacing_vx: float | None


@dataclass
class UnsupervisedLocalizationReport:
    """Label-free, mesh-free 3D wrap localization report (works directly on reserved scrolls!)."""
    voxel_size_um: float
    hessian_sigma_vx: float
    sheet_energy_concentration: float  # fraction of excess ink mass landing on physical papyrus (higher = better)
    sheet_ridge_concentration: float   # fraction of top-5% predicted ink voxels on Hessian sheet ridges
    air_gap_spill_ratio: float         # mean pred in empty air gaps / mean pred on papyrus (lower = better)
    mean_pred_on_papyrus: float
    mean_pred_in_air_gap: float
    papyrus_voxel_fraction: float


@dataclass
class AntiBleedReport:
    voxel_size_um: float
    thin_slab_half_width_vx: int
    n_ink_pixels: int
    n_bg_pixels: int
    d_recto: int
    neighbor_offsets: list[int]
    unmeasured_neighbor_offsets: list[int]
    recto_slab_auc: float | None
    recto_slab_ap: float | None
    nbr_neg_bleed_auc: float | None
    nbr_pos_bleed_auc: float | None
    worst_neighbor_bleed_auc: float | None
    bleed_leakage_index: float | None
    sheet_specificity_auc: float | None
    bleed_ratio_raw: float | None
    bleed_ratio_excess: float | None
    air_gap_spill_ratio: float | None
    recto_ink_mean: float
    recto_bg_mean: float
    neighbor_ink_mean: float | None
    ink_cnr: float
    normal_fwhm_voxels: float | None
    normal_fwhm_um: float | None
    depth_auc_curve: list[list[float | None]]
    depth_excess_curve: list[list[float | None]]


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with average tie handling."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(y_score)
    y_true, y_score = y_true[valid], y_score[valid]
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact step-function Average Precision (PR-AUC)."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(y_score)
    y_true, y_score = y_true[valid], y_score[valid]
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="stable")
    ordered = y_score[order]
    endpoints = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(order) - 1]
    true_positives = np.cumsum(y_true[order] == 1)[endpoints]
    precision = true_positives / (endpoints + 1)
    return float(np.sum(precision * np.diff(true_positives, prepend=0)) / n_pos)


def compute_surface_normals(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    smooth_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth unit normals (nx, ny, nz) for a parametrized surface (sx, sy, sz)."""
    if smooth_sigma > 0:
        fx = ndi.gaussian_filter(sx.astype(np.float64), smooth_sigma)
        fy = ndi.gaussian_filter(sy.astype(np.float64), smooth_sigma)
        fz = ndi.gaussian_filter(sz.astype(np.float64), smooth_sigma)
    else:
        fx, fy, fz = sx.astype(np.float64), sy.astype(np.float64), sz.astype(np.float64)

    def gradient(axis_data: np.ndarray, axis: int) -> np.ndarray:
        if axis_data.shape[axis] < 2:
            return np.zeros_like(axis_data)
        return np.gradient(axis_data, axis=axis)

    dx_v, dy_v, dz_v = (gradient(field, 0) for field in (fx, fy, fz))
    dx_u, dy_u, dz_u = (gradient(field, 1) for field in (fx, fy, fz))

    # n = d_u x d_v
    nx = dy_u * dz_v - dz_u * dy_v
    ny = dz_u * dx_v - dx_u * dz_v
    nz = dx_u * dy_v - dy_u * dx_v
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    return (nx / norm).astype(np.float32), (ny / norm).astype(np.float32), (nz / norm).astype(np.float32)


def sample_normal_slab(
    vol_zyx: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    offsets: Sequence[int],
    order: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 3D volume (Z, Y, X) along surface normals -> (H, W, len(offsets)), valid_mask."""
    D, H_v, W_v = vol_zyx.shape
    H, W = sx.shape
    K = len(offsets)
    slab = np.zeros((H, W, K), dtype=np.float32)
    valid = np.zeros((H, W, K), dtype=bool)
    for k, d in enumerate(offsets):
        qz = sz + d * nz
        qy = sy + d * ny
        qx = sx + d * nx
        ok = (qz >= 0.0) & (qz <= D - 1.0) & (qy >= 0.0) & (qy <= H_v - 1.0) & (qx >= 0.0) & (qx <= W_v - 1.0)
        valid[:, :, k] = ok
        slab[:, :, k] = ndi.map_coordinates(vol_zyx, [qz, qy, qx], order=order, mode="nearest")
    return slab, valid


def detect_sheet_geometry(
    ct_slab: np.ndarray,
    valid_slab: np.ndarray,
    surface_mask: np.ndarray,
    offsets: Sequence[int],
    recto_search_radius: int = 5,
    min_neighbor_dist: int = 8,
) -> SheetGeometry:
    """Detect recto peak, inter-sheet air gaps, and neighboring papyrus sheets from CT normal profile."""
    offs = [int(d) for d in offsets]
    prof = []
    covered = []
    for k in range(len(offs)):
        m = surface_mask & valid_slab[:, :, k]
        covered.append(bool(m.any()))
        prof.append(float(np.median(ct_slab[:, :, k][m])) if covered[-1] else 0.0)
    prof_arr = np.asarray(prof, dtype=np.float64)
    # Light 1D smoothing to avoid 1-voxel noise picking fake local extrema
    prof_s = ndi.gaussian_filter1d(prof_arr, sigma=1.0)

    # 1. Find recto peak near d = 0
    zero_candidates = [i for i, d in enumerate(offs) if abs(d) <= recto_search_radius]
    recto_idx = max(zero_candidates, key=lambda i: (covered[i], prof_s[i], -abs(offs[i])))
    d_recto = offs[recto_idx]

    def find_gap_and_neighbor(direction: int) -> tuple[int | None, int | None]:
        # Walk outward from recto_idx until finding an air-gap minimum, then a neighbor peak
        if not covered[recto_idx] or np.ptp(prof_arr[np.asarray(covered)]) <= 1e-8:
            return None, None
        indices = [i for i, d in enumerate(offs) if covered[i] and (d - d_recto) * direction >= 3]
        if direction < 0:
            indices = list(reversed(indices))
        if len(indices) < 4:
            return None, None

        # Find first clear local minimum (air gap) within [3, 16] voxels
        gap_idx = None
        min_val = float("inf")
        for idx_pos, i in enumerate(indices):
            dist = abs(offs[i] - d_recto)
            if dist > 16:
                break
            if prof_s[i] < min_val:
                min_val = prof_s[i]
                gap_idx = i
            # Stop searching for gap once intensity rises significantly past the valley
            if gap_idx is not None and (prof_s[i] - min_val) > 0.15 * max(prof_s[recto_idx] - min_val, 1.0):
                break
        if gap_idx is None:
            return None, None

        # Beyond the gap, find the strongest neighboring sheet peak
        nbr_candidates = [
            i for i in indices
            if abs(offs[i] - d_recto) >= max(min_neighbor_dist, abs(offs[gap_idx] - d_recto) + 2)
        ]
        if not nbr_candidates:
            return offs[gap_idx], None
        nbr_idx = max(nbr_candidates, key=lambda i: prof_s[i])
        if prof_s[nbr_idx] - prof_s[gap_idx] <= 0.15 * max(prof_s[recto_idx] - prof_s[gap_idx], 1e-8):
            return None, None
        return offs[gap_idx], offs[nbr_idx]

    d_gap_neg, d_nbr_neg = find_gap_and_neighbor(-1)
    d_gap_pos, d_nbr_pos = find_gap_and_neighbor(+1)

    spacings = []
    if d_nbr_neg is not None:
        spacings.append(abs(d_recto - d_nbr_neg))
    if d_nbr_pos is not None:
        spacings.append(abs(d_nbr_pos - d_recto))
    est_spacing = float(np.mean(spacings)) if spacings else None

    return SheetGeometry(
        offsets=offs,
        ct_profile_median=[round(x, 3) for x in prof],
        d_recto=d_recto,
        d_gap_neg=d_gap_neg,
        d_gap_pos=d_gap_pos,
        d_nbr_neg=d_nbr_neg,
        d_nbr_pos=d_nbr_pos,
        estimated_sheet_spacing_vx=round(est_spacing, 2) if est_spacing is not None else None,
    )


def compute_normal_fwhm(offsets: Sequence[int], excess_profile: np.ndarray, d_peak: int) -> float | None:
    """Compute Full Width at Half Maximum (in voxels) around d_peak using linear interpolation."""
    offs = np.asarray(offsets, dtype=np.float64)
    y = np.asarray(excess_profile, dtype=np.float64)
    # Locate peak index near d_peak (+/- 3 vx)
    near = np.where(np.abs(offs - d_peak) <= 3)[0]
    if len(near) == 0:
        return None
    near = near[np.isfinite(y[near])]
    if not len(near):
        return None
    pk_idx = near[int(np.argmax(y[near]))]
    pk_val = y[pk_idx]
    if pk_val <= 1e-6:
        return None
    half = 0.5 * pk_val

    # Walk left from peak
    left_d = None
    for i in range(pk_idx - 1, -1, -1):
        if not np.isfinite(y[i]):
            break
        if y[i] <= half:
            frac = (half - y[i]) / max(y[i + 1] - y[i], 1e-12)
            left_d = offs[i] + frac * (offs[i + 1] - offs[i])
            break
    # Walk right from peak
    right_d = None
    for i in range(pk_idx + 1, len(offs)):
        if not np.isfinite(y[i]):
            break
        if y[i] <= half:
            frac = (half - y[i]) / max(y[i - 1] - y[i], 1e-12)
            right_d = offs[i] - frac * (offs[i] - offs[i - 1])
            break
    if left_d is None or right_d is None:
        return None
    return float(max(0.0, right_d - left_d))


def evaluate_3d_ink_volume(
    pred_vol_zyx: np.ndarray,
    ct_vol_zyx: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    ink_mask: np.ndarray,
    bg_mask: np.ndarray,
    voxel_size_um: float = 8.640,
    max_offset_vx: int = 24,
    thin_slab_half_width_vx: int = 2,
    explicit_neighbor_offsets: Sequence[int] | None = None,
    smooth_normal_sigma: float = 2.0,
    surface_valid: np.ndarray | None = None,
) -> tuple[AntiBleedReport, SheetGeometry, dict[str, np.ndarray]]:
    """
    Evaluate a 3D ink prediction volume along the true sheet normal for:
      - Thin recto slab readability (AUC & AP)
      - Cross-sheet bleed onto neighboring papyrus wraps
      - Normal-axis localization sharpness (FWHM)
    """
    _validate_volumes(pred_vol_zyx, ct_vol_zyx, voxel_size_um)
    if not pred_vol_zyx.size:
        raise ValueError("supervised evaluation requires a nonempty volume")
    if not 0 <= thin_slab_half_width_vx <= max_offset_vx or max_offset_vx < 1:
        raise ValueError("normal offsets must cover the requested recto slab")
    if sx.ndim != 2 or not sx.size or any(
        v.shape != sx.shape for v in (sy, sz, ink_mask, bg_mask)
    ):
        raise ValueError("surface coordinates and label masks must share a nonempty 2D grid")
    ink_mask, bg_mask = np.asarray(ink_mask, bool), np.asarray(bg_mask, bool)
    if np.any(ink_mask & bg_mask):
        raise ValueError("ink and background masks must be disjoint")
    finite = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sz)
    if surface_valid is not None:
        if surface_valid.shape != sx.shape:
            raise ValueError("surface validity mask must match the coordinate grid")
        finite &= surface_valid
    if np.any(finite) and not np.all(finite):
        nearest = ndi.distance_transform_edt(~finite, return_distances=False, return_indices=True)
        sx, sy, sz = (axis[tuple(nearest)] for axis in (sx, sy, sz))
    elif not np.any(finite):
        sx, sy, sz = (np.zeros_like(sx) for _ in range(3))

    offsets = list(range(-max_offset_vx, max_offset_vx + 1))
    nx, ny, nz = compute_surface_normals(sx, sy, sz, smooth_sigma=smooth_normal_sigma)
    ct_slab, valid_slab = sample_normal_slab(ct_vol_zyx, sx, sy, sz, nx, ny, nz, offsets)
    pred_slab, _ = sample_normal_slab(pred_vol_zyx, sx, sy, sz, nx, ny, nz, offsets)
    valid_slab &= (finite & ((nx != 0) | (ny != 0) | (nz != 0)))[..., None]

    geom = detect_sheet_geometry(ct_slab, valid_slab, ink_mask | bg_mask, offsets)
    d_recto = geom.d_recto
    detected = (geom.d_nbr_neg, geom.d_nbr_pos)
    requested = detected if explicit_neighbor_offsets is None else explicit_neighbor_offsets
    candidates = {int(d) for d in requested if d is not None}
    neg_center = max((d for d in candidates if d < d_recto), default=None)
    pos_center = min((d for d in candidates if d > d_recto), default=None)
    centers = [d for d in (neg_center, pos_center) if d is not None]
    nbr_centers = [d for d in centers if abs(d) + thin_slab_half_width_vx <= max_offset_vx
                   and abs(d - d_recto) > 2 * thin_slab_half_width_vx]

    recto_k = [k for k, d in enumerate(offsets) if abs(d - d_recto) <= thin_slab_half_width_vx]
    nbr_k = [k for k, d in enumerate(offsets) if any(abs(d - c) <= thin_slab_half_width_vx for c in nbr_centers)]
    recto_valid = np.all(valid_slab[..., recto_k], axis=-1)
    m_ink = ink_mask & recto_valid
    m_bg = bg_mask & recto_valid
    m_eval = m_ink | m_bg
    m_paired = m_ink & np.all(valid_slab[..., nbr_k], axis=-1) if nbr_k else np.zeros_like(m_ink)
    recto_map = pred_slab[..., recto_k].max(axis=-1)
    nbr_map = pred_slab[..., nbr_k].max(axis=-1) if nbr_k else np.zeros_like(recto_map)
    y_true = m_ink[m_eval].astype(np.int32)
    r_auc = roc_auc(y_true, recto_map[m_eval])
    r_ap = average_precision(y_true, recto_map[m_eval])

    # Per-side neighbor-bleed AUC: evaluates the RECTO ink mask separately on the
    # negative-normal neighbor wrap and the positive-normal neighbor wrap.
    # Real independent ink on neighboring wraps yields ~0.50 (chance); values > 0.50
    # measure how strongly the adjacent-wrap response aligns with the recto labels.
    # Keeping sides separate prevents asymmetric bleed (e.g. recto-facing air gap)
    # from being masked by an independent louder neighbor on the opposite side.
    def _side_slab_auc(center_d: int | None) -> float | None:
        if center_d is None:
            return None
        ks = [k for k, d in enumerate(offsets) if abs(d - center_d) <= thin_slab_half_width_vx]
        if not ks:
            return None
        ok_side = np.all(valid_slab[:, :, ks], axis=-1)
        mi_s = ink_mask & ok_side
        mb_s = bg_mask & ok_side
        me_s = mi_s | mb_s
        if not (np.any(mi_s) and np.any(mb_s)):
            return None
        side_map = pred_slab[:, :, ks].max(axis=-1)
        return roc_auc(mi_s[me_s].astype(np.int32), side_map[me_s])

    nbr_neg_auc = _side_slab_auc(neg_center) if neg_center in nbr_centers else None
    nbr_pos_auc = _side_slab_auc(pos_center) if pos_center in nbr_centers else None
    unmeasured = [d for d, auc in ((neg_center, nbr_neg_auc), (pos_center, nbr_pos_auc))
                  if d is not None and auc is None]
    side_aucs = [v for v in (nbr_neg_auc, nbr_pos_auc) if v is not None and np.isfinite(v)]
    worst_nbr_auc = max(side_aucs, default=None)
    bleed_leakage_idx = None
    if not unmeasured and worst_nbr_auc is not None and np.isfinite(r_auc) and r_auc > 0.5:
        bleed_leakage_idx = max(0.0, worst_nbr_auc - 0.5) / max(r_auc - 0.5, 1e-4)

    ink_recto_vals = recto_map[m_ink]
    paired_recto_vals = recto_map[m_paired]
    ink_nbr_vals = nbr_map[m_paired]
    spec_y = np.r_[np.ones(len(paired_recto_vals)), np.zeros(len(ink_nbr_vals))]
    spec_auc = roc_auc(spec_y, np.r_[paired_recto_vals, ink_nbr_vals])
    recto_ink_mean = float(ink_recto_vals.mean()) if len(ink_recto_vals) else 0.0
    recto_bg_mean = float(recto_map[m_bg].mean()) if np.any(m_bg) else 0.0
    recto_bg_std = float(recto_map[m_bg].std()) if np.any(m_bg) else 1e-6
    nbr_ink_mean = float(ink_nbr_vals.mean()) if len(ink_nbr_vals) else None
    supported = valid_slab & m_eval[..., None]
    bg_floor = float(np.percentile(pred_slab[supported], 10)) if supported.any() else 0.0
    exc_recto = float(np.maximum(0.0, ink_recto_vals - bg_floor).mean()) if len(ink_recto_vals) else 0.0
    bleed_raw = bleed_excess = None
    if nbr_ink_mean is not None:
        paired_mean = float(paired_recto_vals.mean())
        paired_excess = float(np.maximum(0.0, paired_recto_vals - bg_floor).mean())
        exc_nbr = float(np.maximum(0.0, ink_nbr_vals - bg_floor).mean())
        bleed_raw = nbr_ink_mean / max(paired_mean, 1e-6)
        bleed_excess = exc_nbr / max(paired_excess, 1e-6)
    ink_cnr = (recto_ink_mean - recto_bg_mean) / max(recto_bg_std, 1e-6)

    # Air-gap spill ratio along surface normal: mean pred in inter-sheet air gaps / mean pred at recto ink
    gap_centers = [d for d in (geom.d_gap_neg, geom.d_gap_pos) if d is not None]
    air_gap_spill: float | None = None
    if gap_centers and np.any(m_ink):
        gap_ks = [k for k, d in enumerate(offsets) if any(abs(d - g) <= 1 for g in gap_centers)]
        gap_mask = m_ink & np.all(valid_slab[..., gap_ks], axis=-1)
        if gap_ks and gap_mask.any():
            gap_vals = pred_slab[..., gap_ks].mean(axis=-1)[gap_mask]
            gap_exc = float(np.maximum(0.0, gap_vals - bg_floor).mean())
            air_gap_spill = round(float(gap_exc / max(exc_recto, 1e-6)), 4)

    # Depth curves (AUC & excess ink response at every offset d)
    depth_auc = []
    depth_exc = []
    exc_arr = []
    for k, d in enumerate(offsets):
        vk = valid_slab[:, :, k]
        mi_k = ink_mask & vk
        mb_k = bg_mask & vk
        me_k = mi_k | mb_k
        if np.any(mi_k) and np.any(mb_k):
            auc_k = roc_auc(mi_k[me_k].astype(np.int32), pred_slab[:, :, k][me_k])
            exc_k = float(pred_slab[:, :, k][mi_k].mean() - pred_slab[:, :, k][mb_k].mean())
        else:
            auc_k = float("nan")
            exc_k = float("nan")
        depth_auc.append([float(d), round(auc_k, 4) if np.isfinite(auc_k) else None])
        depth_exc.append([float(d), _round_finite(exc_k, 5)])
        exc_arr.append(exc_k)

    fwhm_vx = compute_normal_fwhm(offsets, np.asarray(exc_arr), d_recto)
    fwhm_um = round(fwhm_vx * voxel_size_um, 1) if fwhm_vx is not None else None

    report = AntiBleedReport(
        voxel_size_um=float(voxel_size_um),
        thin_slab_half_width_vx=int(thin_slab_half_width_vx),
        n_ink_pixels=int(m_ink.sum()),
        n_bg_pixels=int(m_bg.sum()),
        d_recto=int(d_recto),
        neighbor_offsets=nbr_centers,
        unmeasured_neighbor_offsets=unmeasured,
        recto_slab_auc=_round_finite(r_auc, 4),
        recto_slab_ap=_round_finite(r_ap, 4),
        nbr_neg_bleed_auc=_round_finite(nbr_neg_auc, 4),
        nbr_pos_bleed_auc=_round_finite(nbr_pos_auc, 4),
        worst_neighbor_bleed_auc=_round_finite(worst_nbr_auc, 4),
        bleed_leakage_index=_round_finite(bleed_leakage_idx, 4),
        sheet_specificity_auc=_round_finite(spec_auc, 4),
        bleed_ratio_raw=_round_finite(bleed_raw, 4),
        bleed_ratio_excess=_round_finite(bleed_excess, 4),
        air_gap_spill_ratio=air_gap_spill,
        recto_ink_mean=round(recto_ink_mean, 4),
        recto_bg_mean=round(recto_bg_mean, 4),
        neighbor_ink_mean=_round_finite(nbr_ink_mean, 4),
        ink_cnr=round(ink_cnr, 3),
        normal_fwhm_voxels=round(fwhm_vx, 2) if fwhm_vx is not None else None,
        normal_fwhm_um=fwhm_um,
        depth_auc_curve=depth_auc,
        depth_excess_curve=depth_exc,
    )
    arrays = {
        "ct_slab": ct_slab,
        "pred_slab": pred_slab,
        "valid_slab": valid_slab,
        "recto_map": recto_map,
        "nbr_map": nbr_map,
        "offsets": np.asarray(offsets, dtype=np.int32),
    }
    return report, geom, arrays


def _validate_volumes(prediction: np.ndarray, ct: np.ndarray, voxel_um: float) -> None:
    if ct.ndim != 3 or prediction.shape != ct.shape:
        raise ValueError("CT and prediction must be matching 3D ZYX arrays")
    if not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("voxel size must be positive and finite")
    if not np.isfinite(ct).all() or not np.isfinite(prediction).all():
        raise ValueError("CT and prediction must contain finite values")


def compute_crop_internal_sheetness(
    cube_ct: np.ndarray,
    sigma: float = 1.6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly crop-internal 3D planar sheetness detector (ZERO external mesh/segmentation!).
    Uses the 3D Hessian eigenvalues of the smoothed CT crop:
      Bright planar papyrus sheets have lambda_1 << 0 and |lambda_2|, |lambda_3| << |lambda_1|.
    Returns:
      sheetness: (D, H, W) float32 in [0, 1], peaking sharply on papyrus sheet ridges and 0 in air gaps.
      papyrus_gate: (D, H, W) float32 soft intensity mask suppressing low-density air gaps.
    """
    if cube_ct.ndim != 3 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sheetness requires a 3D crop and positive finite sigma")
    vol = cube_ct.astype(np.float32, copy=False)
    if not vol.size or vol.min() == vol.max():
        return np.zeros_like(vol), np.zeros_like(vol)
    # Normalize crop intensities cleanly
    p10, p95 = np.percentile(vol, [10, 95])
    vol_n = np.clip((vol - p10) / max(p95 - p10, 1e-6), 0.0, 1.5)

    # Soft intensity gate (suppresses dark inter-sheet air gaps)
    papyrus_gate = np.clip((vol_n - 0.15) / 0.45, 0.0, 1.0).astype(np.float32)

    # 3D Hessian components at scale sigma
    h_zz = ndi.gaussian_filter(vol_n, sigma=sigma, order=(2, 0, 0))
    h_yy = ndi.gaussian_filter(vol_n, sigma=sigma, order=(0, 2, 0))
    h_xx = ndi.gaussian_filter(vol_n, sigma=sigma, order=(0, 0, 2))
    h_zy = ndi.gaussian_filter(vol_n, sigma=sigma, order=(1, 1, 0))
    h_zx = ndi.gaussian_filter(vol_n, sigma=sigma, order=(1, 0, 1))
    h_yx = ndi.gaussian_filter(vol_n, sigma=sigma, order=(0, 1, 1))

    D, H, W = vol.shape
    sheetness = np.zeros((D, H, W), dtype=np.float32)
    # Batch the eigensolver to bound temporary Hessian-matrix storage.
    slab_sz = 32
    for z0 in range(0, D, slab_sz):
        z1 = min(D, z0 + slab_sz)
        sz_len = z1 - z0
        M = np.empty((sz_len, H, W, 3, 3), dtype=np.float32)
        M[..., 0, 0] = h_zz[z0:z1]
        M[..., 1, 1] = h_yy[z0:z1]
        M[..., 2, 2] = h_xx[z0:z1]
        M[..., 0, 1] = M[..., 1, 0] = h_zy[z0:z1]
        M[..., 0, 2] = M[..., 2, 0] = h_zx[z0:z1]
        M[..., 1, 2] = M[..., 2, 1] = h_yx[z0:z1]
        # Eigenvalues sorted ascending: eig[..., 0] <= eig[..., 1] <= eig[..., 2]
        eig = np.linalg.eigvalsh(M)
        # Sort by descending magnitude so |l1| >= |l2| >= |l3|
        idx = np.argsort(np.abs(eig), axis=-1)[..., ::-1]
        l1 = np.take_along_axis(eig, idx[..., 0:1], axis=-1)[..., 0]
        l2 = np.take_along_axis(eig, idx[..., 1:2], axis=-1)[..., 0]
        l3 = np.take_along_axis(eig, idx[..., 2:3], axis=-1)[..., 0]

        # Bright sheet ridge: l1 < 0, planar ratio R_a = |l2| / |l1| small
        neg_mask = l1 < 0.0
        abs_l1 = np.maximum(np.abs(l1), 1e-6)
        r_a = np.abs(l2) / abs_l1
        frob = np.sqrt(l1 * l1 + l2 * l2 + l3 * l3)
        # Scale c calibrated to 75th percentile of negative ridge magnitude
        c = 0.08
        s_slab = np.where(
            neg_mask,
            np.exp(-(r_a * r_a) / (2.0 * 0.5 * 0.5)) * (1.0 - np.exp(-(frob * frob) / (2.0 * c * c))),
            0.0,
        )
        sheetness[z0:z1] = s_slab.astype(np.float32)

    # Normalize sheetness to [0, 1] using p99 inside the crop
    p99 = float(np.percentile(sheetness, 99.5))
    if p99 > 1e-6:
        sheetness = np.clip(sheetness / p99, 0.0, 1.0)
    return sheetness, papyrus_gate


def evaluate_unsupervised_3d_localization(
    pred_vol_zyx: np.ndarray,
    ct_vol_zyx: np.ndarray,
    voxel_size_um: float = 8.640,
    hessian_sigma_vx: float = 1.6,
) -> tuple[UnsupervisedLocalizationReport, np.ndarray, np.ndarray]:
    """
    Label-free, mesh-free 3D wrap localization audit (works directly on the 13 reserved scrolls!).
    Uses crop-internal 3D Hessian planar sheetness and CT papyrus density to quantify how much
    predicted ink mass lands on physical papyrus sheets vs floating in inter-sheet air gaps.
    """
    _validate_volumes(pred_vol_zyx, ct_vol_zyx, voxel_size_um)
    sheetness, papyrus_gate = compute_crop_internal_sheetness(ct_vol_zyx, sigma=hessian_sigma_vx)
    pred = pred_vol_zyx.astype(np.float32, copy=False)
    if not pred.size:
        empty = UnsupervisedLocalizationReport(voxel_size_um, hessian_sigma_vx, 0, 0, 0, 0, 0, 0)
        return empty, sheetness, papyrus_gate

    pap_mask = papyrus_gate >= 0.55
    # Restrict air-gap evaluation to inter-sheet air within ~6 voxels of papyrus
    # so far-away empty exterior scroll background cannot dilute air_gap_spill_ratio!
    near_pap = ndi.binary_dilation(pap_mask, iterations=6)
    air_mask = (papyrus_gate <= 0.15) & near_pap
    if not np.any(air_mask):
        air_mask = papyrus_gate <= 0.15
    ridge_mask = sheetness >= 0.25

    bg_floor = float(np.percentile(pred, 25))
    excess = np.maximum(0.0, pred - bg_floor)
    total_mass = float(excess.sum())

    sheet_energy = float(excess[pap_mask].sum() / total_mass) if total_mass > 1e-8 else 0.0
    p95_pred = float(np.percentile(pred, 95))
    top5_mask = pred >= max(p95_pred, bg_floor + 1e-6)
    ridge_conc = float(ridge_mask[top5_mask].mean()) if np.any(top5_mask) else 0.0

    mean_pap = float(excess[pap_mask].mean()) if np.any(pap_mask) else 0.0
    mean_air = float(excess[air_mask].mean()) if np.any(air_mask) else 0.0
    air_spill = float(mean_air / max(mean_pap, 1e-6))

    rep = UnsupervisedLocalizationReport(
        voxel_size_um=float(voxel_size_um),
        hessian_sigma_vx=float(hessian_sigma_vx),
        sheet_energy_concentration=round(sheet_energy, 4),
        sheet_ridge_concentration=round(ridge_conc, 4),
        air_gap_spill_ratio=round(air_spill, 4),
        mean_pred_on_papyrus=round(mean_pap, 5),
        mean_pred_in_air_gap=round(mean_air, 5),
        papyrus_voxel_fraction=round(float(pap_mask.mean()), 4),
    )
    return rep, sheetness, papyrus_gate


def render_antibleed_diagnostic_png(
    out_png: str | Path,
    ct_vol_zyx: np.ndarray,
    pred_vol_zyx: np.ndarray,
    report: AntiBleedReport | None = None,
    geom: SheetGeometry | None = None,
    arrays: dict[str, np.ndarray] | None = None,
    sheetness_zyx: np.ndarray | None = None,
    unsup_report: UnsupervisedLocalizationReport | None = None,
) -> None:
    """Render a clean diagnostic PNG showing 3D wrap cross-sections (and recto/neighbor slabs if available)."""
    from PIL import Image, ImageDraw

    if not ct_vol_zyx.size:
        image = Image.new("RGB", (320, 50), (14, 15, 19))
        ImageDraw.Draw(image).text((10, 17), "Empty CT crop", fill=(225, 240, 225))
        image.save(out_png)
        return

    def _norm_u8(arr: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
        a = arr.astype(np.float32)
        if lo is None:
            lo = float(np.percentile(a, 2))
        if hi is None:
            hi = float(np.percentile(a, 98))
        return (np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255).astype(np.uint8)

    def _heat(u8: np.ndarray) -> np.ndarray:
        x = u8.astype(np.float32) / 255.0
        r = np.clip(1.6 * x, 0, 1)
        g = np.clip(1.6 * x - 0.55, 0, 1)
        b = np.clip(2.0 * x - 1.35 + 0.35 * np.sin(np.pi * x), 0, 1)
        return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

    SZ = 320
    PAD = 10
    HDR = 28

    def _res(rgb: np.ndarray) -> Image.Image:
        return Image.fromarray(rgb).resize((SZ, SZ), Image.BILINEAR)

    def _metric(value: float | None, digits: int) -> str:
        return "unavailable" if value is None else f"{value:.{digits}f}"

    rows = []
    # Optional Row 1: Recto vs Neighbor Bleed slabs when surface evaluation ran
    if (report is not None and geom is not None and arrays is not None
            and report.neighbor_offsets):
        ct_slab = arrays["ct_slab"]
        offs = arrays["offsets"]
        k_recto = int(np.where(offs == geom.d_recto)[0][0])
        nbr_d = report.neighbor_offsets[0]
        k_nbr = int(np.where(offs == nbr_d)[0][0])
        rm = arrays["recto_map"]
        nm = arrays["nbr_map"]
        hi_r = max(float(np.percentile(rm, 99.2)), 1e-4)
        ct_r = _norm_u8(ct_slab[:, :, k_recto])
        ct_n = _norm_u8(ct_slab[:, :, k_nbr])
        row_s = [
            (f"CT Recto (d={geom.d_recto})", _res(np.stack([ct_r] * 3, axis=-1))),
            (f"Pred Recto (AUC={_metric(report.recto_slab_auc, 3)})", _res(_heat(_norm_u8(rm, 0.0, hi_r)))),
            (f"CT Neighbor (d={nbr_d})", _res(np.stack([ct_n] * 3, axis=-1))),
            (f"Neighbor Slabs (leak={_metric(report.bleed_leakage_index, 2)})", _res(_heat(_norm_u8(nm, 0.0, hi_r)))),
        ]
        rows.append(row_s)

    # Row: 3D Cross-section (mid-z slice) showing CT wraps, Sheetness, Pred overlay, and Normal/Stats card
    z_mid = ct_vol_zyx.shape[0] // 2
    ct_sl = _norm_u8(ct_vol_zyx[z_mid])
    ct_rgb = np.stack([ct_sl] * 3, axis=-1)
    p_hi = max(float(np.percentile(pred_vol_zyx, 99.5)), 1e-4)
    p_sl = np.clip(pred_vol_zyx[z_mid].astype(np.float32) / p_hi, 0.0, 1.0)
    heat_sl = _heat((p_sl * 255).astype(np.uint8)).astype(np.float32)
    alpha = np.clip((p_sl - 0.15) / 0.85, 0.0, 1.0)[..., None] * 0.80
    ov = np.clip(ct_rgb.astype(np.float32) * (1.0 - alpha) + heat_sl * alpha, 0, 255).astype(np.uint8)

    if sheetness_zyx is not None:
        sh_im = _res(_heat(_norm_u8(sheetness_zyx[z_mid], 0.0, 1.0)))
    else:
        sh_im = _res(_heat((p_sl * 255).astype(np.uint8)))

    card = Image.new("RGB", (SZ, SZ), (18, 20, 26))
    cd = ImageDraw.Draw(card)
    y_txt = 16
    cd.text((12, y_txt), "3D Ink Anti-Bleed Scorecard", fill=(180, 240, 200))
    y_txt += 26
    if report is not None:
        lines = [
            f"recto_slab_auc   : {_metric(report.recto_slab_auc, 4)}",
            f"recto_slab_ap    : {_metric(report.recto_slab_ap, 4)}",
            f"nbr_neg_bleed    : {report.nbr_neg_bleed_auc}",
            f"nbr_pos_bleed    : {report.nbr_pos_bleed_auc}",
            f"bleed_leakage_idx: {_metric(report.bleed_leakage_index, 3)}",
            f"air_gap_spill    : {report.air_gap_spill_ratio}",
            f"normal_fwhm_um   : {report.normal_fwhm_um}",
        ]
        for ln in lines:
            cd.text((12, y_txt), ln, fill=(220, 225, 235))
            y_txt += 20
        y_txt += 8
    if unsup_report is not None:
        cd.text((12, y_txt), "Unsupervised (Label-Free):", fill=(150, 220, 255))
        y_txt += 22
        for ln in [
            f"sheet_energy_conc: {unsup_report.sheet_energy_concentration:.3f}",
            f"sheet_ridge_conc : {unsup_report.sheet_ridge_concentration:.3f}",
            f"air_gap_spill    : {unsup_report.air_gap_spill_ratio:.3f}",
        ]:
            cd.text((12, y_txt), ln, fill=(220, 225, 235))
            y_txt += 20

    row_x = [
        (f"3D Cross-Section CT (z={z_mid})", _res(ct_rgb)),
        ("3D Hessian Sheetness" if sheetness_zyx is not None else "3D Pred Slice", sh_im),
        ("3D Pred Overlay on Wraps", _res(ov)),
        ("Summary Metrics", card),
    ]
    rows.append(row_x)

    W_tot = 4 * SZ + 5 * PAD
    H_tot = len(rows) * (SZ + HDR + PAD) + PAD
    canvas = Image.new("RGB", (W_tot, H_tot), (14, 15, 19))
    draw = ImageDraw.Draw(canvas)
    for r_i, r in enumerate(rows):
        y_top = PAD + r_i * (SZ + HDR + PAD)
        for c_i, (title, im) in enumerate(r):
            x_left = PAD + c_i * (SZ + PAD)
            draw.text((x_left + 4, y_top + 6), title, fill=(225, 240, 225))
            canvas.paste(im, (x_left, y_top + HDR))
    canvas.save(out_png)


def report_to_dict(report: AntiBleedReport, geom: SheetGeometry) -> dict[str, Any]:
    return {"metrics": asdict(report), "sheet_geometry": asdict(geom)}
