"""Cross-model 3D mask refinement: fuse TAPSeg (individual teeth + pulp) with DentalSegmentator
(Upper Teeth=3, Lower Teeth=4) to remove non-tooth artifacts and split fused opposing molars.

General, anatomy-principled rules (zero scan-specific hardcoding):
1. Debris / bite-block removal:
   Drop any TAPSeg tooth instance whose voxel overlap with DentalSegmentator teeth (class 3 | 4)
   is below `min_ds_teeth_overlap` (default 0.15). Removes plastic bite-blocks / chin-rests.
2. Opposing-arch fused-tooth split:
   If a TAPSeg tooth instance overlaps BOTH DS Upper Teeth (3) >= `split_min_ratio` (0.20) AND
   DS Lower Teeth (4) >= `split_min_ratio` (0.20), split it cleanly into an upper and lower
   instance via Euclidean distance transform to DS class 3 vs class 4.
3. Affected-quadrant FDI sequence repair:
   When a quadrant had a false-positive tooth removed or a split tooth inserted (in FDI mode),
   compact/re-sequence ONLY that affected quadrant's teeth from midline (anterior) to posterior
   along the arch (positions 1..8) without touching clean quadrants.
4. Synchronized pulp reassignment:
   Re-assign pulp connected components to the refined tooth IDs (`tooth_id + 100`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from anatomy_geometry import align_mask_to_reference, assign_pulp_to_teeth, classify_tooth_labels


def _quadrant_of_fdi(tid: int) -> int:
    return tid // 10 if (11 <= tid <= 48) else 0


def _resequence_quadrant_fdi(
    teeth_arr: np.ndarray,
    quadrant: int,
    member_ids: List[int],
    affine: np.ndarray,
) -> Dict[int, int]:
    """Order teeth in a single FDI quadrant (1, 2, 3, or 4) from anterior midline -> posterior.

    Uses physical RAS coordinates:
    - X: Right (+X) / Left (-X); midline is near X=0 (or arch mean X).
    - Y: Anterior (+Y) / Posterior (-Y).
    Ordering along the half-arch from central incisor (position 1) to wisdom tooth (position 8):
    project onto polar angle around the arch posterior center, which is strictly monotonic along
    a U-shaped dental arch (incisors -> canine -> premolars -> molars).
    """
    if not member_ids:
        return {}
    centroids_ras: List[Tuple[int, np.ndarray]] = []
    for tid in member_ids:
        coords = np.argwhere(teeth_arr == tid)
        if coords.size == 0:
            continue
        c_ijk = coords.mean(axis=0)
        c_xyz = (affine @ np.array([c_ijk[0], c_ijk[1], c_ijk[2], 1.0], dtype=np.float64))[:3]
        centroids_ras.append((tid, c_xyz))

    if not centroids_ras:
        return {}

    # Compute arch center across ALL teeth in the same jaw (upper: Q1+Q2, lower: Q3+Q4) for stable polar angle.
    same_jaw_qs = (1, 2) if quadrant in (1, 2) else (3, 4)
    jaw_pts = []
    for v in np.unique(teeth_arr):
        vi = int(v)
        if _quadrant_of_fdi(vi) in same_jaw_qs or vi in member_ids:
            cs = np.argwhere(teeth_arr == vi)
            if cs.size > 0:
                c_ijk = cs.mean(axis=0)
                jaw_pts.append((affine @ np.array([c_ijk[0], c_ijk[1], c_ijk[2], 1.0], dtype=np.float64))[:3])
    jaw_pts_arr = np.asarray(jaw_pts, dtype=np.float64)
    mid_x = float(np.median(jaw_pts_arr[:, 0]))
    post_y = float(np.min(jaw_pts_arr[:, 1])) - 5.0  # behind posterior-most molars

    # Angle from anterior midline (+Y axis, angle=0) sweeping laterally & posteriorly toward the molars:
    # Right side (Q1, Q4): dx = x - mid_x >= 0 -> atan2(+dx, y - post_y) increases from incisor -> molar.
    # Left side  (Q2, Q3): dx = mid_x - x >= 0 -> atan2(+dx, y - post_y) increases from incisor -> molar.
    is_right = quadrant in (1, 4)

    def _arch_key(item: Tuple[int, np.ndarray]) -> float:
        _, xyz = item
        dx = (xyz[0] - mid_x) if is_right else (mid_x - xyz[0])
        dy = xyz[1] - post_y
        return float(np.arctan2(dx, dy))

    centroids_ras.sort(key=_arch_key)
    mapping: Dict[int, int] = {}
    for pos, (old_tid, _) in enumerate(centroids_ras, start=1):
        if pos <= 8:
            mapping[old_tid] = quadrant * 10 + pos
        else:
            mapping[old_tid] = 1000 + old_tid
    return mapping


def refine_three_masks(
    *,
    volume_path: Path,
    teeth_mask_path: Path,
    pulp_mask_path: Path,
    jaw_canal_mask_path: Path,
    out_teeth_path: Path,
    out_pulp_path: Path,
    min_ds_teeth_overlap: float = 0.15,
    split_min_ratio: float = 0.20,
    min_split_voxels: int = 300,
) -> Dict[str, Any]:
    """Run cross-model TAPSeg + DentalSegmentator refinement and write refined teeth & pulp NIfTIs."""
    ref_img = nib.as_closest_canonical(nib.load(str(volume_path)))
    affine = np.asarray(ref_img.affine, dtype=np.float64)

    teeth_arr, _ = align_mask_to_reference(nib.load(str(teeth_mask_path)), ref_img)
    pulp_arr, _ = align_mask_to_reference(nib.load(str(pulp_mask_path)), ref_img)
    jaw_arr, _ = align_mask_to_reference(nib.load(str(jaw_canal_mask_path)), ref_img)

    ds_upper = jaw_arr == 3
    ds_lower = jaw_arr == 4
    ds_teeth = ds_upper | ds_lower
    has_ds_teeth = bool(np.any(ds_teeth))

    orig_cls = classify_tooth_labels(teeth_arr)
    is_fdi_mode = orig_cls["mode"] in ("tapseg_fdi_heuristic", "tapseg_fdi_heuristic_with_extras")

    refined = teeth_arr.astype(np.int32, copy=True)
    dropped: List[Dict[str, Any]] = []
    splits: List[Dict[str, Any]] = []
    arch_flips: List[Dict[str, Any]] = []
    affected_quadrants: Set[int] = set()
    temp_split_quadrant: Dict[int, int] = {}  # temp_id -> target quadrant (1,2,3,4)
    next_temp_id = 900

    # Precompute arch midline X in RAS for reliable Left/Right quadrant assignment on cross-arch flips
    arch_mid_x = 0.0
    if has_ds_teeth:
        ds_pts = np.argwhere(ds_teeth[::4, ::4, ::4]) * 4.0
        if ds_pts.size > 0:
            ras_pts = (affine @ np.hstack([ds_pts, np.ones((len(ds_pts), 1))]).T).T[:, 0]
            arch_mid_x = float(np.median(ras_pts))

    if has_ds_teeth:
        for tid in list(orig_cls["label_ids"]):
            m = refined == tid
            n = int(np.count_nonzero(m))
            if n == 0:
                continue
            ou = int(np.count_nonzero(m & ds_upper))
            ol = int(np.count_nonzero(m & ds_lower))
            oa_ratio = (ou + ol) / float(n)

            # Rule 1: Drop non-tooth artifact / bite-block with negligible DS teeth overlap
            if oa_ratio < min_ds_teeth_overlap:
                refined[m] = 0
                q = _quadrant_of_fdi(tid)
                if q:
                    affected_quadrants.add(q)
                dropped.append({
                    "dropped_id": int(tid),
                    "voxels": n,
                    "ds_teeth_overlap_ratio": round(oa_ratio, 4),
                    "reason": "below_min_ds_teeth_overlap",
                })
                continue

            # Rule 2a: Cross-arch FDI flip repair (e.g., partial-FOV lower tooth mis-labeled as upper 22/23)
            ru = ou / float(n)
            rl = ol / float(n)
            q_orig = _quadrant_of_fdi(tid)
            if is_fdi_mode and q_orig in (1, 2, 3, 4):
                is_upper_fdi = q_orig in (1, 2)
                wrong_upper = is_upper_fdi and rl >= 0.70 and ru <= 0.15
                wrong_lower = (not is_upper_fdi) and ru >= 0.70 and rl <= 0.15
                if wrong_upper or wrong_lower:
                    c_ijk = np.argwhere(m).mean(axis=0)
                    cx_ras = float((affine @ np.array([c_ijk[0], c_ijk[1], c_ijk[2], 1.0]))[0])
                    is_right_side = cx_ras >= arch_mid_x
                    q_target = (4 if is_right_side else 3) if wrong_upper else (1 if is_right_side else 2)
                    new_temp = next_temp_id
                    next_temp_id += 1
                    refined[m] = new_temp
                    temp_split_quadrant[new_temp] = q_target
                    affected_quadrants.add(q_orig)
                    affected_quadrants.add(q_target)
                    arch_flips.append({
                        "original_id": int(tid),
                        "new_temp_id": int(new_temp),
                        "from_quadrant": int(q_orig),
                        "to_quadrant": int(q_target),
                        "ds_upper_ratio": round(ru, 4),
                        "ds_lower_ratio": round(rl, 4),
                    })
                    continue

            # Rule 2b: Split opposing-arch fused teeth (both DS_upper and DS_lower >= split_min_ratio)
            if ru >= split_min_ratio and rl >= split_min_ratio:
                coords = np.argwhere(m)
                lo = np.maximum(0, coords.min(axis=0) - 2)
                hi = np.minimum(np.array(refined.shape), coords.max(axis=0) + 3)
                sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

                m_sub = m[sl]
                u_sub = ds_upper[sl]
                l_sub = ds_lower[sl]
                dist_u = ndi.distance_transform_edt(~u_sub)
                dist_l = ndi.distance_transform_edt(~l_sub)
                upper_part = m_sub & (dist_u <= dist_l)
                lower_part = m_sub & (~upper_part)

                nu = int(np.count_nonzero(upper_part))
                nl = int(np.count_nonzero(lower_part))
                if nu >= min_split_voxels and nl >= min_split_voxels:
                    q_orig = _quadrant_of_fdi(tid)
                    # Determine side (Right: Q1/Q4, Left: Q2/Q3) from original quadrant or physical X
                    if q_orig in (1, 4):
                        q_upper, q_lower = 1, 4
                    elif q_orig in (2, 3):
                        q_upper, q_lower = 2, 3
                    else:
                        c_ijk = coords.mean(axis=0)
                        cx_ras = float((affine @ np.array([c_ijk[0], c_ijk[1], c_ijk[2], 1.0]))[0])
                        q_upper, q_lower = (1, 4) if cx_ras >= 0 else (2, 3)

                    new_temp = next_temp_id
                    next_temp_id += 1
                    sub_ref = refined[sl]
                    if q_orig in (3, 4):
                        # Keep lower part on original tid, move upper part to new_temp in q_upper
                        sub_ref[upper_part] = new_temp
                        temp_split_quadrant[new_temp] = q_upper
                        affected_quadrants.add(q_upper)
                        kept_arch, split_arch = "lower", "upper"
                    else:
                        # Keep upper part on original tid, move lower part to new_temp in q_lower
                        sub_ref[lower_part] = new_temp
                        temp_split_quadrant[new_temp] = q_lower
                        affected_quadrants.add(q_lower)
                        kept_arch, split_arch = "upper", "lower"

                    splits.append({
                        "original_id": int(tid),
                        "kept_arch": kept_arch,
                        "new_temp_id": int(new_temp),
                        "split_arch": split_arch,
                        "upper_voxels": nu,
                        "lower_voxels": nl,
                    })

    # Rule 3: Compact/resequence ONLY affected quadrants in FDI mode
    relabel_maps: Dict[str, Dict[str, int]] = {}
    if is_fdi_mode and affected_quadrants:
        final_arr = refined.copy()
        for q in sorted(affected_quadrants):
            members = [
                int(v) for v in np.unique(refined)
                if _quadrant_of_fdi(int(v)) == q or temp_split_quadrant.get(int(v)) == q
            ]
            q_map = _resequence_quadrant_fdi(refined, q, members, affine)
            # Clear old voxels of this quadrant first, then write remapped labels cleanly
            for old_id in members:
                final_arr[refined == old_id] = 0
            for old_id, new_id in q_map.items():
                final_arr[refined == old_id] = new_id
            relabel_maps[f"Q{q}"] = {str(k): int(v) for k, v in q_map.items()}
        refined = final_arr

    # Rule 4: Reassign pulp components cleanly to refined tooth IDs
    pulp_refined, pulp_info = assign_pulp_to_teeth(
        refined, pulp_arr > 0, min_overlap_ratio=0.01, tooth_id_offset=100
    )

    out_teeth_path = Path(out_teeth_path).resolve()
    out_pulp_path = Path(out_pulp_path).resolve()
    out_teeth_path.parent.mkdir(parents=True, exist_ok=True)
    out_pulp_path.parent.mkdir(parents=True, exist_ok=True)

    for p_out, arr_out in ((out_teeth_path, refined.astype(np.uint16)), (out_pulp_path, pulp_refined.astype(np.uint16))):
        img_out = nib.Nifti1Image(arr_out, ref_img.affine)
        img_out.set_sform(ref_img.affine, code=1)
        img_out.set_qform(ref_img.affine, code=1)
        nib.save(img_out, str(p_out))

    after_cls = classify_tooth_labels(refined)
    return {
        "refinement_applied": True,
        "has_ds_teeth_prior": has_ds_teeth,
        "before_tooth_count": orig_cls["tooth_count"],
        "after_tooth_count": after_cls["tooth_count"],
        "after_mode": after_cls["mode"],
        "dropped_artifacts": dropped,
        "cross_arch_flips": arch_flips,
        "split_opposing_teeth": splits,
        "affected_quadrants_resequenced": relabel_maps,
        "pulp_reassignment": pulp_info,
        "out_teeth_path": str(out_teeth_path),
        "out_pulp_path": str(out_pulp_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-model 3D refinement: TAPSeg + DentalSegmentator.")
    ap.add_argument("--volume", required=True)
    ap.add_argument("--teeth-mask", required=True)
    ap.add_argument("--pulp-mask", required=True)
    ap.add_argument("--jaw-canal-mask", required=True)
    ap.add_argument("--out-teeth", required=True)
    ap.add_argument("--out-pulp", required=True)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    rep = refine_three_masks(
        volume_path=Path(args.volume),
        teeth_mask_path=Path(args.teeth_mask),
        pulp_mask_path=Path(args.pulp_mask),
        jaw_canal_mask_path=Path(args.jaw_canal_mask),
        out_teeth_path=Path(args.out_teeth),
        out_pulp_path=Path(args.out_pulp),
    )
    if args.report:
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
