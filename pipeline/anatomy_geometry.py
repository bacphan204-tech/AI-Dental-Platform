"""Geometry verification, FDI vs raw-instance classification, pulp assignment, and 3-plane QA overlay.

Keeps teeth, pulp, and jaw/canal masks strictly separate while validating alignment to the reference CBCT volume.
Works both on Kaggle GPU and on local Windows CPU (requires only numpy, scipy, nibabel, Pillow).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

VALID_FDI_TEETH = {
    11, 12, 13, 14, 15, 16, 17, 18,
    21, 22, 23, 24, 25, 26, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38,
    41, 42, 43, 44, 45, 46, 47, 48,
}

# DentalSegmentator v1.0.0-alpha official label table (from SlicerDentalSegmentator SegmentationWidget.py)
DENTAL_SEGMENTATOR_LABELS = {
    1: "Maxilla & Upper Skull",
    2: "Mandible",
    3: "Upper Teeth",
    4: "Lower Teeth",
    5: "Mandibular canal",
}


def align_mask_to_reference(
    mask_img: nib.Nifti1Image,
    ref_img: nib.Nifti1Image,
    atol_affine: float = 1e-3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return mask array in ref_img canonical grid, using nearest-neighbor resample only if needed."""
    ref_can = nib.as_closest_canonical(ref_img)
    msk_can = nib.as_closest_canonical(mask_img)

    same_shape = msk_can.shape == ref_can.shape
    same_affine = np.allclose(msk_can.affine, ref_can.affine, atol=atol_affine)
    resampled = False

    if same_shape and same_affine:
        arr = np.asarray(msk_can.dataobj, dtype=np.int32)
    else:
        from nibabel.processing import resample_from_to

        res_img = resample_from_to(msk_can, (ref_can.shape, ref_can.affine), order=0)
        arr = np.rint(np.asarray(res_img.dataobj)).astype(np.int32)
        resampled = True

    return arr, {
        "original_shape": [int(x) for x in mask_img.shape],
        "canonical_shape": [int(x) for x in msk_can.shape],
        "reference_shape": [int(x) for x in ref_can.shape],
        "same_shape": bool(same_shape),
        "same_affine": bool(same_affine),
        "resampled_nearest": bool(resampled),
        "max_affine_diff": float(np.max(np.abs(msk_can.affine - ref_can.affine))),
    }


def classify_tooth_labels(teeth_mask: np.ndarray) -> Dict[str, Any]:
    """Distinguish valid FDI labels (11..48), TAPSeg FDI + extras (>=1000), and raw fallback instance IDs.

    TAPSeg relabel_smooth.py uses extras_offset=1000 for unmatched/supernumerary teeth while labeling
    matched teeth as FDI 11..48. Preserves valid FDI teeth instead of downgrading the entire scan.
    """
    vals, counts = np.unique(teeth_mask, return_counts=True)
    nonzero = [(int(v), int(c)) for v, c in zip(vals, counts) if int(v) > 0]
    ids = [v for v, _ in nonzero]
    if not ids:
        return {
            "mode": "empty",
            "fdi_verified": False,
            "tooth_count": 0,
            "label_ids": [],
            "fdi_ids": [],
            "extra_ids": [],
            "non_fdi_ids": [],
            "voxel_counts": {},
            "note": "No tooth labels present in mask.",
        }

    fdi_ids = [v for v in ids if v in VALID_FDI_TEETH]
    extra_ids = [v for v in ids if v >= 1000]
    other_non_fdi = [v for v in ids if v not in VALID_FDI_TEETH and v < 1000]

    if not other_non_fdi and fdi_ids and not extra_ids:
        mode = "tapseg_fdi_heuristic"
        note = (
            "All nonzero IDs fall in FDI set (11..48), produced by heuristic relabeling; "
            "manual clinician verification of tooth numbering is still required."
        )
    elif not other_non_fdi and fdi_ids and extra_ids:
        mode = "tapseg_fdi_heuristic_with_extras"
        note = (
            f"Found {len(fdi_ids)} heuristic FDI teeth (11..48) plus {len(extra_ids)} TAPSeg extra/unmatched "
            f"tooth ID(s) >=1000 ({extra_ids[:6]}); clinician verification required."
        )
    else:
        mode = "raw_instance_id"
        note = (
            f"Found non-FDI label IDs {(other_non_fdi + extra_ids)[:10]} — "
            "treating as raw instance IDs, NOT clinical FDI numbers."
        )

    return {
        "mode": mode,
        "fdi_verified": False,
        "tooth_count": len(ids),
        "label_ids": ids,
        "fdi_ids": fdi_ids,
        "extra_ids": extra_ids,
        "non_fdi_ids": other_non_fdi + extra_ids,
        "voxel_counts": {str(v): c for v, c in nonzero},
        "note": note,
    }


def assign_pulp_to_teeth(
    teeth_mask: np.ndarray,
    pulp_binary: np.ndarray,
    min_overlap_ratio: float = 0.01,
    tooth_id_offset: int = 100,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Assign 3D connected components of binary pulp mask to overlapping tooth IDs.

    Mirrors TAPSeg's _assignPulpComponentsToToothLabels logic:
    - Each connected component C of pulp_binary is assigned to argmax_t |C ∩ M_t|
      if max(|C ∩ M_t|) / |C| >= min_overlap_ratio.
    - Output label is (tooth_id + tooth_id_offset) when teeth are FDI (e.g. 11 -> 111),
      or (tooth_id + tooth_id_offset) with metadata clearly noting instance mode.
    """
    pulp_bool = np.asarray(pulp_binary) != 0
    out = np.zeros(teeth_mask.shape, dtype=np.uint16)
    if not np.any(pulp_bool):
        return out, {"components_total": 0, "components_assigned": 0, "components_dropped": 0, "assigned_teeth": []}

    cc, n_comp = ndi.label(pulp_bool, structure=np.ones((3, 3, 3), dtype=np.uint8))
    boxes = ndi.find_objects(cc)
    assigned_count = 0
    dropped_count = 0
    assigned_teeth = set()

    for idx in range(1, n_comp + 1):
        sl = boxes[idx - 1]
        if sl is None:
            continue
        comp_mask = cc[sl] == idx
        comp_voxels = int(np.count_nonzero(comp_mask))
        if comp_voxels == 0:
            continue
        overlapping = teeth_mask[sl][comp_mask]
        overlapping = overlapping[overlapping > 0]
        if overlapping.size == 0:
            dropped_count += 1
            continue
        u_ids, u_counts = np.unique(overlapping, return_counts=True)
        best_pos = int(np.argmax(u_counts))
        best_tooth = int(u_ids[best_pos])
        overlap_ratio = float(u_counts[best_pos]) / float(comp_voxels)
        if overlap_ratio < min_overlap_ratio:
            dropped_count += 1
            continue
        out[sl][comp_mask] = np.uint16(best_tooth + tooth_id_offset)
        assigned_count += 1
        assigned_teeth.add(best_tooth)

    return out, {
        "components_total": int(n_comp),
        "components_assigned": int(assigned_count),
        "components_dropped": int(dropped_count),
        "min_overlap_ratio": float(min_overlap_ratio),
        "tooth_id_offset": int(tooth_id_offset),
        "assigned_teeth": sorted(assigned_teeth),
        "pulp_voxels_assigned": int(np.count_nonzero(out)),
    }


def _normalize_slice(sl2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    arr = np.clip((sl2d.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


def _overlay_rgb(
    base_u8: np.ndarray,
    teeth_2d: np.ndarray,
    pulp_2d: np.ndarray,
    jaw_2d: np.ndarray,
) -> np.ndarray:
    rgb = np.stack([base_u8, base_u8, base_u8], axis=-1).astype(np.float32)

    def blend(mask: np.ndarray, color: Tuple[int, int, int], alpha: float) -> None:
        if np.any(mask):
            c = np.array(color, dtype=np.float32)
            rgb[mask] = rgb[mask] * (1.0 - alpha) + c * alpha

    # DentalSegmentator: 1=Maxilla, 2=Mandible, 5=Mandibular canal
    blend(jaw_2d == 1, (90, 170, 255), 0.25)    # Maxilla (soft blue)
    blend(jaw_2d == 2, (120, 210, 160), 0.25)   # Mandible (soft green)
    blend(teeth_2d > 0, (255, 220, 90), 0.42)   # Individual teeth (gold)
    blend(pulp_2d > 0, (255, 75, 110), 0.72)    # Pulp (bright coral/red)
    blend(jaw_2d == 5, (255, 130, 0), 0.80)     # Mandibular canal (orange)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def save_mpr_qa_overlay(
    volume: np.ndarray,
    teeth_mask: np.ndarray,
    pulp_mask: np.ndarray,
    jaw_canal_mask: np.ndarray,
    output_png: Path,
    title: str = "CBCT 3-Mask QA Overlay (AI Inference)",
) -> Dict[str, Any]:
    """Render Axial / Coronal / Sagittal center slices (on tooth centroid if present) with color overlays."""
    # Choose center on teeth centroid if available, else volume center.
    fg = teeth_mask > 0
    if not np.any(fg):
        fg = jaw_canal_mask > 0
    if np.any(fg):
        coords = np.argwhere(fg)
        cx, cy, cz = [int(round(v)) for v in coords.mean(axis=0)]
    else:
        cx, cy, cz = [s // 2 for s in volume.shape]

    lo = float(np.percentile(volume, 5))
    hi = float(np.percentile(volume, 99.5))

    # Canonical RAS: X=R->L, Y=P->A, Z=I->S
    # Axial (Z=cz): rotate so A is top and R is on viewer's left (radiological convention)
    ax_v = np.flipud(volume[:, :, cz].T)
    ax_t = np.flipud(teeth_mask[:, :, cz].T)
    ax_p = np.flipud(pulp_mask[:, :, cz].T)
    ax_j = np.flipud(jaw_canal_mask[:, :, cz].T)

    # Coronal (Y=cy): S is top, R is on viewer's left
    co_v = np.flipud(volume[:, cy, :].T)
    co_t = np.flipud(teeth_mask[:, cy, :].T)
    co_p = np.flipud(pulp_mask[:, cy, :].T)
    co_j = np.flipud(jaw_canal_mask[:, cy, :].T)

    # Sagittal (X=cx): S is top, A is on left
    sa_v = np.flipud(volume[cx, :, :].T)
    sa_t = np.flipud(teeth_mask[cx, :, :].T)
    sa_p = np.flipud(pulp_mask[cx, :, :].T)
    sa_j = np.flipud(jaw_canal_mask[cx, :, :].T)

    panels = [
        (f"Axial Z={cz}", _overlay_rgb(_normalize_slice(ax_v, lo, hi), ax_t, ax_p, ax_j)),
        (f"Coronal Y={cy}", _overlay_rgb(_normalize_slice(co_v, lo, hi), co_t, co_p, co_j)),
        (f"Sagittal X={cx}", _overlay_rgb(_normalize_slice(sa_v, lo, hi), sa_t, sa_p, sa_j)),
    ]

    panel_size = 360
    header_h = 46
    footer_h = 34
    pad = 12
    canvas_w = pad * 4 + panel_size * 3
    canvas_h = header_h + panel_size + footer_h + pad * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 14), title, fill=(235, 242, 250))

    for i, (label, rgb) in enumerate(panels):
        im = Image.fromarray(rgb)
        im.thumbnail((panel_size, panel_size), Image.Resampling.BILINEAR)
        x0 = pad + i * (panel_size + pad)
        y0 = header_h
        ox = x0 + (panel_size - im.width) // 2
        oy = y0 + (panel_size - im.height) // 2
        canvas.paste(im, (ox, oy))
        draw.rectangle([x0, y0, x0 + panel_size - 1, y0 + panel_size - 1], outline=(70, 84, 105), width=1)
        draw.text((x0 + 8, y0 + 8), label, fill=(255, 240, 180))

    legend = "Legend: Gold=Teeth | Red=Pulp | Blue=Maxilla | Green=Mandible | Orange=Mandibular Canal"
    draw.text((pad, header_h + panel_size + pad), legend, fill=(190, 205, 222))

    output_png = Path(output_png).resolve()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_png))
    return {"qa_png": str(output_png), "slice_center_ras": [cx, cy, cz]}


def verify_three_masks(
    volume_path: Path,
    teeth_mask_path: Path,
    pulp_mask_path: Path,
    jaw_canal_mask_path: Path,
    qa_png_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full geometry + label QA report across the 3 separate AI masks and reference CBCT volume."""
    ref_img = nib.as_closest_canonical(nib.load(str(volume_path)))
    vol = np.asarray(ref_img.dataobj, dtype=np.float32)
    spacing = [float(x) for x in ref_img.header.get_zooms()[:3]]
    voxel_vol_mm3 = float(np.prod(spacing))

    teeth_arr, teeth_align = align_mask_to_reference(nib.load(str(teeth_mask_path)), ref_img)
    pulp_arr, pulp_align = align_mask_to_reference(nib.load(str(pulp_mask_path)), ref_img)
    jaw_arr, jaw_align = align_mask_to_reference(nib.load(str(jaw_canal_mask_path)), ref_img)

    tooth_info = classify_tooth_labels(teeth_arr)
    jaw_vals, jaw_counts = np.unique(jaw_arr, return_counts=True)
    jaw_summary = {
        DENTAL_SEGMENTATOR_LABELS.get(int(v), f"class_{int(v)}"): {
            "label_id": int(v),
            "voxels": int(c),
            "volume_mm3": round(int(c) * voxel_vol_mm3, 2),
        }
        for v, c in zip(jaw_vals, jaw_counts)
        if int(v) > 0
    }

    pulp_nonzero = int(np.count_nonzero(pulp_arr))
    pulp_in_teeth = int(np.count_nonzero((pulp_arr > 0) & (teeth_arr > 0)))
    pulp_overlap_ratio = round(pulp_in_teeth / pulp_nonzero, 4) if pulp_nonzero else 0.0

    qa_visual = None
    if qa_png_path is not None:
        qa_visual = save_mpr_qa_overlay(
            vol,
            teeth_arr,
            pulp_arr,
            jaw_arr,
            qa_png_path,
            title=f"AI 3-Mask QA | Teeth={tooth_info['tooth_count']} ({tooth_info['mode']})",
        )

    return {
        "reference_shape_ras": [int(x) for x in vol.shape],
        "reference_spacing_mm": spacing,
        "alignment": {
            "teeth": teeth_align,
            "pulp": pulp_align,
            "jaw_canal": jaw_align,
        },
        "teeth": tooth_info,
        "pulp": {
            "voxels": pulp_nonzero,
            "volume_mm3": round(pulp_nonzero * voxel_vol_mm3, 2),
            "inside_teeth_voxels": pulp_in_teeth,
            "inside_teeth_ratio": pulp_overlap_ratio,
        },
        "jaw_canal": jaw_summary,
        "qa_visual": qa_visual,
    }
