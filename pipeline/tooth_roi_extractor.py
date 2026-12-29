"""Stage 1 -> Stage 2 bridge: extract coordinate-preserving per-tooth 3D ROI crops from CBCT + tooth/pulp masks.

Why this exists (per WORKLOG.md & Lo_trinh_AI_Ton_thuong_rang.pdf):
- Stage 1 separates every tooth + pulp from 3D CBCT (TAPSeg / ToothSeg).
- Stage 2 (Dental Caries CBCT 3D) operates on per-tooth 3D ROIs with strict patient-level splitting
  and must map predictions back to exact original patient CBCT coordinates.

Outputs per tooth under <output_dir>/<case_id>/:
- tooth_<id>_cbct.nii.gz : cropped 3D CBCT volume (float32) with exact shifted RAS affine
- tooth_<id>_mask.nii.gz : cropped 3D binary/2-class mask (1 = tooth hard tissue, 2 = pulp)
- roi_manifest.json      : exact crop bbox, physical mm size, inverse voxel-offset mapping to full CBCT,
                           patient_id key (for leak-free train/val/test split), and label placeholder
                           (caries_label=None until verified by a dentist).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import nibabel as nib
import numpy as np

from anatomy_geometry import align_mask_to_reference, classify_tooth_labels


def extract_tooth_rois(
    *,
    case_id: str,
    patient_id: str,
    volume_path: Path,
    teeth_mask_path: Path,
    pulp_mask_path: Optional[Path] = None,
    output_dir: Path,
    margin_mm: float = 3.0,
    min_tooth_voxels: int = 50,
    write_nifti: bool = True,
) -> Dict[str, Any]:
    """Extract padded 3D per-tooth ROIs preserving exact physical RAS affine back to full CBCT."""
    ref_img = nib.as_closest_canonical(nib.load(str(volume_path)))
    vol = np.asarray(ref_img.dataobj, dtype=np.float32)
    affine = np.asarray(ref_img.affine, dtype=np.float64)
    spacing = np.array([float(x) for x in ref_img.header.get_zooms()[:3]], dtype=np.float64)
    voxel_vol_mm3 = float(np.prod(spacing))

    teeth_arr, teeth_align = align_mask_to_reference(nib.load(str(teeth_mask_path)), ref_img)
    if pulp_mask_path is not None and Path(pulp_mask_path).is_file():
        pulp_arr, pulp_align = align_mask_to_reference(nib.load(str(pulp_mask_path)), ref_img)
    else:
        pulp_arr = np.zeros_like(teeth_arr)
        pulp_align = None

    tooth_cls = classify_tooth_labels(teeth_arr)
    pad_vox = np.maximum(1, np.ceil(margin_mm / spacing).astype(int))
    shape = np.array(vol.shape, dtype=int)

    case_out = Path(output_dir).resolve() / case_id
    if write_nifti:
        case_out.mkdir(parents=True, exist_ok=True)

    pulp_vals = set(int(v) for v in np.unique(pulp_arr) if int(v) > 0)
    has_assigned_pulp = any(v >= 100 for v in pulp_vals)

    rois: List[Dict[str, Any]] = []
    for tid in tooth_cls["label_ids"]:
        tooth_bin = teeth_arr == tid
        if has_assigned_pulp and (tid + 100) in pulp_vals:
            pulp_bin = pulp_arr == (tid + 100)
        else:
            pulp_bin = (pulp_arr > 0) & tooth_bin

        union_bin = tooth_bin | pulp_bin
        n_tooth = int(np.count_nonzero(union_bin))
        if n_tooth < min_tooth_voxels:
            continue
        n_pulp = int(np.count_nonzero(pulp_bin))

        coords = np.argwhere(union_bin)
        lo = np.maximum(0, coords.min(axis=0) - pad_vox)
        hi = np.minimum(shape, coords.max(axis=0) + 1 + pad_vox)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

        crop_vol = vol[sl].astype(np.float32, copy=False)
        crop_mask = np.zeros(crop_vol.shape, dtype=np.uint8)
        crop_mask[tooth_bin[sl]] = 1  # Hard tissue / tooth body
        crop_mask[pulp_bin[sl]] = 2   # Pulp chamber/canal

        # Exact shifted RAS affine: world_xyz(crop_ijk) == world_xyz(crop_ijk + lo)
        crop_affine = affine.copy()
        crop_affine[:3, 3] = (affine @ np.array([lo[0], lo[1], lo[2], 1.0], dtype=np.float64))[:3]

        cbct_file = None
        mask_file = None
        if write_nifti:
            cbct_p = case_out / f"tooth_{tid}_cbct.nii.gz"
            mask_p = case_out / f"tooth_{tid}_mask.nii.gz"
            for p_out, arr_out in ((cbct_p, crop_vol), (mask_p, crop_mask)):
                img_out = nib.Nifti1Image(arr_out, crop_affine)
                img_out.set_sform(crop_affine, code=1)
                img_out.set_qform(crop_affine, code=1)
                nib.save(img_out, str(p_out))
            cbct_file = cbct_p.name
            mask_file = mask_p.name

        rois.append(
            {
                "tooth_label_id": int(tid),
                "is_fdi_heuristic": bool(tid in tooth_cls.get("fdi_ids", [])),
                "bbox_start_ijk": [int(x) for x in lo],
                "bbox_stop_ijk": [int(x) for x in hi],
                "crop_shape": [int(x) for x in crop_vol.shape],
                "crop_size_mm": [round(float(crop_vol.shape[i] * spacing[i]), 2) for i in range(3)],
                "crop_affine": crop_affine.tolist(),
                "tooth_voxels": n_tooth,
                "tooth_volume_mm3": round(n_tooth * voxel_vol_mm3, 2),
                "pulp_voxels": n_pulp,
                "pulp_volume_mm3": round(n_pulp * voxel_vol_mm3, 2),
                "cbct_file": cbct_file,
                "mask_file": mask_file,
                "mask_legend": {"0": "background", "1": "tooth_hard_tissue", "2": "pulp"},
                "caries_label": None,
                "caries_label_verified": False,
            }
        )

    manifest = {
        "schema_version": 1,
        "case_id": case_id,
        "patient_id": patient_id,
        "source_volume": str(Path(volume_path).resolve()),
        "reference_shape_ras": [int(x) for x in vol.shape],
        "reference_spacing_mm": [float(x) for x in spacing],
        "reference_affine_ras": affine.tolist(),
        "margin_mm": float(margin_mm),
        "tooth_labeling_mode": tooth_cls["mode"],
        "fdi_verified": False,
        "roi_count": len(rois),
        "alignment": {"teeth": teeth_align, "pulp": pulp_align},
        "rois": rois,
        "note": (
            "Per-tooth 3D ROI crops for Stage 2 caries labeling/training. "
            "caries_label remains null until confirmed by a clinician; always split train/val/test by patient_id."
        ),
    }
    if write_nifti:
        (case_out / "roi_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract coordinate-preserving per-tooth 3D ROIs for Stage 2 caries workflow.")
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--patient-id", required=True, help="De-identified patient key for leak-free train/val/test splitting")
    ap.add_argument("--volume", required=True)
    ap.add_argument("--teeth-mask", required=True)
    ap.add_argument("--pulp-mask", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--margin-mm", type=float, default=3.0)
    args = ap.parse_args()

    manifest = extract_tooth_rois(
        case_id=args.case_id,
        patient_id=args.patient_id,
        volume_path=Path(args.volume),
        teeth_mask_path=Path(args.teeth_mask),
        pulp_mask_path=Path(args.pulp_mask) if args.pulp_mask else None,
        output_dir=Path(args.output),
        margin_mm=args.margin_mm,
    )
    print(json.dumps({
        "ok": True,
        "case_id": manifest["case_id"],
        "roi_count": manifest["roi_count"],
        "tooth_labeling_mode": manifest["tooth_labeling_mode"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
