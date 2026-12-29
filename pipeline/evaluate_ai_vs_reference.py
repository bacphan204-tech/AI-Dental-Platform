"""Objective 3D evaluation harness: compare AI-inferred masks (TAPSeg + DentalSegmentator)
against an independent expert ToothFairy3 reference label (which was NEVER passed to the AI models).

Computes:
- Overall tooth union 3D Dice & IoU
- Per-tooth matched instance Dice (both geometry-matched by best overlap AND exact FDI match rate)
- Missing teeth (FN) and extra/false-positive tooth instances (FP)
- Overall pulp union 3D Dice & IoU
- Mandible (DS=2 vs TF3=1), Maxilla (DS=1 vs TF3=2), Mandibular canal (DS=5 vs TF3 in {3,4}) 3D Dice & IoU

Usage:
  python D:/AI-Dental-Platform/pipeline/evaluate_ai_vs_reference.py \
      --result-dir D:/AI-Dental-Platform/pipeline/results/ToothFairy3F_016_ai \
      --ref-label-zip D:/TaiXuong/ToothFairy3_v02_Samples.zip \
      --ref-entry labelsTr/ToothFairy3F_016.nii.gz
"""
from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np

from anatomy_geometry import VALID_FDI_TEETH, align_mask_to_reference, classify_tooth_labels


def _dice_iou(pred: np.ndarray, ref: np.ndarray) -> Dict[str, Any]:
    p = np.asarray(pred, dtype=bool)
    r = np.asarray(ref, dtype=bool)
    p_sum = int(np.count_nonzero(p))
    r_sum = int(np.count_nonzero(r))
    inter = int(np.count_nonzero(p & r))
    union = p_sum + r_sum - inter
    if p_sum == 0 and r_sum == 0:
        return {"dice": None, "iou": None, "pred_voxels": 0, "ref_voxels": 0, "status": "both_empty"}
    dice = (2.0 * inter) / (p_sum + r_sum) if (p_sum + r_sum) > 0 else 0.0
    iou = inter / union if union > 0 else 0.0
    return {
        "dice": round(float(dice), 4),
        "iou": round(float(iou), 4),
        "pred_voxels": p_sum,
        "ref_voxels": r_sum,
        "intersection_voxels": inter,
    }


def evaluate_ai_against_tf3_reference(
    *,
    volume_path: Path,
    teeth_mask_path: Path,
    pulp_mask_path: Path,
    jaw_canal_mask_path: Path,
    ref_label_path: Path,
    min_match_dice: float = 0.5,
) -> Dict[str, Any]:
    """Compare 3 separate AI masks against a ToothFairy3 multi-class reference label."""
    ref_vol = nib.as_closest_canonical(nib.load(str(volume_path)))
    ref_lab, ref_align = align_mask_to_reference(nib.load(str(ref_label_path)), ref_vol)
    ai_teeth, _ = align_mask_to_reference(nib.load(str(teeth_mask_path)), ref_vol)
    ai_pulp, _ = align_mask_to_reference(nib.load(str(pulp_mask_path)), ref_vol)
    ai_jaw, _ = align_mask_to_reference(nib.load(str(jaw_canal_mask_path)), ref_vol)

    tooth_cls = classify_tooth_labels(ai_teeth)

    # ToothFairy3 conventions:
    # 1 = Lower Jawbone (Mandible), 2 = Upper Jawbone (Maxilla), 3 & 4 = L/R Inferior Alveolar Canal
    # 11..48 = FDI Teeth, 111..148 = FDI Pulp (note: TF3 tooth mask excludes pulp; union(tooth, pulp) = full tooth)
    tf3_mandible = ref_lab == 1
    tf3_maxilla = ref_lab == 2
    tf3_canal = (ref_lab == 3) | (ref_lab == 4)
    tf3_pulp_union = (ref_lab >= 111) & (ref_lab <= 148)
    tf3_teeth_ids = sorted(int(v) for v in np.unique(ref_lab) if int(v) in VALID_FDI_TEETH)
    tf3_teeth_union = np.isin(ref_lab, tf3_teeth_ids) | tf3_pulp_union

    # DentalSegmentator conventions: 1 = Upper Skull (Maxilla), 2 = Mandible, 5 = Mandibular canal
    ds_maxilla = ai_jaw == 1
    ds_mandible = ai_jaw == 2
    ds_canal = ai_jaw == 5

    ai_teeth_union = (ai_teeth > 0) | (ai_pulp > 0)
    ai_pulp_union = ai_pulp > 0

    anatomy_scores = {
        "teeth_union": _dice_iou(ai_teeth_union, tf3_teeth_union),
        "pulp_union": _dice_iou(ai_pulp_union, tf3_pulp_union),
        "mandible": _dice_iou(ds_mandible, tf3_mandible),
        "maxilla_vs_upper_skull": _dice_iou(ds_maxilla, tf3_maxilla),
        "mandibular_canal": _dice_iou(ds_canal, tf3_canal),
    }

    # Per-tooth instance matching (greedy best overlap per reference tooth)
    ai_ids = tooth_cls["label_ids"]
    matched_ai = set()
    per_tooth: List[Dict[str, Any]] = []
    fdi_exact_matches = 0
    matched_dices: List[float] = []

    for ref_tid in tf3_teeth_ids:
        ref_m = (ref_lab == ref_tid) | (ref_lab == (ref_tid + 100))
        overlap_vals = ai_teeth[ref_m]
        overlap_vals = overlap_vals[overlap_vals > 0]
        if overlap_vals.size == 0:
            per_tooth.append(
                {
                    "ref_fdi": ref_tid,
                    "matched_ai_id": None,
                    "dice": 0.0,
                    "matched": False,
                    "fdi_exact": False,
                }
            )
            continue

        u_ids, u_cnts = np.unique(overlap_vals, return_counts=True)
        best_ai_id = int(u_ids[int(np.argmax(u_cnts))])
        ai_m = (ai_teeth == best_ai_id) | (ai_pulp == (best_ai_id + 100))
        sc = _dice_iou(ai_m, ref_m)
        dice_val = sc["dice"] or 0.0
        is_matched = dice_val >= min_match_dice
        is_fdi_exact = is_matched and (tooth_cls["mode"] == "tapseg_fdi_heuristic") and (best_ai_id == ref_tid)
        if is_matched:
            matched_ai.add(best_ai_id)
            matched_dices.append(dice_val)
        if is_fdi_exact:
            fdi_exact_matches += 1
        per_tooth.append(
            {
                "ref_fdi": ref_tid,
                "matched_ai_id": best_ai_id,
                "dice": dice_val,
                "matched": is_matched,
                "fdi_exact": is_fdi_exact,
            }
        )

    n_ref = len(tf3_teeth_ids)
    n_pred = len(ai_ids)
    n_tp = len(matched_dices)
    n_fn = n_ref - n_tp
    extra_ai_ids = sorted(i for i in ai_ids if i not in matched_ai)
    n_fp = len(extra_ai_ids)

    recall = round(n_tp / n_ref, 4) if n_ref > 0 else 0.0
    precision = round(n_tp / n_pred, 4) if n_pred > 0 else 0.0
    fdi_acc = round(fdi_exact_matches / n_ref, 4) if n_ref > 0 else 0.0

    return {
        "evaluation_type": "AI_vs_independent_expert_reference",
        "reference_alignment": ref_align,
        "ai_tooth_labeling_mode": tooth_cls["mode"],
        "anatomy_union_scores": anatomy_scores,
        "tooth_instance_summary": {
            "ref_tooth_count": n_ref,
            "pred_tooth_count": n_pred,
            "matched_tp": n_tp,
            "missed_fn": n_fn,
            "extra_fp": n_fp,
            "extra_ai_ids": extra_ai_ids,
            "min_match_dice": min_match_dice,
            "instance_recall": recall,
            "instance_precision": precision,
            "mean_matched_tooth_dice": round(float(np.mean(matched_dices)), 4) if matched_dices else 0.0,
            "fdi_exact_matches": fdi_exact_matches,
            "fdi_exact_rate_over_ref": fdi_acc,
        },
        "per_tooth": per_tooth,
        "caveat": (
            "DentalSegmentator 'Upper Skull' (class 1) includes skull structures beyond ToothFairy3 'Upper Jawbone' (class 2), "
            "so maxilla_vs_upper_skull Dice is lower than true maxillary boundary accuracy and must be interpreted with visual QA."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate AI 3-mask Kaggle output against ToothFairy3 expert reference label.")
    ap.add_argument("--result-dir", required=True, help="Unpacked pipeline/results/<CASE_ID> directory")
    ap.add_argument("--ref-label", default=None, help="Path to reference ToothFairy3 .nii.gz label")
    ap.add_argument("--ref-label-zip", default=None, help="Optional ZIP containing reference label (e.g. ToothFairy3_v02_Samples.zip)")
    ap.add_argument("--ref-entry", default=None, help="Member path inside --ref-label-zip (e.g. labelsTr/ToothFairy3F_016.nii.gz)")
    ap.add_argument("--output", default=None, help="Output JSON report path (default: <result-dir>/eval_vs_reference.json)")
    args = ap.parse_args()

    rdir = Path(args.result_dir).resolve()
    out_path = Path(args.output) if args.output else (rdir / "eval_vs_reference.json")

    if args.ref_label:
        report = evaluate_ai_against_tf3_reference(
            volume_path=rdir / "input_canonical.nii.gz",
            teeth_mask_path=rdir / "teeth_mask.nii.gz",
            pulp_mask_path=rdir / "pulp_mask.nii.gz",
            jaw_canal_mask_path=rdir / "jaw_canal_mask.nii.gz",
            ref_label_path=Path(args.ref_label),
        )
    elif args.ref_label_zip and args.ref_entry:
        with tempfile.TemporaryDirectory(prefix="tf3_ref_") as td:
            ref_tmp = Path(td) / Path(args.ref_entry).name
            with zipfile.ZipFile(args.ref_label_zip, "r") as zf, ref_tmp.open("wb") as dst:
                dst.write(zf.read(args.ref_entry))
            report = evaluate_ai_against_tf3_reference(
                volume_path=rdir / "input_canonical.nii.gz",
                teeth_mask_path=rdir / "teeth_mask.nii.gz",
                pulp_mask_path=rdir / "pulp_mask.nii.gz",
                jaw_canal_mask_path=rdir / "jaw_canal_mask.nii.gz",
                ref_label_path=ref_tmp,
            )
    else:
        raise ValueError("Provide either --ref-label OR both --ref-label-zip and --ref-entry.")

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "output": str(out_path),
        "anatomy_union_scores": report["anatomy_union_scores"],
        "tooth_instance_summary": report["tooth_instance_summary"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
