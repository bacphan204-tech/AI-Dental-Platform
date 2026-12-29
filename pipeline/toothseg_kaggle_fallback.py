"""Kaggle GPU fallback runner for MIC-DKFZ ToothSeg (self-correcting dual-branch tooth segmentation & FDI numbering).

Use ONLY as Plan B if TAPSeg misses teeth or falls back to raw instance IDs on difficult scans.
Upstream pinned source:
- Repo: https://github.com/MIC-DKFZ/ToothSeg (commit b29d1017fa124f89645fa56f98649e3f3f43bdb0, Apache-2.0)
- Weights: https://zenodo.org/api/records/14893540/files/ToothSeg.zip/content (920.02 MB, CC BY 4.0)

Produces a drop-in teeth_mask.nii.gz compatible with anatomy_geometry.py, build_ai_viewer_bundle.py,
and evaluate_ai_vs_reference.py. Does NOT segment pulp, jaws, or mandibular canal (pair with TAPSeg pulp
and DentalSegmentator for those structures).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

TOOTHSEG_REPO = "https://github.com/MIC-DKFZ/ToothSeg.git"
TOOTHSEG_COMMIT = "b29d1017fa124f89645fa56f98649e3f3f43bdb0"
TOOTHSEG_ZENODO_URL = "https://zenodo.org/api/records/14893540/files/ToothSeg.zip/content"
TOOTHSEG_EXPECTED_BYTES = 920_019_129


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd, env=None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    res = subprocess.run(cmd, env=env, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")


def _download_weights(dest_zip: Path) -> Path:
    if dest_zip.is_file() and dest_zip.stat().st_size == TOOTHSEG_EXPECTED_BYTES:
        return dest_zip
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_zip.with_suffix(".zip.part")
    req = urllib.request.Request(TOOTHSEG_ZENODO_URL, headers={"User-Agent": "ai-dental-platform/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest_zip)
    return dest_zip


def run_toothseg_single(
    *,
    input_nifti: Path,
    output_teeth_mask: Path,
    work_dir: Path,
    num_processes: int = 4,
) -> Dict[str, object]:
    """Run MIC-DKFZ ToothSeg 5-step dual-branch inference on a single canonical .nii.gz CBCT scan."""
    input_nifti = Path(input_nifti).resolve()
    output_teeth_mask = Path(output_teeth_mask).resolve()
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    code_dir = work_dir / "ToothSeg_repo"
    if not code_dir.exists():
        _run(["git", "clone", "--quiet", TOOTHSEG_REPO, str(code_dir)])
    _run(["git", "-C", str(code_dir), "checkout", "--quiet", TOOTHSEG_COMMIT])

    weights_zip = _download_weights(work_dir / "weights" / "ToothSeg.zip")
    nnunet_results = work_dir / "weights" / "nnUNet_results"
    if not nnunet_results.exists() or not any(nnunet_results.iterdir()):
        nnunet_results.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(weights_zip, "r") as zf:
            zf.extractall(nnunet_results)

    # Stage single input as <case>_0000.nii.gz inside imagesTs
    case_stem = "case001"
    in_root = work_dir / "run_io"
    images_ts = in_root / "imagesTs"
    resized_ts = in_root / "imagesTs_resized_02"
    out_root = in_root / "out"
    for d in (images_ts, resized_ts, out_root):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_nifti, images_ts / f"{case_stem}_0000.nii.gz")

    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["nnUNet_compile"] = "F"
    env["nnUNet_results"] = str(nnunet_results)
    env.setdefault("nnUNet_raw", str(work_dir / "nnUNet_raw"))
    env.setdefault("nnUNet_preprocessed", str(work_dir / "nnUNet_preprocessed"))
    env["PYTHONPATH"] = str(code_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    # 1. Resize for instance branch (0.2 mm)
    _run(
        [
            "python",
            str(code_dir / "toothseg/toothseg/test_set_prediction_and_eval/resize_test_set.py"),
            "-i", str(images_ts),
            "-o", str(resized_ts),
        ],
        env=env,
    )

    # 2.1 Semantic branch (Dataset 181)
    sem_out = out_root / "semseg_branch"
    _run(
        [
            "nnUNetv2_predict", "--continue_prediction", "--save_probabilities",
            "-i", str(images_ts), "-o", str(sem_out),
            "-d", "181", "-tr", "nnUNetTrainer_onlyMirror01_DASegOrd0",
            "-c", "3d_fullres_resample_torch_256_bs8", "-f", "all", "-nps", "1",
        ],
        env=env,
    )

    # 2.2 Instance branch (Dataset 188)
    inst_bc_out = out_root / "instseg_branch_border_core"
    _run(
        [
            "nnUNetv2_predict", "--continue_prediction",
            "-i", str(resized_ts), "-o", str(inst_bc_out),
            "-d", "188", "-c", "3d_fullres_resample_torch_192_bs8", "-f", "all",
        ],
        env=env,
    )

    # 3. Border-core -> instances
    inst_conv = out_root / "instseg_instances"
    _run(
        [
            "python",
            str(code_dir / "toothseg/toothseg/postprocess_predictions/border_core_to_instances.py"),
            "-i", str(inst_bc_out), "-o", str(inst_conv), "-np", str(num_processes),
        ],
        env=env,
    )

    # 4. Resize instances back to original spacing
    inst_res = out_root / "instseg_resized"
    _run(
        [
            "python",
            str(code_dir / "toothseg/toothseg/postprocess_predictions/resize_predictions.py"),
            "-i", str(inst_conv), "-o", str(inst_res), "-ref", str(images_ts), "-np", str(num_processes),
        ],
        env=env,
    )

    # 5. Min-cost FDI label assignment
    final_dir = out_root / "final_prediction"
    _run(
        [
            "python",
            str(code_dir / "toothseg/toothseg/postprocess_predictions/assign_mincost_tooth_labels.py"),
            "-ifolder", str(inst_res), "-sfolder", str(sem_out), "-o", str(final_dir), "-np", str(min(4, num_processes)),
        ],
        env=env,
    )

    pred_file = final_dir / f"{case_stem}.nii.gz"
    if not pred_file.is_file():
        raise FileNotFoundError(f"Expected ToothSeg final output missing: {pred_file}")
    output_teeth_mask.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pred_file, output_teeth_mask)

    return {
        "model": "MIC-DKFZ ToothSeg",
        "commit": TOOTHSEG_COMMIT,
        "weights_url": TOOTHSEG_ZENODO_URL,
        "weights_sha256": _sha256_file(weights_zip),
        "license_code": "Apache-2.0",
        "license_weights": "CC BY 4.0",
        "output_teeth_mask": str(output_teeth_mask),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MIC-DKFZ ToothSeg fallback on Kaggle GPU.")
    ap.add_argument("--input", required=True, help="Canonical 3D CBCT .nii.gz")
    ap.add_argument("--output", required=True, help="Output teeth_mask.nii.gz")
    ap.add_argument("--work-dir", default="/kaggle/working/toothseg_work")
    ap.add_argument("--num-processes", type=int, default=4)
    args = ap.parse_args()
    info = run_toothseg_single(
        input_nifti=Path(args.input),
        output_teeth_mask=Path(args.output),
        work_dir=Path(args.work_dir),
        num_processes=args.num_processes,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
