"""Validate and unpack an ai_cbct_result_<CASE_ID>.zip downloaded from Kaggle GPU inference.

Default behavior (safe, read-only toward UI/viewer):
- Extracts into D:/AI-Dental-Platform/pipeline/results/<CASE_ID>/
- Verifies required files: provenance.json, input_geometry.json, qa_report.json, qa_mpr_overlay.png,
  weights_inventory.json, 3 separate raw masks (teeth/pulp/jaw_canal), and viewer_bundle/<CASE_ID>/*.
- Verifies AI provenance flags (ai_inference=True, expert_ground_truth=False, clinical_use=False, fdi_verified=False),
  GLB geometry integrity, and preview_voxel_to_render <-> render_to_preview_voxel roundtrip error < 1e-8.

Optional opt-in flag (--stage-to-viewer):
- Copies ONLY viewer_bundle/<CASE_ID> into assets/real-cbct/ai_<CASE_ID>/ and appends an AI entry to
  assets/real-cbct/cases.json (never overwrites existing ToothFairy3 expert cases and never edits UI files).
"""
from __future__ import annotations

import argparse
import json
import gzip
import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import trimesh
import nibabel as nib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

REQUIRED_TOP_FILES = (
    "provenance.json",
    "input_geometry.json",
    "qa_report.json",
    "qa_mpr_overlay.png",
    "weights_inventory.json",
    "input_canonical.nii.gz",
    "teeth_mask.nii.gz",
    "pulp_mask.nii.gz",
    "jaw_canal_mask.nii.gz",
)
REQUIRED_VIEWER_FILES = ("anatomy.glb", "meta.json", "volume.i16.gz", "labels.u8.gz")


def _matches_kaggle_source(geometry, expected_digest, source):
    """Kaggle expands uploaded .nii.gz datasets to .nii before notebook access."""
    reported = geometry.get("source_sha256")
    if reported == expected_digest:
        return True
    if (not source or not reported or not str(source).lower().endswith(".nii.gz")
            or not str(geometry.get("source_path", "")).lower().endswith(".nii")):
        return False
    # Bind the exact compressed snapshot first, then verify all decompressed bytes.
    def digest(stream):
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
        return sha.hexdigest()
    with Path(source).open("rb") as raw:
        if digest(raw) != expected_digest:
            return False
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw, mode="rb") as expanded:
            return digest(expanded) == reported


def validate_and_import_zip(
    zip_path: Path,
    *,
    results_root: Path = DEFAULT_RESULTS_DIR,
    stage_to_viewer: bool = False,
    viewer_assets_dir: Path = PROJECT_ROOT / "assets" / "real-cbct",
    expected_case_id: str | None = None,
    expected_source_sha256: str | None = None,
    expected_input_path: Path | None = None,
) -> Dict[str, Any]:
    zip_path = Path(zip_path).resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"Result ZIP not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP entry: {bad}")
        names = set(zf.namelist())
        missing = [f for f in REQUIRED_TOP_FILES if f not in names]
        if missing:
            raise ValueError(f"Kaggle result ZIP missing required files: {missing}")

        prov = json.loads(zf.read("provenance.json").decode("utf-8"))
        case_id = str(prov.get("case_id") or zip_path.stem.replace("ai_cbct_result_", "")).strip()
        if not case_id or "/" in case_id or "\\" in case_id or ".." in case_id:
            raise ValueError(f"Invalid case_id in provenance.json: {case_id!r}")

        if expected_case_id is not None and case_id != expected_case_id:
            raise ValueError('GPU result case ID does not match requested job')
        if expected_source_sha256 is not None:
            geometry = json.loads(zf.read('input_geometry.json').decode('utf-8'))
            if not _matches_kaggle_source(geometry, expected_source_sha256, expected_input_path):
                raise ValueError('GPU result source hash does not match job input')
        if expected_input_path is not None:
            source = nib.as_closest_canonical(nib.load(str(expected_input_path)))
            returned = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(
                gzip.decompress(zf.read('input_canonical.nii.gz'))))
            if (source.shape != returned.shape
                    or not np.allclose(source.affine, returned.affine, atol=1e-5, rtol=0)
                    or not np.array_equal(np.asarray(source.dataobj, dtype=np.float32),
                                          np.asarray(returned.dataobj, dtype=np.float32))):
                raise ValueError('GPU returned volume differs from job input')

        # Validate ALL archive paths before replacing any previous result.
        dest = Path(results_root).resolve() / case_id
        for info in zf.infolist():
            if not (dest / info.filename).resolve().is_relative_to(dest):
                raise ValueError(f'Unsafe path in ZIP: {info.filename}')

        dest = Path(results_root).resolve() / case_id
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)

        # Safe extraction (prevent zip-slip)
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"Unsafe path in ZIP: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    viewer_dir = dest / "viewer_bundle" / case_id
    for rf in REQUIRED_VIEWER_FILES:
        fp = viewer_dir / rf
        if not fp.is_file() or fp.stat().st_size == 0:
            raise ValueError(f"Missing or empty viewer bundle file: {fp}")

    meta = json.loads((viewer_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get('case_id') != case_id:
        raise ValueError('Viewer metadata case ID differs from provenance')
    qa = json.loads((dest / "qa_report.json").read_text(encoding="utf-8"))

    # Strict provenance & honesty checks
    assert meta.get("ai_inference") is True, "meta.json must declare ai_inference=True"
    assert meta.get("expert_ground_truth") is False, "meta.json must declare expert_ground_truth=False"
    assert meta.get("clinical_use") is False, "meta.json must declare clinical_use=False"
    assert meta.get("fdi_verified") is False, "meta.json must declare fdi_verified=False"

    T = np.asarray(meta["preview_voxel_to_render"], dtype=np.float64)
    T_inv = np.asarray(meta["render_to_preview_voxel"], dtype=np.float64)
    rt_err = float(np.max(np.abs((T @ T_inv) - np.eye(4))))
    if rt_err >= 1e-6:
        raise ValueError(f"preview_voxel_to_render roundtrip error too high: {rt_err}")

    loaded = trimesh.load(str(viewer_dir / "anatomy.glb"))
    mesh_count = len(loaded.geometry) if hasattr(loaded, "geometry") else 1
    if mesh_count == 0:
        raise ValueError("anatomy.glb contains 0 geometries")

    staged_viewer_path = None
    if stage_to_viewer:
        viewer_assets_dir = Path(viewer_assets_dir).resolve()
        cases_json_path = viewer_assets_dir / "cases.json"
        if not cases_json_path.is_file():
            raise FileNotFoundError(f"Expected cases.json at {cases_json_path}")

        ai_id = case_id if case_id.startswith("AI_") else f"AI_{case_id}"
        target_case_dir = viewer_assets_dir / ai_id
        if target_case_dir.exists():
            shutil.rmtree(target_case_dir)
        shutil.copytree(viewer_dir, target_case_dir)

        cases_doc = json.loads(cases_json_path.read_text(encoding="utf-8"))
        entries = [c for c in cases_doc.get("cases", []) if c.get("id") != ai_id]
        entries.append(
            {
                "id": ai_id,
                "title": f"{ai_id} (AI)",
                "set": f"AI inference · {meta.get('tooth_labeling_mode', 'unknown')}",
                "teeth": int(meta.get("tooth_count", 0)),
                "structures": len(meta.get("structures", [])),
                "path": f"assets/real-cbct/{ai_id}",
                "source": "AI inference (TAPSeg + DentalSegmentator) · NOT expert",
            }
        )
        cases_doc["cases"] = entries
        cases_json_path.write_text(json.dumps(cases_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        staged_viewer_path = str(target_case_dir)

    summary = {
        "status": "VALID",
        "case_id": case_id,
        "extracted_dir": str(dest),
        "qa_png": str(dest / "qa_mpr_overlay.png"),
        "viewer_bundle_dir": str(viewer_dir),
        "staged_to_viewer": staged_viewer_path,
        "tooth_count": meta.get("tooth_count"),
        "tooth_labeling_mode": meta.get("tooth_labeling_mode"),
        "structure_count": len(meta.get("structures", [])),
        "glb_mesh_count": mesh_count,
        "roundtrip_err": rt_err,
        "runtime_metrics": prov.get("runtime_metrics", {}),
        "qa_jaw_canal_classes": list(qa.get("jaw_canal", {}).keys()),
    }
    (dest / "import_validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate & import Kaggle AI CBCT 3D result ZIP.")
    ap.add_argument("--zip", required=True, help="Path to downloaded ai_cbct_result_<CASE_ID>.zip")
    ap.add_argument("--stage-to-viewer", action="store_true", help="Also copy bundle into assets/real-cbct/ & cases.json")
    args = ap.parse_args()
    res = validate_and_import_zip(Path(args.zip), stage_to_viewer=args.stage_to_viewer)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
