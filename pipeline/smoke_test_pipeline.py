"""Local CPU smoke test for the CT 2D/3D -> 3D pretrained inference pipeline modules.

Tests WITHOUT downloading heavy weights (~457 MB / 230 MB) or modifying UI files:
1. dicom_to_nifti:
   - Synthetic 2D DICOM slices -> canonical 3D NIfTI (checks physical sorting, RAS affine, spacing)
   - Rejects single 2D image (.jpg) and mixed SeriesInstanceUID and missing-slice gap
   - Validates an existing 3D NIfTI volume
2. anatomy_geometry:
   - FDI vs raw instance ID classification (raw IDs 1..10 never mislabeled as FDI)
   - Pulp-to-tooth assignment (tooth_id + 100, min_overlap_ratio=0.01)
   - Nearest-neighbor resampling alignment check
   - 3-plane QA PNG overlay generation
3. build_ai_viewer_bundle:
   - DentalSegmentator class swap verification (1=Maxilla -> jaw_2, 2=Mandible -> jaw_1, 5=Canal -> canal_3/canal_4)
   - Exports valid anatomy.glb, meta.json, volume.i16.gz, labels.u8.gz
   - Verifies voxel_to_render / render_to_preview_voxel roundtrip error < 1e-8
   - Verifies AI provenance flags (ai_inference=True, expert_ground_truth=False, clinical_use=False)
4. Notebook & starter kit verification:
   - Every Python cell in Kaggle_CBCT_3D_Pretrained_Inference.ipynb compiles via ast.parse
   - Embedded module sources match local pipeline/*.py verbatim
   - CBCT_3D_Kaggle_Inference_Kit.zip passes testzip()
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import anatomy_geometry
import build_ai_viewer_bundle
import dicom_to_nifti
import evaluate_ai_vs_reference
import import_kaggle_result
import refine_ai_masks
import tooth_roi_extractor
import toothseg_kaggle_fallback


def _make_synthetic_cbct_and_masks(tmp: Path):
    shape = (48, 48, 40)
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    affine[:3, 3] = [-12.0, -12.0, -10.0]

    rng = np.random.default_rng(42)
    vol = rng.normal(-400.0, 80.0, size=shape).astype(np.float32)

    # Synthetic 3 separate masks (keeping DentalSegmentator native IDs: 1=Maxilla, 2=Mandible, 5=Canal)
    teeth = np.zeros(shape, dtype=np.uint16)
    pulp_bin = np.zeros(shape, dtype=np.uint8)
    jaw = np.zeros(shape, dtype=np.uint8)

    # Maxilla (DS=1) upper Z=24..34; Mandible (DS=2) lower Z=6..16; Canal (DS=5) on left & right
    jaw[10:38, 12:36, 25:34] = 1
    jaw[10:38, 12:36, 6:15] = 2
    jaw[12:17, 18:30, 8:12] = 5  # Left side (X < 24)
    jaw[31:36, 18:30, 8:12] = 5  # Right side (X >= 24)

    # Two FDI teeth: 11 (upper right) and 36 (lower left) + pulp inside each
    teeth[26:33, 20:27, 18:27] = 11
    pulp_bin[28:31, 22:25, 20:25] = 1
    teeth[13:20, 20:27, 13:22] = 36
    pulp_bin[15:18, 22:25, 15:20] = 1
    jaw[teeth > 0] = 0  # DentalSegmentator assigns tooth voxels to classes 3/4, not jaw classes 1/2

    # Add realistic bright HU inside bone/teeth
    vol[jaw > 0] = 750.0
    vol[teeth > 0] = 1600.0
    vol[pulp_bin > 0] = 200.0

    pulp_assigned, pulp_info = anatomy_geometry.assign_pulp_to_teeth(teeth, pulp_bin != 0)

    def save_nii(arr, path):
        img = nib.Nifti1Image(arr, affine)
        img.set_sform(affine, code=1)
        img.set_qform(affine, code=1)
        nib.save(img, str(path))
        return path

    vol_p = save_nii(vol, tmp / "vol.nii.gz")
    teeth_p = save_nii(teeth, tmp / "teeth.nii.gz")
    pulp_p = save_nii(pulp_assigned, tmp / "pulp.nii.gz")
    jaw_p = save_nii(jaw, tmp / "jaw.nii.gz")
    return vol_p, teeth_p, pulp_p, jaw_p, pulp_info


def run_all_checks() -> dict:
    checks = []
    with tempfile.TemporaryDirectory(prefix="dental_pipeline_smoke_") as td:
        tmp = Path(td)

        # 1. Synthetic 2D DICOM slice assembly (intentionally reversed order to test physical sorting)
        slices = []
        for k in range(12):
            arr = np.full((32, 28), 100 + k * 10, dtype=np.int16)
            slices.append(
                {
                    "path": f"slice_{k:03d}.dcm",
                    "series_uid": "1.2.840.TEST.SERIES.1",
                    "instance_number": 12 - k,
                    "ipp": [10.0, 20.0, -5.0 + k * 0.5],
                    "iop": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    "pixel_spacing": [0.4, 0.4],
                    "slope": 1.0,
                    "intercept": -1024.0,
                    "pixel_array": arr,
                }
            )
        dicom_out = tmp / "from_dicom.nii.gz"
        rep_dcm = dicom_to_nifti.assemble_dicom_slices_to_nifti(list(reversed(slices)), dicom_out)
        assert rep_dcm["canonical"]["shape"] == [28, 32, 12]
        assert np.allclose(rep_dcm["canonical"]["spacing_mm"], [0.4, 0.4, 0.5], atol=1e-4)
        assert rep_dcm["canonical"]["axcodes"] == "RAS"

        # 1b. Guardrails: reject single 2D JPG, mixed series, missing slice gap
        fake_jpg = tmp / "pano.jpg"
        fake_jpg.write_bytes(b"\xff\xd8\xff\xd9")
        try:
            dicom_to_nifti.convert_input_to_3d_nifti(fake_jpg, tmp / "bad.nii.gz")
            raise AssertionError("Should have rejected single 2D JPG")
        except ValueError:
            pass

        mixed = list(slices)
        mixed[0] = {**mixed[0], "series_uid": "1.2.840.OTHER"}
        try:
            dicom_to_nifti.assemble_dicom_slices_to_nifti(mixed, tmp / "mixed.nii.gz")
            raise AssertionError("Should have rejected mixed SeriesInstanceUID")
        except ValueError:
            pass

        gapped = slices[:5] + slices[7:]  # drop 2 slices in the middle
        try:
            dicom_to_nifti.assemble_dicom_slices_to_nifti(gapped, tmp / "gapped.nii.gz")
            raise AssertionError("Should have rejected missing-slice gap")
        except ValueError:
            pass
        # 1c. Multi-frame Enhanced DICOM extraction check
        from types import SimpleNamespace
        fake_mf = SimpleNamespace(
            pixel_array=np.full((10, 24, 20), 50, dtype=np.int16),
            SeriesInstanceUID="1.2.840.TEST.MF.1",
            ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ImagePositionPatient=[0.0, 0.0, 0.0],
            PixelSpacing=[0.3, 0.3],
            SliceThickness=0.3,
            RescaleSlope=1.0,
            RescaleIntercept=-1000.0,
        )
        mf_slices = dicom_to_nifti._extract_multiframe_slices(fake_mf, "enhanced_cbct.dcm")
        mf_rep = dicom_to_nifti.assemble_dicom_slices_to_nifti(mf_slices, tmp / "from_mf.nii.gz")
        assert mf_rep["canonical"]["shape"] == [20, 24, 10] and np.allclose(mf_rep["canonical"]["spacing_mm"], [0.3, 0.3, 0.3], atol=1e-4)
        checks.append("dicom_to_nifti: physical slice sorting, multi-frame CBCT, LPS->RAS affine, rejects 2D JPG / mixed series / slice gaps")

        # 2. Anatomy geometry + FDI vs raw instance ID distinction + QA overlay
        raw_fallback_mask = np.zeros((16, 16, 16), dtype=np.uint16)
        raw_fallback_mask[2:5, 2:5, 2:5] = 1
        raw_fallback_mask[6:9, 6:9, 6:9] = 2
        raw_cls = anatomy_geometry.classify_tooth_labels(raw_fallback_mask)
        assert raw_cls["mode"] == "raw_instance_id" and raw_cls["fdi_verified"] is False

        vol_p, teeth_p, pulp_p, jaw_p, pulp_info = _make_synthetic_cbct_and_masks(tmp)
        assert pulp_info["assigned_teeth"] == [11, 36]

        qa_png = tmp / "qa_mpr_overlay.png"
        qa = anatomy_geometry.verify_three_masks(vol_p, teeth_p, pulp_p, jaw_p, qa_png_path=qa_png)
        assert qa["teeth"]["mode"] == "tapseg_fdi_heuristic"
        assert qa["teeth"]["tooth_count"] == 2
        assert qa["pulp"]["inside_teeth_ratio"] == 1.0
        assert qa_png.is_file() and qa_png.stat().st_size > 1000
        checks.append("anatomy_geometry: FDI vs raw-ID guard, pulp assignment (111/136), 3-mask alignment, QA PNG rendered")

        # 3. Viewer adapter bundle + DentalSegmentator Maxilla/Mandible swap + roundtrip transform
        viewer_out = tmp / "viewer_case"
        meta = build_ai_viewer_bundle.build_ai_viewer_bundle(
            case_id="smoke_ai_01",
            volume_path=vol_p,
            teeth_mask_path=teeth_p,
            pulp_mask_path=pulp_p,
            jaw_canal_mask_path=jaw_p,
            output_dir=viewer_out,
            provenance={"smoke_test": True},
        )
        assert meta["ai_inference"] is True
        assert meta["expert_ground_truth"] is False
        assert meta["clinical_use"] is False
        assert meta["fdi_verified"] is False
        by_mesh = {s["mesh_name"]: s for s in meta["structures"]}
        assert by_mesh["jaw_1"]["source_class_id"] == 2  # Mandible -> jaw_1
        assert by_mesh["jaw_2"]["source_class_id"] == 1  # Maxilla  -> jaw_2
        assert "canal_3" in by_mesh and "canal_4" in by_mesh
        assert "tooth_11" in by_mesh and "tooth_36" in by_mesh
        assert "pulp_111" in by_mesh and "pulp_136" in by_mesh

        # Transform roundtrip accuracy
        T = np.asarray(meta["preview_voxel_to_render"], dtype=np.float64)
        T_inv = np.asarray(meta["render_to_preview_voxel"], dtype=np.float64)
        err = float(np.max(np.abs((T @ T_inv) - np.eye(4))))
        assert err < 1e-8, f"Transform roundtrip error too high: {err}"

        # Valid GLB loadable by trimesh
        loaded = trimesh.load(str(viewer_out / "anatomy.glb"))
        assert len(loaded.geometry) == len(meta["structures"])
        for req_f in ("anatomy.glb", "meta.json", "volume.i16.gz", "labels.u8.gz"):
            assert (viewer_out / req_f).is_file() and (viewer_out / req_f).stat().st_size > 0
        checks.append(f"build_ai_viewer_bundle: GLB/meta/preview built, DS jaw swap verified, roundtrip err={err:.2e}")

        # 3a. Verify raw-instance-ID non-collision mapping (51..99 instead of 1..4 jaw/canal)
        raw_teeth = np.zeros((32, 32, 24), dtype=np.uint16)
        raw_pulp = np.zeros((32, 32, 24), dtype=np.uint16)
        raw_jaw = np.zeros((32, 32, 24), dtype=np.uint8)
        raw_vol = np.full((32, 32, 24), -200.0, dtype=np.float32)
        raw_jaw[4:28, 6:26, 2:8] = 2   # Mandible -> jaw_1 (label 1)
        raw_teeth[10:18, 10:18, 8:16] = 1  # Raw instance ID 1 (would collide with jaw_1 if unmapped!)
        raw_pulp[12:16, 12:16, 10:14] = 101
        aff_s = np.diag([0.5, 0.5, 0.5, 1.0])
        for fn, ar in (("rv.nii.gz", raw_vol), ("rt.nii.gz", raw_teeth), ("rp.nii.gz", raw_pulp), ("rj.nii.gz", raw_jaw)):
            nib.save(nib.Nifti1Image(ar, aff_s), str(tmp / fn))
        raw_meta = build_ai_viewer_bundle.build_ai_viewer_bundle(
            case_id="smoke_raw_ids",
            volume_path=tmp / "rv.nii.gz",
            teeth_mask_path=tmp / "rt.nii.gz",
            pulp_mask_path=tmp / "rp.nii.gz",
            jaw_canal_mask_path=tmp / "rj.nii.gz",
            output_dir=tmp / "raw_viewer_case",
        )
        assert raw_meta["tooth_labeling_mode"] == "raw_instance_id"
        raw_mesh_map = {s["mesh_name"]: s for s in raw_meta["structures"]}
        assert raw_mesh_map["jaw_1"]["label"] == 1
        assert raw_mesh_map["tooth_inst_1"]["label"] == 51 and raw_mesh_map["tooth_inst_1"]["raw_instance_id"] == 1
        assert raw_mesh_map["pulp_151"]["label"] == 151
        checks.append("build_ai_viewer_bundle(raw_id): non-colliding display slots (51/151 vs jaw_1) verified")

        # 3a-extras. Verify TAPSeg FDI + extras (>=1000) keeps FDI teeth & maps extra to slot 60..99
        ex_teeth = np.zeros((32, 32, 24), dtype=np.uint16)
        ex_teeth[4:10, 8:14, 8:16] = 11
        ex_teeth[18:24, 8:14, 8:16] = 1005  # TAPSeg relabel_smooth extras_offset=1000
        ex_cls = anatomy_geometry.classify_tooth_labels(ex_teeth)
        assert ex_cls["mode"] == "tapseg_fdi_heuristic_with_extras" and ex_cls["fdi_ids"] == [11] and ex_cls["extra_ids"] == [1005]
        nib.save(nib.Nifti1Image(ex_teeth, aff_s), str(tmp / "et.nii.gz"))
        ex_meta = build_ai_viewer_bundle.build_ai_viewer_bundle(
            case_id="smoke_fdi_extras",
            volume_path=tmp / "rv.nii.gz",
            teeth_mask_path=tmp / "et.nii.gz",
            pulp_mask_path=tmp / "rp.nii.gz",
            jaw_canal_mask_path=tmp / "rj.nii.gz",
            output_dir=tmp / "ex_viewer_case",
        )
        ex_map = {s["mesh_name"]: s for s in ex_meta["structures"]}
        assert ex_map["tooth_11"]["label"] == 11 and ex_map["tooth_11"]["fdi_heuristic"] is True
        assert ex_map["tooth_extra_1005"]["label"] == 60 and ex_map["tooth_extra_1005"]["fdi_heuristic"] is False
        checks.append("anatomy_geometry + bundle(fdi_with_extras): preserves FDI 11..48 & maps TAPSeg >=1000 extras to slot 60+")

        # 3a-roi. Verify Stage 1 -> Stage 2 per-tooth 3D ROI extractor coordinate roundtrip
        roi_man = tooth_roi_extractor.extract_tooth_rois(
            case_id="smoke_ai_01",
            patient_id="PT_SMOKE_001",
            volume_path=vol_p,
            teeth_mask_path=teeth_p,
            pulp_mask_path=pulp_p,
            output_dir=tmp / "rois_out",
            margin_mm=2.0,
        )
        assert roi_man["roi_count"] == 2 and roi_man["patient_id"] == "PT_SMOKE_001"
        full_aff = np.asarray(roi_man["reference_affine_ras"], dtype=np.float64)
        for r in roi_man["rois"]:
            assert r["caries_label"] is None and r["caries_label_verified"] is False
            c_aff = np.asarray(r["crop_affine"], dtype=np.float64)
            lo = np.array(r["bbox_start_ijk"], dtype=np.float64)
            test_local = np.array([3.0, 4.0, 5.0, 1.0])
            test_full = np.array([lo[0] + 3.0, lo[1] + 4.0, lo[2] + 5.0, 1.0])
            w_err = float(np.max(np.abs((c_aff @ test_local) - (full_aff @ test_full))))
            assert w_err < 1e-8, f"ROI crop world coord mismatch: {w_err}"
        checks.append("tooth_roi_extractor: per-tooth 3D CBCT+mask crops, patient_id key, exact RAS affine roundtrip (<1e-8 mm)")

        # 3a-eval. Verify evaluate_ai_vs_reference against synthetic ToothFairy3 reference label
        ref_tf3 = np.zeros((48, 48, 40), dtype=np.uint8)
        ref_tf3[10:38, 12:36, 25:34] = 2   # TF3 2 = Maxilla (matches DS=1)
        ref_tf3[10:38, 12:36, 6:15] = 1    # TF3 1 = Mandible (matches DS=2)
        ref_tf3[12:17, 18:30, 8:12] = 3    # TF3 3 = Left Canal (matches DS=5)
        ref_tf3[31:36, 18:30, 8:12] = 4    # TF3 4 = Right Canal (matches DS=5)
        ref_tf3[26:33, 20:27, 18:27] = 11
        ref_tf3[28:31, 22:25, 20:25] = 111
        ref_tf3[13:20, 20:27, 13:22] = 36
        ref_tf3[15:18, 22:25, 15:20] = 136
        ref_tf3_path = tmp / "ref_tf3.nii.gz"
        ref_affine = nib.load(str(vol_p)).affine
        nib.save(nib.Nifti1Image(ref_tf3, ref_affine), str(ref_tf3_path))
        ev = evaluate_ai_vs_reference.evaluate_ai_against_tf3_reference(
            volume_path=vol_p,
            teeth_mask_path=teeth_p,
            pulp_mask_path=pulp_p,
            jaw_canal_mask_path=jaw_p,
            ref_label_path=ref_tf3_path,
        )
        assert ev["anatomy_union_scores"]["mandible"]["dice"] == 1.0
        assert ev["anatomy_union_scores"]["maxilla_vs_upper_skull"]["dice"] == 1.0
        assert ev["anatomy_union_scores"]["mandibular_canal"]["dice"] == 1.0
        assert ev["anatomy_union_scores"]["pulp_union"]["dice"] == 1.0
        assert ev["tooth_instance_summary"]["fdi_exact_rate_over_ref"] == 1.0
        checks.append("evaluate_ai_vs_reference: Mandible/Maxilla/Canal/Pulp/FDI 3D Dice evaluator verified")

        # 3b. Test import_kaggle_result end-to-end on synthetic Kaggle export ZIP (in temp dir)
        fake_export = tmp / "ai_cbct_result_smoke_ai_01.zip"
        source_hash = hashlib.sha256(vol_p.read_bytes()).hexdigest()
        with zipfile.ZipFile(fake_export, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("provenance.json", json.dumps({"case_id": "smoke_ai_01", "ai_inference": True}))
            zf.writestr("input_geometry.json", json.dumps({"input_kind": "nifti_3d", "source_sha256": source_hash}))
            zf.writestr("qa_report.json", json.dumps(qa))
            zf.writestr("weights_inventory.json", json.dumps({"tapseg": {}, "dental_segmentator": {}}))
            zf.write(qa_png, arcname="qa_mpr_overlay.png")
            zf.write(vol_p, arcname="input_canonical.nii.gz")
            zf.write(teeth_p, arcname="teeth_mask.nii.gz")
            zf.write(pulp_p, arcname="pulp_mask.nii.gz")
            zf.write(jaw_p, arcname="jaw_canal_mask.nii.gz")
            for rf in ("anatomy.glb", "meta.json", "volume.i16.gz", "labels.u8.gz"):
                zf.write(viewer_out / rf, arcname=f"viewer_bundle/smoke_ai_01/{rf}")

        fake_assets = tmp / "fake_real_cbct"
        fake_assets.mkdir()
        (fake_assets / "cases.json").write_text(json.dumps({"cases": [{"id": "ToothFairy3F_016"}]}), encoding="utf-8")
        imp = import_kaggle_result.validate_and_import_zip(
            fake_export,
            expected_case_id='smoke_ai_01', expected_source_sha256=source_hash, expected_input_path=vol_p,
            results_root=tmp / "imported",
            stage_to_viewer=True,
            viewer_assets_dir=fake_assets,
        )
        assert imp["status"] == "VALID" and imp["roundtrip_err"] < 1e-8
        updated_cases = json.loads((fake_assets / "cases.json").read_text(encoding="utf-8"))["cases"]
        assert len(updated_cases) == 2 and updated_cases[1]["id"] == "AI_smoke_ai_01"
        checks.append("import_kaggle_result: ZIP integrity, provenance guard, safe staging & cases.json append verified")

    # 3c. Validate real staged CBCT NIfTI geometry (ToothFairy3F_016_0000.nii.gz, NO labels)
    real_cbct = Path(r"D:\AI-Dental-Datasets\kaggle_input_ready\ToothFairy3F_016_0000.nii.gz")
    real_cbct_info = None
    if real_cbct.is_file():
        real_rep = dicom_to_nifti.validate_nifti_volume(real_cbct, output_nifti=None, canonicalize=True)
        assert real_rep["canonical"]["axcodes"] == "RAS"
        assert real_rep["ground_truth_used"] is False
        real_cbct_info = {
            "file": real_cbct.name,
            "original_shape": real_rep["original"]["shape"],
            "original_axcodes": real_rep["original"]["axcodes"],
            "canonical_shape": real_rep["canonical"]["shape"],
            "spacing_mm": [round(x, 4) for x in real_rep["canonical"]["spacing_mm"]],
            "warnings": real_rep["warnings"],
        }
        checks.append(
            f"real_CBCT_geometry: {real_cbct.name} validated (shape={real_cbct_info['canonical_shape']}, "
            f"spacing={real_cbct_info['spacing_mm']}, {real_cbct_info['original_axcodes']}->RAS)"
        )

    # 4. Verify generated Kaggle notebook + embedded modules sync + ZIP integrity
    nb_path = HERE / "Kaggle_CBCT_3D_Pretrained_Inference.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 9, f"Expected 9 code cells, got {len(code_cells)}"
    for idx, cell in enumerate(code_cells, 1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{idx}.py")

    # Verify embedded modules in Cell 2 match disk files byte-for-byte
    cell2_tree = ast.parse("".join(code_cells[1]["source"]))
    embedded_dict = None
    for node in cell2_tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EMBEDDED_MODULES" for t in node.targets):
            embedded_dict = ast.literal_eval(node.value)
            break
    assert isinstance(embedded_dict, dict), "EMBEDDED_MODULES dict not found in Cell 2"
    for fname in ("dicom_to_nifti.py", "anatomy_geometry.py", "refine_ai_masks.py", "build_ai_viewer_bundle.py"):
        disk_text = (HERE / fname).read_text(encoding="utf-8")
        assert embedded_dict[fname] == disk_text, f"Embedded {fname} out of sync with disk!"

    # Verify ToothSeg fallback constants & syntax
    assert toothseg_kaggle_fallback.TOOTHSEG_COMMIT == "b29d1017fa124f89645fa56f98649e3f3f43bdb0"
    ast.parse((HERE / "toothseg_kaggle_fallback.py").read_text(encoding="utf-8"))

    # Verify Cell 1 PyTorch 2.6+ guard, Cell 3 Python 3.13 compatible nnunetv2 install, and Cell 6 LPS DICOMOrient for TAPSeg
    cell1_src = "".join(code_cells[0]["source"])
    cell3_src = "".join(code_cells[2]["source"])
    cell6_src = "".join(code_cells[5]["source"])
    assert cell1_src.index("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") < cell1_src.index("import torch")
    assert '"nnunetv2"' in cell3_src and "scikit-image==0.22.0" not in cell3_src
    assert 'DICOMOrient(' in cell6_src and '"LPS"' in cell6_src

    kit_zip = HERE / "CBCT_3D_Kaggle_Inference_Kit.zip"
    with zipfile.ZipFile(kit_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in starter kit ZIP: {bad}"
    checks.append("Kaggle notebook: 9 code cells AST-valid, PyTorch 2.6+ & skimage pins verified, embedded modules match disk, ZIP verified")

    result = {
        "status": "PASS",
        "checks": checks,
        "real_cbct_staged": real_cbct_info,
        "inference_claim": "This test run uses local CPU/synthetic inputs; it does not rerun GPU inference. Historical real GPU artifacts are tracked separately in results/ and WORKLOG.md.",
        "not_tested": [
            "Downloading & extracting TAPSeg.7z (457 MB) and Dataset111_453CT_v100.zip (230 MB)",
            "Real GPU inference runtime, VRAM peak, and anatomical accuracy on a CBCT scan",
        ],
        "checked_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_json = HERE / "smoke_results.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_all_checks()
    print(json.dumps(res, ensure_ascii=False, indent=2))
