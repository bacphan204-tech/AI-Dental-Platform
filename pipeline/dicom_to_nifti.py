"""Convert a 2D CT/CBCT DICOM series into a canonical 3D NIfTI volume, or validate an existing 3D NIfTI.

Strict geometry rules:
- Multi-slice 2D CT/CBCT DICOM series with valid spatial metadata -> 3D NIfTI (.nii.gz).
- Rejects single 2D images (JPG/PNG/single slice/panoramic) — never hallucinates 3D anatomy.
- Rejects mixed SeriesInstanceUID folders unless --series-uid is explicitly selected.
- Checks slice ordering, duplicates, slice spacing uniformity, orientation, and affine validity.
"""
from __future__ import annotations

import argparse
import gzip
import shutil
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np

IMAGE_2D_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NIFTI_EXTS = (".nii.gz", ".nii")


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_nifti(path: Path) -> bool:
    low = path.name.lower()
    return any(low.endswith(ext) for ext in NIFTI_EXTS)


def _validate_volume_array(data: np.ndarray, affine: np.ndarray, source_desc: str) -> Dict[str, Any]:
    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {data.shape} from {source_desc}")
    if min(data.shape) < 8:
        raise ValueError(
            f"Volume has too few slices/voxels along an axis ({data.shape}); "
            "a single 2D image or tiny stack cannot form a valid 3D CBCT volume."
        )
    if not np.isfinite(data).all():
        raise ValueError(f"Volume contains NaN or Inf values: {source_desc}")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError(f"Invalid 4x4 affine matrix: {affine.shape}")
    det = float(np.linalg.det(affine[:3, :3]))
    if abs(det) < 1e-12:
        raise ValueError("Affine rotation/scale matrix is singular (det ~ 0).")
    zooms = [float(np.linalg.norm(affine[:3, i])) for i in range(3)]
    if any(z <= 0 or z > 5.0 for z in zooms):
        raise ValueError(f"Unrealistic voxel spacing (mm): {zooms}")
    axcodes = "".join(nib.aff2axcodes(affine))
    low, high = np.percentile(data.ravel(order="K"), [5, 99.5])
    return {
        "shape": [int(x) for x in data.shape],
        "spacing_mm": zooms,
        "axcodes": axcodes,
        "affine_det": det,
        "intensity_min": float(np.min(data)),
        "intensity_max": float(np.max(data)),
        "intensity_p05": float(low),
        "intensity_p995": float(high),
    }


def _exact_storage_pixels(data, statistics):
    """Use 16-bit storage only when the existing float32 voxels round-trip exactly."""
    lo, hi = statistics['intensity_min'], statistics['intensity_max']
    if lo >= -32768 and hi <= 32767:
        dtype = np.int16
    elif lo >= 0 and hi <= 65535:
        dtype = np.uint16
    else:
        return data
    # The input has already passed finite-value validation. Check small blocks
    # so a large CBCT does not allocate a second float volume during detection.
    for block in np.array_split(data, min(data.shape[0], 64), axis=0):
        if np.any(block != np.trunc(block)):
            return data
    return data.astype(dtype)


def validate_nifti_volume(
    input_nifti: Path,
    output_nifti: Optional[Path] = None,
    canonicalize: bool = True,
    preserve_canonical_storage: bool = False,
) -> Dict[str, Any]:
    """Validate an existing 3D NIfTI volume and optionally write a canonical RAS copy."""
    input_nifti = Path(input_nifti).resolve()
    if not input_nifti.is_file() or not _is_nifti(input_nifti):
        raise ValueError(f"Expected existing .nii or .nii.gz file, got: {input_nifti}")

    img = nib.load(str(input_nifti))
    orig_affine = np.asarray(img.affine, dtype=np.float64)
    orig_data = np.asarray(img.dataobj, dtype=np.float32)
    orig_stats = _validate_volume_array(orig_data, orig_affine, str(input_nifti))

    can_img = nib.as_closest_canonical(img) if canonicalize else img
    if can_img is img:
        can_affine, can_data, can_stats = orig_affine, orig_data, dict(orig_stats)
    else:
        can_affine = np.asarray(can_img.affine, dtype=np.float64)
        can_data = np.asarray(can_img.dataobj, dtype=np.float32)
        can_stats = _validate_volume_array(can_data, can_affine, f"{input_nifti} (canonical)")
    warnings: List[str] = []
    if orig_stats["axcodes"] != can_stats["axcodes"]:
        warnings.append(
            f"Reoriented from {orig_stats['axcodes']} to canonical {can_stats['axcodes']}."
        )
    if max(can_stats["spacing_mm"]) > 1.5:
        warnings.append(f"Coarse voxel spacing detected: {can_stats['spacing_mm']} mm.")
    if max(can_stats["spacing_mm"]) / min(can_stats["spacing_mm"]) > 1.15:
        warnings.append(
            f"Anisotropic voxel spacing detected ({can_stats['spacing_mm']} mm); "
            "TAPSeg rescales using spacing[0] uniformly, so verify 3D alignment carefully."
        )

    written_path: Optional[Path] = None
    if output_nifti is not None:
        written_path = Path(output_nifti).resolve()
        written_path.parent.mkdir(parents=True, exist_ok=True)
        proxy = img.dataobj
        can_copy = (
            preserve_canonical_storage
            and can_img is img
            and type(img) is nib.Nifti1Image
            and img.get_data_dtype().name in ("int16", "uint16", "float32")
            and proxy.slope == 1.0
            and proxy.inter == 0.0
            and written_path.name.lower().endswith(".nii.gz")
        )
        if can_copy:
            if input_nifti != written_path:
                if input_nifti.name.lower().endswith(".nii.gz"):
                    shutil.copyfile(input_nifti, written_path)
                else:
                    with input_nifti.open("rb") as source, gzip.open(written_path, "wb", compresslevel=1) as target:
                        shutil.copyfileobj(source, target)
        else:
            out_img = nib.Nifti1Image(_exact_storage_pixels(can_data, can_stats), can_affine)
            out_img.set_sform(can_affine, code=1)
            out_img.set_qform(can_affine, code=1)
            nib.save(out_img, str(written_path))

    return {
        "input_kind": "nifti_3d",
        "source_path": str(input_nifti),
        "source_sha256": _sha256_file(input_nifti),
        "output_nifti": str(written_path) if written_path else str(input_nifti),
        "original": {**orig_stats, "affine": orig_affine.tolist()},
        "canonical": {**can_stats, "affine": can_affine.tolist()},
        "dicom_series": None,
        "warnings": warnings,
        "ground_truth_used": False,
    }


def assemble_dicom_slices_to_nifti(
    slices: List[Dict[str, Any]],
    output_nifti: Path,
    canonicalize: bool = True,
    spacing_tol_rel: float = 0.05,
) -> Dict[str, Any]:
    """Assemble validated in-memory DICOM slice descriptors into a 3D NIfTI volume.

    Each slice dict must provide:
      pixel_array (2D ndarray, rows x cols), ipp (3,), iop (6,), pixel_spacing (2: [row, col]),
      series_uid (str), instance_number (int|None), slope (float), intercept (float), path (str).
    """
    if len(slices) < 8:
        raise ValueError(
            f"Found only {len(slices)} 2D DICOM slice(s). Need a multi-slice 3D series (>=8 slices); "
            "cannot construct a 3D CBCT volume from a single 2D image."
        )

    series_uids = sorted({str(s["series_uid"]) for s in slices})
    if len(series_uids) > 1:
        raise ValueError(
            f"Mixed DICOM series detected ({len(series_uids)} SeriesInstanceUIDs: {series_uids}). "
            "Pass --series-uid to choose exactly one series."
        )

    shapes = {(int(s["pixel_array"].shape[0]), int(s["pixel_array"].shape[1])) for s in slices}
    if len(shapes) != 1:
        raise ValueError(f"Inconsistent 2D slice dimensions across series: {sorted(shapes)}")
    rows, cols = next(iter(shapes))

    ref_iop = np.asarray(slices[0]["iop"], dtype=np.float64)
    if ref_iop.shape != (6,):
        raise ValueError(f"Invalid ImageOrientationPatient shape: {ref_iop.shape}")
    row_cos = ref_iop[:3] / np.linalg.norm(ref_iop[:3])
    col_cos = ref_iop[3:] / np.linalg.norm(ref_iop[3:])
    slice_normal = np.cross(row_cos, col_cos)
    slice_normal = slice_normal / np.linalg.norm(slice_normal)

    ref_ps = np.asarray(slices[0]["pixel_spacing"], dtype=np.float64)
    if ref_ps.shape != (2,) or np.any(ref_ps <= 0):
        raise ValueError(f"Invalid PixelSpacing: {ref_ps}")

    for s in slices[1:]:
        iop = np.asarray(s["iop"], dtype=np.float64)
        if not np.allclose(iop, ref_iop, atol=1e-3):
            raise ValueError("Inconsistent ImageOrientationPatient across slices (tilted or mixed scan).")
        ps = np.asarray(s["pixel_spacing"], dtype=np.float64)
        if not np.allclose(ps, ref_ps, rtol=1e-3, atol=1e-4):
            raise ValueError(f"Inconsistent PixelSpacing across slices: {ps} vs {ref_ps}")

    # Sort strictly by physical projection along slice normal (robust against filename/InstanceNumber inversion).
    projected = []
    for s in slices:
        ipp = np.asarray(s["ipp"], dtype=np.float64)
        proj = float(np.dot(ipp, slice_normal))
        projected.append((proj, s))
    projected.sort(key=lambda item: item[0])

    projs = np.array([p for p, _ in projected], dtype=np.float64)
    diffs = np.diff(projs)
    if np.any(diffs <= 1e-4):
        n_dup = int(np.count_nonzero(diffs <= 1e-4))
        raise ValueError(
            f"Detected {n_dup} duplicate or zero-step slice position(s) along slice normal."
        )

    median_dz = float(np.median(diffs))
    min_dz = float(np.min(diffs))
    max_dz = float(np.max(diffs))
    max_rel_dev = float(np.max(np.abs(diffs - median_dz)) / median_dz)
    warnings: List[str] = []
    if max_rel_dev > spacing_tol_rel:
        gap_count = int(np.count_nonzero(diffs > median_dz * 1.5))
        if gap_count > 0:
            raise ValueError(
                f"Missing slices detected: {gap_count} gap(s) exceed 1.5x median spacing "
                f"(median={median_dz:.4f} mm, max={max_dz:.4f} mm)."
            )
        warnings.append(
            f"Non-uniform slice spacing detected (min={min_dz:.4f}, median={median_dz:.4f}, "
            f"max={max_dz:.4f} mm, max_rel_dev={max_rel_dev:.3f})."
        )

    # Check if original InstanceNumber order was inverted relative to physical normal.
    inst_nums = [s.get("instance_number") for _, s in projected]
    if all(isinstance(v, (int, float)) for v in inst_nums):
        inst_diffs = np.diff(np.asarray(inst_nums, dtype=np.float64))
        if np.all(inst_diffs < 0):
            warnings.append("InstanceNumber ran opposite to physical slice normal; sorted physically.")

    # Stack into (X=col, Y=row, Z=slice) matching nibabel NIfTI convention.
    vol = np.empty((cols, rows, len(projected)), dtype=np.float32, order="F")
    for k, (_, s) in enumerate(projected):
        arr = np.asarray(s["pixel_array"], dtype=np.float32)
        slope = float(s.get("slope", 1.0))
        intercept = float(s.get("intercept", 0.0))
        arr = arr * slope + intercept
        vol[:, :, k] = arr.T  # transpose (row, col) -> (col, row)

    # Build DICOM LPS -> NIfTI RAS affine: flip X and Y signs from LPS to RAS.
    ipp_first = np.asarray(projected[0][1]["ipp"], dtype=np.float64)
    ipp_last = np.asarray(projected[-1][1]["ipp"], dtype=np.float64)
    step_vec_lps = (ipp_last - ipp_first) / float(len(projected) - 1)

    row_spacing, col_spacing = float(ref_ps[0]), float(ref_ps[1])
    affine_lps = np.eye(4, dtype=np.float64)
    affine_lps[:3, 0] = row_cos * col_spacing   # i (column index) moves along row_cos
    affine_lps[:3, 1] = col_cos * row_spacing   # j (row index) moves along col_cos
    affine_lps[:3, 2] = step_vec_lps            # k (slice index) moves along physical stack step
    affine_lps[:3, 3] = ipp_first

    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine_ras = lps_to_ras @ affine_lps

    raw_img = nib.Nifti1Image(vol, affine_ras)
    raw_img.set_sform(affine_ras, code=1)
    raw_img.set_qform(affine_ras, code=1)
    orig_stats = _validate_volume_array(vol, affine_ras, "assembled_dicom_series")

    if canonicalize:
        can_img = nib.as_closest_canonical(raw_img)
        can_affine = np.asarray(can_img.affine, dtype=np.float64)
        can_data = np.asarray(can_img.dataobj, dtype=np.float32)
    else:
        can_img = raw_img
        can_affine = affine_ras
        can_data = vol

    can_stats = (dict(orig_stats) if can_img is raw_img else
                 _validate_volume_array(can_data, can_affine, "assembled_dicom_series (canonical)"))
    if orig_stats["axcodes"] != can_stats["axcodes"]:
        warnings.append(
            f"Reoriented from {orig_stats['axcodes']} to canonical {can_stats['axcodes']}."
        )

    output_nifti = Path(output_nifti).resolve()
    output_nifti.parent.mkdir(parents=True, exist_ok=True)
    out_img = nib.Nifti1Image(_exact_storage_pixels(can_data, can_stats), can_affine)
    out_img.set_sform(can_affine, code=1)
    out_img.set_qform(can_affine, code=1)
    nib.save(out_img, str(output_nifti))

    return {
        "input_kind": "dicom_2d_series",
        "output_nifti": str(output_nifti),
        "output_sha256": _sha256_file(output_nifti),
        "original": {**orig_stats, "affine": affine_ras.tolist()},
        "canonical": {**can_stats, "affine": can_affine.tolist()},
        "dicom_series": {
            "series_instance_uid": series_uids[0],
            "slice_count": len(projected),
            "slice_spacing_min_mm": min_dz,
            "slice_spacing_median_mm": median_dz,
            "slice_spacing_max_mm": max_dz,
            "slice_spacing_max_rel_dev": max_rel_dev,
            "pixel_spacing_row_col_mm": [row_spacing, col_spacing],
        },
        "warnings": warnings,
        "ground_truth_used": False,
    }


def _extract_multiframe_slices(ds: Any, path_str: str) -> List[Dict[str, Any]]:
    """Extract per-frame 2D slices from an Enhanced/Multi-frame CT/CBCT DICOM file."""
    arr = ds.pixel_array
    if arr.ndim != 3 or arr.shape[0] < 8:
        raise ValueError(
            f"Multi-frame DICOM {Path(path_str).name} has shape {arr.shape}; need >=8 frames for 3D CBCT."
        )
    suid = str(getattr(ds, "SeriesInstanceUID", "MULTIFRAME_SERIES"))
    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)

    def _get_from_fg(fg_item, seq_name, attr_name):
        if fg_item is None or not hasattr(fg_item, seq_name):
            return None
        seq = getattr(fg_item, seq_name)
        if not seq or not hasattr(seq[0], attr_name):
            return None
        return getattr(seq[0], attr_name)

    shared_item = shared[0] if shared else None
    shared_iop = _get_from_fg(shared_item, "PlaneOrientationSequence", "ImageOrientationPatient")
    shared_ps = _get_from_fg(shared_item, "PixelMeasuresSequence", "PixelSpacing")
    shared_st = _get_from_fg(shared_item, "PixelMeasuresSequence", "SpacingBetweenSlices") or _get_from_fg(
        shared_item, "PixelMeasuresSequence", "SliceThickness"
    )
    shared_slope = _get_from_fg(shared_item, "PixelValueTransformationSequence", "RescaleSlope")
    shared_intercept = _get_from_fg(shared_item, "PixelValueTransformationSequence", "RescaleIntercept")

    fallback_iop = getattr(ds, "ImageOrientationPatient", shared_iop or [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    fallback_ps = getattr(ds, "PixelSpacing", shared_ps)
    if fallback_ps is None:
        raise ValueError(f"Multi-frame DICOM {Path(path_str).name} lacks PixelSpacing metadata.")
    fallback_ipp0 = np.asarray(getattr(ds, "ImagePositionPatient", [0.0, 0.0, 0.0]), dtype=np.float64)
    fallback_dz = float(shared_st or getattr(ds, "SpacingBetweenSlices", 0.0) or getattr(ds, "SliceThickness", 0.0))

    slices: List[Dict[str, Any]] = []
    for k in range(arr.shape[0]):
        pf = per_frame[k] if (per_frame and k < len(per_frame)) else None
        ipp = _get_from_fg(pf, "PlanePositionSequence", "ImagePositionPatient")
        iop = _get_from_fg(pf, "PlaneOrientationSequence", "ImageOrientationPatient") or fallback_iop
        ps = _get_from_fg(pf, "PixelMeasuresSequence", "PixelSpacing") or fallback_ps
        slope = _get_from_fg(pf, "PixelValueTransformationSequence", "RescaleSlope") or shared_slope or getattr(ds, "RescaleSlope", 1.0)
        intercept = _get_from_fg(pf, "PixelValueTransformationSequence", "RescaleIntercept") or shared_intercept or getattr(ds, "RescaleIntercept", 0.0)
        if ipp is None:
            if fallback_dz <= 0:
                raise ValueError(
                    f"Multi-frame DICOM {Path(path_str).name} lacks per-frame ImagePositionPatient and SliceThickness."
                )
            rc = np.asarray(iop[:3], dtype=np.float64)
            cc = np.asarray(iop[3:], dtype=np.float64)
            normal = np.cross(rc, cc)
            normal = normal / np.linalg.norm(normal)
            ipp = (fallback_ipp0 + normal * (k * fallback_dz)).tolist()
        slices.append(
            {
                "path": f"{path_str}#frame{k}",
                "series_uid": suid,
                "instance_number": k + 1,
                "ipp": [float(x) for x in ipp],
                "iop": [float(x) for x in iop],
                "pixel_spacing": [float(x) for x in ps],
                "slope": float(slope),
                "intercept": float(intercept),
                "pixel_array": arr[k],
            }
        )
    return slices


def _read_dicom_dir_pydicom(dicom_dir: Path, series_uid: Optional[str] = None) -> List[Dict[str, Any]]:
    import pydicom

    candidates = [p for p in sorted(dicom_dir.rglob("*")) if p.is_file()]
    bad_2d = [p for p in candidates if p.suffix.lower() in IMAGE_2D_EXTS]
    if bad_2d and len(bad_2d) == len(candidates):
        raise ValueError(
            "Folder contains plain 2D images (JPG/PNG/etc.), not a 3D CT/CBCT DICOM series. "
            "Single/plain 2D images lack physical slice geometry and cannot reconstruct real 3D anatomy."
        )

    by_series: Dict[str, List[Dict[str, Any]]] = {}
    skipped = 0
    for p in candidates:
        if p.suffix.lower() in IMAGE_2D_EXTS or p.suffix.lower() in {".json", ".txt", ".md", ".csv"}:
            continue
        try:
            ds = pydicom.dcmread(str(p), force=False)
        except Exception:
            skipped += 1
            continue
        if not hasattr(ds, "PixelData"):
            skipped += 1
            continue
        suid = str(getattr(ds, "SeriesInstanceUID", "UNKNOWN_SERIES"))
        if series_uid and suid != series_uid:
            continue
        modality = str(getattr(ds, "Modality", "")).upper()
        if modality and modality not in {"CT", "CBCT", "DX", "OT"}:
            skipped += 1
            continue
        arr = ds.pixel_array
        if arr.ndim == 3:
            by_series.setdefault(suid, []).extend(_extract_multiframe_slices(ds, str(p)))
            continue
        if arr.ndim != 2 or not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "ImageOrientationPatient"):
            skipped += 1
            continue
        by_series.setdefault(suid, []).append(
            {
                "path": str(p),
                "series_uid": suid,
                "instance_number": int(ds.InstanceNumber) if hasattr(ds, "InstanceNumber") else None,
                "ipp": [float(x) for x in ds.ImagePositionPatient],
                "iop": [float(x) for x in ds.ImageOrientationPatient],
                "pixel_spacing": [float(x) for x in ds.PixelSpacing],
                "slope": float(getattr(ds, "RescaleSlope", 1.0)),
                "intercept": float(getattr(ds, "RescaleIntercept", 0.0)),
                "pixel_array": arr,
            }
        )

    if not by_series:
        raise ValueError(
            f"No valid 2D CT/CBCT DICOM slices with spatial metadata found in {dicom_dir} (skipped={skipped})."
        )
    if len(by_series) > 1:
        summary = {k: len(v) for k, v in by_series.items()}
        raise ValueError(
            f"Multiple DICOM SeriesInstanceUIDs found in {dicom_dir}: {summary}. "
            "Pass --series-uid <UID> to select one series cleanly."
        )
    return next(iter(by_series.values()))


def _convert_dicom_dir_sitk(
    dicom_dir: Path,
    output_nifti: Path,
    series_uid: Optional[str] = None,
    canonicalize: bool = True,
) -> Dict[str, Any]:
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    series_ids = list(reader.GetGDCMSeriesIDs(str(dicom_dir)) or [])
    if not series_ids:
        raise ValueError(f"SimpleITK/GDCM found no DICOM series in {dicom_dir}")
    if series_uid:
        if series_uid not in series_ids:
            raise ValueError(f"Requested --series-uid {series_uid} not in {series_ids}")
        chosen = series_uid
    else:
        if len(series_ids) > 1:
            raise ValueError(
                f"Multiple DICOM series detected by GDCM: {series_ids}. Pass --series-uid explicitly."
            )
        chosen = series_ids[0]

    file_names = list(reader.GetGDCMSeriesFileNames(str(dicom_dir), chosen))
    if len(file_names) < 8:
        raise ValueError(f"Series {chosen} has only {len(file_names)} slice(s); need >=8 for 3D CBCT.")

    reader.SetFileNames(file_names)
    img = reader.Execute()
    tmp_path = output_nifti.with_suffix(".raw_sitk.nii.gz")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(tmp_path))
    try:
        report = validate_nifti_volume(tmp_path, output_nifti=output_nifti, canonicalize=canonicalize)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    report["input_kind"] = "dicom_2d_series_sitk"
    report["dicom_series"] = {
        "series_instance_uid": chosen,
        "slice_count": len(file_names),
        "backend": "SimpleITK",
    }
    return report


def convert_input_to_3d_nifti(
    input_path: Path,
    output_nifti: Path,
    *,
    series_uid: Optional[str] = None,
    backend: str = "auto",
    canonicalize: bool = True,
) -> Dict[str, Any]:
    """Unified entry point: accepts a 2D DICOM series directory or an existing 3D NIfTI file."""
    input_path = Path(input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_2D_EXTS:
            raise ValueError(
                f"Rejected single 2D image ({input_path.name}). "
                "A single 2D/panoramic photo cannot produce real 3D CBCT anatomy."
            )
        if _is_nifti(input_path):
            return validate_nifti_volume(input_path, output_nifti=output_nifti, canonicalize=canonicalize)
        raise ValueError(
            f"Unsupported single file input: {input_path.name}. "
            "Provide a 3D .nii/.nii.gz file or a directory of 2D DICOM slices."
        )

    # Directory -> DICOM series
    if backend == "sitk":
        return _convert_dicom_dir_sitk(input_path, output_nifti, series_uid=series_uid, canonicalize=canonicalize)

    try:
        slices = _read_dicom_dir_pydicom(input_path, series_uid=series_uid)
        return assemble_dicom_slices_to_nifti(slices, output_nifti=output_nifti, canonicalize=canonicalize)
    except ImportError:
        if backend == "pydicom":
            raise
        return _convert_dicom_dir_sitk(input_path, output_nifti, series_uid=series_uid, canonicalize=canonicalize)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert 2D CT/CBCT DICOM series or validate 3D NIfTI.")
    ap.add_argument("--input", required=True, help="DICOM series folder OR existing .nii/.nii.gz file")
    ap.add_argument("--output", required=True, help="Output canonical 3D .nii.gz path")
    ap.add_argument("--report", default=None, help="Optional JSON path for input_geometry.json")
    ap.add_argument("--series-uid", default=None, help="Explicit DICOM SeriesInstanceUID when folder has multiple")
    ap.add_argument("--backend", choices=["auto", "pydicom", "sitk"], default="auto")
    ap.add_argument("--no-canonical", action="store_true", help="Preserve original axis orientation")
    args = ap.parse_args()

    report = convert_input_to_3d_nifti(
        Path(args.input),
        Path(args.output),
        series_uid=args.series_uid,
        backend=args.backend,
        canonicalize=not args.no_canonical,
    )
    report_path = Path(args.report) if args.report else Path(args.output).with_name("input_geometry.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": report["output_nifti"], "report": str(report_path), "warnings": report["warnings"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
