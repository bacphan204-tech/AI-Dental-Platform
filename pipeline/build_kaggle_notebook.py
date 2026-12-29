"""Generate standalone Kaggle GPU notebook Kaggle_CBCT_3D_Pretrained_Inference.ipynb
with embedded local helper modules (dicom_to_nifti.py, anatomy_geometry.py, build_ai_viewer_bundle.py).

Run: python D:/AI-Dental-Platform/pipeline/build_kaggle_notebook.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELPER_FILES = [
    "dicom_to_nifti.py",
    "anatomy_geometry.py",
    "refine_ai_masks.py",
    "build_ai_viewer_bundle.py",
]


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip("\n").splitlines()],
    }


def build_notebook() -> Path:
    embedded = {name: (HERE / name).read_text(encoding="utf-8") for name in HELPER_FILES}

    cells = [
        _md_cell(
            """# AI Dental Platform — CT 2D/3D → 3D Pretrained Inference (TAPSeg + DentalSegmentator)

**Mục tiêu:** Chạy **inference pretrained** (KHÔNG train mới) trên **Kaggle GPU** để tách:
- **Từng răng + tủy:** [TAPSeg v0.1.0](https://github.com/simzhangbest/TAPSeg/releases/tag/v0.1.0) (`Apache-2.0` cho mã/weights riêng)
- **Xương hàm trên, xương hàm dưới, ống thần kinh hàm dưới:** [DentalSegmentator v1.0.0-alpha](https://github.com/gaudot/SlicerDentalSegmentator/releases/tag/v1.0.0-alpha) (`Apache-2.0` / `CC BY 4.0`)

**Đầu vào hỗ trợ:**
1. Một thư mục chứa **chuỗi lát 2D CT/CBCT DICOM (`.dcm`)** cùng lần chụp → tự kiểm tra hình học và ghép thành volume 3D NIfTI chuẩn `RAS`.
2. Hoặc một file **volume 3D NIfTI (`.nii` / `.nii.gz`)** (không đưa file nhãn chuyên gia vào model).
3. *Từ chối* ảnh 2D đơn / panoramic / JPG — không dùng AI sinh để bịa giải phẫu 3D.

**Cách chạy trên Kaggle:**
1. Create Notebook → **File → Import Notebook** → chọn file `.ipynb` này.
2. Trong **Notebook Settings**: bật **GPU (T4 x2 hoặc P100)** và bật **Internet**.
3. Trong **Add Input**: upload 1 file `.nii.gz` (ví dụ 1 ca CBCT ảnh gốc `*_0000.nii.gz`) hoặc 1 thư mục DICOM series.
4. Chỉnh `CASE_ID` và `INPUT_PATH` ở Ô 1 (hoặc để trống `INPUT_PATH = ""` để tự tìm ảnh trong `/kaggle/input`), sau đó chạy lần lượt từng ô.
5. Nếu **Draft Session** hiển thị **Running**, bạn có thể quay về tab Dental Studio. Khi Kaggle có ZIP, quay lại notebook và chọn **Save Version → Quick Save → Advanced Settings → Save output for this version → Save**.
   Dental Studio sẽ nhận ZIP khi Kaggle lưu xong. Nếu chuẩn bị rời máy, bật **Session options → Persistence → Files only** trước khi chạy để Kaggle có thể giữ tệp khi phiên rảnh tự đóng.
   Bạn cũng có thể tải `ai_cbct_result_<CASE_ID>.zip` ở **Output** và nhập vào Dental Studio.
"""
        ),
        _code_cell(
            """# Cell 1: Configuration & Hardware Check
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

# PyTorch 2.6+ defaults torch.load(..., weights_only=True), which breaks legacy nnUNetv2 2.5.1 and TAPSeg .pth checkpoints.
# Only load checkpoints from pinned official releases verified in Cell 4.
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import torch

CASE_ID = "ToothFairy3F_016_ai"

# Set explicit path under /kaggle/input/..., OR leave "" to auto-discover the first NIfTI or DICOM folder
# (files/folders containing 'label', 'mask', or 'labelsTr' are automatically excluded).
INPUT_PATH = ""
SERIES_UID = None  # Only needed if a DICOM folder contains multiple SeriesInstanceUIDs

RUN_TAPSEG_TEETH = True
RUN_TAPSEG_PULP = True
RUN_DENTAL_SEGMENTATOR = True
BUILD_VIEWER_GLB = True
FAST_PREVIEW = False
SAVE_ONLY_RESULT_ZIP = False

# Pinned upstream revisions & official release assets (per PRETRAINED_MODEL_REVIEW.md)
TAPSEG_REPO = "https://github.com/simzhangbest/TAPSeg.git"
TAPSEG_COMMIT = "b58dcdf1c41e18d1ec160a38a2bc92029c99b261"
TAPSEG_7Z_URL = "https://github.com/simzhangbest/TAPSeg/releases/download/v0.1.0/TAPSeg.7z"

DENTAL_SEG_REPO = "https://github.com/gaudot/SlicerDentalSegmentator.git"
DENTAL_SEG_COMMIT = "a65bdb81f3bbdc6449c51b745501c7d94d0f69bf"
DENTAL_SEG_ZIP_URL = "https://github.com/gaudot/SlicerDentalSegmentator/releases/download/v1.0.0-alpha/Dataset111_453CT_v100.zip"

KAGGLE_OUTPUT = Path("/kaggle/working")
if KAGGLE_OUTPUT.is_dir() and SAVE_ONLY_RESULT_ZIP:
    import tempfile
    WORK = Path(tempfile.gettempdir()) / "dental_cbct_work" / CASE_ID
elif KAGGLE_OUTPUT.is_dir():
    WORK = KAGGLE_OUTPUT / "cbct_3d_work"
else:
    WORK = Path("./cbct_3d_work").resolve()
LIB_DIR = WORK / "lib"
WEIGHTS_DIR = WORK / "weights"
OUT_DIR = WORK / "outputs" / CASE_ID
for d in (LIB_DIR, WEIGHTS_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "NONE (CPU)"
gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0
disk_free_gb = round(shutil.disk_usage(WORK).free / (1024**3), 2)

ENV_INFO = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda_available": cuda_ok,
    "gpu_name": gpu_name,
    "gpu_vram_gb": gpu_vram_gb,
    "disk_free_gb": disk_free_gb,
    "work_dir": str(WORK),
}
print(json.dumps(ENV_INFO, indent=2))
if not cuda_ok:
    print("WARNING: No CUDA GPU detected. Enable GPU accelerator in Kaggle Settings for reasonable runtime.")
"""
        ),
        _code_cell(
            "# Cell 2: Materialize embedded helper modules (synced from D:/AI-Dental-Platform/pipeline/)\n"
            + f"EMBEDDED_MODULES = {json.dumps(embedded, ensure_ascii=False)}\n\n"
            + "for fname, content in EMBEDDED_MODULES.items():\n"
            + "    p = LIB_DIR / fname\n"
            + "    p.write_text(content, encoding='utf-8')\n"
            + "    print(f'Wrote {p} ({len(content)} chars)')\n"
        ),
        _code_cell(
            """# Cell 3: Install Dependencies (preserving Kaggle CUDA PyTorch) & Clone Pinned TAPSeg Repo
import subprocess

def run_cmd(cmd, check=True):
    print("+", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout[-2500:])
    if res.returncode != 0:
        print(res.stderr[-2500:])
        if check:
            raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res

# Install inference + DICOM + 3D mesh dependencies (Python 3.13 / PyTorch 2.6+ compatible, preserving Kaggle CUDA torch/skimage)
pkgs = [
    "nnunetv2",
    "SimpleITK",
    "pydicom",
    "nibabel",
    "trimesh",
    "fast-simplification",
    "py7zr",
]
run_cmd([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "fft-conv-pytorch==1.2.0"], check=False)

# Clone pinned TAPSeg repo (code only; weights come from official v0.1.0 release archive)
TAPSEG_CODE_DIR = WORK / "TAPSeg_repo"
if not TAPSEG_CODE_DIR.exists():
    run_cmd(["git", "clone", "--quiet", TAPSEG_REPO, str(TAPSEG_CODE_DIR)])
run_cmd(["git", "-C", str(TAPSEG_CODE_DIR), "checkout", "--quiet", TAPSEG_COMMIT])
head_sha = subprocess.check_output(["git", "-C", str(TAPSEG_CODE_DIR), "rev-parse", "HEAD"], text=True).strip()
assert head_sha == TAPSEG_COMMIT, f"Unexpected TAPSeg commit: {head_sha}"
print("TAPSeg code ready at commit:", head_sha)
"""
        ),
        _code_cell(
            """# Cell 4: Download, Extract & Inventory Pretrained Weights (TAPSeg v0.1.0 + DentalSegmentator v1.0.0-alpha)
import hashlib
import urllib.request
import zipfile

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ai-dental-platform/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length", "0") or "0")
        done = 0
        last_pct = -1
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 20:
                    print(f"  {pct}% ({done / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)
                    last_pct = pct
    tmp.replace(dest)
    return dest

# 4A. TAPSeg v0.1.0 (7z archive ~457 MB)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=2) as pool:
    tapseg_download = pool.submit(download_file, TAPSEG_7Z_URL, WEIGHTS_DIR / "TAPSeg.7z")
    dental_download = pool.submit(download_file, DENTAL_SEG_ZIP_URL, WEIGHTS_DIR / "Dataset111_453CT_v100.zip")
    tapseg_7z = tapseg_download.result()
    ds_zip = dental_download.result()
tapseg_extract = WEIGHTS_DIR / "tapseg_extracted"
if not tapseg_extract.exists() or not any(tapseg_extract.iterdir()):
    tapseg_extract.mkdir(parents=True, exist_ok=True)
    if shutil.which("7z"):
        run_cmd(["7z", "x", "-y", f"-o{tapseg_extract}", str(tapseg_7z)])
    else:
        import py7zr
        print("Extracting TAPSeg.7z via py7zr ...", flush=True)
        with py7zr.SevenZipFile(tapseg_7z, mode="r") as z:
            z.extractall(path=tapseg_extract)

# Locate TAPSeg tooth weights dir (contains roi/ + cnt|skl_off + sin|inst_*)
tooth_weights_dir = None
for roi_dir in tapseg_extract.rglob("roi"):
    if roi_dir.is_dir():
        parent = roi_dir.parent
        has_cnt = (parent / "cnt").is_dir() or (parent / "skl_off").is_dir()
        has_sin = any((parent / c).is_dir() for c in ("sin", "inst_v1_bd_test_zy", "inst_v1_bd_test", "inst_noise"))
        if has_cnt and has_sin:
            tooth_weights_dir = parent
            break

# Locate TAPSeg pulp nnU-Net model dir (contains plans.json + dataset.json + fold_*)
pulp_model_dir = None
pulp_fold = None
pulp_checkpoint = None
for plans in tapseg_extract.rglob("plans.json"):
    parent = plans.parent
    if (parent / "dataset.json").is_file():
        for fold_name, fold_val in (("fold_0", (0,)), ("fold_all", ("all",))):
            fdir = parent / fold_name
            if fdir.is_dir():
                for ckpt_name in ("checkpoint_best.pth", "checkpoint_final.pth"):
                    if (fdir / ckpt_name).is_file():
                        pulp_model_dir = parent
                        pulp_fold = fold_val
                        pulp_checkpoint = ckpt_name
                        break
            if pulp_model_dir:
                break
    if pulp_model_dir:
        break

# 4B. DentalSegmentator v1.0.0-alpha (ZIP ~230 MB)
ds_extract = WEIGHTS_DIR / "dentalsegmentator_extracted"
if not ds_extract.exists() or not any(ds_extract.iterdir()):
    ds_extract.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ds_zip, "r") as z:
        z.extractall(ds_extract)

ds_model_dir = None
ds_fold = None
ds_checkpoint = None
for plans in ds_extract.rglob("plans.json"):
    parent = plans.parent
    if (parent / "dataset.json").is_file():
        for fold_name, fold_val in (("fold_0", (0,)), ("fold_all", ("all",))):
            fdir = parent / fold_name
            if fdir.is_dir():
                for ckpt_name in ("checkpoint_final.pth", "checkpoint_best.pth"):
                    if (fdir / ckpt_name).is_file():
                        ds_model_dir = parent
                        ds_fold = fold_val
                        ds_checkpoint = ckpt_name
                        break
            if ds_model_dir:
                break
    if ds_model_dir:
        break

def list_weight_files(root: Path):
    if root is None or not root.exists():
        return []
    return [
        {
            "relpath": str(p.relative_to(root)),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p) if p.suffix in {".pth", ".pt", ".json"} else None,
        }
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in {".pth", ".pt", ".json"}
    ]

WEIGHTS_INVENTORY = {
    "tapseg": {
        "commit": TAPSEG_COMMIT,
        "archive_url": TAPSEG_7Z_URL,
        "archive_bytes": tapseg_7z.stat().st_size,
        "archive_sha256": sha256_file(tapseg_7z),
        "tooth_weights_dir": str(tooth_weights_dir) if tooth_weights_dir else None,
        "tooth_files": list_weight_files(tooth_weights_dir),
        "pulp_model_dir": str(pulp_model_dir) if pulp_model_dir else None,
        "pulp_fold": list(pulp_fold) if pulp_fold else None,
        "pulp_checkpoint": pulp_checkpoint,
        "pulp_dataset_json": json.loads((pulp_model_dir / "dataset.json").read_text(encoding="utf-8")) if pulp_model_dir else None,
        "pulp_files": list_weight_files(pulp_model_dir),
    },
    "dental_segmentator": {
        "commit": DENTAL_SEG_COMMIT,
        "archive_url": DENTAL_SEG_ZIP_URL,
        "archive_bytes": ds_zip.stat().st_size,
        "archive_sha256": sha256_file(ds_zip),
        "model_dir": str(ds_model_dir) if ds_model_dir else None,
        "fold": list(ds_fold) if ds_fold else None,
        "checkpoint": ds_checkpoint,
        "dataset_json": json.loads((ds_model_dir / "dataset.json").read_text(encoding="utf-8")) if ds_model_dir else None,
        "files": list_weight_files(ds_model_dir),
    },
}
(OUT_DIR / "weights_inventory.json").write_text(json.dumps(WEIGHTS_INVENTORY, indent=2), encoding="utf-8")
print("TAPSeg tooth dir:", tooth_weights_dir)
print("TAPSeg pulp dir :", pulp_model_dir, "fold:", pulp_fold, "ckpt:", pulp_checkpoint)
print("DentalSeg dir   :", ds_model_dir, "fold:", ds_fold, "ckpt:", ds_checkpoint)
assert tooth_weights_dir is not None, "Could not find TAPSeg tooth weights (roi/cnt/sin) inside TAPSeg.7z"
assert pulp_model_dir is not None, "Could not find TAPSeg pulp nnU-Net folder inside TAPSeg.7z"
assert ds_model_dir is not None, "Could not find DentalSegmentator nnU-Net folder inside Dataset111_453CT_v100.zip"
"""
        ),
        _code_cell(
            """# Cell 5: Input CT 2D DICOM Series -> 3D NIfTI (or validate 3D NIfTI)
import dicom_to_nifti

def auto_find_input() -> Path:
    if INPUT_PATH:
        return Path(INPUT_PATH)
    roots = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else [Path(".")]
    bad_tokens = ("label", "mask", "labelstr", "seg", "gt_")
    # 1. Prefer an existing 3D NIfTI image (e.g., *_0000.nii.gz)
    for root in roots:
        for p in sorted(root.rglob("*.nii*")):
            low = str(p).lower()
            if any(tok in low for tok in bad_tokens):
                continue
            return p
    # 2. Otherwise find first directory with >=8 .dcm files
    for root in roots:
        dirs = {}
        for p in sorted(root.rglob("*.dcm")):
            dirs[p.parent] = dirs.get(p.parent, 0) + 1
        for d, cnt in sorted(dirs.items(), key=lambda kv: -kv[1]):
            if cnt >= 8:
                return d
    raise FileNotFoundError(
        "No CBCT NIfTI (.nii.gz) or 2D DICOM series (>=8 .dcm) found. "
        "Upload a CBCT volume or DICOM folder via Kaggle Add Input and set INPUT_PATH."
    )

resolved_input = auto_find_input()
print("Selected raw input (NO ground-truth labels passed to models):", resolved_input)

INPUT_NIFTI = OUT_DIR / "input_canonical.nii.gz"
if SAVE_ONLY_RESULT_ZIP and resolved_input.is_file() and resolved_input.name.lower().endswith((".nii", ".nii.gz")):
    INPUT_GEOMETRY = dicom_to_nifti.validate_nifti_volume(
        resolved_input, INPUT_NIFTI, canonicalize=True, preserve_canonical_storage=True,
    )
else:
    INPUT_GEOMETRY = dicom_to_nifti.convert_input_to_3d_nifti(
        resolved_input,
        INPUT_NIFTI,
        series_uid=SERIES_UID,
        backend="auto",
        canonicalize=True,
    )
(OUT_DIR / "input_geometry.json").write_text(json.dumps(INPUT_GEOMETRY, ensure_ascii=False, indent=2), encoding="utf-8")
print("Input kind:", INPUT_GEOMETRY["input_kind"])
print("Canonical shape:", INPUT_GEOMETRY["canonical"]["shape"], "spacing_mm:", INPUT_GEOMETRY["canonical"]["spacing_mm"], "axes:", INPUT_GEOMETRY["canonical"]["axcodes"])
if INPUT_GEOMETRY["warnings"]:
    print("Warnings:", INPUT_GEOMETRY["warnings"])
"""
        ),
        _code_cell(
            """# Cell 6: Run TAPSeg Pretrained Inference (Individual Teeth + Pulp)
import contextlib
import io
import nibabel as nib
import numpy as np
import anatomy_geometry

TEETH_MASK_PATH = OUT_DIR / "teeth_mask.nii.gz"
PULP_RAW_MASK_PATH = OUT_DIR / "pulp_raw_mask.nii.gz"
PULP_MASK_PATH = OUT_DIR / "pulp_mask.nii.gz"

RUNTIME_METRICS = {}

def run_nnunet_single(model_dir: Path, input_nii: Path, output_nii: Path, folds, checkpoint_name: str):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    os.environ.setdefault("nnUNet_n_proc_DA", "4")
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=not FAST_PREVIEW,
        perform_everything_on_device=(dev.type == "cuda"),
        device=dev,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(
        model_training_output_dir=str(model_dir),
        use_folds=tuple(folds),
        checkpoint_name=str(checkpoint_name),
    )
    file_ending = predictor.dataset_json.get("file_ending", ".nii.gz")
    out_str = str(output_nii)
    assert out_str.endswith(file_ending), f"Output {out_str} must end with {file_ending}"
    out_trunc = [out_str[:-len(file_ending)]]
    predictor.predict_from_files(
        list_of_lists_or_source_folder=[[str(input_nii)]],
        output_folder_or_list_of_truncated_output_files=out_trunc,
        save_probabilities=False,
        overwrite=True,
        num_processes_preprocessing=1,
        num_processes_segmentation_export=1,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0,
    )

# 6A. TAPSeg individual teeth (VNet ROI -> Centroid -> SingleTooth + relabel_smooth)
# Pass an LPS-oriented copy to TAPSeg so sitk.GetDirection() is exact identity (1,0,0,0,1,0,0,0,1),
# enabling TAPSeg's full mirror-DSC Left/Right symmetry refiner in relabel_smooth.py; then align back to RAS.
tapseg_relabel_fallback = False
if RUN_TAPSEG_TEETH:
    import SimpleITK as sitk
    tapseg_pkg_root = str((TAPSEG_CODE_DIR / "TAPSeg").resolve())
    if tapseg_pkg_root not in sys.path:
        sys.path.insert(0, tapseg_pkg_root)
    from medic import tooth_backend_simzhang as tapseg_backend

    tapseg_in_lps = OUT_DIR / "_tmp_input_lps.nii.gz"
    tapseg_out_lps = OUT_DIR / "_tmp_teeth_lps.nii.gz"
    sitk.WriteImage(sitk.DICOMOrient(sitk.ReadImage(str(INPUT_NIFTI)), "LPS"), str(tapseg_in_lps))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tapseg_backend.exec_math_one(
            "",
            input_file=str(tapseg_in_lps),
            output_file=str(tapseg_out_lps),
            model_dir=str(tooth_weights_dir),
        )
    logs = buf.getvalue()
    print(logs)
    tapseg_relabel_fallback = "using raw segmentation instead" in logs

    # Align TAPSeg LPS output back onto canonical RAS reference grid (nearest-neighbor, zero distortion)
    ref_img_ras = nib.as_closest_canonical(nib.load(str(INPUT_NIFTI)))
    teeth_ras_arr, teeth_reorient_info = anatomy_geometry.align_mask_to_reference(
        nib.load(str(tapseg_out_lps)), ref_img_ras
    )
    teeth_ras_img = nib.Nifti1Image(teeth_ras_arr.astype(np.uint16), ref_img_ras.affine)
    teeth_ras_img.set_sform(ref_img_ras.affine, code=1)
    teeth_ras_img.set_qform(ref_img_ras.affine, code=1)
    nib.save(teeth_ras_img, str(TEETH_MASK_PATH))
    for tmp_p in (tapseg_in_lps, tapseg_out_lps):
        if tmp_p.exists():
            tmp_p.unlink()

    RUNTIME_METRICS["tapseg_teeth"] = {
        "seconds": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "relabel_fallback_triggered": tapseg_relabel_fallback,
        "lps_direction_identity_used": True,
        "ras_realign": teeth_reorient_info,
    }
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# 6B. TAPSeg pulp (nnU-Net v2 semantic pulp -> assigned to tooth_id + 100)
pulp_assign_info = {}
if RUN_TAPSEG_PULP:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    run_nnunet_single(pulp_model_dir, INPUT_NIFTI, PULP_RAW_MASK_PATH, pulp_fold, pulp_checkpoint)

    ref_img = nib.as_closest_canonical(nib.load(str(INPUT_NIFTI)))
    teeth_arr, _ = anatomy_geometry.align_mask_to_reference(nib.load(str(TEETH_MASK_PATH)), ref_img)
    pulp_raw_arr, _ = anatomy_geometry.align_mask_to_reference(nib.load(str(PULP_RAW_MASK_PATH)), ref_img)
    pulp_assigned, pulp_assign_info = anatomy_geometry.assign_pulp_to_teeth(
        teeth_arr, pulp_raw_arr != 0, min_overlap_ratio=0.01, tooth_id_offset=100
    )
    out_pulp = nib.Nifti1Image(pulp_assigned.astype(np.uint16), ref_img.affine)
    out_pulp.set_sform(ref_img.affine, code=1)
    out_pulp.set_qform(ref_img.affine, code=1)
    nib.save(out_pulp, str(PULP_MASK_PATH))

    RUNTIME_METRICS["tapseg_pulp"] = {
        "seconds": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "assignment": pulp_assign_info,
    }
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("TAPSeg metrics:", json.dumps(RUNTIME_METRICS, indent=2))
"""
        ),
        _code_cell(
            """# Cell 7: Run DentalSegmentator Pretrained Inference (Maxilla, Mandible, Mandibular Canal)
JAW_CANAL_MASK_PATH = OUT_DIR / "jaw_canal_mask.nii.gz"

if RUN_DENTAL_SEGMENTATOR:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    run_nnunet_single(ds_model_dir, INPUT_NIFTI, JAW_CANAL_MASK_PATH, ds_fold, ds_checkpoint)
    RUNTIME_METRICS["dental_segmentator"] = {
        "seconds": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
    }
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("All model runtime metrics:", json.dumps(RUNTIME_METRICS, indent=2))
"""
        ),
        _code_cell(
            """# Cell 8: Cross-Model 3D Refinement (TAPSeg + DentalSegmentator), Geometry QA & Inline Visual Check
from IPython.display import display, Image as IPyImage
import refine_ai_masks

REFINEMENT_REPORT = {"refinement_applied": False}
if RUN_TAPSEG_TEETH and RUN_DENTAL_SEGMENTATOR:
    REFINED_TEETH_PATH = OUT_DIR / "teeth_mask_refined.nii.gz"
    REFINED_PULP_PATH = OUT_DIR / "pulp_mask_refined.nii.gz"
    REFINEMENT_REPORT = refine_ai_masks.refine_three_masks(
        volume_path=INPUT_NIFTI,
        teeth_mask_path=TEETH_MASK_PATH,
        pulp_mask_path=PULP_MASK_PATH,
        jaw_canal_mask_path=JAW_CANAL_MASK_PATH,
        out_teeth_path=REFINED_TEETH_PATH,
        out_pulp_path=REFINED_PULP_PATH,
    )
    (OUT_DIR / "refinement_report.json").write_text(json.dumps(REFINEMENT_REPORT, ensure_ascii=False, indent=2), encoding="utf-8")
    # Preserve raw masks as *_raw.nii.gz and promote refined masks as primary teeth_mask.nii.gz / pulp_mask.nii.gz
    shutil.copy2(TEETH_MASK_PATH, OUT_DIR / "teeth_mask_raw.nii.gz")
    shutil.copy2(PULP_MASK_PATH, OUT_DIR / "pulp_mask_raw.nii.gz")
    shutil.move(str(REFINED_TEETH_PATH), str(TEETH_MASK_PATH))
    shutil.move(str(REFINED_PULP_PATH), str(PULP_MASK_PATH))
    print("Cross-model refinement:", json.dumps({
        "dropped_artifacts": REFINEMENT_REPORT["dropped_artifacts"],
        "split_opposing_teeth": REFINEMENT_REPORT["split_opposing_teeth"],
        "affected_quadrants_resequenced": REFINEMENT_REPORT["affected_quadrants_resequenced"],
    }, indent=2))

QA_PNG_PATH = OUT_DIR / "qa_mpr_overlay.png"
QA_REPORT = anatomy_geometry.verify_three_masks(
    volume_path=INPUT_NIFTI,
    teeth_mask_path=TEETH_MASK_PATH,
    pulp_mask_path=PULP_MASK_PATH,
    jaw_canal_mask_path=JAW_CANAL_MASK_PATH,
    qa_png_path=QA_PNG_PATH,
)
(OUT_DIR / "qa_report.json").write_text(json.dumps(QA_REPORT, ensure_ascii=False, indent=2), encoding="utf-8")

print("Tooth count:", QA_REPORT["teeth"]["tooth_count"], "| Mode:", QA_REPORT["teeth"]["mode"])
print("Note:", QA_REPORT["teeth"]["note"])
print("Pulp inside teeth ratio:", QA_REPORT["pulp"]["inside_teeth_ratio"])
print("Jaw & Canal summary:", json.dumps(QA_REPORT["jaw_canal"], indent=2))
display(IPyImage(filename=str(QA_PNG_PATH)))
"""
        ),
        _code_cell(
            """# Cell 9: Build Viewer-Ready 3D Bundle (anatomy.glb + meta.json) & Export Result ZIP
import build_ai_viewer_bundle

PROVENANCE = {
    "case_id": CASE_ID,
    "pipeline": "CT_2D_or_3D_to_3D_Pretrained_Inference",
    "ai_inference": True,
    "trained_new_model": False,
    "inference_profile": "fast_preview" if FAST_PREVIEW else "standard",
    "expert_ground_truth_used_as_input": False,
    "clinical_use": False,
    "environment": ENV_INFO,
    "weights": {
        "tapseg_commit": TAPSEG_COMMIT,
        "tapseg_archive_sha256": WEIGHTS_INVENTORY["tapseg"]["archive_sha256"],
        "tapseg_pulp_fold": WEIGHTS_INVENTORY["tapseg"]["pulp_fold"],
        "tapseg_pulp_checkpoint": WEIGHTS_INVENTORY["tapseg"]["pulp_checkpoint"],
        "dental_segmentator_commit": DENTAL_SEG_COMMIT,
        "dental_segmentator_archive_sha256": WEIGHTS_INVENTORY["dental_segmentator"]["archive_sha256"],
        "dental_segmentator_fold": WEIGHTS_INVENTORY["dental_segmentator"]["fold"],
        "dental_segmentator_checkpoint": WEIGHTS_INVENTORY["dental_segmentator"]["checkpoint"],
    },
    "runtime_metrics": RUNTIME_METRICS,
    "qa_summary": {
        "tooth_count": QA_REPORT["teeth"]["tooth_count"],
        "tooth_labeling_mode": QA_REPORT["teeth"]["mode"],
        "pulp_inside_teeth_ratio": QA_REPORT["pulp"]["inside_teeth_ratio"],
        "jaw_canal_classes": list(QA_REPORT["jaw_canal"].keys()),
    },
}
(OUT_DIR / "provenance.json").write_text(json.dumps(PROVENANCE, ensure_ascii=False, indent=2), encoding="utf-8")

VIEWER_DIR = OUT_DIR / "viewer_bundle" / CASE_ID
bundle_started = time.monotonic()
if BUILD_VIEWER_GLB:
    meta = build_ai_viewer_bundle.build_ai_viewer_bundle(
        case_id=CASE_ID,
        volume_path=INPUT_NIFTI,
        teeth_mask_path=TEETH_MASK_PATH,
        pulp_mask_path=PULP_MASK_PATH,
        jaw_canal_mask_path=JAW_CANAL_MASK_PATH,
        output_dir=VIEWER_DIR,
        provenance=PROVENANCE,
        include_illustrative_gingiva=not FAST_PREVIEW,
    )
    RUNTIME_METRICS["viewer_build"] = {"seconds": round(time.monotonic() - bundle_started, 2)}
    (OUT_DIR / "provenance.json").write_text(json.dumps(PROVENANCE, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Viewer build seconds: {RUNTIME_METRICS['viewer_build']['seconds']:.2f}", flush=True)
    print(f"Built viewer bundle: {VIEWER_DIR} | structures={len(meta['structures'])} | glb_MB={(VIEWER_DIR / 'anatomy.glb').stat().st_size / 1e6:.2f}")

EXPORT_ZIP = (Path("/kaggle/working") if Path("/kaggle/working").exists() else WORK) / f"ai_cbct_result_{CASE_ID}.zip"
zip_started = time.monotonic()
with zipfile.ZipFile(EXPORT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file():
            compression = zipfile.ZIP_STORED if p.suffix.lower() == ".gz" else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=str(p.relative_to(OUT_DIR)), compress_type=compression)

print(f"ZIP export seconds: {time.monotonic() - zip_started:.2f}", flush=True)
print(f"DONE! Download result bundle from Kaggle Output: {EXPORT_ZIP} ({EXPORT_ZIP.stat().st_size / 1e6:.2f} MB)")
"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    nb_path = HERE / "Kaggle_CBCT_3D_Pretrained_Inference.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")

    # Package portable starter kit ZIP (lightweight code + notebook only, zero heavy weights/data)
    kit_zip = HERE / "CBCT_3D_Kaggle_Inference_Kit.zip"
    kit_files = [
        "Kaggle_CBCT_3D_Pretrained_Inference.ipynb",
        "dicom_to_nifti.py",
        "anatomy_geometry.py",
        "refine_ai_masks.py",
        "build_ai_viewer_bundle.py",
        "import_kaggle_result.py",
        "evaluate_ai_vs_reference.py",
        "toothseg_kaggle_fallback.py",
        "tooth_roi_extractor.py",
        "README.md",
    ]
    with zipfile.ZipFile(kit_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in kit_files:
            fp = HERE / fname
            if fp.is_file():
                zf.write(fp, arcname=fname)

    print(f"Wrote {nb_path} ({nb_path.stat().st_size} bytes)")
    print(f"Wrote {kit_zip} ({kit_zip.stat().st_size} bytes)")
    return nb_path


if __name__ == "__main__":
    build_notebook()
