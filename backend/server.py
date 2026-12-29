"""Local FastAPI backend core for AI Dental Platform (SC-05).

Serves:
1. REST API (/api/*):
   - GET  /api/health
   - GET  /api/modules                  (5 clinical pathology modules + CT 2D->3D intake policy)
   - GET  /api/cases
   - GET  /api/cases/{case_id}
   - GET  /api/cases/{case_id}/reviews
   - POST /api/cases/{case_id}/reviews
   - POST /api/pipeline/upload-ct       (multi-file 2D DICOM slices or 3D NIfTI -> RAS 3D + immediate preview viewer bundle)
   - POST /api/pipeline/upload-zip      (upload Kaggle ai_cbct_result_*.zip -> validate & stage to viewer)
   - POST /api/pipeline/convert-dicom   (convert local folder/NIfTI -> canonical 3D RAS)
   - POST /api/pipeline/import-zip      (validate & unpack local Kaggle ai_cbct_result_*.zip)
   - POST /api/pipeline/refine-and-build(cross-model mask refinement + 3D GLB viewer bundle rebuild)
   - POST /api/pipeline/extract-rois    (Stage 1 -> Stage 2 per-tooth 3D ROI cropper)
   - GET  /api/jobs
   - POST /api/inference/analyze        (unified 5-module pathology inference contract; returns 501 until trained)
2. Static viewer & assets (/) with no-cache headers for HTML/JS/CSS/JSON.
"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = PROJECT_ROOT / "pipeline"
REAL_CBCT_DIR = PROJECT_ROOT / "assets" / "real-cbct"
CASES_JSON_PATH = REAL_CBCT_DIR / "cases.json"

for p in (str(Path(__file__).resolve().parent), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from public_files import public_path


class PublicStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        path = 'index.html' if path in ('', '.', '/') else path
        if public_path(path) is None:
            raise HTTPException(status_code=404, detail="Not found")
        return await super().get_response(path or 'index.html', scope)

from db import DEFAULT_DB_PATH, DentalLocalDB
from gpu_worker import _gpu_slot, get_gpu_status, save_kaggle_credentials, start_full_3d_job, watch_saved_kaggle_result, resume_saved_result_watchers
from pathology_modules import CT_INTAKE_POLICY, PATHOLOGY_MODULES, get_module


class KaggleConfigRequest(BaseModel):
    username: str
    key: str


class TriggerFull3DRequest(BaseModel):
    case_id: str
    interactive: bool = True
    fast: bool = False


class ReviewSaveRequest(BaseModel):
    module: str = Field(default="real_cbct", max_length=64)
    payload: Dict[str, Any]


class ImportZipRequest(BaseModel):
    zip_path: str
    stage_to_viewer: bool = False


class ConvertDicomRequest(BaseModel):
    case_id: str
    input_path: str
    series_uid: Optional[str] = None
    output_dir: Optional[str] = None


class RefineAndBuildRequest(BaseModel):
    case_id: str
    result_dir: Optional[str] = None
    stage_to_viewer: bool = False


class ExtractRoisRequest(BaseModel):
    case_id: str
    patient_id: str
    result_dir: Optional[str] = None
    margin_mm: float = 3.0


class CaseChange(BaseModel):
    action: str
    title: str = ""
    confirm_id: str = ""


class InferenceAnalyzeRequest(BaseModel):
    case_id: str
    module: str = Field(default="caries", description="Target pathology module (caries|apical|boneloss|resorption|fracture)")
    tooth_id: Optional[int] = None
    scope: str = Field(default="tooth", description="'tooth' or 'full_arch'")


def _safe_case_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", raw.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError("Mã ca bệnh (case_id) không hợp lệ.")
    return cleaned[:64]


def _register_case_in_catalog(entry: Dict[str, Any]) -> None:
    if CASES_JSON_PATH.is_file():
        doc = json.loads(CASES_JSON_PATH.read_text(encoding="utf-8"))
    else:
        doc = {"source": "AI Dental Platform Local Catalog", "cases": []}
    existing = [c for c in doc.get("cases", []) if c.get("id") != entry["id"]]
    doc["cases"] = [entry] + existing
    CASES_JSON_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_immediate_ct_preview_bundle(
    case_id: str,
    nifti_path: Path,
    report: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """Build an immediate viewer-ready 3D preview (bone/teeth intensity surface + 3-plane MPR)
    directly from an uploaded 2D DICOM series or 3D NIfTI — NO AI fabrication, explicitly flagged preview_only."""
    import trimesh
    from scipy import ndimage as ndi
    from skimage.measure import marching_cubes

    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    im = nib.as_closest_canonical(nib.load(str(nifti_path)))
    data = np.asarray(im.dataobj, dtype=np.float32)
    affine = np.asarray(im.affine, dtype=np.float64)
    spacing = [float(x) for x in im.header.get_zooms()[:3]]

    # Center render frame at volume midpoint, RAS -> Three.js Y-up (-X, +Z, -Y)
    center_ijk = np.array([(s - 1) * 0.5 for s in data.shape], dtype=np.float64)
    center_ras = (affine @ np.append(center_ijk, 1.0))[:3]
    ras_to_render = np.array(
        [[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    shift = np.eye(4, dtype=np.float64)
    shift[:3, 3] = -center_ras
    M = ras_to_render @ shift @ affine

    # Downsample for fast local 3D surface preview (<= 160 max axis) + MPR preview (<= 256 max axis)
    step = max(1, int(np.ceil(max(data.shape) / 256)))
    preview_vol = data[::step, ::step, ::step]
    vol_i16 = np.clip(np.rint(preview_vol), -32768, 32767).astype("<i2")
    lab_u8 = np.zeros(vol_i16.shape, dtype="uint8")
    shape_preview = [int(x) for x in vol_i16.shape]
    for fname, arr in (("volume.i16.gz", vol_i16), ("labels.u8.gz", lab_u8)):
        with gzip.open(output_dir / fname, "wb", compresslevel=6) as f:
            f.write(arr.tobytes(order="C"))

    T = M @ np.diag([step, step, step, 1.0])
    T_inv = np.linalg.inv(T)

    # Extract high-density hard-tissue surface (teeth/cortical bone threshold) for immediate 3D inspection
    m_step = max(1, int(np.ceil(max(data.shape) / 140)))
    sub = data[::m_step, ::m_step, ::m_step]
    sub_smooth = ndi.gaussian_filter(sub, sigma=0.8)
    hi = float(np.percentile(sub_smooth, 99.5))
    lo = float(np.percentile(sub_smooth, 50.0))
    # Prefer standard CT bone/enamel HU threshold if volume is in HU range, else adaptive high-density percentile
    thresh = 650.0 if (lo < 200.0 and hi > 900.0) else (lo + 0.55 * (hi - lo))
    scene = trimesh.Scene()
    structures: List[Dict[str, Any]] = []
    if float(sub_smooth.max()) > thresh > float(sub_smooth.min()):
        verts, faces, _, _ = marching_cubes(sub_smooth, level=thresh)
        if len(faces) > 0:
            ijk = verts * m_step
            hom = np.hstack([ijk, np.ones((len(ijk), 1), dtype=np.float64)])
            r_verts = (hom @ M.T)[:, :3]
            mesh = trimesh.Trimesh(vertices=r_verts, faces=faces, process=True)
            if len(mesh.faces) > 45000:
                try:
                    mesh = mesh.simplify_quadric_decimation(face_count=45000)
                except Exception:
                    pass
            mesh.fix_normals()
            scene.add_geometry(mesh, geom_name="jaw_1", node_name="jaw_1")
            structures.append(
                {
                    "label": 1,
                    "name": "CBCT Hard-Tissue Preview (Chưa tách từng răng bằng AI)",
                    "kind": "jaw",
                    "mesh_name": "jaw_1",
                    "voxels": int(np.count_nonzero(sub_smooth >= thresh)),
                    "vertices": int(len(mesh.vertices)),
                    "faces": int(len(mesh.faces)),
                    "bounds_render_mm": [mesh.vertices.min(axis=0).tolist(), mesh.vertices.max(axis=0).tolist()],
                }
            )
    if not structures:
        # Ensure valid GLB even for low-contrast synthetic test volumes
        box = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
        scene.add_geometry(box, geom_name="jaw_1", node_name="jaw_1")
        structures.append(
            {
                "label": 1,
                "name": "CBCT Bounding Preview (Chưa tách từng răng bằng AI)",
                "kind": "jaw",
                "mesh_name": "jaw_1",
                "voxels": 0,
                "vertices": int(len(box.vertices)),
                "faces": int(len(box.faces)),
                "bounds_render_mm": [box.vertices.min(axis=0).tolist(), box.vertices.max(axis=0).tolist()],
            }
        )

    scene.export(str(output_dir / "anatomy.glb"), include_normals=True)
    meta: Dict[str, Any] = {
        "case_id": case_id,
        "source": "Uploaded CBCT 2D->3D (Dựng preview ngưỡng mô cứng · Chưa chạy AI tách từng răng)",
        "label_source": "Chưa chạy AI tách răng (upload CT gốc -> sẵn sàng đẩy GPU chạy TAPSeg + DentalSegmentator)",
        "ai_inference": False,
        "preview_only": True,
        "expert_ground_truth": False,
        "pathology_ground_truth": False,
        "clinical_use": False,
        "fdi_verified": False,
        "intake_report": {
            "input_kind": report.get("input_kind"),
            "dicom_series": report.get("dicom_series"),
            "warnings": report.get("warnings", []),
            "canonical_nifti": str(nifti_path),
        },
        "original_shape": report.get("original", {}).get("shape", [int(x) for x in data.shape]),
        "canonical_shape": [int(x) for x in data.shape],
        "canonical_axes": ["R", "A", "S"],
        "canonical_affine": affine.tolist(),
        "voxel_to_render": M.tolist(),
        "preview_voxel_to_render": T.tolist(),
        "render_to_preview_voxel": T_inv.tolist(),
        "shape": shape_preview,
        "preview_step": int(step),
        "spacing_mm": spacing,
        "preview_spacing_mm": [s * step for s in spacing],
        "volume_dtype": "int16-le",
        "label_dtype": "uint8",
        "center": [int(s // 2) for s in shape_preview],
        "intensity_range": [float(data.min()), float(data.max())],
        "teeth": [],
        "tooth_count": 0,
        "tooth_center_render": [0.0, 0.0, 0.0],
        "structures": structures,
        "build_seconds": round(time.time() - started, 2),
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def create_app(db_path: Path = DEFAULT_DB_PATH) -> FastAPI:
    db = DentalLocalDB(db_path=db_path)

    @asynccontextmanager
    async def lifespan(app):
        resume_saved_result_watchers(db)
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="AI Dental Platform · SC-05 Local Backend Core",
        version="0.3.0",
        description="Unified FastAPI + SQLite backend for CT 2D->3D intake, 3D viewer, 5-module clinical review, and Stage 2 training prep.",
    )

    @app.middleware("http")
    async def no_stale_cache(request: Request, call_next):
        response = await call_next(request)
        low = request.url.path.lower()
        if low.endswith((".html", ".js", ".css", ".json")) or low == "/":
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "backend": "fastapi",
            "version": "0.3.0",
            "db_path": str(db.db_path),
            "clinical_use": False,
            "stage1_ct_to_3d_ready": True,
            "stage2_caries_model_loaded": False,
            "pathology_modules_total": len(PATHOLOGY_MODULES),
            "pathology_modules_trained": sum(1 for m in PATHOLOGY_MODULES if m["model_loaded"]),
            "gpu_worker": get_gpu_status(),
            "cases_json_exists": CASES_JSON_PATH.is_file(),
        }

    @app.get("/api/gpu/status")
    def gpu_status() -> Dict[str, Any]:
        return get_gpu_status()

    @app.post("/api/gpu/configure-kaggle")
    def configure_kaggle_gpu(req: KaggleConfigRequest) -> Dict[str, Any]:
        try:
            saved = save_kaggle_credentials(req.username, req.key)
            return {"ok": True, **saved, "gpu_status": get_gpu_status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/gpu/configure-kaggle-file")
    async def configure_kaggle_file(file: UploadFile = File(...)) -> Dict[str, Any]:
        try:
            raw = json.loads((await file.read()).decode("utf-8"))
            u = str(raw.get("username", "")).strip()
            k = str(raw.get("key") or raw.get("api_token") or "").strip()
            saved = save_kaggle_credentials(u, k)
            return {"ok": True, **saved, "gpu_status": get_gpu_status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"File kaggle.json không hợp lệ: {exc}") from exc

    @app.get("/api/modules")
    def list_modules() -> Dict[str, Any]:
        return {
            "ct_intake_policy": CT_INTAKE_POLICY,
            "modules": PATHOLOGY_MODULES,
        }

    @app.get("/api/cases")
    def list_cases(include_deleted: bool = False) -> Dict[str, Any]:
        if not CASES_JSON_PATH.is_file():
            raise HTTPException(status_code=404, detail="assets/real-cbct/cases.json not found")
        doc = json.loads(CASES_JSON_PATH.read_text(encoding="utf-8"))
        rev_counts = db.review_counts_by_case(module="real_cbct")
        settings=db.case_settings()
        enriched = []
        for c in doc.get("cases", []):
            cid = c.get("id")
            item = dict(c)
            setting=settings.get(cid,{})
            if setting.get('deleted_at') and not include_deleted:
                continue
            item['deleted_at']=setting.get('deleted_at')
            item['title']=setting.get('display_name') or item.get('title') or cid
            item["server_reviews"] = rev_counts.get(cid, {"versions": 0, "latest_version": 0, "last_saved_at": None})
            enriched.append(item)
        return {
            "count": len(enriched),
            "cases": enriched,
            "source": doc.get("source"),
        }

    @app.post("/api/cases/{case_id}/manage")
    def manage_case(case_id: str, req: CaseChange):
        if req.action not in ('rename','delete','restore'):
            raise HTTPException(400,'Thao tác không hợp lệ.')
        if req.action=='delete' and req.confirm_id!=case_id:
            raise HTTPException(400,'Chưa xác nhận đúng mã ca.')
        title=' '.join(req.title.split())
        if req.action=='rename' and (not title or len(title)>80 or any(ch in title for ch in '<>')):
            raise HTTPException(400,'Tên cần từ 1 đến 80 ký tự và không chứa dấu < >.')
        with _gpu_slot():
            items=list_cases(include_deleted=True)['cases']
            item=next((c for c in items if c['id']==case_id),None)
            if not item:
                raise HTTPException(404,'Không tìm thấy ca.')
            if bool(item['deleted_at']) != (req.action=='restore'):
                raise HTTPException(409,'Trạng thái ca đã thay đổi. Vui lòng làm mới.')
            try:
                db.change_case(case_id,req.action,title)
            except ValueError as exc:
                raise HTTPException(409,str(exc)) from exc
        return {'ok':True,'case_id':case_id}

    @app.get("/api/cases/{case_id}")
    def get_case_detail(case_id: str) -> Dict[str, Any]:
        if not case_id.strip() or "/" in case_id or "\\" in case_id:
            raise HTTPException(status_code=400, detail="Invalid case_id")
        if not CASES_JSON_PATH.is_file():
            raise HTTPException(status_code=404, detail="assets/real-cbct/cases.json not found")
        doc = json.loads(CASES_JSON_PATH.read_text(encoding="utf-8"))
        match = next((c for c in doc.get("cases", []) if c.get("id") == case_id), None)
        if not match:
            raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")
        meta_path = REAL_CBCT_DIR / case_id / "meta.json"
        meta_summary: Optional[Dict[str, Any]] = None
        if meta_path.is_file():
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_summary = {
                "ai_inference": bool(m.get("ai_inference", False)),
                "preview_only": bool(m.get("preview_only", False)),
                "expert_ground_truth": bool(m.get("expert_ground_truth", False)),
                "clinical_use": bool(m.get("clinical_use", False)),
                "fdi_verified": bool(m.get("fdi_verified", False)),
                "tooth_count": m.get("tooth_count"),
                "structure_count": len(m.get("structures", [])),
                "spacing_mm": m.get("spacing_mm"),
                "canonical_shape": m.get("canonical_shape"),
                "label_source": m.get("label_source"),
            }
        reviews = db.list_reviews(case_id=case_id, module="real_cbct", limit=1)
        return {
            "case": match,
            "meta": meta_summary,
            "latest_review": reviews[0] if reviews else None,
        }

    @app.get("/api/cases/{case_id}/reviews")
    def get_case_reviews(
        case_id: str,
        module: str = Query(default="real_cbct", max_length=64),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> Dict[str, Any]:
        items = db.list_reviews(case_id=case_id, module=module, limit=limit)
        return {
            "case_id": case_id,
            "module": module,
            "count": len(items),
            "latest": items[0] if items else None,
            "history": items,
        }

    @app.post("/api/cases/{case_id}/reviews")
    def save_case_review(case_id: str, req: ReviewSaveRequest) -> Dict[str, Any]:
        if not case_id.strip() or "/" in case_id or "\\" in case_id:
            raise HTTPException(status_code=400, detail="Invalid case_id")
        if req.payload.get('case_id') != case_id:
            raise HTTPException(status_code=400, detail='Review case ID mismatch')
        if req.payload.get('review_complete') and (
            req.payload.get('has_unresolved') or any(
                a.get('status') == 'pending_review' for a in req.payload.get('annotations', [])
                if isinstance(a, dict))):
            raise HTTPException(status_code=409, detail='Resolve pending annotations before finalizing')
        saved = db.save_review(case_id=case_id, payload=req.payload, module=req.module)
        return {"ok": True, **saved}

    @app.post("/api/pipeline/upload-ct")
    def upload_ct_and_build_preview(
        case_id: str = Form(...),
        files: List[UploadFile] = File(...),
        series_uid: Optional[str] = Form(default=None),
        stage_to_viewer: bool = Form(default=True),
        run_full_ai: bool = Form(default=True),
        interactive: bool = Form(default=True),
        fast: bool = Form(default=False),
    ) -> Dict[str, Any]:
        """Upload multi-slice 2D CT/CBCT DICOM files (unlimited count, >=8 slices required)
        OR a single 3D NIfTI (.nii/.nii.gz), validate geometry, convert to canonical RAS 3D,
        and immediately build a 3D preview + 3-plane MPR viewer bundle."""
        import dicom_to_nifti

        try:
            safe_id = _safe_case_id(case_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not files:
            raise HTTPException(status_code=400, detail="Chưa chọn file ảnh CT nào.")

        job_id = db.reserve_intake_job(safe_id)
        if job_id is None:
            raise HTTPException(status_code=409, detail='Ca đang xử lý hoặc nằm trong thùng rác. Kiểm tra danh sách hoặc dùng mã khác.')

        intake_dir = PIPELINE_DIR / "intake" / safe_id
        raw_dir = intake_dir / "raw_upload"
        saved_paths: List[Path] = []
        try:
            # FastAPI runs this synchronous route in a worker thread, keeping status requests responsive.
            def progress(stage, message):
                db.update_job_progress(job_id, summary={'stage':stage,'message':message})
            progress('received','Đã nhận CT · Đang lưu tệp trên máy')
            if raw_dir.exists():
                shutil.rmtree(raw_dir)
            raw_dir.mkdir(parents=True, exist_ok=True)
            for idx, uf in enumerate(files):
                orig = Path(uf.filename or f"slice_{idx:04d}.dcm").name
                low = orig.lower()
                if any(low.endswith(ext) for ext in dicom_to_nifti.IMAGE_2D_EXTS):
                    raise ValueError(
                        f"Từ chối ảnh 2D thường ({orig}). Không thể dựng giải phẫu 3D thật từ ảnh JPG/PNG/X-quang đơn; "
                        f"cần chuỗi ít nhất {CT_INTAKE_POLICY['min_slices_technical']} lát cắt DICOM (.dcm) hoặc file 3D NIfTI (.nii.gz)."
                    )
                dest = raw_dir / f"{idx:05d}_{orig}"
                with dest.open('wb') as output:
                    shutil.copyfileobj(uf.file, output, length=1024*1024)
                saved_paths.append(dest)

            nifti_files = [p for p in saved_paths if p.name.lower().endswith((".nii", ".nii.gz"))]
            if len(nifti_files) == 1 and len(saved_paths) == 1:
                convert_target = nifti_files[0]
            elif len(nifti_files) > 0:
                raise ValueError("Chỉ tải 1 file NIfTI (.nii/.nii.gz) mỗi lần hoặc chỉ tải chuỗi lát DICOM (.dcm).")
            else:
                # Multi-slice 2D DICOM (or single Enhanced Multi-frame DICOM)
                if len(saved_paths) > 1 and len(saved_paths) < CT_INTAKE_POLICY["min_slices_technical"]:
                    raise ValueError(
                        f"Mới nhận {len(saved_paths)} file lát cắt 2D. "
                        f"Cần tối thiểu {CT_INTAKE_POLICY['min_slices_technical']} lát cắt DICOM liên tiếp "
                        f"(khuyến nghị >= {CT_INTAKE_POLICY['recommended_slices_clinical']} lát để dựng 3D nét)."
                    )
                convert_target = raw_dir

            out_nifti = intake_dir / "input_canonical.nii.gz"
            progress('converting','Đang kiểm tra và ghép các lát CT')
            report = dicom_to_nifti.convert_input_to_3d_nifti(
                convert_target,
                out_nifti,
                series_uid=series_uid or None,
                canonicalize=True,
            )
            slice_count = int(report.get("canonical", {}).get("shape", [0, 0, 0])[2])
            if slice_count < CT_INTAKE_POLICY["recommended_slices_clinical"]:
                report.setdefault("warnings", []).append(
                    f"Số lát cắt ({slice_count}) thấp hơn mức khuyến nghị lâm sàng ({CT_INTAKE_POLICY['recommended_slices_clinical']}+ lát); "
                    "vẫn dựng được 3D nhưng độ nét sẽ giảm."
                )
            (intake_dir / "input_geometry.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            viewer_staged = False
            viewer_meta = None
            if stage_to_viewer:
                viewer_dir = REAL_CBCT_DIR / safe_id
                progress('preview',f'Đã ghép {slice_count} lát · Đang dựng bản xem trước 3D')
                viewer_meta = _build_immediate_ct_preview_bundle(safe_id, out_nifti, report, viewer_dir)
                with _gpu_slot():
                    _register_case_in_catalog(
                        {
                            "id": safe_id,
                            "title": f"{safe_id} · CT mới (Preview 3D)",
                            "set": f"Upload 2D->3D ({len(saved_paths)} file · {slice_count} lát) · chờ GPU tách từng răng",
                            "path": f"assets/real-cbct/{safe_id}",
                            "teeth": 0,
                            "preview_only": True,
                        }
                    )
                viewer_staged = True

            if run_full_ai:
                progress('preparing','Đã dựng bản xem trước · Đang chuẩn bị gửi GPU')
            ai_job = start_full_3d_job(db, safe_id, out_nifti, interactive=interactive, fast=fast) if run_full_ai else {"started": False, "job_id": None, "gpu_status": get_gpu_status()}

            summary = {
                "case_id": safe_id,
                "uploaded_files": len(saved_paths),
                "input_kind": report.get("input_kind"),
                "canonical_shape": report.get("canonical", {}).get("shape"),
                "spacing_mm": report.get("canonical", {}).get("spacing_mm"),
                "warnings": report.get("warnings", []),
                "canonical_nifti": str(out_nifti),
                "viewer_staged": viewer_staged,
                "ai_job_started": bool(ai_job["started"]),
                "ai_job_id": ai_job["job_id"],
                "gpu_status": ai_job["gpu_status"],
                "next_step_gpu": (
                    "Đã dựng bản xem trước. Theo dõi yêu cầu GPU trong Tiến trình."
                    if ai_job["started"]
                    else "Đã dựng bản xem trước. Chưa gửi GPU."
                ),
                "build_seconds": viewer_meta["build_seconds"] if viewer_meta else 0,
            }
            db.finish_job(job_id, status="succeeded", summary=summary)
            return {"ok": True, "job_id": job_id, "result": summary}
        except Exception as exc:
            shutil.rmtree(intake_dir, ignore_errors=True)
            db.finish_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/pipeline/upload-zip")
    async def upload_kaggle_zip(
        file: UploadFile = File(...),
        stage_to_viewer: bool = Form(default=True),
    ) -> Dict[str, Any]:
        """Upload Kaggle ai_cbct_result_*.zip directly from browser, validate, unpack & stage to viewer."""
        import import_kaggle_result

        fname = Path(file.filename or "ai_result.zip").name
        if not fname.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="Chỉ chấp nhận gói kết quả .zip từ Kaggle GPU.")

        job_id = db.create_job("upload_kaggle_zip", case_id=Path(fname).stem)
        tmp_dir = Path(tempfile.mkdtemp(prefix="dental_zip_upload_"))
        tmp_zip = tmp_dir / fname
        try:
            tmp_zip.write_bytes(await file.read())
            summary = import_kaggle_result.validate_and_import_zip(
                tmp_zip,
                stage_to_viewer=stage_to_viewer,
            )
            db.finish_job(job_id, status="succeeded", summary=summary)
            return {"ok": True, "job_id": job_id, "result": summary}
        except Exception as exc:
            db.finish_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @app.post("/api/pipeline/convert-dicom")
    def convert_dicom_to_3d(req: ConvertDicomRequest) -> Dict[str, Any]:
        import dicom_to_nifti

        if not req.case_id.strip() or "/" in req.case_id or "\\" in req.case_id:
            raise HTTPException(status_code=400, detail="Invalid case_id")
        out_dir = Path(req.output_dir).resolve() if req.output_dir else (PIPELINE_DIR / "intake" / req.case_id)
        out_nifti = out_dir / "input_canonical.nii.gz"
        job_id = db.create_job("convert_dicom_to_3d", case_id=req.case_id)
        try:
            report = dicom_to_nifti.convert_input_to_3d_nifti(
                Path(req.input_path),
                out_nifti,
                series_uid=req.series_uid,
                canonicalize=True,
            )
            report_path = out_dir / "input_geometry.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            summary = {
                "case_id": req.case_id,
                "input_kind": report.get("input_kind"),
                "output_nifti": str(out_nifti),
                "report_path": str(report_path),
                "canonical_shape": report.get("canonical", {}).get("shape"),
                "spacing_mm": report.get("canonical", {}).get("spacing_mm"),
                "warnings": report.get("warnings", []),
            }
            db.finish_job(job_id, status="succeeded", summary=summary)
            return {"ok": True, "job_id": job_id, "result": summary}
        except Exception as exc:
            db.finish_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/pipeline/import-zip")
    def import_kaggle_zip(req: ImportZipRequest) -> Dict[str, Any]:
        import import_kaggle_result

        job_id = db.create_job("import_kaggle_zip", case_id=Path(req.zip_path).stem)
        try:
            summary = import_kaggle_result.validate_and_import_zip(
                Path(req.zip_path),
                stage_to_viewer=req.stage_to_viewer,
            )
            db.finish_job(job_id, status="succeeded", summary=summary)
            return {"ok": True, "job_id": job_id, "result": summary}
        except Exception as exc:
            db.finish_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/pipeline/refine-and-build")
    def refine_and_build_3d(req: RefineAndBuildRequest) -> Dict[str, Any]:
        import build_ai_viewer_bundle
        import refine_ai_masks

        if not req.case_id.strip() or "/" in req.case_id or "\\" in req.case_id:
            raise HTTPException(status_code=400, detail="Invalid case_id")
        base_dir = Path(req.result_dir).resolve() if req.result_dir else (PIPELINE_DIR / "results" / req.case_id)
        vol_p = base_dir / "input_canonical.nii.gz"
        teeth_p = base_dir / "teeth_mask.nii.gz"
        pulp_p = base_dir / "pulp_mask.nii.gz"
        jaw_p = base_dir / "jaw_canal_mask.nii.gz"
        for p in (vol_p, teeth_p, pulp_p, jaw_p):
            if not p.is_file():
                raise HTTPException(status_code=404, detail=f"Missing required file: {p}")

        refined_dir = base_dir / "refined"
        ref_teeth = refined_dir / "teeth_mask_refined.nii.gz"
        ref_pulp = refined_dir / "pulp_mask_refined.nii.gz"
        viewer_out = (REAL_CBCT_DIR / req.case_id) if req.stage_to_viewer else (refined_dir / "viewer_bundle" / req.case_id)
        prov_p = base_dir / "provenance.json"
        prov = json.loads(prov_p.read_text(encoding="utf-8")) if prov_p.is_file() else {}

        job_id = db.create_job("refine_and_build_3d", case_id=req.case_id)
        try:
            ref_report = refine_ai_masks.refine_three_masks(
                volume_path=vol_p,
                teeth_mask_path=teeth_p,
                pulp_mask_path=pulp_p,
                jaw_canal_mask_path=jaw_p,
                out_teeth_path=ref_teeth,
                out_pulp_path=ref_pulp,
            )
            (refined_dir / "refinement_report.json").write_text(
                json.dumps(ref_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            meta = build_ai_viewer_bundle.build_ai_viewer_bundle(
                case_id=req.case_id,
                volume_path=vol_p,
                teeth_mask_path=ref_teeth,
                pulp_mask_path=ref_pulp,
                jaw_canal_mask_path=jaw_p,
                output_dir=viewer_out,
                provenance=prov,
            )
            summary = {
                "case_id": req.case_id,
                "viewer_dir": str(viewer_out),
                "tooth_count": meta["tooth_count"],
                "structure_count": len(meta["structures"]),
                "build_seconds": meta["build_seconds"],
                "dropped_artifacts": len(ref_report.get("dropped_artifacts", [])),
                "split_fused_teeth": len(ref_report.get("split_opposing_teeth", [])),
            }
            db.finish_job(job_id, status="succeeded", summary=summary)
            return {"ok": True, "job_id": job_id, "summary": summary}
        except Exception as exc:
            db.finish_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/pipeline/extract-rois")
    def extract_stage2_rois(req: ExtractRoisRequest) -> Dict[str, Any]:
        import tooth_roi_extractor

        # Resolve result dir cleanly even if viewer case_id has AI_..._refined prefix/suffix
        candidates = []
        if req.result_dir:
            candidates.append(Path(req.result_dir).resolve())
        else:
            candidates.append(PIPELINE_DIR / "results" / req.case_id)
            stripped = re.sub(r"^AI_", "", req.case_id)
            stripped = re.sub(r"_refined$", "_ai", stripped)
            candidates.append(PIPELINE_DIR / "results" / stripped)

        base_dir = next((c for c in candidates if (c / "input_canonical.nii.gz").is_file()), candidates[0])
        refined_teeth = base_dir / "refined" / "teeth_mask_refined.nii.gz"
        refined_pulp = base_dir / "refined" / "pulp_mask_refined.nii.gz"
        teeth_p = refined_teeth if refined_teeth.is_file() else (base_dir / "teeth_mask.nii.gz")
        pulp_p = refined_pulp if refined_pulp.is_file() else (base_dir / "pulp_mask.nii.gz")
        vol_p = base_dir / "input_canonical.nii.gz"

        if not vol_p.is_file() or not teeth_p.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Chưa có volume gốc & mask tách răng cho ca '{req.case_id}' (tìm tại {base_dir}). Chỉ ca đã qua AI tách răng mới cắt được ROI từng răng.",
            )

        out_root = PIPELINE_DIR / "stage2_rois"
        job_id = db.create_job("extract_tooth_rois", case_id=req.case_id)
        try:
            manifest = tooth_roi_extractor.extract_tooth_rois(
                case_id=req.case_id,
                patient_id=req.patient_id,
                volume_path=vol_p,
                teeth_mask_path=teeth_p,
                pulp_mask_path=pulp_p if pulp_p.is_file() else None,
                output_dir=out_root,
                margin_mm=req.margin_mm,
            )
            summary = {
                "case_id": manifest["case_id"],
                "patient_id": manifest["patient_id"],
                "roi_count": manifest["roi_count"],
                "tooth_labeling_mode": manifest["tooth_labeling_mode"],
                "output_dir": str((out_root / req.case_id).resolve()),
            }
            db.finish_job(job_id, status="succeeded", summary=summary)
            return {"ok": True, "job_id": job_id, "summary": summary}
        except Exception as exc:
            db.finish_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/pipeline/trigger-full-3d")
    def trigger_full_3d_for_case(req: TriggerFull3DRequest) -> Dict[str, Any]:
        safe_id = _safe_case_id(req.case_id)
        if any(db.case_settings().get(key,{}).get('deleted_at') for key in (safe_id,'AI_'+safe_id)):
            raise HTTPException(409,'Khôi phục ca trước khi chạy lại.')
        nifti_p = PIPELINE_DIR / "intake" / safe_id / "input_canonical.nii.gz"
        if not nifti_p.is_file():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh CT gốc của ca '{safe_id}' tại {nifti_p}.")
        res = start_full_3d_job(db, safe_id, nifti_p, interactive=req.interactive, fast=req.fast)
        if not res["started"]:
            raise HTTPException(status_code=503, detail=res["gpu_status"]["hint"])
        return {"ok": True, "case_id": safe_id, "job_id": res["job_id"], "gpu_status": res["gpu_status"]}

    @app.post("/api/jobs/{job_id}/watch-kaggle-output")
    def watch_kaggle_output(job_id: str):
        previous = db.get_job(job_id)
        if not previous or previous['job_type'] != 'full_3d_gpu_inference':
            raise HTTPException(404, 'Không tìm thấy tiến trình Kaggle.')
        case_id = previous['case_id']
        if _safe_case_id(case_id) != case_id:
            raise HTTPException(400, 'Mã ca không hợp lệ.')
        if previous['status'] not in ('cancelled', 'failed'):
            raise HTTPException(409, 'Chỉ nối kết quả từ tiến trình đã hủy hoặc lỗi.')
        if any(db.case_settings().get(key, {}).get('deleted_at') for key in (case_id,'AI_'+case_id)):
            raise HTTPException(409, 'Khôi phục ca trước khi nhập kết quả.')
        try:
            new_job = watch_saved_kaggle_result(db, previous, PIPELINE_DIR/'intake'/case_id/'input_canonical.nii.gz')
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {'job_id':new_job, 'case_id':case_id}

    @app.post("/api/jobs/{job_id}/control/{action}")
    def control_gpu(job_id: str, action: str):
        if not db.get_job(job_id):
            raise HTTPException(404, "Không tìm thấy tiến trình.")
        command={"pause":"pause","resume":"run","cancel":"cancel"}.get(action)
        if not command or not db.control_job(job_id,command):
            raise HTTPException(409, "Trạng thái đã đổi hoặc đang ghi kết quả. Hãy làm mới.")
        return db.get_job(job_id)

    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(default=30, ge=1, le=100)) -> Dict[str, Any]:
        jobs = db.list_jobs(limit=limit)
        return {"count": len(jobs), "jobs": jobs}

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> Dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/inference/analyze")
    def analyze_pathology(req: InferenceAnalyzeRequest) -> JSONResponse:
        mod = get_module(req.module)
        if not mod:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown pathology module '{req.module}'. Valid: {[m['id'] for m in PATHOLOGY_MODULES]}",
            )
        return JSONResponse(
            status_code=501,
            content={
                "ok": False,
                "status": "model_not_trained",
                "case_id": req.case_id,
                "module": mod["id"],
                "module_name": mod["name"],
                "tooth_id": req.tooth_id,
                "scope": req.scope,
                "roi_mode": mod["roi_mode"],
                "output_kind": mod["output_kind"],
                "model_loaded": False,
                "model_version": None,
                "clinical_use": False,
                "findings": [],
                "doctor_checklist": mod["doctor_checklist"],
                "detail": (
                    f"Module '{mod['code']} · {mod['name']}' đã sẵn sàng lõi giao diện & API, "
                    f"nhưng chưa nạp weights AI ({mod['priority_stage']}). "
                    "Bác sĩ có thể đối chiếu 3 lát cắt theo checklist, đánh dấu thủ công và lưu duyệt vào SQLite."
                ),
            },
        )

    # Mount static frontend last so /api/* routes always take precedence
    app.mount("/", PublicStaticFiles(directory=str(PROJECT_ROOT), html=True), name="static")
    return app


app = create_app()
