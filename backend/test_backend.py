"""End-to-end automated verification for the local FastAPI + SQLite backend core."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from server import create_app


def run_tests() -> dict:
    checks = []
    with tempfile.TemporaryDirectory(prefix="dental_backend_test_") as td:
        db_path = Path(td) / "test_dental.db"
        app = create_app(db_path=db_path)
        client = TestClient(app)

        # 1. Health check
        r = client.get("/api/health")
        assert r.status_code == 200
        h = r.json()
        assert h["status"] == "ok" and h["stage1_ct_to_3d_ready"] is True and h["pathology_modules_total"] == 5
        checks.append("GET /api/health -> 200 OK (stage1 ready, 5 pathology modules registered)")

        # 2. Modules & CT 2D->3D intake policy
        rm = client.get("/api/modules")
        assert rm.status_code == 200
        md = rm.json()
        assert md["ct_intake_policy"]["min_slices_technical"] == 8
        assert [m["id"] for m in md["modules"]] == ["caries", "apical", "boneloss", "resorption", "fracture"]
        checks.append("GET /api/modules -> 5 clinical modules + fixed min_slices=8 policy verified")

        # 3. Cases listing & single case detail
        r = client.get("/api/cases")
        assert r.status_code == 200
        cases = r.json()["cases"]
        assert any(c["id"] == "AI_ToothFairy3F_016_refined" for c in cases)
        rd = client.get("/api/cases/AI_ToothFairy3F_016_refined")
        assert rd.status_code == 200 and rd.json()["meta"]["ai_inference"] is True
        checks.append(f"GET /api/cases & /api/cases/{{id}} -> {len(cases)} cases incl. AI_ToothFairy3F_016_refined")

        # 4. Upload CT negative checks: rejects JPG and <8 2D DICOM files honestly
        r_jpg = client.post(
            "/api/pipeline/upload-ct",
            data={"case_id": "bad_jpg", "stage_to_viewer": "false"},
            files=[("files", ("panoramic.jpg", b"\xff\xd8\xff\xd9", "image/jpeg"))],
        )
        assert r_jpg.status_code == 400 and "2D" in r_jpg.json()["detail"]

        r_few = client.post(
            "/api/pipeline/upload-ct",
            data={"case_id": "too_few", "stage_to_viewer": "false"},
            files=[("files", (f"s{i}.dcm", b"fake", "application/dicom")) for i in range(4)],
        )
        assert r_few.status_code == 400 and "8" in r_few.json()["detail"]
        checks.append("POST /api/pipeline/upload-ct -> rejects JPG & <8 slices with HTTP 400")

        # 5. Upload CT positive check: valid 3D NIfTI converted to canonical RAS (stage_to_viewer=false, run_full_ai=false)
        vol = np.zeros((24, 24, 16), dtype=np.float32)
        vol[6:18, 6:18, 4:12] = 1200.0
        nii_path = Path(td) / "synth_cbct.nii.gz"
        nib.save(nib.Nifti1Image(vol, np.diag([0.4, 0.4, 0.4, 1.0])), str(nii_path))
        r_ok = client.post(
            "/api/pipeline/upload-ct",
            data={"case_id": "TEST_UPLOAD_TEMP", "stage_to_viewer": "false", "run_full_ai": "false"},
            files=[("files", ("synth_cbct.nii.gz", nii_path.read_bytes(), "application/gzip"))],
        )
        assert r_ok.status_code == 200 and r_ok.json()["ok"] is True
        assert r_ok.json()["result"]["canonical_shape"] == [24, 24, 16]
        rgpu = client.get("/api/gpu/status")
        assert rgpu.status_code == 200 and "active_backend" in rgpu.json()
        rjob = client.get(f"/api/jobs/{r_ok.json()['job_id']}")
        assert rjob.status_code == 200 and rjob.json()["status"] == "succeeded"
        # Clean temporary intake folder created by test
        intake_tmp = Path(__file__).resolve().parents[1] / "pipeline" / "intake" / "TEST_UPLOAD_TEMP"
        if intake_tmp.exists():
            import shutil
            shutil.rmtree(intake_tmp, ignore_errors=True)
        checks.append("POST /api/pipeline/upload-ct -> valid 3D volume converted to RAS canonical cleanly")

        # 6. Versioned doctor review persistence (POST draft v1 -> POST finalized v2 -> GET history)
        p1 = {"schema_version": 2, "case_id": "AI_ToothFairy3F_016_refined", "ai_inference": True, "review_complete": False, "annotations": [{"id": "a1", "module": "caries", "tooth": 11, "status": "confirmed", "note": "v1"}]}
        p2 = {"schema_version": 2, "case_id": "AI_ToothFairy3F_016_refined", "ai_inference": True, "review_complete": True, "annotations": [{"id": "a1", "module": "caries", "tooth": 11, "status": "confirmed", "note": "v2"}, {"id": "a2", "module": "apical", "tooth": 26, "status": "edited", "note": "check"}]}
        r1 = client.post("/api/cases/AI_ToothFairy3F_016_refined/reviews", json={"module": "real_cbct", "payload": p1})
        r2 = client.post("/api/cases/AI_ToothFairy3F_016_refined/reviews", json={"module": "real_cbct", "payload": p2})
        assert r1.status_code == 200 and r1.json()["version"] == 1
        assert r2.status_code == 200 and r2.json()["version"] == 2
        rg = client.get("/api/cases/AI_ToothFairy3F_016_refined/reviews?module=real_cbct")
        assert rg.status_code == 200 and rg.json()["count"] == 2
        assert rg.json()["latest"]["review_complete"] is True and len(rg.json()["latest"]["payload"]["annotations"]) == 2
        checks.append("POST/GET /api/cases/{id}/reviews -> SQLite versioned draft & finalized review verified")

        # 7. Unified 5-module inference contract returns honest 501 + doctor checklist for every module
        for mod_id in ("caries", "apical", "boneloss", "resorption", "fracture"):
            ri = client.post("/api/inference/analyze", json={"case_id": "AI_ToothFairy3F_016_refined", "module": mod_id, "tooth_id": 16})
            assert ri.status_code == 501
            body = ri.json()
            assert body["clinical_use"] is False and body["model_loaded"] is False and len(body["doctor_checklist"]) >= 2
        checks.append("POST /api/inference/analyze -> 5/5 pathology modules return honest 501 + clinical checklists")

        # 8. Jobs listing & static UI serving
        rj = client.get("/api/jobs")
        assert rj.status_code == 200 and len(rj.json()["jobs"]) >= 3
        rs = client.get("/real-cbct.html")
        assert rs.status_code == 200 and "Dental Studio" in rs.text
        assert "no-cache" in rs.headers.get("cache-control", "")
        checks.append("GET /api/jobs & static /real-cbct.html (with no-cache header) verified")

    return {"status": "PASS", "checks": checks}


if __name__ == "__main__":
    print(json.dumps(run_tests(), ensure_ascii=False, indent=2))
