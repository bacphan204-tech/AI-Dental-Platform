"""Unified GPU Worker Adapter for 1-click full 3D CBCT segmentation (TAPSeg + DentalSegmentator).

Supports 2 interchangeable backends controlled by env `DENTAL_GPU_BACKEND` (default: 'auto'):
1. `remote_http`: On-premise hospital GPU server (e.g. Vinmec RTX server) or Cloud Serverless GPU
   (RunPod / Modal / GCP) configured via `DENTAL_GPU_ENDPOINT` (+ optional `DENTAL_GPU_API_KEY`).
2. `kaggle_api`: Free automated background GPU via Kaggle API (for dev/demo when local PC has no CUDA GPU).
   Uses per-user credentials outside the webroot, ~/.kaggle/kaggle.json, or environment variables.

Never logs or echoes API keys. Runs asynchronously in a background thread and updates SQLite `jobs`
with live stage labels and percentage progress so the web UI can display real-time progress and
auto-open the full 3D bundle once completed.
"""
from __future__ import annotations

import json
import hashlib
import csv
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from job_control import bind_job, current_checkpoint, controlled_sleep, run_command, JobCancelled, cancelled_summary

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
PIPELINE_DIR = PROJECT_ROOT / "pipeline"
CREDENTIALS_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / '.local' / 'share'))) / 'AI-Dental-Platform' / 'credentials'
LOCAL_KAGGLE_JSON = CREDENTIALS_DIR / "kaggle.json"
USER_KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
LOCAL_ACCESS_TOKEN = CREDENTIALS_DIR / "kaggle_access_token.json"
USER_ACCESS_TOKEN = Path.home() / ".kaggle" / "access_token"
NOTEBOOK_PATH = PIPELINE_DIR / "Kaggle_CBCT_3D_Pretrained_Inference.ipynb"
_QUEUE_LOCK = threading.Lock()
_CREDENTIAL_LOCK = threading.Lock()


def _migrate_legacy_credentials() -> None:
    """Move only the two named legacy credential files, never print their contents."""
    with _CREDENTIAL_LOCK:
        CREDENTIALS_DIR.mkdir(parents=True, exist_ok=True)
        for dest in (LOCAL_KAGGLE_JSON, LOCAL_ACCESS_TOKEN, CREDENTIALS_DIR / 'access_token_cache.json'):
            source = BACKEND_DIR / dest.name
            if source.is_file() and not dest.exists():
                shutil.move(str(source), str(dest))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _gpu_slot():
    """Serialize only catalog staging across threads AND server processes."""
    lock_path = PROJECT_ROOT / 'backend' / 'gpu_worker.lock'
    with _QUEUE_LOCK, lock_path.open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        while True:
            current_checkpoint()
            try:
                handle.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, OSError):
                time.sleep(.2)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


def _read_kaggle_creds() -> Optional[Dict[str, str]]:
    """Return dict with auth details ('username', 'key'/'api_token', 'config_dir') if configured."""
    _migrate_legacy_credentials()
    env_u = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_k = os.environ.get("KAGGLE_KEY", "").strip()
    env_t = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if env_u and env_t:
        return {"username": env_u, "api_token": env_t, "config_dir": str(CREDENTIALS_DIR)}
    if env_u and env_k:
        return {"username": env_u, "key": env_k, "config_dir": str(CREDENTIALS_DIR)}

    if LOCAL_ACCESS_TOKEN.is_file():
        try:
            d = json.loads(LOCAL_ACCESS_TOKEN.read_text(encoding="utf-8"))
            u = str(d.get("username", "")).strip()
            t = str(d.get("api_token", "")).strip()
            if u and t:
                return {"username": u, "api_token": t, "config_dir": str(CREDENTIALS_DIR)}
        except Exception:
            pass

    for candidate in (LOCAL_KAGGLE_JSON, USER_KAGGLE_JSON):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                u = str(data.get("username", "")).strip()
                k = str(data.get("key", "")).strip()
                if u and k:
                    return {"username": u, "key": k, "config_dir": str(candidate.parent)}
            except Exception:
                pass
    return None


def save_kaggle_credentials(username: str, key_or_token: str) -> Dict[str, Any]:
    _migrate_legacy_credentials()
    u = username.strip()
    val = key_or_token.strip()
    if not u or not val:
        raise ValueError("Thiếu username hoặc API key/token của Kaggle.")
    # Support both Kaggle 2.x API tokens (KGAT_...) and legacy kaggle.json key
    if val.startswith("KGAT_") or len(val) > 40:
        LOCAL_ACCESS_TOKEN.write_text(json.dumps({"username": u, "api_token": val}, indent=2), encoding="utf-8")
        try:
            USER_ACCESS_TOKEN.parent.mkdir(parents=True, exist_ok=True)
            USER_ACCESS_TOKEN.write_text(val, encoding="utf-8")
        except Exception:
            pass
    else:
        LOCAL_KAGGLE_JSON.write_text(json.dumps({"username": u, "key": val}, indent=2), encoding="utf-8")
    return {"configured": True, "username": u, "backend": "kaggle_api"}


def get_gpu_status() -> Dict[str, Any]:
    mode_pref = os.environ.get("DENTAL_GPU_BACKEND", "auto").strip().lower()
    remote_url = os.environ.get("DENTAL_GPU_ENDPOINT", "").strip()
    kaggle_creds = _read_kaggle_creds()

    if mode_pref == "remote_http" or (mode_pref == "auto" and remote_url):
        ready = bool(remote_url)
        return {
            "ready": ready,
            "active_backend": "remote_http" if ready else "unconfigured",
            "label": "GPU Server nội bộ / Cloud" if ready else "Chưa cấu hình GPU Server",
            "endpoint": remote_url or None,
            "kaggle_username": kaggle_creds["username"] if kaggle_creds else None,
            "hint": "Sẵn sàng chạy AI tách 32 răng + tủy tự động." if ready else "Cần đặt biến DENTAL_GPU_ENDPOINT.",
        }

    if mode_pref in ("kaggle_api", "auto"):
        if kaggle_creds:
            return {
                "ready": True,
                "active_backend": "kaggle_api",
                "label": f"Kaggle GPU ngầm ({kaggle_creds['username']})",
                "endpoint": None,
                "kaggle_username": kaggle_creds["username"],
                "hint": "Đã cấu hình Kaggle. Thời gian chờ cấp GPU phụ thuộc hàng đợi.",
            }

    return {
        "ready": False,
        "active_backend": "unconfigured",
        "label": "Chưa kết nối GPU",
        "endpoint": None,
        "kaggle_username": None,
        "hint": (
            "Cấu hình 1 lần file kaggle.json (miễn phí 0đ cho bản demo) hoặc đặt DENTAL_GPU_ENDPOINT "
            "(khi cắm server GPU bệnh viện) để bấm 1 nút dựng full 3D."
        ),
    }


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9\-]+", "-", text.lower()).strip("-")
    return s[:40] or "case"


def _run_kaggle_cli(args: list[str], env: dict[str, str], cwd: Optional[Path] = None, timeout: int = 300) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "kaggle"] + args
    # Fallback to `kaggle` executable if `python -m kaggle` isn't runnable
    res = run_command(cmd, cwd=str(cwd) if cwd else None, env=env, timeout=timeout)
    if res.returncode != 0 and "No module named kaggle.__main__" in (res.stderr or ""):
        kaggle_exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "Scripts" / "kaggle.exe")
        res = run_command([kaggle_exe] + args, cwd=str(cwd) if cwd else None, env=env, timeout=timeout)
    return res


def wait_for_ct_dataset(ref, filename, env):
    # Kaggle can acknowledge creation long before unpacking a .nii.gz finishes.
    expected = {filename, filename.removesuffix('.gz')}
    for attempt in range(60):
        current_checkpoint()
        status = _run_kaggle_cli(['datasets','status',ref],env=env,timeout=40)
        if status.returncode == 0 and status.stdout.strip().lower() == 'ready':
            listing = _run_kaggle_cli(['datasets','files',ref,'--csv'],env=env,timeout=40)
            if listing.returncode == 0:
                rows = csv.DictReader(io.StringIO(listing.stdout))
                for row in rows:
                    if row.get('name') in expected and int(row.get('size') or 0)>0:
                        return row['name']
        controlled_sleep(5)
    raise TimeoutError('Kaggle chưa hoàn tất dữ liệu CT. Chưa gửi chạy GPU.')


def verify_kernel_input(kernel_ref, dataset_ref, env):
    for _ in range(3):
        with tempfile.TemporaryDirectory(prefix='ct_source_check_') as tmp:
            response=_run_kaggle_cli(['kernels','pull',kernel_ref,'-m','-p',tmp],env=env,timeout=60)
            path=Path(tmp)/'kernel-metadata.json'
            if not response.returncode and path.is_file():
                meta=json.loads(path.read_text(encoding='utf-8'))
                if meta.get('dataset_sources') == [dataset_ref] and meta.get('is_private') is True:
                    return
        controlled_sleep(2)
    raise RuntimeError('Không xác minh được liên kết giữa notebook riêng tư và bộ CT. Kiểm tra Input trên Kaggle.')


def download_case_result(kernel_ref, case_id, directory, env):
    # A Kaggle notebook also publishes its working directory, including weights.
    # Only the case ZIP is consumed by the importer.
    pattern = "^" + re.escape(f"ai_cbct_result_{case_id}.zip") + "$"
    return _run_kaggle_cli(["kernels","output",kernel_ref,"-p",str(directory),
                            "--file-pattern",pattern],env=env,timeout=600)


def remote_cancelled(db, job_id):
    summary = dict(db.get_job(job_id).get('summary') or {})
    summary.update(stage='cancelled',remote_cancel_status='confirmed',
                   message='Kaggle xác nhận phiên đã bị hủy. Chưa có kết quả AI.')
    db.finish_job(job_id,status='cancelled',summary=summary)


def _patch_notebook_for_case(src_nb: Path, dst_nb: Path, case_id: str, *, fast=False) -> None:
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if 'CASE_ID = ' in src and 'INPUT_PATH = ' in src:
            src = re.sub(r'CASE_ID\s*=\s*"[^"]*"', f'CASE_ID = "{case_id}"', src, count=1)
            src = re.sub(r'INPUT_PATH\s*=\s*"[^"]*"', 'INPUT_PATH = ""', src, count=1)
            src = src.replace("SAVE_ONLY_RESULT_ZIP = False", "SAVE_ONLY_RESULT_ZIP = True", 1)
            if fast:
                src = src.replace("FAST_PREVIEW = False", "FAST_PREVIEW = True", 1)
            cell["source"] = src.splitlines(keepends=True)
            break
    dst_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def _update_progress(db: Any, job_id: str, stage: str, percent: int, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
    current_checkpoint()
    payload: Dict[str, Any] = {"stage": stage, "percent": percent, "message": message}
    if extra:
        payload.update(extra)
    while db.update_job_progress(job_id, summary=payload) is False:
        current_checkpoint()
    current_checkpoint()


def _remove_preview_case_if_upgraded(raw_case_id: str, staged_id: str) -> None:
    """Once full AI 3D case (AI_<id>) is staged, remove the temporary preview-only entry (<id>) so the dropdown stays clean."""
    if not raw_case_id or raw_case_id == staged_id:
        return
    cases_json = PROJECT_ROOT / "assets" / "real-cbct" / "cases.json"
    removed_preview = False
    if cases_json.is_file():
        try:
            doc = json.loads(cases_json.read_text(encoding="utf-8"))
            cases = doc.get("cases", [])
            removed_preview = any(c.get('id') == raw_case_id and c.get('preview_only') for c in cases)
            cleaned = [c for c in cases if not (c.get("id") == raw_case_id and c.get("preview_only"))]
            # Move newly upgraded AI case to the top
            top = [c for c in cleaned if c.get("id") == staged_id]
            rest = [c for c in cleaned if c.get("id") != staged_id]
            doc["cases"] = top + rest
            cases_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    prev_dir = PROJECT_ROOT / "assets" / "real-cbct" / raw_case_id
    if removed_preview and prev_dir.is_dir():
        shutil.rmtree(prev_dir, ignore_errors=True)


def _kaggle_env(credentials):
    env = os.environ.copy()
    env['KAGGLE_USERNAME'] = credentials['username']
    env['KAGGLE_CONFIG_DIR'] = credentials['config_dir']
    for key, variable in (('api_token', 'KAGGLE_API_TOKEN'), ('key', 'KAGGLE_KEY')):
        if credentials.get(key):
            env[variable] = credentials[key]
    return env


# Run the official SDK with credentials scoped to the child process.
_KERNEL_METADATA = """
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi, ApiGetKernelRequest
api = KaggleApi()
api.authenticate()
request = ApiGetKernelRequest()
request.user_name, request.kernel_slug = sys.argv[1].split('/')
with api.build_kaggle_client() as client:
    meta = client.kernels.kernels_api_client.get_kernel(request).metadata
    print(json.dumps({
        'version': meta.current_version_number,
        'private': meta.is_private,
        'datasets': meta.dataset_data_sources,
    }))
"""


def _latest_kernel_metadata(ref, env):
    response = run_command([sys.executable, '-c', _KERNEL_METADATA, ref], env=env, timeout=30)
    if response.returncode:
        raise RuntimeError('Không đọc được phiên bản notebook từ Kaggle.')
    return json.loads(response.stdout.strip().splitlines()[-1])


def _wait_for_interactive_result(db, job_id, case_id, nifti_path, work, env, binding):
    import import_kaggle_result

    # The old automatic job can remain cancelled. The version saved from Run All is independent.
    _update_progress(db, job_id, 'waiting_interactive_output', 24,
        'Chờ Output Kaggle · Bấm Run All trong notebook, thấy Draft Session Running thì quay lại app. Khi có ZIP, Quick Save kèm Output để app tự nhập.', extra=binding)
    deadline = time.monotonic() + 24 * 3600
    failed_polls = 0
    download_seconds = None
    while time.monotonic() < deadline:
        try:
            kernel_ref = binding['kernel_ref']
            metadata = _latest_kernel_metadata(kernel_ref, env)
            version = metadata['version']
            if metadata['private'] is not True or metadata['datasets'] != [binding['dataset_ref']]:
                raise ValueError('Notebook đã đổi quyền hoặc đổi bộ CT. Hãy kiểm tra Input trên Kaggle.')
            if version > binding['minimum_version']:
                pinned = f'{kernel_ref}/{version}'
                status = _run_kaggle_cli(['kernels', 'status', pinned], env=env, timeout=30)
                if status.returncode:
                    raise RuntimeError('Không kiểm tra được trạng thái phiên bản Kaggle.')
                if 'KernelWorkerStatus.COMPLETE' in status.stdout:
                    folder = work / str(version)
                    folder.mkdir(exist_ok=True)
                    archive = folder / f'ai_cbct_result_{case_id}.zip'
                    if not archive.exists():
                        _update_progress(db, job_id, 'downloading_result', 88, 'Đang tìm ZIP trong Output của phiên đã lưu…')
                        download_started = time.monotonic()
                        output = download_case_result(pinned, case_id, folder, env)
                        download_seconds = round(time.monotonic() - download_started, 2)
                        if output.returncode:
                            archive.unlink(missing_ok=True)
                            raise RuntimeError('Chưa tải được đầu ra Kaggle.')
                    if archive.is_file() and archive.stat().st_size:
                        break
                    _update_progress(db, job_id, 'waiting_saved_zip', 24,
                                     'Phiên đã lưu chưa có ZIP. Khi notebook có ZIP, chọn Quick Save kèm Output.')
                else:
                    _update_progress(db, job_id, 'checking_saved_output', 24, 'Đang chờ Kaggle hoàn tất phiên đã lưu…')
            failed_polls = 0
        except (RuntimeError, subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
            failed_polls += 1
            if failed_polls >= 8:
                raise RuntimeError('Mất liên lạc Kaggle. Chọn lại Nhận kết quả để theo dõi tiếp.')
        controlled_sleep(20)
    else:
        raise TimeoutError('Hết thời gian theo dõi. Có thể bật lại Nhận kết quả khi đã Quick Save kèm Output.')

    _update_progress(db, job_id, 'staging_3d_viewer', 95, 'Đã tải ZIP · Đang đối chiếu đúng phim và dựng viewer…')
    import_started = time.monotonic()
    with _gpu_slot():
        if _sha256(nifti_path) != binding['input_sha256']:
            raise ValueError('CT nguồn đã thay đổi. Dừng nhập để tránh ghép nhầm ca.')
        result = import_kaggle_result.validate_and_import_zip(
            archive, stage_to_viewer=True, expected_case_id=case_id,
            expected_source_sha256=binding['input_sha256'], expected_input_path=nifti_path,
        )
    db.finish_job(job_id, status='succeeded', summary={
        **binding, 'stage':'completed', 'percent':100, 'source_version':version,
        'message':'Đã nhập kết quả Run All từ Kaggle.',
        'staged_case_id':Path(result['staged_to_viewer']).name, 'import_summary':result,
        'download_seconds': download_seconds,
        'local_import_seconds': round(time.monotonic() - import_started, 2),
    })


def _monitor_kaggle_batch(db, job_id, case_id, nifti_path, work, env, binding):
    """Follow a single submitted version without submitting another GPU run."""
    import import_kaggle_result

    pinned_ref = f'{binding["kernel_ref"]}/{binding["source_version"]}'
    # Step 3: Poll kernel status until COMPLETE
    started = binding.get("submitted_epoch", time.time())
    max_wait = 1440 * 60
    status_errors = 0
    while True:
        elapsed = int(time.time() - started)
        if elapsed > max_wait:
            raise TimeoutError("Đã ngừng theo dõi sau 24 giờ. Kiểm tra phiên Kaggle trước khi gửi lại.")
        controlled_sleep(15)
        try:
            st = _run_kaggle_cli(["kernels", "status", pinned_ref], env=env, timeout=60)
            if st.returncode:
                raise RuntimeError("Không đọc được trạng thái Kaggle.")
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            status_errors += 1
            if status_errors >= 6:
                raise RuntimeError("Mất kết nối theo dõi. Kiểm tra phiên Kaggle trước khi chạy lại.") from exc
            _update_progress(db,job_id,"checking_gpu_status",24,f"Đang kết nối lại Kaggle (lần {status_errors})…")
            continue
        status_errors = 0
        elapsed = int(time.time() - started)
        txt = ((st.stdout or "") + " " + (st.stderr or "")).lower()
        pct = 50
        if "complete" in txt:
            break
        if "cancel_acknowledged" in txt or "cancelled" in txt:
            remote_cancelled(db, job_id)
            return
        if "error" in txt or "cancel" in txt:
            raise RuntimeError(f"Phiên GPU báo lỗi: {txt.strip()[-500:]}")
        if "queued" in txt:
            _update_progress(db, job_id, "waiting_for_gpu", 24,
                f"Kaggle đang xếp hàng cấp GPU ({elapsed // 60}p{elapsed % 60:02d}s) — chưa chạy model.")
            continue
        if "running" not in txt:
            _update_progress(db, job_id, "checking_gpu_status", 24,
                "Đang chờ Kaggle xác nhận trạng thái phiên; chưa xác nhận model đang chạy.")
            continue
        _update_progress(
            db,
            job_id,
            "running_gpu_inference",
            pct,
            f"Đang chạy GPU tách răng, tủy và xương hàm ({elapsed // 60}p{elapsed % 60:02d}s)…",
        )

    # Step 4: Download result ZIP
    _update_progress(db, job_id, "downloading_result", 88, "GPU đã chạy xong — đang tải gói kết quả 3D về máy…")
    dl_dir = work / "output"
    dl_dir.mkdir(parents=True, exist_ok=True)
    download_started = time.monotonic()
    res_out = download_case_result(pinned_ref, case_id, dl_dir, env)
    download_seconds = round(time.monotonic() - download_started, 2)
    if res_out.returncode != 0:
        raise RuntimeError(f"Không tải được kết quả từ Kaggle: {(res_out.stderr or res_out.stdout)[-500:]}")

    result_zip = dl_dir / f"ai_cbct_result_{case_id}.zip"
    if not result_zip.is_file():
        raise FileNotFoundError("Phiên GPU hoàn tất nhưng không thấy file ai_cbct_result_*.zip trong Output.")

    # Step 5: Validate, unpack & stage into local viewer
    _update_progress(db, job_id, "staging_3d_viewer", 95, "Đang đối chiếu CT và nạp 3D…")
    import_started = time.monotonic()
    with _gpu_slot():
        if _sha256(nifti_path) != binding["input_sha256"]:
            raise ValueError("CT nguồn đã đổi. Dừng nhập để tránh ghép nhầm ca.")
        summary = import_kaggle_result.validate_and_import_zip(
            result_zip, stage_to_viewer=True, expected_case_id=case_id,
            expected_source_sha256=binding["input_sha256"], expected_input_path=nifti_path,
        )
        staged_dir = summary.get("staged_to_viewer")
        staged_id = Path(staged_dir).name if staged_dir else (summary.get("staged_case_id") or summary.get("case_id"))
        _remove_preview_case_if_upgraded(case_id, staged_id)
    db.finish_job(
        job_id,
        status="succeeded",
        summary={
            **binding,
            "stage": "completed",
            "percent": 100,
            "message": "Đã tự động nhập kết quả 3D từ Kaggle.",
            "download_seconds": download_seconds,
            "local_import_seconds": round(time.monotonic() - import_started, 2),
            "staged_case_id": staged_id,
            "import_summary": summary,
        },
    )


def _execute_kaggle_full_3d(db: Any, job_id: str, case_id: str, nifti_path: Path,
                            *, interactive=False, fast=False) -> None:
    creds = _read_kaggle_creds()
    if not creds:
        db.finish_job(job_id, status="failed", error="Chưa cấu hình Kaggle API.")
        return
    username = creds['username']
    env = _kaggle_env(creds)

    work = Path(tempfile.mkdtemp(prefix=f"dental_kgpu_{_slugify(case_id)}_"))
    try:
        ds_slug = f"dental-intake-{job_id.replace('-', '')}"
        ds_ref = f"{username}/{ds_slug}"
        kernel_slug = f"dental-worker-{job_id.replace('-', '')}"
        kernel_ref = f"{username}/{kernel_slug}"

        # Step 1: Prepare & upload de-identified canonical NIfTI dataset
        _update_progress(db, job_id, "uploading_to_gpu", 12, "Đang đẩy ảnh CT 3D đã chuẩn hóa lên GPU…")
        ds_dir = work / "dataset"
        ds_dir.mkdir(parents=True, exist_ok=True)
        target_nii = ds_dir / f"{case_id}_0000.nii.gz"
        shutil.copy2(nifti_path, target_nii)
        (ds_dir / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": ds_slug,
                    "id": ds_ref,
                    "licenses": [{"name": "other"}],
                    "description": "Private processing copy. Original authors retain all rights; this application does not relicense source images. Public ToothFairy3 samples retain CC BY-NC-SA 4.0 and attribution: https://ditto.ing.unimore.it/toothfairy3/ . Other inputs require their own source authorization.",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Each job owns an immutable dataset and kernel. Kaggle creates datasets private
        # by default; never pass --public or update another job's dataset version.
        res_new = _run_kaggle_cli(
            ["datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"],
            env=env, timeout=600,
        )
        if res_new.returncode != 0:
            raise RuntimeError(f"Kaggle dataset upload failed: {(res_new.stderr or res_new.stdout)[-600:]}")

        # Give Kaggle a moment to index the new dataset version
        _update_progress(db, job_id, "queuing_gpu", 18, "Đã tải CT lên Kaggle · Chờ lập chỉ mục dữ liệu…")
        verified_file = wait_for_ct_dataset(ds_ref, target_nii.name, env)

        # Step 2: Push patched GPU inference kernel
        k_dir = work / "kernel"
        k_dir.mkdir(parents=True, exist_ok=True)
        nb_file = k_dir / "cbct_3d_worker.ipynb"
        if fast:
            _patch_notebook_for_case(NOTEBOOK_PATH, nb_file, case_id, fast=True)
        else:
            _patch_notebook_for_case(NOTEBOOK_PATH, nb_file, case_id)
        (k_dir / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": kernel_ref,
                    "title": kernel_slug,
                    "code_file": nb_file.name,
                    "language": "python",
                    "kernel_type": "notebook",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_tpu": False,
                    "enable_internet": True,
                    "dataset_sources": [ds_ref],
                    "competition_sources": [],
                    "kernel_sources": [],
                    "model_sources": [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        source_hash = _sha256(nifti_path)
        binding = dict(kernel_ref=kernel_ref, dataset_ref=ds_ref, dataset_file=verified_file,
                       input_sha256=source_hash, fast_preview=fast)
        if interactive:
            _update_progress(db, job_id, 'binding_input', 19, 'Đang chuẩn bị notebook Run All…', extra=binding)
            draft = _run_kaggle_cli(['kernels', 'push', '-p', str(k_dir), '--no-run'], env=env, timeout=180)
            if draft.returncode:
                raise RuntimeError('Kaggle không lưu được notebook Run All.')
            verify_kernel_input(kernel_ref, ds_ref, env)
            _wait_for_interactive_result(db, job_id, case_id, nifti_path, work, env,
                                         dict(binding, manual_watch=True, minimum_version=1))
            return
        _update_progress(db,job_id,'submitting',20,'Đang gửi yêu cầu chạy Kaggle…',
                         extra=binding)
        res_push = _run_kaggle_cli(
            ["kernels", "push", "-p", str(k_dir), "--accelerator", "NvidiaTeslaT4"],
            env=env, timeout=180,
        )
        if res_push.returncode != 0:
            raise RuntimeError(f"Kaggle GPU kernel push failed: {(res_push.stderr or res_push.stdout)[-600:]}")
        metadata = _latest_kernel_metadata(kernel_ref, env)
        if metadata['private'] is not True or metadata['datasets'] != [ds_ref] or not metadata['version']:
            raise ValueError('Notebook Kaggle không khớp bộ CT riêng tư của ca.')
        source_version = metadata['version']
        binding.update(source_version=source_version, input_verified=True, monitor_pid=os.getpid(),
                       submitted_epoch=time.time())
        _update_progress(db, job_id, 'checking_gpu_status', 22, 'Đã gửi Kaggle; đang kiểm tra cấp GPU.',
                         extra=binding)

        _monitor_kaggle_batch(db, job_id, case_id, nifti_path, work, env, binding)
    except JobCancelled:
        db.finish_job(job_id,status='cancelled',summary=cancelled_summary(db.get_job(job_id)))
    except Exception as exc:
        db.finish_job(
            job_id,
            status="failed",
            summary={**(db.get_job(job_id).get("summary") or {}), "stage": "failed", "percent": 0, "message": str(exc)},
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _execute_remote_http_full_3d(db: Any, job_id: str, case_id: str, nifti_path: Path) -> None:
    """Adapter for hospital on-premise GPU server or RunPod/Modal HTTP endpoint."""
    import import_kaggle_result

    endpoint = os.environ.get("DENTAL_GPU_ENDPOINT", "").strip()
    api_key = os.environ.get("DENTAL_GPU_API_KEY", "").strip()
    work = Path(tempfile.mkdtemp(prefix=f"dental_rgpu_{_slugify(case_id)}_"))
    try:
        _update_progress(db, job_id, "uploading_to_gpu", 20, f"Đang gửi CT sang GPU Server ({endpoint})…")
        headers = {"X-Case-ID": case_id, "Content-Type": "application/gzip"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(endpoint, data=nifti_path.read_bytes(), headers=headers, method="POST")
        _update_progress(db, job_id, "running_gpu_inference", 55, "GPU Server đang tách 32 răng, tủy & xương hàm…")
        with urllib.request.urlopen(req, timeout=1800) as resp:
            zip_bytes = resp.read()
        out_zip = work / f"ai_cbct_result_{case_id}.zip"
        out_zip.write_bytes(zip_bytes)
        _update_progress(db, job_id, "staging_3d_viewer", 92, "Đang nạp mô hình full 3D lên web…")
        with _gpu_slot():
            summary = import_kaggle_result.validate_and_import_zip(
                out_zip, stage_to_viewer=True, expected_case_id=case_id,
                expected_source_sha256=_sha256(nifti_path), expected_input_path=nifti_path,
            )
            staged_dir = summary.get("staged_to_viewer")
            staged_id = Path(staged_dir).name if staged_dir else (summary.get("staged_case_id") or summary.get("case_id"))
            _remove_preview_case_if_upgraded(case_id, staged_id)
        db.finish_job(
            job_id,
            status="succeeded",
            summary={
                "stage": "completed",
                "percent": 100,
                "message": "Đã dựng xong full 3D từ GPU Server!",
                "staged_case_id": staged_id,
                "import_summary": summary,
            },
        )
    except JobCancelled:
        db.finish_job(job_id,status='cancelled',summary=cancelled_summary(db.get_job(job_id)))
    except Exception as exc:
        db.finish_job(
            job_id,
            status="failed",
            summary={**(db.get_job(job_id).get("summary") or {}), "stage": "failed", "percent": 0, "message": str(exc)},
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def start_full_3d_job(db: Any, case_id: str, nifti_path: Path, *, interactive=False, fast=False) -> Dict[str, Any]:
    """Launch background full 3D AI segmentation job via active GPU backend (deduplicates running jobs)."""
    status = get_gpu_status()
    if interactive and _read_kaggle_creds():
        status = {**status, 'ready':True, 'active_backend':'kaggle_api', 'label':'Kaggle'}
    if not status["ready"] or (interactive and status['active_backend']!='kaggle_api'):
        return {"started": False, "gpu_status": status, "job_id": None}

    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', case_id):
        raise ValueError('Invalid case ID')
    job_id, reused = db.reserve_gpu_job(case_id)
    if reused:
        return {"started": True, "gpu_status": status, "job_id": job_id, "reused_existing": True}
    _update_progress(db, job_id, "queued", 5, f"Đang chuẩn bị gửi CT tới {status['label']}…")

    target = _execute_remote_http_full_3d if status["active_backend"] == "remote_http" else _execute_kaggle_full_3d
    # Snapshot before queueing so another upload cannot mutate an in-flight input.
    snapshot_dir = Path(tempfile.mkdtemp(prefix='dental_job_input_'))
    snapshot = snapshot_dir / 'input_canonical.nii.gz'
    try:
        shutil.copy2(nifti_path, snapshot)
        def run():
            try:
                with bind_job(db, job_id):
                    if target is _execute_kaggle_full_3d and (interactive or fast):
                        target(db, job_id, case_id, snapshot, interactive=interactive, fast=fast)
                    else:
                        target(db, job_id, case_id, snapshot)
            except JobCancelled:
                db.finish_job(job_id,status='cancelled',summary=cancelled_summary(db.get_job(job_id)))
            except Exception as exc:
                db.finish_job(job_id, status='failed', error=f'{type(exc).__name__}: {exc}')
            finally:
                shutil.rmtree(snapshot_dir, ignore_errors=True)
        threading.Thread(target=run, daemon=True).start()
    except Exception as exc:
        shutil.rmtree(snapshot_dir, ignore_errors=True)
        db.finish_job(job_id, status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    return {"started": True, "gpu_status": status, "job_id": job_id}


def watch_saved_kaggle_result(db, previous, source):
    """Attach a new local import job to a previously verified notebook."""
    case_id = previous['case_id']
    old = previous['summary'] or {}
    kernel_ref, dataset_ref = old.get('kernel_ref', ''), old.get('dataset_ref', '')
    if not all(re.fullmatch(r'[\w-]+/dental-(?:worker|intake)-[a-f0-9]{32}', ref, re.ASCII)
               for ref in (kernel_ref, dataset_ref)):
        raise ValueError('Không tìm thấy notebook và bộ CT của tiến trình cũ.')
    if kernel_ref.replace('/dental-worker-', '/dental-intake-') != dataset_ref:
        raise ValueError('Notebook và bộ CT cũ không cùng tiến trình.')
    credentials = _read_kaggle_creds()
    if not credentials or kernel_ref.split('/')[0] != credentials['username']:
        raise ValueError('Cần cấu hình đúng tài khoản Kaggle đã gửi phim.')
    if not source.is_file():
        raise ValueError('Không tìm thấy phim CT trên máy.')
    recovered = db.saved_kaggle_import(case_id, kernel_ref, previous['job_id'])
    if recovered:
        result = json.loads(recovered['summary_json'])
        staged = result.get('staged_case_id')
        if staged and (PROJECT_ROOT/'assets'/'real-cbct'/staged/'anatomy.glb').is_file():
            return recovered['job_id']
    job_id, reused = db.reserve_gpu_job(case_id, require_idle_intake=True)
    if reused:
        current = db.get_job(job_id)['summary'] or {}
        if current.get('manual_watch') and current.get('kernel_ref') == kernel_ref:
            return job_id
        raise ValueError('Ca đang có tiến trình khác. Hủy theo dõi tiến trình đó trước nếu muốn chạy tay.')
    digest = _sha256(source)
    if old.get('input_sha256') and old['input_sha256'] != digest:
        db.finish_job(job_id,status='failed',error='CT hiện tại khác bản đã gửi.')
        raise ValueError('CT hiện tại khác bản đã gửi.')
    binding = dict(manual_watch=True, kernel_ref=kernel_ref, dataset_ref=dataset_ref,
                   input_sha256=digest, minimum_version=0, source_job_id=previous['job_id'])
    _update_progress(db, job_id, 'waiting_interactive_output', 24,
        'Chờ Output từ notebook đang theo dõi · Quick Save kèm Output để app tự nhập.', extra=binding)
    _launch_saved_result_watcher(db, job_id, case_id, source, credentials, binding)
    return job_id


def _launch_saved_result_watcher(db, job_id, case_id, source, credentials, binding):
    def run():
        try:
            with bind_job(db, job_id), tempfile.TemporaryDirectory(prefix='dental_interactive_') as work:
                _wait_for_interactive_result(db, job_id, case_id, source, Path(work), _kaggle_env(credentials), binding)
        except JobCancelled:
            db.finish_job(job_id, status='cancelled', summary=cancelled_summary(db.get_job(job_id)))
        except Exception as exc:
            db.finish_job(job_id, status='failed', summary=binding, error=str(exc))

    threading.Thread(target=run, name=f'kaggle-output-{case_id}', daemon=True).start()


def _resume_kaggle_batch(db, job, source, credentials):
    job_id, case_id = job['job_id'], job['case_id']
    last = job['summary']
    keys = ('kernel_ref', 'dataset_ref', 'dataset_file', 'input_sha256', 'fast_preview',
            'source_version', 'input_verified', 'submitted_epoch')
    binding = {key: last[key] for key in keys if key in last}
    binding.setdefault('submitted_epoch', datetime.fromisoformat(last['stage_started_at']).timestamp())
    binding['monitor_pid'] = os.getpid()
    kernel_ref = binding['kernel_ref']
    suffix = job_id.replace('-', '')
    if (not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', case_id)
            or kernel_ref != f"{credentials['username']}/dental-worker-{suffix}"
            or binding.get('dataset_ref') != f"{credentials['username']}/dental-intake-{suffix}"):
        return

    def run():
        try:
            with bind_job(db, job_id), tempfile.TemporaryDirectory(prefix='dental_batch_resume_') as directory:
                if not source.is_file() or _sha256(source) != binding.get('input_sha256'):
                    raise ValueError('CT nguồn đã đổi hoặc không còn trên máy.')
                _update_progress(db, job_id, last['stage'], last['percent'], last['message'], extra=binding)
                _monitor_kaggle_batch(db, job_id, case_id, source, Path(directory), _kaggle_env(credentials), binding)
        except JobCancelled:
            db.finish_job(job_id, status='cancelled', summary=cancelled_summary(db.get_job(job_id)))
        except Exception as exc:
            db.finish_job(job_id, status='failed', summary=binding, error=str(exc))

    threading.Thread(target=run, name=f'kaggle-batch-{case_id}', daemon=True).start()


def resume_saved_result_watchers(db):
    credentials = _read_kaggle_creds()
    if not credentials:
        return
    for job in db.list_jobs(limit=500):
        binding = job['summary'] or {}
        if (job['status'] not in ('running', 'paused', 'pausing')
                or not binding.get('kernel_ref', '').startswith(credentials['username'] + '/')):
            continue
        source = PIPELINE_DIR / 'intake' / job['case_id'] / 'input_canonical.nii.gz'
        if binding.get('manual_watch') is not True:
            version = binding.get('source_version')
            if binding.get('input_verified') and isinstance(version, int) and version > 0:
                _resume_kaggle_batch(db, job, source, credentials)
            continue

        keys = ('manual_watch', 'kernel_ref', 'dataset_ref', 'input_sha256', 'minimum_version',
                'source_job_id', 'fast_preview')
        binding = {key: binding[key] for key in keys if key in binding}
        _launch_saved_result_watcher(db, job['job_id'], job['case_id'], source, credentials, binding)
