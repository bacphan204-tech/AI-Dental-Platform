"""Offline regression tests; no real cloud requests, tokens or patient uploads."""
import functools
import hashlib
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'backend'), str(ROOT/'pipeline')]
import gpu_worker as worker
import import_kaggle_result as importer
from db import DentalLocalDB
from server import create_app
from run_local import PublicFileHandler
from public_files import public_path
from tools import watch_kaggle_case as watcher
from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='dental_safety_')
        self.root = Path(self.temp.name)
        self.db = DentalLocalDB(self.root/'db.sqlite')

    def tearDown(self):
        self.temp.cleanup()

    def test_static_allowlist_fastapi_and_fallback(self):
        blocked = ['/backend/kaggle_access_token.json', '/backend/kaggle.json', '/backend/dental_local.db',
                   '/backend/gpu_worker.py', '/pipeline/results/a/input_canonical.nii.gz', '/WORKLOG.md',
                   '/.git/config', '/assets/../backend/gpu_worker.py', '/assets/%2e%2e/backend/gpu_worker.py',
                   '/vendor/', '/assets/real-cbct/']
        client = TestClient(create_app(self.root/'api.sqlite'))
        for path in blocked:
            for method in ('GET', 'HEAD'):
                self.assertIn(client.request(method, path).status_code, (403, 404), (method, path))
        for path in ['/', '/real-cbct.html', '/real-cbct.js', '/real-cbct.css', '/assets/real-cbct/cases.json']:
            self.assertEqual(client.get(path).status_code, 200, path)
        class Quiet(PublicFileHandler):
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Quiet, directory=str(ROOT)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port)
            for path in blocked + ['/real-cbct.html']:
                conn.request('HEAD', path)
                response = conn.getresponse()
                self.assertEqual(response.status, 200 if path == '/real-cbct.html' else 404, path)
                response.read()
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_allowlist_rejects_escape_symlink(self):
        (self.root/'assets').mkdir()
        # Use an existing test DB as the external target: no content read through HTTP.
        try:
            (self.root/'assets'/'escape.json').symlink_to(self.root/'db.sqlite')
        except OSError:
            self.skipTest('Symlink creation unavailable on this Windows account')
        self.assertIsNone(public_path('/assets/escape.json', self.root))

    def test_credentials_migrate_outside_project_and_still_load(self):
        backend = self.root/'project'/'backend'
        credentials = self.root/'user-config'
        backend.mkdir(parents=True)
        fixture = {'username':'fixture-user','api_token':'fixture-token'}
        (backend/'kaggle_access_token.json').write_text(json.dumps(fixture))
        with patch.object(worker,'BACKEND_DIR',backend), patch.object(worker,'CREDENTIALS_DIR',credentials), \
             patch.object(worker,'LOCAL_ACCESS_TOKEN',credentials/'kaggle_access_token.json'), \
             patch.object(worker,'LOCAL_KAGGLE_JSON',credentials/'kaggle.json'), \
             patch.dict(worker.os.environ, {'KAGGLE_USERNAME':'','KAGGLE_KEY':'','KAGGLE_API_TOKEN':''}):
            actual = worker._read_kaggle_creds()
            self.assertEqual(actual['username'],'fixture-user')
            self.assertEqual(actual['api_token'],'fixture-token')
            self.assertFalse((backend/'kaggle_access_token.json').exists())
            self.assertTrue((credentials/'kaggle_access_token.json').is_file())

    def test_atomic_reservation_across_connections(self):
        def reserve(_):
            return DentalLocalDB(self.db.db_path).reserve_gpu_job('SAME')
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(reserve, range(16)))
        self.assertEqual(len({r[0] for r in results}), 1)
        self.assertEqual(sum(not reused for _, reused in results), 1)
        self.assertNotEqual(self.db.reserve_gpu_job('OTHER')[0], results[0][0])

    def test_intake_does_not_overwrite_running_case(self):
        first = self.db.reserve_intake_job('CASE')
        self.assertIsNotNone(first)
        self.assertIsNone(self.db.reserve_intake_job('CASE'))
        self.db.finish_job(first, status='succeeded')
        gpu, _ = self.db.reserve_gpu_job('CASE')
        self.assertIsNone(self.db.reserve_intake_job('CASE'))
        self.db.finish_job(gpu, status='succeeded')
        self.assertIsNotNone(self.db.reserve_intake_job('CASE'))

    def test_queue_snapshot_and_same_case_deduplication(self):
        source = self.root/'input.nii.gz'
        source.write_bytes(b'original-input')
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        seen = []
        (self.root/'backend').mkdir(exist_ok=True)
        def execute(db, job, case, path):
            seen.append((case, path.read_bytes()))
            if case == 'A':
                entered.set()
                if not release.wait(5):
                    raise TimeoutError('Test queue timeout')
            db.finish_job(job, status='succeeded')
            if case == 'B':
                finished.set()
            else:
                entered.clear()
        with patch.object(worker, 'get_gpu_status', return_value={'ready':True,'active_backend':'kaggle_api','label':'mock'}), \
             patch.object(worker, 'PROJECT_ROOT', self.root), \
             patch.object(worker, '_execute_kaggle_full_3d', side_effect=execute):
            a = worker.start_full_3d_job(self.db, 'A', source)
            self.assertTrue(entered.wait(5))
            a2 = worker.start_full_3d_job(self.db, 'A', source)
            self.assertEqual(a['job_id'], a2['job_id'])
            b = worker.start_full_3d_job(self.db, 'B', source)
            source.write_bytes(b'changed-after-submission')
            self.assertTrue(finished.wait(5))
            release.set()
            for _ in range(100):
                if not entered.is_set(): break
                time.sleep(.02)
            self.assertFalse(entered.is_set())
            self.assertEqual(seen, [('A', b'original-input'), ('B', b'original-input')])
            self.assertEqual(self.db.get_job(b['job_id'])['status'], 'succeeded')

    def test_case_management(self):
        import server
        catalog=self.root/'cases.json'
        catalog.write_text(json.dumps({'cases':[{'id':'C','title':'C'}]}))
        with patch.object(server,'CASES_JSON_PATH',catalog),patch.object(server,'_gpu_slot',return_value=nullcontext()):
            c=TestClient(create_app(self.db.db_path))
            def change(action,**params):
                return c.post('/api/cases/C/manage',json=dict(action=action,**params)).status_code
            self.assertEqual(change('rename',title='  Sample  CT '),200)
            self.assertEqual(c.get('/api/cases').json()['cases'][0]['title'],'Sample CT')
            self.assertEqual(change('rename',title='<img>'),400)
            self.assertEqual(change('delete'),400)
            job,_=self.db.reserve_gpu_job('C')
            self.assertEqual(change('delete',confirm_id='C'),409)
            self.db.finish_job(job,status='failed')
            self.assertEqual(change('delete',confirm_id='C'),200)
            self.assertEqual(c.get('/api/cases').json()['count'],0)
            self.assertIsNone(self.db.reserve_intake_job('C'))
            self.assertEqual(c.get('/api/cases?include_deleted=true').json()['count'],1)
            self.assertEqual(change('restore'),200)
            self.assertEqual(c.get('/api/cases').json()['cases'][0]['title'],'Sample CT')
            self.assertEqual(change('restore'),409)

    def test_job_control_and_immutable_terminal(self):
        from job_control import checkpoint, JobCancelled
        c=TestClient(create_app(self.db.db_path))
        job,_=self.db.reserve_gpu_job('DEMO')
        prefix=f'/api/jobs/{job}/control/'
        self.db.update_job_progress(job,summary={'kernel_ref':'user/demo'})
        self.assertEqual(c.post(prefix+'pause').status_code,200)
        with ThreadPoolExecutor(max_workers=1) as executor:
            waiting=executor.submit(checkpoint,self.db,job)
            try:
                for _ in range(50):
                    if self.db.get_job(job)['status']=='paused':break
                    time.sleep(.02)
                self.assertEqual(self.db.get_job(job)['status'],'paused')
                self.assertIsNone(self.db.reserve_intake_job('DEMO'))
                self.assertEqual(self.db.reserve_gpu_job('DEMO'),(job,True))
                self.assertEqual(c.post(prefix+'resume').status_code,200)
                waiting.result(2)
            finally:
                self.db.control_job(job,'run')
        self.assertEqual(c.post(prefix+'cancel').json()['summary']['remote_cancel_status'],'unconfirmed')
        with self.assertRaises(JobCancelled):checkpoint(self.db,job)
        self.db.finish_job(job,status='succeeded')
        self.assertEqual(self.db.get_job(job)['status'],'cancelled')
        self.assertEqual(c.post(prefix+'resume').status_code,409)
        self.assertEqual(c.post('/api/jobs/missing/control/cancel').status_code,404)
        new,_=self.db.reserve_gpu_job('DEMO')
        self.assertNotEqual(job,new)
        self.db.update_job_progress(new,summary={'stage':'staging_3d_viewer'})
        self.assertEqual(c.post(f'/api/jobs/{new}/control/cancel').status_code,409)
        intake=self.db.reserve_intake_job('NEW')
        self.assertEqual(c.post(f'/api/jobs/{intake}/control/cancel').status_code,409)

    def test_cancel_local_command(self):
        from job_control import bind_job, run_command, JobCancelled
        job,_=self.db.reserve_gpu_job('SLEEP')
        marker=self.root/'started'
        def process():
            with bind_job(self.db,job):
                run_command([sys.executable,'-c',f'import time,pathlib;pathlib.Path({str(marker)!r}).touch();time.sleep(15)'],timeout=20)
        with ThreadPoolExecutor(max_workers=1) as pool:
            task=pool.submit(process)
            for _ in range(100):
                if marker.exists(): break
                time.sleep(.02)
            self.db.control_job(job,'cancel')
            self.assertTrue(marker.exists())
            with self.assertRaises(JobCancelled):task.result(3)

    def _result_zip(self, case='CASE', hash_value='expected', array_value=1):
        volume = self.root/f'volume_{array_value}.nii.gz'
        nib.save(nib.Nifti1Image(np.full((8,8,8), array_value, np.float32), np.eye(4)), volume)
        archive = self.root/f'result_{case}_{array_value}.zip'
        with zipfile.ZipFile(archive,'w') as z:
            for name in importer.REQUIRED_TOP_FILES:
                if name == 'provenance.json':
                    z.writestr(name, json.dumps({'case_id':case}))
                elif name == 'input_geometry.json':
                    z.writestr(name, json.dumps({'source_sha256':hash_value}))
                elif name == 'input_canonical.nii.gz':
                    z.write(volume, name)
                else:
                    z.writestr(name, b'fixture')
        return archive, volume

    def test_kaggle_expanded_nifti_requires_both_hashes(self):
        import gzip
        _, source = self._result_zip()
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        raw=hashlib.sha256(gzip.decompress(source.read_bytes())).hexdigest()
        geometry={'source_path':'/kaggle/input/data/CASE_0000.nii','source_sha256':raw}
        match=importer._matches_kaggle_source
        self.assertTrue(match(geometry,digest,source))
        self.assertFalse(match(geometry,'wrong',source))
        self.assertFalse(match(geometry,digest,None))
        self.assertFalse(match(dict(geometry,source_sha256='wrong'),digest,source))
        self.assertFalse(match(dict(geometry,source_path='CASE.nii.gz'),digest,source))
        self.assertTrue(match(dict(geometry,source_sha256=digest),digest,source))

    def test_wrong_case_hash_or_returned_volume_never_replaces_result(self):
        dest = self.root/'results'/'CASE'
        dest.mkdir(parents=True)
        marker = dest/'keep.txt'
        marker.write_text('existing')
        archive, source = self._result_zip()
        args = {'results_root':self.root/'results', 'expected_case_id':'CASE',
                'expected_source_sha256':'expected', 'expected_input_path':source}
        with self.assertRaisesRegex(ValueError, 'case ID'):
            importer.validate_and_import_zip(archive, **{**args,'expected_case_id':'OTHER'})
        with self.assertRaisesRegex(ValueError, 'source hash'):
            importer.validate_and_import_zip(archive, **{**args,'expected_source_sha256':'wrong'})
        other, _ = self._result_zip(array_value=2)
        with self.assertRaisesRegex(ValueError, 'volume differs'):
            importer.validate_and_import_zip(other, **args)
        self.assertEqual(marker.read_text(), 'existing')

    def test_kaggle_waits_for_exact_file_and_rejects_missing_input(self):
        from subprocess import CompletedProcess
        replies=iter(['pending','ready','name,size\nOTHER.nii,123','ready','name,size\nCASE_0000.nii,50'])
        def run(*args,**kwargs):
            return CompletedProcess([],0,next(replies),'')
        with patch.object(worker,'_run_kaggle_cli',side_effect=run),patch.object(worker,'controlled_sleep') as sleep:
            self.assertEqual(worker.wait_for_ct_dataset('owner/data','CASE_0000.nii.gz',{}),'CASE_0000.nii')
            self.assertEqual(sleep.call_count,2)
        def missing(args,**kwargs):
            (Path(args[-1])/'kernel-metadata.json').write_text('{"dataset_sources":[],"is_private":true}')
            return CompletedProcess([],0,'','')
        with patch.object(worker,'_run_kaggle_cli',side_effect=missing),patch.object(worker,'controlled_sleep'):
            with self.assertRaises(RuntimeError):worker.verify_kernel_input('owner/kernel','owner/data',{})

    def test_interactive_import_pins_version_and_preserves_cancelled_job(self):
        from subprocess import CompletedProcess
        case='MANUAL'
        src=self.root/'input.nii.gz'
        src.write_bytes(b'ct')
        suffix='a'*32
        old_job=self.db.create_job('full_3d_gpu_inference',case)
        binding=dict(manual_watch=True,kernel_ref='owner/dental-worker-'+suffix,
                     dataset_ref='owner/dental-intake-'+suffix,minimum_version=2,
                     input_sha256=worker._sha256(src),source_job_id=old_job)
        self.db.finish_job(old_job,status='cancelled',summary=binding)
        job,_=self.db.reserve_gpu_job(case)
        calls=[]
        def download(ref,case_id,out,env):
            calls.append(ref)
            (out/f'ai_cbct_result_{case_id}.zip').write_bytes(b'result')
            return CompletedProcess([],0,'','')
        with patch.object(worker,'_latest_kernel_metadata',return_value={
                 'version':3,'private':True,'datasets':[binding['dataset_ref']]}), \
             patch.object(worker,'_run_kaggle_cli',return_value=CompletedProcess([],0,'KernelWorkerStatus.COMPLETE','')), \
             patch.object(worker,'download_case_result',side_effect=download), \
             patch.object(worker,'_gpu_slot',return_value=nullcontext()), \
             patch.object(importer,'validate_and_import_zip',return_value={'staged_to_viewer':str(self.root/'AI_MANUAL')}) as ingest:
            worker._wait_for_interactive_result(self.db,job,case,src,self.root,{},binding)
        self.assertEqual(calls,[binding['kernel_ref']+'/3'])
        self.assertEqual(self.db.get_job(old_job)['status'],'cancelled')
        result=self.db.get_job(job)
        self.assertEqual(result['status'],'succeeded')
        self.assertEqual(result['summary']['source_version'],3)
        self.assertEqual(ingest.call_args.kwargs['expected_source_sha256'],binding['input_sha256'])
        self.assertEqual(ingest.call_args.kwargs['expected_input_path'],src)

    def test_interactive_reconnect_from_cancelled_route(self):
        import server
        case='RECONNECT'
        root=self.root/'intake'/case
        root.mkdir(parents=True)
        source=root/'input_canonical.nii.gz';source.write_bytes(b'original')
        suffix='f'*32
        old=self.db.create_job('full_3d_gpu_inference',case)
        self.db.finish_job(old,status='cancelled',summary={
            'kernel_ref':'owner/dental-worker-'+suffix,'dataset_ref':'owner/dental-intake-'+suffix,
            'input_sha256':worker._sha256(source),
        })
        with patch.object(server,'PIPELINE_DIR',self.root), \
             patch.object(worker,'_read_kaggle_creds',return_value={'username':'owner'}), \
             patch.object(worker,'_launch_saved_result_watcher') as launch:
            client=TestClient(create_app(self.db.db_path))
            path=f'/api/jobs/{old}/watch-kaggle-output'
            r=client.post(path)
            self.assertEqual(r.status_code,200,r.text)
            new=r.json()['job_id']
            self.assertNotEqual(old,new)
            self.assertEqual(client.post(path).json()['job_id'],new)
            self.assertEqual(self.db.get_job(new)['summary']['source_job_id'],old)
            self.assertEqual(self.db.get_job(old)['status'],'cancelled')
            launch.assert_called_once()
            with patch.object(worker,'PIPELINE_DIR',self.root):
                worker.resume_saved_result_watchers(self.db)
                self.assertEqual(launch.call_count,2)

    def test_kaggle_jobs_have_distinct_resources_and_bound_import(self):
        source = self.root/'input.nii.gz'
        source.write_bytes(b'cloud-fixture')
        resources = []
        titles = []
        imports = []
        polled = set()
        stages = []
        original_progress = worker._update_progress
        def progress(db, job, stage, percent, message, **kwargs):
            stages.append((stage, message))
            return original_progress(db, job, stage, percent, message, **kwargs)
        def cli(args, **kwargs):
            if args[:2] in (['kernels','status'], ['kernels','output']):
                self.assertTrue(args[2].endswith('/1'))
            if args[:2] == ['kernels','status'] and current_case[0] not in polled:
                polled.add(current_case[0])
                return type('Result',(),{'returncode':0,'stdout':'KernelWorkerStatus.QUEUED','stderr':''})()
            if args[:2] == ['datasets','status']:
                return type('Result',(),{'returncode':0,'stdout':'ready'})()
            if args[:2] == ['datasets','files']:
                return type('Result',(),{'returncode':0,'stdout':f'name,size\n{current_case[0]}_0000.nii,1024\n'})()
            if args[:2] == ['kernels','pull']:
                (Path(args[-1])/'kernel-metadata.json').write_text(json.dumps({'dataset_sources':[args[2].replace('dental-worker','dental-intake')],'is_private':True}))
            if args[:2] == ['datasets','create']:
                metadata = json.loads((Path(args[args.index('-p')+1])/'dataset-metadata.json').read_text())
                self.assertNotIn('--public', args)
                self.assertEqual(metadata['licenses'], [{'name':'other'}])
                self.assertIn('Original authors retain all rights', metadata['description'])
                titles.append(metadata['title'])
                resources.append(metadata['id'])
            elif args[:2] == ['kernels','push']:
                self.assertNotIn('--no-run', args)
                self.assertEqual(args[args.index('--accelerator')+1], 'NvidiaTeslaT4')
                metadata = json.loads((Path(args[args.index('-p')+1])/'kernel-metadata.json').read_text())
                self.assertTrue(metadata['is_private'])
                titles.append(metadata['title'])
                resources.append(metadata['id'])
            elif args[:2] == ['kernels','output']:
                self.assertEqual(args[-2], '--file-pattern')
                self.assertEqual(args[-1], '^ai_cbct_result_'+current_case[0]+r'\.zip$')
                (Path(args[args.index('-p')+1])/f'ai_cbct_result_{current_case[0]}.zip').write_bytes(b'fixture')
            return type('Result',(),{'returncode':0,'stdout':'complete','stderr':''})()
        def bound_import(path, **kwargs):
            imports.append(kwargs)
            return {'staged_to_viewer':str(self.root/('AI_'+current_case[0]))}
        current_case = ['A']
        with patch.object(worker,'_read_kaggle_creds',return_value={'username':'test-user','config_dir':str(self.root),'api_token':'fixture'}), \
             patch.object(worker,'_run_kaggle_cli',side_effect=cli), \
             patch.object(worker,'_update_progress',side_effect=progress), \
             patch.object(worker,'_latest_kernel_metadata',side_effect=lambda ref, env: {
                 'private':True, 'version':1, 'datasets':[ref.replace('dental-worker','dental-intake')],
             }), \
             patch.object(worker,'_patch_notebook_for_case',side_effect=lambda a,b,c: b.write_text('{}')), \
             patch.object(worker,'_remove_preview_case_if_upgraded'), \
             patch.object(importer,'validate_and_import_zip',side_effect=bound_import), \
             patch.object(worker.time,'sleep'):
            for case in ['A','B']:
                current_case[0] = case
                job = self.db.create_job('full_3d_gpu_inference',case)
                worker._execute_kaggle_full_3d(self.db,job,case,source)
                self.assertEqual(self.db.get_job(job)['status'],'succeeded',self.db.get_job(job)['error'])
        self.assertEqual(len(set(resources)),4)
        self.assertEqual(len(set(titles)),4)
        self.assertEqual(sum(stage=='waiting_for_gpu' for stage, _ in stages),2)
        self.assertFalse(any(stage=='running_gpu_inference' for stage, _ in stages))
        self.assertEqual([x['expected_case_id'] for x in imports],['A','B'])
        self.assertTrue(all(x['expected_source_sha256']==hashlib.sha256(b'cloud-fixture').hexdigest() for x in imports))

    def test_interactive_prepare_pushes_only_no_run(self):
        case = 'HANDOFF'
        job = self.db.create_job('full_3d_gpu_inference', case)
        source = self.root / 'handoff.nii.gz'
        source.write_bytes(b'handoff-fixture')
        seen = []

        def cli(args, **kwargs):
            seen.append(args)
            if args[:2] == ['kernels', 'push']:
                self.assertIn('--no-run', args)
                self.assertNotIn('--accelerator', args)
                meta = json.loads((Path(args[args.index('-p')+1])/'kernel-metadata.json').read_text())
                self.assertTrue(meta['is_private'])
                self.assertEqual(len(meta['dataset_sources']), 1)
            return type('Result', (), {'returncode':0})()

        creds = {'username':'test-user', 'config_dir':str(self.root), 'api_token':'fixture'}
        with patch.object(worker, '_read_kaggle_creds', return_value=creds), \
             patch.object(worker, '_run_kaggle_cli', side_effect=cli), \
             patch.object(worker, 'wait_for_ct_dataset', return_value=case+'_0000.nii'), \
             patch.object(worker, 'verify_kernel_input') as verified, \
             patch.object(worker, '_wait_for_interactive_result') as watch:
            worker._execute_kaggle_full_3d(self.db, job, case, source, interactive=True)
        self.assertEqual([cmd[:2] for cmd in seen], [['datasets','create'],['kernels','push']])
        binding = watch.call_args.args[-1]
        self.assertTrue(binding['manual_watch'])
        self.assertEqual(binding['input_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(verified.call_args.args[:2], (binding['kernel_ref'], binding['dataset_ref']))

    def test_watcher_resumes_without_submitting_and_keeps_input_binding(self):
        case='RESUME'; job,_=self.db.reserve_gpu_job(case)
        source=self.root/'input.nii.gz';source.write_bytes(b'original-cloud-input')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        receipt={'case_id':case,'job_id':job,'input_snapshot':str(source),'input_sha256':digest,
            'kernel_ref':'test-user/dental-worker-'+job.replace('-',''),
            'report_path':str(self.root/'report.json')}
        manifest=self.root/'receipt.json';manifest.write_text(json.dumps(receipt))
        for name in ('WORKLOG.md','CHANGELOG.md'):(self.root/name).write_text('fixture\n')
        calls=[]; states=iter(['KernelWorkerStatus.QUEUED','KernelWorkerStatus.COMPLETE'])
        def cli(args,**kwargs):
            calls.append(args[:2])
            value=next(states) if args[:2]==['kernels','status'] else ''
            return type('Result',(),{'returncode':0,'stdout':value,'stderr':''})()
        with patch.object(watcher,'ROOT',self.root), \
             patch.object(watcher,'DentalLocalDB',return_value=self.db), \
             patch.object(worker,'_read_kaggle_creds',return_value={'username':'test-user','config_dir':str(self.root)}), \
             patch.object(worker,'_gpu_slot',return_value=nullcontext()), \
             patch.object(worker,'_run_kaggle_cli',side_effect=cli), \
             patch.object(worker,'_remove_preview_case_if_upgraded'), \
             patch.object(watcher.time,'sleep'), \
             patch.object(importer,'validate_and_import_zip',return_value={'staged_to_viewer':str(self.root/'AI_RESUME')}) as validate:
            watcher.run(manifest,minutes=1)
        self.assertEqual(calls,[['kernels','status'],['kernels','status'],['kernels','output']])
        self.assertEqual(validate.call_args.kwargs['expected_source_sha256'],digest)
        self.assertEqual(validate.call_args.kwargs['expected_input_path'],source)
        self.assertEqual(validate.call_args.kwargs['expected_case_id'],case)
        self.assertEqual(self.db.get_job(job)['status'],'succeeded',self.db.get_job(job)['error'])
        self.assertFalse(json.loads((self.root/'report.json').read_text(encoding='utf-8'))['new_case_browser_verified'])
        receipt['input_sha256']='wrong';manifest.write_text(json.dumps(receipt))
        with patch.object(watcher,'ROOT',self.root), \
             patch.object(watcher,'DentalLocalDB',return_value=self.db), \
             patch.object(worker,'_read_kaggle_creds') as credentials:
            with self.assertRaisesRegex(ValueError,'snapshot changed'):
                watcher.run(manifest,minutes=1)
            credentials.assert_not_called()

    def test_preview_cleanup_preserves_expert_case(self):
        folder = self.root/'assets'/'real-cbct'
        folder.mkdir(parents=True)
        (folder/'expert').mkdir()
        (folder/'cases.json').write_text(json.dumps({'cases':[{'id':'expert'}]}))
        with patch.object(worker,'PROJECT_ROOT',self.root):
            worker._remove_preview_case_if_upgraded('expert','AI_expert')
        self.assertTrue((folder/'expert').is_dir())

    def test_review_rejects_wrong_case_and_unresolved_finalize(self):
        c=TestClient(create_app(self.root/'api.sqlite'))
        self.assertEqual(c.post('/api/cases/A/reviews',json={'payload':{'case_id':'B'}}).status_code,400)
        payload={'case_id':'A','review_complete':True,'annotations':[{'status':'pending_review'}]}
        self.assertEqual(c.post('/api/cases/A/reviews',json={'payload':payload}).status_code,409)
        payload['annotations'][0]['status']='confirmed'
        self.assertEqual(c.post('/api/cases/A/reviews',json={'payload':payload}).status_code,200)


if __name__ == '__main__':
    unittest.main(verbosity=2)
