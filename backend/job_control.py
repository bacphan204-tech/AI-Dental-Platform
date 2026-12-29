"""Cooperative local job control. Pausing monitoring does not freeze a remote GPU."""
import subprocess
import threading
import time
from contextlib import contextmanager

_context=threading.local()
ACTIVE_JOBS=set()


class JobCancelled(Exception):
    pass


def checkpoint(db, job_id, allow_pause=True):
    while True:
        job=db.get_job(job_id)
        command=db.job_command(job_id)
        if command=='cancel' or not job or job['status']=='cancelled':
            raise JobCancelled('Đã hủy xử lý local; CT và bản duyệt được giữ nguyên.')
        if command!='pause' or not allow_pause:
            return
        db.set_job_paused(job_id)
        time.sleep(.25)


@contextmanager
def bind_job(db, job_id):
    previous=getattr(_context,'job',None)
    _context.job=(db,job_id)
    ACTIVE_JOBS.add(job_id)
    try:
        yield
    finally:
        ACTIVE_JOBS.discard(job_id)
        _context.job=previous


def current_checkpoint(allow_pause=True):
    context=getattr(_context,'job',None)
    if context:checkpoint(*context,allow_pause=allow_pause)


def controlled_sleep(seconds):
    current_checkpoint()
    remaining=seconds
    while remaining>0:
        current_checkpoint()
        step=min(.25,remaining)
        time.sleep(step)
        remaining-=step


def run_command(cmd, *, timeout, **kwargs):
    current_checkpoint()
    process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,**kwargs)
    deadline=time.monotonic()+timeout
    try:
        while True:
            current_checkpoint(allow_pause=False)
            remaining=deadline-time.monotonic()
            if remaining<=0:raise subprocess.TimeoutExpired(cmd,timeout)
            try:
                out,err=process.communicate(timeout=min(.5,remaining))
                break
            except subprocess.TimeoutExpired:
                pass
        current_checkpoint()
        return subprocess.CompletedProcess(cmd,process.returncode,out,err)
    except BaseException:
        if process.poll() is None:process.kill()
        process.communicate()
        raise


def cancelled_summary(job):
    summary=dict(job.get('summary') or {})
    remote=bool(summary.get('kernel_ref'))
    summary.update(stage='cancelled',message='Đã hủy xử lý local. '+(
        'Phiên Kaggle đã gửi: mở Kaggle để Stop Session; chưa xác nhận hủy cloud.' if remote else 'Không giữ hàng đợi local.'),
        remote_cancel_status='unconfirmed' if remote else 'not_submitted')
    return summary
