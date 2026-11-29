"""Strict opt-in Linux namespace candidate worker; fail closed when not supported.
No same-interpreter or unrestricted-subprocess candidate execution is available.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from code_watermarking.utils.code_execution import apptainer_python_command
from code_watermarking.evaluation.humaneval_grader import grade_humaneval
from code_watermarking.utils.humaneval_transport import CandidateTransportError, _Channel, _stop_worker
from code_watermarking.utils import humaneval_worker

class Grader:
    def __init__(self, image=None, backend='auto'):
        self.image=image; self.backend=os.environ.get('WM_GRADER_BACKEND', backend) if backend=='auto' and not image else backend; self.ready=False; self.reason='No vetted isolated worker configured'; self.cache={}; self.canonical={}
    def command(self, program):
        if self.image: return apptainer_python_command(self.image,'-c',program)
        if self.backend=='wasi':
            from . import wasi_backend
            return wasi_backend.command(program)
        if self.backend not in ('auto','bubblewrap'): raise RuntimeError('Namespace backend not selected')
        if not sys.platform.startswith('linux'): raise RuntimeError('Linux namespaces required')
        binary=shutil.which('bwrap')
        if not binary or not Path('/usr/bin/python3').exists(): raise RuntimeError('Bubblewrap and system Python are unavailable')
        # Use only the system runtime; never bind the notebook, cache, home, /opt, /etc, or /kaggle.
        # Library directories are trusted system runtime inputs, not the ML environment.
        cmd=[binary,'--unshare-all','--unshare-user','--unshare-net','--unshare-pid','--disable-userns','--die-with-parent','--new-session','--uid','65534','--gid','65534','--cap-drop','ALL','--clearenv','--setenv','PATH','/usr/bin','--setenv','LANG','C.UTF-8','--ro-bind','/usr/bin/python3','/usr/bin/python3','--ro-bind','/usr/lib','/usr/lib']
        for path in ('/lib','/lib64'):
            if Path(path).exists(): cmd += ['--ro-bind',path,path]
        return cmd+['--proc','/proc','--dev','/dev','--tmpfs','/tmp','--chdir','/tmp','/usr/bin/python3','-IB','-c',program]
    def env(self):
        if self.backend=='wasi' and not self.image:
            # These are host process settings, not inherited by the WASI guest.
            return {'PATH':os.defpath,'LANG':'C.UTF-8','HOME':os.environ.get('HOME','/tmp'),'WM_WASI_RUNTIME':os.environ.get('WM_WASI_RUNTIME','/kaggle/working/wm_wasi_runtime')}
        return {k:os.environ[k] for k in ('PATH','LANG','HOME','LD_LIBRARY_PATH') if k in os.environ} if self.image else {'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'}
    @contextmanager
    def worker(self,source,entry):
        program=Path(humaneval_worker.__file__).read_text(encoding='utf-8')
        if self.backend=='wasi' and not self.image:
            from . import wasi_backend
            program=wasi_backend.worker_program(program)
        with subprocess.Popen(self.command(program),cwd='/',env=self.env(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True) as proc:
            try:
                channel=_Channel(proc)
                if channel.exchange((source,entry))!='ready': raise CandidateTransportError('Invalid worker startup reply')
                yield lambda *args,**kwargs: channel.exchange((args,kwargs))
            finally: _stop_worker(proc)
    def raw_grade(self,source,tests,entry):
        # Only trusted pinned benchmark tests execute on host. Candidate is never executed here.
        if not __debug__: raise RuntimeError('Assertions disabled')
        ns={}; exec(compile(tests,'<trusted MBPP assertions>','exec'),ns)
        with self.worker(source,entry) as candidate:
            return grade_humaneval(ns['check'],candidate)
    def health(self):
        return self.raw_grade('def f(x): return x+1','def check(f):\n    assert f(1)==2\n','f')
    def probe(self):
        self.ready=False
        if self.backend=='wasi' and not self.image:
            try:
                from . import wasi_backend
                self.reason=wasi_backend.probe(self); self.ready=True
            except Exception as e: self.reason=f'WASI isolation unavailable: {type(e).__name__}: {e}'
            return self.ready
        if self.backend=='disabled' and not self.image: self.reason='Isolation explicitly disabled'; return False
        try:
            # A trusted probe must prove the expected namespaces and mounts, not just that a command runs.
            with tempfile.TemporaryDirectory(prefix='wm-sentinel-') as tmp:
                marker=Path(tmp)/'private'; marker.write_text('sentinel')
                code=f"import os,json\nprint(json.dumps(dict(uid=os.geteuid(),net=os.readlink('/proc/self/ns/net'),pid=os.readlink('/proc/self/ns/pid'),mnt=os.readlink('/proc/self/ns/mnt'),visible=os.path.exists({str(marker)!r}),kaggle=os.path.exists('/kaggle/working'),secrets=any(k in os.environ for k in ('HF_TOKEN','KAGGLE_KEY','KAGGLE_API_TOKEN')))))"
                p=subprocess.run(self.command(code),cwd='/',env=self.env(),capture_output=True,text=True,check=True,timeout=20)
                result=json.loads(p.stdout)
                if result['uid']==0 or result['visible'] or result['kaggle'] or result['secrets'] or any(result[k]==os.readlink('/proc/self/ns/'+k) for k in ('net','pid','mnt')): raise RuntimeError('Namespace or filesystem probe failed')
            if not self.health(): raise RuntimeError('Canonical sandbox probe failed')
            tests='def check(f):\n    assert f(1)==2\n'
            checks=['def f(x): return x','def f(x): raise SystemExit(0)','def f(x):\n    while True: pass','def f(x):\n    raise RuntimeError()','def f(x):\n    a=bytearray(400*1024**2)\n    return 2','def f(x):\n    import os\n    os._exit(0)']
            for source in checks:
                try: verdict=self.raw_grade(source,tests,'f')
                except CandidateTransportError: verdict=False
                if verdict: raise RuntimeError('Sandbox behavioral failure')
            if not self.health(): raise RuntimeError('Sandbox failed post-probe health check')
            self.ready=True; self.reason='Namespace and basic behavior probes passed; not an independent security audit'
        except Exception as e: self.reason=f'Isolation unavailable: {e}'
        return self.ready
    def canonical_ok(self,row):
        if not self.ready or not row.get('host_tests'): return False
        k=row['task_id']
        if k not in self.canonical:
            try: self.canonical[k]=self.raw_grade(row['code'],row['host_tests'],row['entry'])
            except CandidateTransportError:
                if not self.health(): raise RuntimeError('Grading infrastructure unavailable')
                self.canonical[k]=False
        return self.canonical[k]
    def grade(self,row,source):
        if not self.ready or not row.get('host_tests') or not self.canonical_ok(row): return None
        if source is None: return False
        key=(row['task_id'],source)
        if key not in self.cache:
            try: verdict=self.raw_grade(source,row['host_tests'],row['entry'])
            except CandidateTransportError: verdict=False
            if not verdict and not self.health(): raise RuntimeError('Grading infrastructure failed health check')
            self.cache[key]=verdict
        return self.cache[key]
