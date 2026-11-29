"""CPU-only coverage for persistent inference scheduling and recovery."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

from code_watermarking.final_run.scheduler import Budget
from code_watermarking.final_run.training import policy_hash
from code_watermarking.final_run.workers import (
    InferencePool, WorkerFailure, _synthetic_worker, assemble_groups, assignment,
    throughput_probe,
)
from code_watermarking.phase3.policy import SweetStrengthPolicy


def jobs():
    return [{'kind':'train','job_id':f't:0:7:{i}','row':{'task_id':7},
             'round_index':0,'rollout_index':i,'seed':700+i} for i in range(8)]


def test_candidate_partition_and_complete_groups():
    work=jobs()
    assert [assignment(job,2) for job in work]==[0,1]*4
    results={job['job_id']:({'seed':job['seed']},None) for job in reversed(work)}
    group=assemble_groups(results,work,8)[(0,7)]
    assert [record['seed'] for record,_ in group]==list(range(700,708))
    with pytest.raises(WorkerFailure,match='Missing candidate'):
        assemble_groups(dict(list(results.items())[:-1]),work,8)


def test_persistent_workers_sync_reproducibility_and_fallback():
    policy=SweetStrengthPolicy(4)
    with torch.no_grad():policy.bias.fill_(0.2)
    pool=InferencePool({},gpu_ids=(0,1),target=_synthetic_worker,
                       startup_timeout=30,job_timeout=30)
    try:
        assert pool.worker_count==2
        first=pool.run_jobs(jobs(),policy=policy,policy_sha256=policy_hash(policy))
        assert [first[job['job_id']][0]['seed'] for job in jobs()]==list(range(700,708))
        assert {str(i) for i in pool.report()['per_gpu']}=={'0','1'}
        with torch.no_grad():policy.bias.add_(0.1)
        second=pool.run_jobs(jobs(),policy=policy,policy_sha256=policy_hash(policy))
        assert first==second
        assert pool.current_sha==policy_hash(policy)
    finally:pool.close()
    fallback=InferencePool({'fail_second':True},gpu_ids=(0,1),
                           target=_synthetic_worker,startup_timeout=30,job_timeout=30)
    try:
        assert fallback.worker_count==1
        assert fallback.run_jobs(jobs())['t:0:7:7'][0]['seed']==707
        assert fallback.report()['worker_failures'][0]['stage']=='startup'
    finally:fallback.close()


def test_runtime_worker_failure_replays_on_one_gpu():
    pool=InferencePool({'fail_job_on_second':True},gpu_ids=(0,1),
                       target=_synthetic_worker,startup_timeout=30,job_timeout=30)
    try:
        returned=pool.run_jobs(jobs())
        assert len(returned)==8 and pool.worker_count==1
        assert pool.report()['worker_failures'][0]['stage']=='runtime'
    finally:pool.close()


def test_budget_keeps_evaluation_reserve_under_parallel_throughput():
    now=[0.]
    stages={'preflight':15,'pilot':25,'main':210,'ablations':50,
            'calibration':30,'benchmark':120,'report':30}
    budget=Budget(450,stages,clock=lambda:now[0],hard_minutes=480)
    budget.begin('main')
    assert budget.reserve('main',calibration_available=False)==150*60
    assert budget.allow('main',60,calibration_available=False,margin=0)
    now[0]=300*60
    budget.begin('main')
    assert not budget.allow('main',60,calibration_available=False,margin=0)
    assert budget.hard_remaining()==180*60


def test_probe_drops_slow_second_worker(monkeypatch):
    class Pool:
        worker_count=2
        failures=[]
        def run_jobs(self,work,**kwargs):return {}
        def single_fallback(self,reason):self.worker_count=1
    class ProbeBudget:
        def estimate(self,*args):return 10.
        def allow(self,*args,**kwargs):return True
        def observe(self,*args,**kwargs):pass
    import code_watermarking.final_run.workers as workers
    times=iter((0.,2.,2.,3.))
    monkeypatch.setattr(workers.time,'monotonic',lambda:next(times))
    rows=[{'task_id':i} for i in range(10)]
    result=throughput_probe(Pool(),rows,{'dual_gpu':{'minimum_speedup':1.1},
        'default_benchmark_arm_seconds':1.,'batch_margin_seconds':0.},ProbeBudget())
    assert result['status']=='single_fallback' and result['speedup']==0.5
