"""CPU regressions for the failed second pilot batch and safe recovery."""
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from code_watermarking.phase3.policy import (PolicyContextError,SweetStrengthPolicy,
    context_features,sample_action,update)
from code_watermarking.final_run.workers import (DeterministicWorkerFailure,InferencePool,
    _synthetic_worker,_json_safe)
from code_watermarking.final_run.pipeline import wanted_stage


@pytest.mark.parametrize('mass', [0.,1.,-1e-7,1.000000119])
def test_rounding_scale_probability_boundaries(mass):
    feature=context_features(torch.tensor([1.,2.],dtype=torch.float16),1.,mass,1,384,10,
                             expected_hidden_size=2)
    assert feature.dtype==torch.float32
    assert 0<=feature[-2]<=1


@pytest.mark.parametrize('mass', [1.1,-.01,float('nan'),float('inf')])
def test_invalid_mass_has_structured_condition(mass):
    with pytest.raises(PolicyContextError) as raised:
        context_features(torch.ones(2),1.,mass,1,384,10,
                         diagnostics={'stage':'pilot','task_id':698})
    assert raised.value.diagnostics['stage']=='pilot'
    assert raised.value.diagnostics['task_id']==698
    assert raised.value.condition.startswith('green_mass_')


@pytest.mark.parametrize('hidden,entropy,position,max_positions,vocab,width,condition', [
    (torch.tensor([float('nan'),1.]),1.,1,384,10,2,'hidden_nonfinite'),
    (torch.tensor([float('inf'),1.]),1.,1,384,10,2,'hidden_nonfinite'),
    (torch.ones((1,2)),1.,1,384,10,2,'hidden_shape'),
    (torch.ones(2),1.,1,384,10,3,'hidden_width'),
    (torch.ones(2),float('nan'),1,384,10,2,'entropy_nonfinite'),
    (torch.ones(2),-1.,1,384,10,2,'entropy_range'),
    (torch.ones(2),3.,1,384,10,2,'entropy_range'),
    (torch.ones(2),1.,384,384,10,2,'position'),
    (torch.ones(2),1.,-1,384,10,2,'position'),
    (torch.ones(2),1.,1,0,10,2,'max_positions'),
    (torch.ones(2),1.,1,384,1,2,'vocab_size'),
])
def test_context_validation_conditions(hidden,entropy,position,max_positions,vocab,width,condition):
    with pytest.raises(PolicyContextError) as raised:
        context_features(hidden,entropy,.5,position,max_positions,vocab,
                         expected_hidden_size=width)
    assert raised.value.condition==condition


def test_fp32_trajectory_serialization_and_consecutive_updates(tmp_path):
    policy=SweetStrengthPolicy(2)
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-4)
    cfg={'updates':1,'clip':.2,'kl':.05,'grad_clip':1.,'strength_bounds':[0.,4.]}
    hashes=[]
    for batch in range(3):
        group=[]
        for index in range(8):
            feature=context_features(torch.tensor([1.125+index,2.],dtype=torch.float16),
                1.,.5,batch,384,10).numpy().astype(np.float32)
            action=sample_action(policy,torch.from_numpy(feature),
                torch.Generator().manual_seed(batch*8+index),(0.,4.))
            group.append(({'reward':float(index%2),'decisions':[action],
                           'generated_token_count':1},feature[None,:]))
        result=update(policy,optimizer,[group],cfg)
        assert result['steps']==1 and np.isfinite(result['gradient_norm'])
        hashes.append(policy.weight.detach().clone())
    assert not torch.equal(hashes[0],hashes[-1])
    from code_watermarking.final_run.training import save_policy,load_policy
    path=tmp_path/'state.pt'
    save_policy(path,policy,optimizer,'fp32_v2',cursor=3,optimizer_updates=3)
    recovered=SweetStrengthPolicy(2)
    reoptimizer=torch.optim.Adam(recovered.parameters(),lr=1e-4)
    state=load_policy(path,recovered,reoptimizer,'fp32_v2')
    assert state['cursor']==3 and state['optimizer_updates']==3
    assert torch.equal(recovered.weight,policy.weight)
    with pytest.raises(ValueError):load_policy(path,recovered,reoptimizer,'legacy')


def test_behavior_logp_mismatch_aborts_before_optimizer_step():
    policy=SweetStrengthPolicy(2)
    with torch.no_grad():policy.weight.fill_(.25)
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-4)
    original=np.array([1.0004,2.,.2,.5,.1],dtype=np.float32)
    action=sample_action(policy,torch.from_numpy(original),torch.Generator().manual_seed(3),(0.,4.))
    rounded=original.astype(np.float16)[None,:]
    group=[({'reward':float(index%2),'decisions':[action],
            'generated_token_count':1},rounded) for index in range(8)]
    before=policy.weight.detach().clone()
    with pytest.raises(PolicyContextError,match='behavior_logp_mismatch'):
        update(policy,optimizer,[group],{'updates':2,'clip':.2,'kl':.05,
                                       'grad_clip':1.,'strength_bounds':[0.,4.]})
    assert torch.equal(policy.weight,before)


def test_deterministic_worker_error_does_not_restart_gpu():
    executor=InferencePool({'deterministic_error':True},gpu_ids=(0,1),
        target=_synthetic_worker,startup_timeout=30,job_timeout=3)
    try:
        jobs=[{'kind':'benchmark','job_id':'pilot:1:698:5','row':{'task_id':698},
               'task_slot':1,'seed':41069805,'arm':'sweet_fixed:2'}]
        with pytest.raises(DeterministicWorkerFailure,match='green_mass_range'):
            executor.run_jobs(jobs)
        assert executor.worker_count==2
        assert executor.report()['worker_failures']==[]
    finally:executor.close()


def test_nonfinite_diagnostics_are_persistable_json():
    assert json.dumps(_json_safe({'mass':float('nan'),'hidden':[float('inf')]}),
                      allow_nan=False)=='{"mass": "nan", "hidden": ["inf"]}'


def test_training_only_stops_before_heldout_evaluation():
    assert [name for name in ('pilot','main','ablations','calibration','benchmark','report')
            if wanted_stage(name,'training-only',None,False)]==['pilot','main']
    assert not wanted_stage('pilot','training-only',None,True)
    assert wanted_stage('benchmark','evaluation-only',None,True)
    assert 41000000+698*100+5==41069805


def test_reassembly_invalidates_training_preflight():
    notebook=Path(__file__).resolve().parents[1]/'Kaggle_Adaptive_Training.ipynb'
    cells=json.loads(notebook.read_text(encoding='utf-8'))['cells']
    assert len(cells)==5
    assert 'GPU_TRAINING_PREFLIGHT_PASSED = False' in ''.join(cells[0]['source'])
    assert 'GPU_TRAINING_PREFLIGHT_PASSED = True' in ''.join(cells[2]['source'])
    assert 'assert GPU_TRAINING_PREFLIGHT_PASSED' in ''.join(cells[3]['source'])


def test_saved_failed_run_contexts_are_finite_when_downloaded():
    archive=Path.home()/'Downloads/final_results.zip'
    if not archive.is_file():pytest.skip('Kaggle failed-run archive not downloaded')
    with zipfile.ZipFile(archive) as packed:
        names=[name for name in packed.namelist()
               if name.startswith('training/rollouts/pilot/') and name.endswith('.npz')]
        if len(names)!=40:pytest.skip('Downloaded archive is not the 40-rollout failed run')
        for name in names:
            with np.load(io.BytesIO(packed.read(name)),allow_pickle=False) as item:
                assert item['hidden'].dtype==np.float16
                assert np.isfinite(item['hidden']).all()
