import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pytest
import torch
import numpy as np
from code_watermarking.overnight.core import Budget,Deadline,save_state,load_state
from code_watermarking.overnight.reward import reward,score
from code_watermarking.overnight.grpo import advantages,new_policy,update,action_loss
from code_watermarking.overnight.metrics import calibrate,summarize
from code_watermarking.overnight.grading import Grader
from code_watermarking.overnight.sft import sft_loss
from code_watermarking.robustness.comment_removal import strip_comments

CFG=dict(alpha=.25,beta=.5,worst_weight=.3)

def test_reward_correct_unscorable():
    assert reward({'passed':True,'z_score':None},{'a':{'passed':True,'z_score':None}},CFG)['reward']==1

def test_reward_incorrect():
    assert reward({'passed':False,'z_score':5},{'a':{'passed':True,'z_score':8}},CFG)['reward']==0

def test_unknown_reward_fails_closed():
    with pytest.raises(RuntimeError): reward({'passed':None,'z_score':0},{},CFG)

def test_worst_attack_penalty():
    a={'passed':True,'z_score':5}; b={'passed':False,'z_score':5}
    assert reward(a,{'a':a,'b':b},CFG)['reward']<reward(a,{'a':a,'b':a},CFG)['reward']

def test_advantage_zero_and_centered():
    assert np.all(advantages([1,1])==0)
    np.testing.assert_allclose(advantages([0,1]),[-1,1],atol=1e-6)

def test_action_ratio_and_gradient():
    p=new_policy(2,'cpu'); x=torch.tensor([[1.,0.]]); u=torch.tensor([1.]); old=-.5*(u.square()+np.log(2*np.pi))
    loss,clip,kl=action_loss(p,x,u,old,1,.2,.01); assert loss.item()==pytest.approx(-1); assert clip.item()==0 and kl.item()==0
    loss.backward(); assert p.weight.grad[0,0]<0

def test_group_update():
    p=new_policy(2,'cpu'); opt=torch.optim.Adam(p.parameters(),lr=.01)
    def row(u,r): return ({'reward':r,'decisions':[{'latent':u,'old_logp':-.5*(u*u+np.log(2*np.pi))}]},np.array([[1,0]],dtype=np.float16))
    cfg=dict(updates=2,clip=.2,kl=.01)
    m=update(p,opt,[[row(-1,0),row(1,1)]],cfg)
    assert m['steps']==2 and m['parameter_change']>0 and p.weight[0,0]>0
    m=update(p,opt,[[row(-1,1),row(1,1)]],cfg); assert m['steps']==0

def test_calibration_with_abstention():
    c=calibrate([None]*80+list(range(20)))
    assert c['threshold']==18 and c['calibration_fpr']==.01 and c['underpowered']
    s=summarize([dict(z_score=None,passed=None),dict(z_score=20,passed=True)],c['threshold'])
    assert s['coverage']==.5 and s['pass_at_1'] is None and s['detected_overall']==.5

def test_checkpoint_integrity(tmp_path):
    p=tmp_path/'state.pt'; save_state(p,dict(fingerprint='a',model={'w':torch.ones(2)}))
    assert torch.equal(load_state(p,'a')['model']['w'],torch.ones(2))
    with pytest.raises(ValueError): load_state(p,'b')
    p.write_bytes(p.read_bytes()+b'bad')
    with pytest.raises(ValueError): load_state(p,'a')

def test_budget():
    with pytest.raises(Deadline): Budget(-1).check()

def test_disabled_grader():
    g=Grader(backend='disabled'); assert not g.probe(); assert g.grade({},'raise SystemExit(0)') is None

def test_sft_gradient():
    x=torch.tensor([[0.,1.],[1.,0.]],requires_grad=True); switch=torch.zeros(2,requires_grad=True)
    loss=sft_loss({'logits':x,'switch':switch},torch.tensor([1,0]),torch.tensor([2.,0.])); loss.backward()
    assert torch.isfinite(loss) and switch.grad[0]<0 and switch.grad[1]>0

def test_comment_only_keeps_docstring():
    src='def f():\n    """doc"""\n    return "#" # remove\n'
    out=strip_comments(src); assert 'doc' in out and '"#"' in out and 'remove' not in out


def test_mocked_pipeline_stage_order(tmp_path,monkeypatch):
    import yaml
    from code_watermarking.overnight.pipeline import Run
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/kaggle_overnight.yaml').read_text())
    run=Run(cfg,tmp_path,Budget(600),False); calls=[]
    def setup():
        calls.append('setup'); run.splits={'validation':[],'test':[]}
    monkeypatch.setattr(run,'setup',setup)
    monkeypatch.setattr(run,'sft',lambda **kw:calls.append('sft'))
    monkeypatch.setattr(run,'evaluate',lambda split,*a,**kw:calls.append(split))
    monkeypatch.setattr(run,'grpo',lambda **kw:calls.append('grpo'))
    monkeypatch.setattr(run,'load_policy',lambda:calls.append('load_policy'))
    monkeypatch.setattr(run,'calibration',lambda:calls.append('calibration') or {})
    run.run('all')
    assert calls==['setup','sft','validation','grpo','load_policy','calibration','comparison','test']
