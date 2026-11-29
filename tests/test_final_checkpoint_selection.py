import torch
import pytest

from code_watermarking.final_run.pipeline import _select_final
from code_watermarking.final_run.training import save_policy
from code_watermarking.phase3.policy import SweetStrengthPolicy


def _metrics(value,cursor):
    return {'mean_reward':value,'coverage':.5,'correctness':.5,
            'detectability':.5,'robustness':.5,'cursor':cursor}


def test_pilot_can_win_development_selection_over_later_main(tmp_path):
    policy=SweetStrengthPolicy(4)
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-3)
    save_policy(tmp_path/'checkpoints/pilot/best/state.pt',policy,optimizer,'trial',
                cursor=4,optimizer_updates=8,selection_metrics=_metrics(.7,4))
    with torch.no_grad():policy.bias.fill_(.25)
    save_policy(tmp_path/'checkpoints/main/best/state.pt',policy,optimizer,'trial',
                cursor=10,optimizer_updates=28,selection_metrics=_metrics(.6,10))
    selected=_select_final(tmp_path,policy,optimizer,'trial',
                           {'model_revision':'synthetic','tokenizer_sha256':'synthetic',
                            'strength_bounds':[0.,4.],'reward':{}})
    assert selected['source']=='pilot_best'
    assert (tmp_path/'checkpoints/selected/state.pt').exists()


def test_selected_policy_cannot_change_after_test_records(tmp_path):
    policy=SweetStrengthPolicy(4)
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-3)
    save_policy(tmp_path/'checkpoints/initial/state.pt',policy,optimizer,'trial',cursor=0,
                optimizer_updates=0)
    cfg={'model_revision':'synthetic','tokenizer_sha256':'synthetic',
         'strength_bounds':[0.,4.],'reward':{}}
    _select_final(tmp_path,policy,optimizer,'trial',cfg,allow_trained=False)
    with torch.no_grad():policy.bias.fill_(.25)
    save_policy(tmp_path/'checkpoints/pilot/best/state.pt',policy,optimizer,'trial',
                cursor=1,optimizer_updates=2,selection_metrics=_metrics(.7,1))
    records=tmp_path/'benchmark/records';records.mkdir(parents=True)
    (records/'test.json').write_text('{}')
    with pytest.raises(ValueError):_select_final(tmp_path,policy,optimizer,'trial',cfg)
