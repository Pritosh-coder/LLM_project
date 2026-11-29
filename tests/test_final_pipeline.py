import json
from pathlib import Path

import yaml

from code_watermarking.final_run.pipeline import synthetic_smoke
from code_watermarking.final_run.preflight import synthetic_optimizer_check,validate_config
from code_watermarking.final_run.training import pilot_passed
from code_watermarking.phase3.evaluation import native_detector


CONFIG=Path(__file__).resolve().parents[1]/'configs/final_10h.yaml'


def test_synthetic_all_stage_smoke(tmp_path):
    config=yaml.safe_load(CONFIG.read_text())
    result=synthetic_smoke(tmp_path,config)
    assert result['status']=='complete' and result['records']==18
    resumed=synthetic_smoke(tmp_path,config)
    assert resumed['records']==18
    assert (tmp_path/'final_results.zip').exists()
    assert (tmp_path/'checkpoints/selected/state.pt').exists()
    hashes=json.loads((tmp_path/'ablations/initialization.json').read_text())
    assert len(set(hashes.values()))==1
    assert (tmp_path/'FINAL_RESULTS.md').exists()
    assert all(item['status']=='complete' for item in
               json.loads((tmp_path/'stage_status.json').read_text())['stages'].values())


def test_synthetic_grpo_update_and_safe_reload(tmp_path):
    metrics=synthetic_optimizer_check(tmp_path)
    assert metrics['gradient_norm']>0
    assert metrics['parameter_change']>0
    assert metrics['steps']==1


def test_failed_pilot_does_not_allow_main():
    cfg=yaml.safe_load(CONFIG.read_text())
    allowed,checks=pilot_passed({'status':'partial','metrics':[]},cfg,.43)
    assert not allowed and not checks['complete']


def test_pilot_safeguards_report_measured_values():
    cfg=yaml.safe_load(CONFIG.read_text())
    metric={'groups':1,'informative_groups':1,'functional_correctness':.4,
            'parameter_change':.1,'action_probe_change':.1,'gradient_norm':.1,
            'reference_kl':.01,'elapsed_seconds':8.,'rollouts':8,
            'infrastructure_failures':0,'loss':0.,'steps':1}
    result={'status':'complete','metrics':[metric]}
    allowed,checks=pilot_passed(result,cfg,.43)
    assert allowed and checks['measurements']['informative_fraction']==1.
    assert checks['measurements']['seconds_per_rollout']==1.
    metric['reference_kl']=1.
    allowed,checks=pilot_passed(result,cfg,.43)
    assert not allowed and not checks['kl_controlled']
    assert checks['measurements']['max_reference_kl']==1.


def test_native_detectors_for_final_arms():
    assert native_detector('ablation_full')=='sweet'
    assert native_detector('sweet_trained')=='sweet'
    assert native_detector('codetracer_latest')=='codetracer'
    assert native_detector('green_red')=='green_red'


def test_final_config_schema():
    cfg=yaml.safe_load(CONFIG.read_text())
    validate_config(cfg)
    cfg['context_width']=3
    try:validate_config(cfg)
    except ValueError:pass
    else:raise AssertionError('Changed green-set context was accepted')
