"""Restore a verified trained policy into a fresh evaluation-only run directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def prepare(checkpoints, config, output):
    import yaml
    from download_research_checkpoints import ARCHIVES, verify
    from restore_final_run import restore
    from code_watermarking.final_run.io import atomic_json
    from code_watermarking.final_run.training import policy_hash
    from code_watermarking.overnight.core import load_state
    from code_watermarking.phase3.policy import SweetStrengthPolicy

    verify(checkpoints, ARCHIVES['adaptive'][1])
    cfg = yaml.safe_load(Path(config).read_text(encoding='utf-8'))
    with ZipFile(checkpoints) as archive:
        archived = yaml.safe_load(archive.read('config_resolved.yaml'))
        scientific = {key:value for key,value in archived.items() if key not in
                      ('model_revision','tokenizer_sha256','trajectory_precision')}
        if cfg != scientific:
            raise ValueError('Scientific configuration differs from trained checkpoint')
        run_hash = json.loads(archive.read('run_fingerprint.json'))['sha256']
        selection = json.loads(archive.read('training/final_checkpoint_selection.json'))
        if selection['source'] != 'main_best':
            raise ValueError('Expected the validated main-best policy')
    output = Path(output)
    restore((checkpoints,), output)
    policy = SweetStrengthPolicy(2240)
    state = load_state(output/'checkpoints/selected/state.pt',run_hash)
    policy.load_state_dict(state['model'])
    if policy_hash(policy) != state['policy_sha256'] or (
        state['policy_sha256'] != selection['source_policy_sha256']):
        raise ValueError('Restored selected policy identity changed')
    status = output/'stage_status.json'
    if not status.exists():
        cfg_hash = hashlib.sha256(json.dumps({**cfg,'trajectory_precision':'fp32_v2'},
                                             sort_keys=True).encode()).hexdigest()
        atomic_json(status,{'config_sha256':cfg_hash,'runtime_consumed_seconds':0.,
            'stages':{'preflight':{'status':'pending'},
                'pilot':{'status':'complete','continuation_allowed':True,
                         'source':'verified adaptive checkpoint archive'},
                'main':{'status':'complete','optimizer_updates':selection['optimizer_updates'],
                        'source':'verified adaptive checkpoint archive'},
                'ablations':{'status':'pending'},'calibration':{'status':'pending'},
                'benchmark':{'status':'pending'},'report':{'status':'pending'}}})
    return {'output':str(output),'scientific_fingerprint':run_hash,
            'selected_policy_sha256':state['policy_sha256'],
            'stage_status_created':status.is_file()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.checkpoints,args.config,args.output),indent=2))
