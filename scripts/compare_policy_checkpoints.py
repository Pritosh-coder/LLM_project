"""Summarize parameter, action and matched-output differences from Phase 2."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',type=Path,default=Path('/kaggle/working/phase2_diagnostics'))
    a=p.parse_args()
    out=a.output_dir
    audit=json.loads((out/'checkpoint_audit.json').read_text(encoding='utf-8'))
    aggregate=json.loads((out/'aggregate.json').read_text(encoding='utf-8'))
    action_path=out/'policy_action_probe.json'
    actions=json.loads(action_path.read_text(encoding='utf-8')) if action_path.exists() else None
    equality=aggregate['equality']
    report={'parameters':audit['policy_comparisons'],'actions_on_shared_hidden_states':actions,
            'matched_output_equality':{f'{protocol}:{pair}':{'n':sum((r['protocol'],r['pair'])==(protocol,pair) for r in equality),
                                             'exact_tokens':sum((r['protocol'],r['pair'])==(protocol,pair) and r['exact_tokens'] for r in equality),
                                             'exact_code':sum((r['protocol'],r['pair'])==(protocol,pair) and r['exact_code'] for r in equality)}
                                       for protocol,pair in sorted({(r['protocol'],r['pair']) for r in equality})}}
    target=out/'policy_checkpoint_comparison.json'
    target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(target)


if __name__=='__main__': main()
