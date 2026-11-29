"""Summarize cached Phase 2 stopping, extraction and action diagnostics."""
import argparse
import json
from pathlib import Path
from statistics import mean


def analyze(folder):
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in folder.glob('*.json')]
    result=[]
    for protocol in sorted({r['protocol'] for r in rows}):
        for method in sorted({r['method'] for r in rows if r['protocol']==protocol}):
            arm=[r for r in rows if (r['protocol'],r['method'])==(protocol,method)]
            result.append({'protocol':protocol,'method':method,'n':len(arm),
                'stopping_reasons':{reason:sum(r['stopping_reason']==reason for r in arm) for reason in sorted({r['stopping_reason'] for r in arm})},
                'extraction_rate':mean(r['extraction_success'] for r in arm),
                'mean_generated_tokens':mean(r['generated_token_count'] for r in arm),
                'mean_eligible_positions':mean(r['eligible_positions'] for r in arm),
                'mean_watermark_actions':mean(r['watermark_actions'] for r in arm)})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',type=Path,default=Path('outputs/phase2_kaggle'))
    a=p.parse_args()
    result=analyze(a.output_dir/'records')
    target=a.output_dir/'generation_diagnostics.json'
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(target)
