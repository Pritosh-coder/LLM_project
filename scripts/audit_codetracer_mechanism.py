"""Explain CodeTracer reproduction mechanics using Phase 2 traces."""
import argparse
import json
from pathlib import Path
from statistics import mean
import zipfile

DEFAULT=Path.home()/'Downloads'/'phase2_results.zip'


def audit(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        records=[json.loads(archive.read(n)) for n in archive.namelist()
                 if n.startswith('records/') and n.endswith('.json')]
    result={'vocab_size':96640,'green_set_cardinality':48320,
            'cardinality_fraction':.5,'sft_target_entropy_nats':1.2,
            'generation_entropy_threshold_nats':.05,'generation_switch_threshold':.5,
            'detector_min_scored':20,'source_only_detector':True,
            'green_construction':'deterministic top half of SFT head logits for preceding two tokens',
            'by_protocol':{}}
    for protocol in ('legacy','chat'):
        result['by_protocol'][protocol]={}
        for method in ('unwatermarked','initial','latest','fixed:2'):
            rows=[r for r in records if (r['protocol'],r['method'])==(protocol,method)]
            features=[f for r in rows for f in r['evaluations']['original']['features']]
            scored=[f for f in features if f['switch_probability']>.1]
            q=[r['mean_green_probability_mass'] for r in rows
               if r.get('mean_green_probability_mass') is not None]
            result['by_protocol'][protocol][method]={
                'n':len(rows),'mean_switch_probability':mean(f['switch_probability'] for f in features) if features else None,
                'green_fraction_switch_gt_0_1':mean(f['green'] for f in scored) if scored else None,
                'generation_green_mass_mean':mean(q) if q else None,
                'source_token_alignment_rate':mean(r['detector_tokens_contiguous_in_generation'] for r in rows) if rows else None,
                'mean_watermark_actions':mean(r['watermark_actions'] for r in rows) if rows else None}
    result['interpretation']='A half-vocabulary list does not imply 0.5 conditional token probability. The SFT head predicts next tokens; detector q must be measured from frozen model probabilities on source-only contexts. This reproduction uses deterministic top-half logits while the pinned upstream wrapper contains Gumbel-perturbed top-k during its forward path; upstream paper equivalence remains unverified.'
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path,default=Path('outputs/phase3/codetracer_mechanism.json'))
    a=p.parse_args()
    result=audit(a.archive)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(a.output)
