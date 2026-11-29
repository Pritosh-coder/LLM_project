"""CPU-only integrity and descriptive audit of exported Phase 2 diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import zipfile

DEFAULT=Path.home()/'Downloads'/'phase2_results.zip'


def audit(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt Phase 2 ZIP member')
        manifest=json.loads(archive.read('export_manifest.json'))
        for name,spec in manifest.items():
            data=archive.read(name)
            if len(data)!=spec['bytes'] or hashlib.sha256(data).hexdigest()!=spec['sha256']:
                raise ValueError(f'Phase 2 manifest mismatch: {name}')
        names=archive.namelist()
        records=[json.loads(archive.read(n)) for n in names if n.startswith('records/') and n.endswith('.json')]
        calibration=[n for n in names if n.startswith('calibration/') and n.endswith('.json')]
        sensitivity=json.loads(archive.read('detector_sensitivity.json'))
        aggregate=json.loads(archive.read('aggregate.json'))
        status=json.loads(archive.read('status.json'))
        report={'archive':str(path),'manifest_verified_files':len(manifest),
                'status':status,'development_generations':len(records),
                'calibration_generations':len(calibration),'sensitivity_rows':len(sensitivity),
                'by_protocol':{},'policy_action_probe':json.loads(archive.read('policy_action_probe.json'))}
        for protocol in ('legacy','chat'):
            rows=[r for r in records if r['protocol']==protocol]
            report['by_protocol'][protocol]={'n':len(rows),
                'mean_generation_length':mean(r['generated_token_count'] for r in rows),
                'truncation_rate':mean(r['length_limit_reached'] for r in rows),
                'functional_correctness':mean(r['evaluations']['original']['passed'] for r in rows
                    if type(r['evaluations']['original']['passed']) is bool),
                'methods':{x['method']:{'coverage':x['coverage'],'mean_z':x['mean_z']}
                           for x in aggregate['summary'] if x['protocol']==protocol}}
        report['matched_initial_latest_code_equal']=all(row['exact_code'] for row in aggregate['equality']
                        if row['pair']=='initial_vs_latest')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path,default=Path('outputs/phase3/phase2_audit.json'))
    a=p.parse_args()
    result=audit(a.archive)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('by_protocol','policy_action_probe')},indent=2))
