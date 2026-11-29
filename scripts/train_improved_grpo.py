"""Start one independent GRPO run after Phase 2 diagnostics select a mode."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def copy_sft(archive_path,out):
    with zipfile.ZipFile(archive_path) as archive:
        hashes=json.loads(archive.read('checkpoint_manifest.json'))
        original=json.loads(archive.read('configs/run_config.json'))
        for name in ('checkpoints/sft/best/state.pt','checkpoints/sft/latest/state.pt'):
            path=out/name
            path.parent.mkdir(parents=True,exist_ok=True)
            expected=hashes[name]
            if not path.exists():
                temp=path.with_suffix('.tmp')
                h=hashlib.sha256()
                with archive.open(name) as source, temp.open('wb') as target:
                    for block in iter(lambda:source.read(4*1024*1024),b''):
                        h.update(block);target.write(block)
                if h.hexdigest()!=expected:
                    temp.unlink();raise ValueError(f'SFT hash mismatch: {name}')
                os.replace(temp,path)
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
                    raise ValueError(f'Existing SFT hash mismatch: {name}')
            path.with_suffix('.sha.json').write_text(json.dumps({'sha256':expected}),encoding='utf-8')
    return original


def main():
    import yaml
    from code_watermarking.overnight.core import Budget,Deadline
    from code_watermarking.overnight.pipeline import Run,export
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'configs/improved_grpo.yaml')
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--mode',required=True,choices=['full','continuous','coverage','correctness','detect_only','ruff','average','hard_min','soft_min'])
    parser.add_argument('--protocol',choices=['legacy','chat'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    settings=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    protocol=args.protocol or settings['generation_protocol']
    archive=args.archive or Path(settings['source_checkpoint_archive'])
    out=args.output or Path(settings['output_root'])/protocol/args.mode
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError('Independent output exists; use --resume')
    out.mkdir(parents=True,exist_ok=True)
    source=copy_sft(archive,out)
    cfg=source['config']
    if cfg['sft']['epochs']!=5 or cfg['sft']['train_samples']!=374:
        raise ValueError('SFT provenance mismatch')
    cfg['sft_checkpoint_fingerprint']=source['fingerprint']
    cfg['grpo'].update(settings['grpo'])
    cfg['generation_protocol']=protocol
    if protocol=='chat' and cfg['grpo']['max_tokens']<384:
        cfg['grpo']['max_tokens']=384
    cfg['reward'].update(settings['reward'])
    cfg['reward']['mode']=args.mode
    cfg['grader_backend']='wasi'
    run=Run(cfg,out,Budget(settings['runtime_hours']*3600),args.resume)
    try:
        run.run('grpo-only')
    except Deadline as exc:
        run.mark('session','partial',reason=str(exc))
    finally:
        export(out,run.status)
    print('Training artifacts:',out)


if __name__=='__main__': main()
