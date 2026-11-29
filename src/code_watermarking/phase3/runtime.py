"""Shared isolated grading and native-detector assessment for Phase 3."""
from __future__ import annotations

from code_watermarking.overnight.generate import KEY,variants
from .evidence import score_source
from .evaluation import native_detector


ATTACKS=('ruff','black','comment_removal','variable_renaming')


def assess_record(record,row,lm,tok,head,device,grader,cfg,cache,*,model_cache=None,variant_cache=None):
    method=record['method']
    detectors=('green_red','sweet','codetracer') if method=='unwatermarked' else (native_detector(method),)
    evaluations={}
    variant_key=(record['source'],record['seed'])
    if variant_cache is not None and variant_key in variant_cache:
        transformed=variant_cache[variant_key]
    else:
        transformed=variants(record['source'],record['seed'],ATTACKS)
        if variant_cache is not None:
            variant_cache[variant_key]=transformed
            if len(variant_cache)>32:variant_cache.pop(next(iter(variant_cache)))
    for detector in detectors:
        def one(source,transform_status=None):
            key=(source,detector)
            if key not in cache:
                kwargs={'mode':detector,'entropy_threshold':cfg['entropy_threshold'],
                        'fraction':cfg['green_fraction']}
                if detector=='codetracer':
                    kwargs.update(head=head,switch_threshold=cfg['codetracer_switch_threshold'])
                else:
                    kwargs['key']=KEY
                cache[key]=score_source(source,tok,lm,device,model_cache=model_cache,**kwargs)
            score=cache[key]
            # Formatter/tool failure is infrastructure missingness, not candidate failure.
            passed=None if transform_status and transform_status.startswith('failed:') else grader.grade(row,source)
            return {'score':score,'passed':passed,'source':source,
                    'transform_status':transform_status}
        evaluations[detector]={'original':one(record['source']),
            'attacks':{name:one(source,status) for name,(source,status) in transformed.items()}}
    record['evaluations']=evaluations
    record['grader_backend']=grader.backend
    return record
