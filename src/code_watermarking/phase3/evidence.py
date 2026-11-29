"""Source-only green evidence with model-mass adjustment.

The variance normalization is a descriptive statistic. Token dependence,
deduplication and model misspecification require empirical calibration.
"""
from __future__ import annotations

import math
from statistics import mean

from code_watermarking.watermark.green_red import green_tokens


def summarize_evidence(features: list[dict], *, min_positions: int = 20,
                       variance_floor: float = 1e-8) -> dict:
    if min_positions < 1 or variance_floor <= 0:
        raise ValueError('Invalid evidence configuration')
    n=len(features)
    for row in features:
        q=row['green_probability_mass']
        if not math.isfinite(q) or not 0 <= q <= 1:
            raise ValueError('Invalid green probability mass')
    green=sum(int(row['green']) for row in features)
    expected=math.fsum(row['green_probability_mass'] for row in features)
    variance=math.fsum(row['green_probability_mass']*(1-row['green_probability_mass']) for row in features)
    evidence=green-expected
    raw=(2*green-n)/math.sqrt(n) if n else None
    adjusted=evidence/math.sqrt(variance) if n and variance>=variance_floor else None
    return {'scored_tokens':n,'green_count':green,'green_fraction':green/n if n else None,
            'mean_green_set_cardinality':mean(row['green_set_cardinality'] for row in features) if n else None,
            'mean_green_probability_mass':expected/n if n else None,
            'expected_green_count':expected,'variance_sum':variance,'evidence_sum':evidence,
            'continuous_raw_z':raw,'raw_z':raw if n>=min_positions else None,
            'continuous_adjusted_evidence':adjusted,
            'adjusted_evidence':adjusted if n>=min_positions else None}


def reliability(n: int, *, minimum: int = 5, tau: float = 20.) -> float:
    if minimum < 1 or tau <= 0 or n < 0:
        raise ValueError('Invalid reliability configuration')
    return n/(n+tau) if n>=minimum else 0.


def distinct_trigrams(ids):
    """Yield first occurrence of each source trigram, matching the old detector."""
    seen=set()
    for index in range(2,len(ids)):
        gram=tuple(ids[index-2:index+1])
        if gram not in seen:
            seen.add(gram)
            yield index,gram


def source_features(source, tokenizer, lm, device, *, mode='sweet', key=b'',
                    entropy_threshold=.05, head=None, switch_threshold=.5,
                    fraction=.5,model_cache=None):
    """Compute every quantity from the extracted source and frozen model only."""
    import torch
    if source is None:
        return {'status':'no_extraction','features':[],'token_ids':[]}
    ids=tokenizer(source,add_special_tokens=False)['input_ids']
    if tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=source:
        return {'status':'roundtrip_mismatch','features':[],'token_ids':ids}
    if len(ids)<3:
        return {'status':'too_short','features':[],'token_ids':ids}
    if mode not in ('sweet','green_red','codetracer'):
        raise ValueError('Unknown detector mode')
    if mode!='codetracer' and not key:
        raise ValueError('Key required for keyed detector')
    if mode=='codetracer' and head is None:
        raise ValueError('CodeTracer head required')
    with torch.inference_mode():
        cached=model_cache.get(source) if model_cache is not None else None
        if cached is not None and cached[0]==ids:
            probabilities,entropies=cached[1],cached[2]
        else:
            logits=lm(input_ids=torch.tensor([ids],device=device),use_cache=False).logits[0].float()
            probabilities=logits.softmax(-1)
            entropies=torch.special.entr(probabilities).sum(-1)
            if model_cache is not None:
                model_cache[source]=(ids,probabilities,entropies)
                if len(model_cache)>8:model_cache.pop(next(iter(model_cache)))
        features=[]
        trigrams=(list((index,tuple(ids[index-2:index+1])) for index in range(2,len(ids)))
                  if mode=='sweet' else list(distinct_trigrams(ids)))
        head_results={}
        if mode=='codetracer':
            for start in range(0,len(trigrams),16):
                subset=trigrams[start:start+16]
                contexts=torch.tensor([gram[:2] for _,gram in subset],device=device)
                prediction=head(contexts)
                switches=prediction['switch'].reshape(-1).sigmoid()
                order=torch.sort(prediction['logits'],descending=True,dim=-1).indices[:,:prediction['logits'].shape[-1]//2]
                for offset,(index,gram) in enumerate(subset):
                    head_results[index]=(float(switches[offset]),order[offset])
        scored_grams=set()
        for index,gram in trigrams:
            entropy=float(entropies[index-1])
            if mode=='sweet' and entropy<=entropy_threshold:
                continue
            if gram in scored_grams:
                continue
            scored_grams.add(gram)
            context=gram[:2]
            switch=None
            if mode=='codetracer':
                switch,green=head_results[index]
                if switch<=switch_threshold:
                    continue
                cardinality=int(green.numel())
                membership=bool((green==gram[2]).any())
            else:
                green=green_tokens(context,probabilities.shape[-1],key=key,fraction=fraction)
                cardinality=len(green)
                membership=gram[2] in green
                green=torch.tensor(list(green),device=device,dtype=torch.long)
            q=float(probabilities[index-1,green].sum())
            features.append({'position':index,'green':membership,
                             'green_probability_mass':min(1.,max(0.,q)),
                             'green_set_cardinality':cardinality,
                             'vocab_size':probabilities.shape[-1],
                             'entropy':entropy,'switch_probability':switch})
    return {'status':'ok','features':features,'token_ids':ids}


def score_source(source,tokenizer,lm,device,**kwargs):
    result=source_features(source,tokenizer,lm,device,**kwargs)
    return {**result,**summarize_evidence(result['features'])}
