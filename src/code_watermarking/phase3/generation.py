"""Chat-protocol adaptive SWEET generation with frozen keyed green sets."""
from __future__ import annotations

import math

import numpy as np
import torch

from code_watermarking.watermark.green_red import green_tokens
from code_watermarking.overnight.generate import KEY
from code_watermarking.overnight.generation_protocol import prompt_for,complete_fence,extract_solution
from .policy import context_features,sample_action


@torch.inference_mode()
def generate_sweet(row,lm,tok,device,seed,cfg,*,fixed_bias=None,policy=None,
                   action_mode='sampled'):
    if (fixed_bias is None)==(policy is None):
        raise ValueError('Choose exactly one fixed bias or policy')
    if fixed_bias is not None and (not math.isfinite(fixed_bias) or fixed_bias<0):
        raise ValueError('Invalid fixed SWEET bias')
    if action_mode not in ('sampled','mean'):
        raise ValueError('Unknown policy action mode')
    maximum=cfg['max_new_tokens']
    prompt=prompt_for(row,tok,'chat')
    ctx=tok(prompt,return_tensors='pt',add_special_tokens=False)['input_ids'].to(device)
    prompt_ids=ctx[0].tolist()
    token_rng=torch.Generator(device=device).manual_seed(seed)
    action_rng=torch.Generator(device=device).manual_seed(seed+1_000_000)
    eos={int(tok.eos_token_id)}
    model_eos=lm.generation_config.eos_token_id
    if model_eos is not None:
        eos.update(model_eos if isinstance(model_eos,(list,tuple,set)) else [model_eos])
    ids=[];decisions=[];features=[];entropies=[];green_masses=[];cardinalities=[]
    cache=None;stop='length_limit'
    for position in range(maximum):
        output=lm(input_ids=ctx,past_key_values=cache,use_cache=True,
                  output_hidden_states=policy is not None)
        cache=output.past_key_values
        logits=output.logits[:,-1,:].float()
        probs=logits.softmax(-1)
        entropy=float(torch.special.entr(probs).sum())
        entropies.append(entropy)
        decision=None
        if len(ids)>=cfg['context_width'] and entropy>cfg['entropy_threshold']:
            context=tuple(ids[-cfg['context_width']:])
            green_set=green_tokens(context,logits.shape[-1],key=KEY,fraction=cfg['green_fraction'])
            green=torch.tensor(sorted(green_set),device=device,dtype=torch.long)
            q=float(probs[0,green].sum())
            green_masses.append(q);cardinalities.append(len(green_set))
            if policy is None:
                delta=fixed_bias
                decision={'position':position,'delta':delta,'entropy':entropy,
                          'green_probability_mass':q,'green_set_cardinality':len(green_set)}
            else:
                hidden=output.hidden_states[-1][0,-1]
                feature=context_features(hidden,entropy,q,position,maximum,logits.shape[-1])
                if action_mode=='sampled':
                    action=sample_action(policy,feature,action_rng,tuple(cfg['strength_bounds']))
                else:
                    mean=policy(feature.float()).reshape(())
                    from .policy import strength_from_latent,transformed_logp
                    delta_tensor=strength_from_latent(mean,tuple(cfg['strength_bounds']))
                    action={'latent':float(mean),'mean':float(mean),'delta':float(delta_tensor),
                            'old_logp':float(transformed_logp(mean,mean,tuple(cfg['strength_bounds'])))}
                delta=action['delta']
                decision={'position':position,'entropy':entropy,'green_probability_mass':q,
                          'green_set_cardinality':len(green_set),**action}
                features.append(feature.cpu().numpy().astype(np.float16))
            if delta:
                logits[0,green]+=delta
        ctx=torch.multinomial((logits/cfg['temperature']).softmax(-1),1,generator=token_rng)
        token_id=int(ctx.item())
        ids.append(token_id)
        if decision is not None:
            decision['green_sampled']=token_id in green_set
            decisions.append(decision)
        if token_id in eos:
            stop='eos_or_end_of_turn';break
        if complete_fence(tok.decode(ids,skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False),row['entry']):
            stop='complete_fence';break
    completion=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    source=extract_solution(completion,row['entry'],'chat')
    source_ids=tok(source,add_special_tokens=False)['input_ids'] if source is not None else []
    source_start=next((start for start in range(len(ids)-len(source_ids)+1)
                       if source_ids and ids[start:start+len(source_ids)]==source_ids),None)
    aligned_actions=sum(source_start is not None and source_start+2<=item['position']<source_start+len(source_ids)
                        for item in decisions)
    actions=[x['delta'] for x in decisions if x['delta']>0]
    record={'task_id':row['task_id'],'seed':seed,'method':'sweet_adaptive' if policy else f'sweet_fixed:{fixed_bias:g}',
            'protocol':'chat','prompt_token_ids':prompt_ids,'token_ids':ids,
            'action_mode':action_mode,
            'generated_token_count':len(ids),'completion':completion,'source':source,
            'extraction_success':source is not None,'syntax_valid':source is not None,
            'stopping_reason':stop,'length_limit_reached':stop=='length_limit',
            'eos_reached':stop=='eos_or_end_of_turn','decisions':decisions,
            'detector_tokens_contiguous_in_generation':source_start is not None,
            'source_context_aligned_actions':aligned_actions,
            'source_context_alignment_rate':aligned_actions/len(decisions) if decisions else None,
            'entropy_context_note':'Generation uses prompt-inclusive entropy; detector uses source-only entropy.',
            'eligible_positions':len(decisions),'watermark_actions':len(actions),
            'strength_mean':float(np.mean(actions)) if actions else None,
            'strength_std':float(np.std(actions)) if actions else None,
            'mean_green_probability_mass_generation':float(np.mean(green_masses)) if green_masses else None,
            'mean_green_set_cardinality_generation':float(np.mean(cardinalities)) if cardinalities else None,
            'pre_bias_entropies':entropies}
    feature_array=np.stack(features) if features else np.empty((0,policy.in_features if policy else 0),dtype=np.float16)
    return record,feature_array
